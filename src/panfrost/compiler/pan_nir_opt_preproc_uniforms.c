/*
 * Copyright (C) 2026 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "pan_nir.h"
#include "pan_compiler.h"

#include <stdlib.h>

/*
 * Uniform preprocessing.
 *
 * Unity-style GLES shaders commonly compute expressions from uniforms alone
 * (sin/cos of uniform angles, uniform*uniform products) and feed the results
 * into per-fragment math on the critical path between texture fetches. The
 * proprietary driver hoists these expressions out of the fragment shader:
 * a preprocessing pass evaluates them once per uniform change and the
 * fragment shader consumes the results as constant FAU words. Mesa computes
 * them per fragment, which dominates the runtime of the affected shaders.
 *
 * This pass finds the uniform-only subgraph: ALU operations whose transitive
 * inputs are only constants and constant-offset loads from the default
 * uniform buffer (UBO 0, the CPU-resident GL uniform storage). The subgraph
 * is serialized into the shader variant's metadata (struct pan_preproc),
 * removed from the NIR, and its boundary uses become load_push_constant of
 * fresh FAU words. The driver evaluates the program on the CPU at draw time
 * (pan_preproc_eval) and fills the FAU words, exactly where the blob keeps
 * its preprocessed values.
 *
 * The pass must run before trig lowering (pan_nir_lower_trig for Kraid,
 * instruction selection otherwise) so the program sees nir_op_fsin/fcos and
 * the CPU evaluator can substitute sinf/cosf.
 *
 * Numerical notes: every whitelisted operation is implemented in IEEE
 * arithmetic on both the GPU and the CPU, so results match bit-for-bit
 * except for the SFU approximations, where libm is more accurate and well
 * within the precision the shading language guarantees.
 *
 * All-or-nothing: if the subgraph does not fit the budgets, nothing is
 * hoisted. The budgets leave FAU room for sysvals, promoted immediates and
 * pushed UBO words, which are allocated after the preprocessed words.
 */

#define PAN_PREPROC_MAX_DEPTH 256

struct preproc_ctx {
   /* Scratch context for the pass */
   void *mem_ctx;

   /* Memoized classification: ALU instr -> uniform-only? */
   struct hash_table *uo;

   /* Value assignment: nir_def -> array of value indices, one per
    * component. Populated for every classified instruction that got a
    * program: transparent aliases alias their source's values, real
    * operations get fresh values (their FAU words).
    */
   struct hash_table *values;

   /* Defs removed from the NIR: nir_def -> value index of component 0 */
   struct hash_table *removed;

   /* Deduplication: uniform byte offset -> input value index */
   struct hash_table *inputs;

   /* Deduplication: 32-bit constant -> const value index */
   struct hash_table *consts;

   /* Program under construction */
   struct pan_preproc *pp;

   /* FAU layout under construction */
   struct pan_fau_layout *fau;

   bool bail;
};

static bool
alu_is_transparent_alias(const nir_alu_instr *alu)
{
   return nir_op_is_vec_or_mov(alu->op);
}

/* Operations the CPU evaluator implements. Everything else makes the
 * subgraph non-uniform-only.
 */
static bool
op_is_whitelisted(nir_op op)
{
   switch (op) {
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_fmul:
   case nir_op_fdiv:
   case nir_op_fmad:
   case nir_op_ffma:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fpow:
   case nir_op_flrp:
   case nir_op_fneg:
   case nir_op_fabs:
   case nir_op_fsign:
   case nir_op_fsat:
   case nir_op_fsat_signed:
   case nir_op_fclamp_pos:
   case nir_op_fcanonicalize:
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_ftrunc:
   case nir_op_fceil:
   case nir_op_ffloor:
   case nir_op_ffract:
   case nir_op_fround_even:
   case nir_op_fsin:
   case nir_op_fcos:
   case nir_op_ftanh:
   case nir_op_fquantize2f16:
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_imul_high:
   case nir_op_umul_high:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_inot:
   case nir_op_ineg:
   case nir_op_iabs:
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_ldexp:
   case nir_op_i2f32:
   case nir_op_u2f32:
   case nir_op_f2i32:
   case nir_op_f2u32:
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f32:
   case nir_op_i2i16:
   case nir_op_i2i32:
   case nir_op_u2u16:
   case nir_op_u2u32:
   case nir_op_bcsel:
   case nir_op_feq: case nir_op_feq32: case nir_op_feq_pan:
   case nir_op_fneu: case nir_op_fneu32: case nir_op_fneu_pan:
   case nir_op_flt: case nir_op_flt32: case nir_op_flt_pan:
   case nir_op_fge: case nir_op_fge32: case nir_op_fge_pan:
   case nir_op_fltu: case nir_op_fltu32: case nir_op_fltu_pan:
   case nir_op_fgeu: case nir_op_fgeu32: case nir_op_fgeu_pan:
   case nir_op_fequ: case nir_op_fequ32: case nir_op_fequ_pan:
   case nir_op_fneo: case nir_op_fneo32: case nir_op_fneo_pan:
   case nir_op_funord: case nir_op_funord32: case nir_op_funord_pan:
   case nir_op_ford: case nir_op_ford32: case nir_op_ford_pan:
   case nir_op_ilt: case nir_op_ilt32: case nir_op_ilt_pan:
   case nir_op_ige: case nir_op_ige32: case nir_op_ige_pan:
   case nir_op_ieq: case nir_op_ieq32: case nir_op_ieq_pan:
   case nir_op_ine: case nir_op_ine32: case nir_op_ine_pan:
   case nir_op_ult: case nir_op_ult32: case nir_op_ult_pan:
   case nir_op_uge: case nir_op_uge32: case nir_op_uge_pan:
   case nir_op_seq:
   case nir_op_sne:
   case nir_op_slt:
   case nir_op_sge:
      return true;
   default:
      return false;
   }
}

/* Constant-offset load from the default uniform buffer (UBO 0), the
 * CPU-resident GL uniform storage.
 */
static bool
intr_is_uniform_load(const nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_load_ubo)
      return false;

   if (!nir_src_is_const(intr->src[0]) || !nir_src_is_const(intr->src[1]))
      return false;

   /* On Valhall the UBO index is carried in a resource handle whose table
    * is PAN_TABLE_UBO (= 0); on Bifrost and older it is a plain index. Any
    * uniform buffer works: the evaluator reads the same CPU-resident
    * storage the GPU would (the cmdstream side passes the per-UBO pointers,
    * defaulting to zeros for buffers it cannot read, which is what the GPU
    * returns for an unbound block).
    */
   if (pan_res_handle_get_index(nir_src_as_uint(intr->src[0])) > UINT8_MAX)
      return false;

   unsigned bytes = intr->def.bit_size / 8;

   if (intr->def.bit_size != 32 && intr->def.bit_size != 16)
      return false;

   const uint32_t off = nir_src_as_uint(intr->src[1]);

   if ((off % bytes) != 0)
      return false;

   /* Offsets are stored in 16-bit fields */
   if (off > UINT16_MAX - (intr->def.num_components * bytes))
      return false;

   return true;
}

static bool
def_is_uniform_only(struct preproc_ctx *ctx, const nir_def *def, unsigned depth);

/* Dedup key for a uniform load: UBO index in the high bits, byte offset in
 * the low 16 (offsets are already limited to UINT16_MAX by the check).
 */
static inline uintptr_t
input_key(unsigned ubo, uint32_t off)
{
   return ((uintptr_t)ubo << 16) | off;
}

static bool
alu_is_uniform_only(struct preproc_ctx *ctx, const nir_alu_instr *alu,
                    unsigned depth);

static bool
def_is_uniform_only(struct preproc_ctx *ctx, const nir_def *def, unsigned depth)
{
   if (depth > PAN_PREPROC_MAX_DEPTH)
      return false;

   const nir_instr *instr = nir_def_instr_const(def);

   switch (instr->type) {
   case nir_instr_type_load_const:
      return true;

   case nir_instr_type_intrinsic:
      return intr_is_uniform_load(nir_instr_as_intrinsic(instr));

   case nir_instr_type_alu:
      return alu_is_uniform_only(ctx, nir_instr_as_alu(instr), depth);

   default:
      return false;
   }
}

static bool
alu_is_uniform_only(struct preproc_ctx *ctx, const nir_alu_instr *alu,
                    unsigned depth)
{
   struct hash_entry *entry = _mesa_hash_table_search(ctx->uo, alu);
   if (entry)
      return (bool)(uintptr_t)entry->data;

   bool res;

   if (depth > PAN_PREPROC_MAX_DEPTH) {
      res = false;
   } else if (alu->def.bit_size != 32 && alu->def.bit_size != 16) {
      /* The CPU evaluator is scalar 16/32-bit */
      res = false;
   } else if (alu_is_transparent_alias(alu)) {
      res = true;
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (!def_is_uniform_only(ctx, alu->src[i].src.ssa, depth + 1)) {
            res = false;
            break;
         }
      }
   } else {
      res = op_is_whitelisted(alu->op);

      for (unsigned i = 0; res && i < nir_op_infos[alu->op].num_inputs; ++i) {
         if (!def_is_uniform_only(ctx, alu->src[i].src.ssa, depth + 1))
            res = false;
      }

      /* A phi use would have to be rewritten at the end of the
       * predecessor block, which may be empty; keep such subgraphs in the
       * shader instead.
       */
      if (res) {
         nir_foreach_use(use, &alu->def) {
            if (nir_src_use_instr(use)->type == nir_instr_type_phi) {
               res = false;
               break;
            }
         }
      }
   }

   _mesa_hash_table_insert(ctx->uo, alu, (void *)(uintptr_t)res);
   return res;
}

/* While the program is built, values live in three separate index spaces
 * (inputs, constants, operation results), tagged in the top bits. They are
 * renumbered into the final contiguous space once the program is complete,
 * because later operations can still grow the input and constant arrays.
 */
#define PAN_PREPROC_TAG_INPUT 0
#define PAN_PREPROC_TAG_CONST 1
#define PAN_PREPROC_TAG_OP    2
#define PAN_PREPROC_TAG_BITS  12

static inline unsigned
preproc_tag(unsigned tag, unsigned idx)
{
   assert(idx < (1 << PAN_PREPROC_TAG_BITS));
   return (tag << PAN_PREPROC_TAG_BITS) | idx;
}

/* Resolve the value index selecting component `comp` of the source. Leaves
 * are deduplicated. Defs of emitted instructions must already have values.
 */
static unsigned
resolve_value(struct preproc_ctx *ctx, const nir_src *src, unsigned comp)
{
   nir_def *def = src->ssa;

   /* Some vecN constructions leave identity swizzles on scalar sources
    * (the builder clamps them, later passes may not); a component past
    * the end of the source always means the last component.
    */
   comp = MIN2(comp, def->num_components - 1);

   nir_instr *instr = nir_def_instr(def);

   if (instr->type == nir_instr_type_load_const) {
      nir_load_const_instr *load = nir_instr_as_load_const(instr);
      uint32_t value = nir_const_value_as_uint(load->value[comp],
                                               load->def.bit_size);

      struct hash_entry *entry =
         _mesa_hash_table_search(ctx->consts, (void *)(uintptr_t)value);
      if (entry)
         return (unsigned)(uintptr_t)entry->data;

      if (ctx->pp->nr_consts == PAN_MAX_PREPROC_CONSTS) {
         ctx->bail = true;
         return 0;
      }

      unsigned idx = ctx->pp->nr_consts;

      ctx->pp->consts[ctx->pp->nr_consts] = value;
      if (load->def.bit_size == 16)
         BITSET_SET(ctx->pp->const_16, ctx->pp->nr_consts);
      ctx->pp->nr_consts++;
      _mesa_hash_table_insert(ctx->consts, (void *)(uintptr_t)value,
                              (void *)(uintptr_t)preproc_tag(
                                 PAN_PREPROC_TAG_CONST, idx));
      return preproc_tag(PAN_PREPROC_TAG_CONST, idx);
   }

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
      assert(intr_is_uniform_load(load));

      unsigned bytes = load->def.bit_size / 8;
      uint32_t off = nir_src_as_uint(load->src[1]) + bytes * comp;
      unsigned ubo = pan_res_handle_get_index(nir_src_as_uint(load->src[0]));
      uintptr_t key = input_key(ubo, off);

      struct hash_entry *entry =
         _mesa_hash_table_search(ctx->inputs, (void *)key);
      if (entry)
         return (unsigned)(uintptr_t)entry->data;

      if (ctx->pp->nr_inputs == PAN_MAX_PREPROC_INPUTS) {
         ctx->bail = true;
         return 0;
      }

      unsigned idx = ctx->pp->nr_inputs;

      ctx->pp->input_offs[ctx->pp->nr_inputs] = off;
      ctx->pp->input_ubo[ctx->pp->nr_inputs] = ubo;
      if (load->def.bit_size == 16)
         BITSET_SET(ctx->pp->input_16, ctx->pp->nr_inputs);
      ctx->pp->nr_inputs++;
      _mesa_hash_table_insert(ctx->inputs, (void *)key,
                              (void *)(uintptr_t)preproc_tag(
                                 PAN_PREPROC_TAG_INPUT, idx));
      return preproc_tag(PAN_PREPROC_TAG_INPUT, idx);
   }

   /* Def of an emitted uniform-only instruction */
   struct hash_entry *entry = _mesa_hash_table_search(ctx->values, def);
   assert(entry && "value must be assigned before use");

   if (!entry) {
      ctx->bail = true;
      return 0;
   }

   return ((unsigned *)entry->data)[comp];
}

/* Emit the program ops for a classified uniform-only instruction.
 * Recursion emits sources first. Transparent aliases get no ops.
 */
static void
emit_op(struct preproc_ctx *ctx, nir_alu_instr *alu)
{
   if (_mesa_hash_table_search(ctx->values, &alu->def))
      return; /* already emitted */

   if (ctx->bail)
      return;

   unsigned nr_comp = alu->def.num_components;

   if (alu_is_transparent_alias(alu)) {
      /* Alias: each component of the def is a component of a source */
      unsigned *vals = ralloc_array(ctx->mem_ctx, unsigned, nr_comp);

      for (unsigned c = 0; c < nr_comp; ++c) {
         unsigned src_idx = (alu->op == nir_op_mov) ? 0 : c;

         /* A move reads component `c` through swizzle[c]; a vecN gathers
          * one component per source, each selected by that source's
          * swizzle[0] (dst.y = src1.x in the opcode's terms).
          */
         unsigned comp = (alu->op == nir_op_mov) ? alu->src[0].swizzle[c]
                                                 : alu->src[c].swizzle[0];
         vals[c] = resolve_value(ctx, &alu->src[src_idx].src, comp);
      }

      if (!ctx->bail)
         _mesa_hash_table_insert(ctx->values, &alu->def, vals);
      return;
   }

   /* Sources first */
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      nir_def *def = alu->src[i].src.ssa;

      if (nir_def_instr(def)->type == nir_instr_type_alu)
         emit_op(ctx, nir_instr_as_alu(nir_def_instr(def)));

      if (ctx->bail)
         return;
   }

   /* Resolve every source of every component first: resolving may grow
    * the input and constant arrays, and the result indices are only
    * defined once the whole value space below them is known.
    */
   unsigned nr_src = nir_op_infos[alu->op].num_inputs;
   unsigned srcs[NIR_MAX_VEC_COMPONENTS][3];

   for (unsigned c = 0; c < nr_comp; ++c) {
      for (unsigned i = 0; i < nr_src; ++i) {
         srcs[c][i] = resolve_value(ctx, &alu->src[i].src,
                                    alu->src[i].swizzle[c]);

         if (ctx->bail)
            return;
      }
   }

   /* Budget: program size, value space, FAU words */
   unsigned base = ctx->pp->nr_inputs + ctx->pp->nr_consts + ctx->pp->nr_ops;

   if ((ctx->pp->nr_ops + nr_comp) > PAN_MAX_PREPROC_OPS ||
       (base + nr_comp) >
          PAN_MAX_PREPROC_INPUTS + PAN_MAX_PREPROC_CONSTS +
          PAN_MAX_PREPROC_OPS ||
       pan_preproc_fau_word(ctx->pp->nr_ops + nr_comp - 1) >=
          PAN_MAX_PREPROC_FAU_WORDS ||
       pan_fau_available(ctx->fau) < nr_comp) {
      ctx->bail = true;
      return;
   }

   /* One scalar op per component of the result, with consecutive result
    * values so a vector def maps to consecutive FAU words.
    */
   unsigned *vals = ralloc_array(ctx->mem_ctx, unsigned, nr_comp);

   for (unsigned c = 0; c < nr_comp; ++c) {
      struct pan_preproc_op *op = &ctx->pp->ops[ctx->pp->nr_ops++];

      op->op = alu->op;
      op->nr_src = nr_src;
      op->bit_size = alu->def.bit_size;
      op->src_mods = 0;
      op->dst = preproc_tag(PAN_PREPROC_TAG_OP, ctx->pp->nr_ops - 1);
      vals[c] = op->dst;

      memset(op->src, 0, sizeof(op->src));
      for (unsigned i = 0; i < nr_src; ++i)
         op->src[i] = srcs[c][i];
   }

   _mesa_hash_table_insert(ctx->values, &alu->def, vals);
}

struct rewrite_state {
   struct preproc_ctx *ctx;
   bool progress;
};

static bool
rewrite_src_cb(nir_src *src, void *data)
{
   struct rewrite_state *state = data;
   struct preproc_ctx *ctx = state->ctx;

   if (!src->ssa)
      return true;

   struct hash_entry *entry = _mesa_hash_table_search(ctx->removed, src->ssa);
   if (!entry)
      return true;

   unsigned base = (unsigned)(uintptr_t)entry->data;
   nir_def *def = src->ssa;
   nir_instr *use = nir_src_use_instr(src);

   /* The value is a draw constant, so the load may be emitted anywhere
    * that dominates the use; right before the use is always safe. Phi
    * users are rejected by the classification, so nothing else is needed.
    */
   nir_builder b = nir_builder_at(nir_before_instr(use));

   nir_def *load = nir_load_push_constant(
      &b, def->num_components, 32, nir_imm_int(&b, base * 4),
      .align_mul = 4, .align_offset = 0);

   /* 16-bit values are pushed zero-extended in 32-bit FAU words; narrow
    * here so the consumer sees the type it expects.
    */
   if (def->bit_size == 16)
      load = nir_u2u16(&b, load);

   nir_src_rewrite(src, load);
   state->progress = true;
   return true;
}

bool
pan_nir_opt_preproc_uniforms(nir_shader *nir, struct pan_shader_info *info)
{
   /* The first four FAU words are reserved for blend constants, which
    * pan_nir_opt_push_ubo / bi_opt_push_ubo add afterwards.
    */
   assert(info->fau.count == 0 && "uniform preprocessing must run first");

   memset(&info->preproc, 0, sizeof(info->preproc));

   static bool dump = false;
   static bool dump_done = false;
   if (!dump_done) {
      dump = getenv("PAN_PREPROC_DUMP") != NULL;
      dump_done = true;
   }

   if (getenv("PAN_PREPROC_DISABLE"))
      return false;

   struct preproc_ctx ctx = {
      .mem_ctx = ralloc_context(NULL),
      .uo = NULL,
      .values = NULL,
      .removed = NULL,
      .inputs = NULL,
      .consts = NULL,
      .pp = &info->preproc,
      .fau = &info->fau,
   };

   ctx.uo = _mesa_pointer_hash_table_create(ctx.mem_ctx);
   ctx.values = _mesa_pointer_hash_table_create(ctx.mem_ctx);
   ctx.removed = _mesa_pointer_hash_table_create(ctx.mem_ctx);
   ctx.inputs = _mesa_pointer_hash_table_create(ctx.mem_ctx);
   ctx.consts = _mesa_pointer_hash_table_create(ctx.mem_ctx);

   /* Phase 1: classify the uniform-only subgraph */
   bool any = false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            if (alu_is_uniform_only(&ctx, nir_instr_as_alu(instr), 0))
               any = true;
         }
      }
   }

   if (any) {
      /* Reserve the blend constant slots; the preprocessed words follow */
      info->fau.count = PAN_PREPROC_FAU_BASE;

      /* Phase 2: emit the program (recursion orders sources first) */
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;

               nir_alu_instr *alu = nir_instr_as_alu(instr);
               struct hash_entry *entry = _mesa_hash_table_search(ctx.uo, alu);

               if (entry && (bool)(uintptr_t)entry->data)
                  emit_op(&ctx, alu);

               if (ctx.bail)
                  goto done;
            }
         }
      }
   }

done:
   if (any && !ctx.bail && ctx.pp->nr_ops > 0) {
      /* Renumber the tagged value indices into the final contiguous
       * space: inputs, then constants, then operation results. Nothing
       * grows the input and constant arrays after this point.
       */
      unsigned nr_in = ctx.pp->nr_inputs;
      unsigned nr_co = ctx.pp->nr_consts;

      for (unsigned j = 0; j < ctx.pp->nr_ops; ++j) {
         struct pan_preproc_op *op = &ctx.pp->ops[j];

         assert(op->dst == preproc_tag(PAN_PREPROC_TAG_OP, j));
         op->dst = nr_in + nr_co + j;

         for (unsigned i = 0; i < op->nr_src; ++i) {
            unsigned idx = op->src[i] & BITFIELD_MASK(PAN_PREPROC_TAG_BITS);

            switch (op->src[i] >> PAN_PREPROC_TAG_BITS) {
            case PAN_PREPROC_TAG_INPUT:
               op->src[i] = idx;
               break;
            case PAN_PREPROC_TAG_CONST:
               op->src[i] = nr_in + idx;
               break;
            case PAN_PREPROC_TAG_OP:
               op->src[i] = nr_in + nr_co + idx;
               break;
            }
         }
      }

      hash_table_foreach(ctx.values, entry) {
         nir_def *def = (nir_def *)(uintptr_t)entry->key;
         unsigned *vals = entry->data;

         for (unsigned c = 0; c < def->num_components; ++c) {
            unsigned idx = vals[c] & BITFIELD_MASK(PAN_PREPROC_TAG_BITS);

            switch (vals[c] >> PAN_PREPROC_TAG_BITS) {
            case PAN_PREPROC_TAG_INPUT:
               vals[c] = idx;
               break;
            case PAN_PREPROC_TAG_CONST:
               vals[c] = nr_in + idx;
               break;
            case PAN_PREPROC_TAG_OP:
               vals[c] = nr_in + nr_co + idx;
               break;
            }
         }
      }

      /* Phase 3: remove the hoisted operations and rewrite their boundary
       * uses into push constant loads.
       */
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;

               nir_alu_instr *alu = nir_instr_as_alu(instr);

               if (alu_is_transparent_alias(alu))
                  continue;

               struct hash_entry *entry =
                  _mesa_hash_table_search(ctx.values, &alu->def);
               if (!entry)
                  continue;

               unsigned *vals = entry->data;
               unsigned fau_word =
                  pan_preproc_fau_word(vals[0] - ctx.pp->nr_inputs -
                                       ctx.pp->nr_consts);
               _mesa_hash_table_insert(ctx.removed, &alu->def,
                                       (void *)(uintptr_t)fau_word);
               nir_instr_remove(instr);
            }
         }
      }

      struct rewrite_state st = { .ctx = &ctx, .progress = false };

      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block)
               nir_foreach_src(instr, rewrite_src_cb, &st);

            /* if-conditions are not instruction sources */
            nir_if *nif = nir_block_get_following_if(block);

            if (nif && nif->condition.ssa &&
                _mesa_hash_table_search(ctx.removed, nif->condition.ssa)) {
               unsigned base = (unsigned)(uintptr_t)
                  _mesa_hash_table_search(ctx.removed, nif->condition.ssa)->data;
               nir_def *def = nif->condition.ssa;

               /* The condition is a draw constant; read it anywhere that
                * dominates the if. Normally the end of this block, but an
                * empty block has nowhere to put it, so use the entry block,
                * which dominates everything.
                */
               nir_cursor cursor =
                  exec_list_is_empty(&block->instr_list)
                     ? nir_before_impl(impl)
                     : nir_before_instr(nir_block_last_instr(block));
               nir_builder b = nir_builder_at(cursor);
               nir_def *load = nir_load_push_constant(
                  &b, def->num_components, 32, nir_imm_int(&b, base * 4),
                  .align_mul = 4, .align_offset = 0);

               nir_src_rewrite(&nif->condition, load);
               st.progress = true;
            }
         }

         nir_progress(true, impl, nir_metadata_control_flow);
      }

      /* Phase 4: allocate the FAU words for the results */
      for (unsigned i = 0; i < ctx.pp->nr_ops; ++i)
         pan_fau_emit_preproc(ctx.fau, i);

      if (dump) {
         fprintf(stderr, "PREPROC: %u inputs, %u consts, %u ops\n",
                 ctx.pp->nr_inputs, ctx.pp->nr_consts, ctx.pp->nr_ops);
         for (unsigned i = 0; i < ctx.pp->nr_inputs; ++i)
            fprintf(stderr, "  in[%u] = ubo0[%u]\n", i, ctx.pp->input_offs[i]);
         for (unsigned i = 0; i < ctx.pp->nr_consts; ++i)
            fprintf(stderr, "  const[%u] = 0x%08x\n", i, ctx.pp->consts[i]);
         for (unsigned i = 0; i < ctx.pp->nr_ops; ++i) {
            struct pan_preproc_op *op = &ctx.pp->ops[i];
            fprintf(stderr, "  op[%u] = %s dst=%u src=%u,%u,%u mods=%u\n", i,
                    nir_op_infos[op->op].name, op->dst, op->src[0], op->src[1],
                    op->src[2], op->src_mods);
         }
      }
   } else {
      /* Nothing hoisted: restore the FAU to its initial state */
      info->fau.count = info->fau.reserved;
      memset(info->fau.is_preproc, 0, sizeof(info->fau.is_preproc));
      memset(&info->preproc, 0, sizeof(info->preproc));
   }

   ralloc_free(ctx.mem_ctx);

   return any && !ctx.bail && ctx.pp->nr_ops > 0;
}
