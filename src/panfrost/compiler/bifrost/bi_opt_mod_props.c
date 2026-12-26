/*
 * Copyright (C) 2021 Collabora, Ltd.
 * Copyright (C) 2021 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "bi_builder.h"
#include "compiler.h"
#include "util/list.h"
#include "valhall.h"

/*
 * Due to a Bifrost encoding restriction, some instructions cannot have an abs
 * modifier on both sources. Check if adding a fabs modifier to a given source
 * of a binary instruction would cause this restriction to be hit.
 */
static bool
bi_would_impact_abs(unsigned arch, bi_instr *I, bi_index repl, unsigned s)
{
   return (arch <= 8) && I->src[1 - s].abs &&
          bi_is_word_equiv(I->src[1 - s], repl);
}

static bool
bi_takes_fabs(unsigned arch, bi_instr *I, bi_index repl, unsigned s)
{
   switch (I->op) {
   case BI_OPCODE_FCMP_V2F16:
   case BI_OPCODE_FMAX_V2F16:
   case BI_OPCODE_FMIN_V2F16:
      return !bi_would_impact_abs(arch, I, repl, s);
   case BI_OPCODE_FADD_V2F16:
      /*
       * For FADD.v2f16, the FMA pipe has the abs encoding hazard,
       * while the FADD pipe cannot encode a clamp. Either case in
       * isolation can be worked around in the scheduler, but both
       * together is impossible to encode. Avoid the hazard.
       */
      return !(I->clamp && bi_would_impact_abs(arch, I, repl, s));
   case BI_OPCODE_V2F32_TO_V2F16:
      /* TODO: Needs both match or lower */
      return false;
   case BI_OPCODE_FLOG_TABLE_F32:
      /* TODO: Need to check mode */
      return false;
   default:
      return bi_get_opcode_props(I)->abs & BITFIELD_BIT(s);
   }
}

static bool
bi_takes_fneg(unsigned arch, bi_instr *I, unsigned s)
{
   switch (I->op) {
   case BI_OPCODE_CUBE_SSEL:
   case BI_OPCODE_CUBE_TSEL:
   case BI_OPCODE_CUBEFACE:
      /* TODO: Bifrost encoding restriction: need to match or lower */
      return arch >= 9;
   case BI_OPCODE_FREXPE_F32:
   case BI_OPCODE_FREXPE_V2F16:
   case BI_OPCODE_FLOG_TABLE_F32:
      /* TODO: Need to check mode */
      return false;
   default:
      return bi_get_opcode_props(I)->neg & BITFIELD_BIT(s);
   }
}

static bool
bi_is_fabsneg(enum bi_opcode op, enum bi_size size)
{
   return (size == BI_SIZE_32 && op == BI_OPCODE_FABSNEG_F32) ||
          (size == BI_SIZE_16 && op == BI_OPCODE_FABSNEG_V2F16);
}

static enum bi_swizzle
bi_compose_swizzle_16(enum bi_swizzle a, enum bi_swizzle b)
{
   assert(a <= BI_SWIZZLE_H11);
   assert(b <= BI_SWIZZLE_H11);

   bool al = (a & BI_SWIZZLE_H10);
   bool ar = (a & BI_SWIZZLE_H01);
   bool bl = (b & BI_SWIZZLE_H10);
   bool br = (b & BI_SWIZZLE_H01);

   return ((al ? br : bl) ? BI_SWIZZLE_H10 : 0) |
          ((ar ? br : bl) ? BI_SWIZZLE_H01 : 0);
}

/* Like bi_replace_index, but composes instead of overwrites */

static inline bi_index
bi_compose_float_index(bi_index old, bi_index repl)
{
   /* abs(-x) = abs(+x) so ignore repl.neg if old.abs is set, otherwise
    * -(-x) = x but -(+x) = +(-x) so need to exclusive-or the negates */
   repl.neg = old.neg ^ (repl.neg && !old.abs);

   /* +/- abs(+/- abs(x)) = +/- abs(x), etc so just or the two */
   repl.abs |= old.abs;

   /* Use the old swizzle to select from the replacement swizzle */
   repl.swizzle = bi_compose_swizzle_16(old.swizzle, repl.swizzle);

   return repl;
}

/* DISCARD.b32(FCMP.f(x, y)) --> DISCARD.f(x, y) */

static inline bool
bi_fuse_discard_fcmp(bi_context *ctx, bi_instr *I, bi_instr *mod)
{
   if (!mod)
      return false;
   if (I->op != BI_OPCODE_DISCARD_B32)
      return false;
   if (mod->op != BI_OPCODE_FCMP_F32 && mod->op != BI_OPCODE_FCMP_V2F16)
      return false;
   if (mod->cmpf >= BI_CMPF_GTLT)
      return false;

   /* result_type doesn't matter */

   /* .abs and .neg modifiers allowed on Valhall DISCARD but not Bifrost */
   bool absneg = mod->src[0].neg || mod->src[0].abs;
   absneg |= mod->src[1].neg || mod->src[1].abs;

   if (ctx->arch <= 8 && absneg)
      return false;

   enum bi_swizzle r = I->src[0].swizzle;

   bi_builder b = bi_init_builder(ctx, bi_before_instr(I));
   I = bi_discard_f32(&b, mod->src[0], mod->src[1], mod->cmpf);

   if (mod->op == BI_OPCODE_FCMP_V2F16) {
      I->src[0].swizzle = bi_compose_swizzle_16(r, I->src[0].swizzle);
      I->src[1].swizzle = bi_compose_swizzle_16(r, I->src[1].swizzle);
   }

   return true;
}

/*
 * S32_TO_F32(S8_TO_S32(x)) -> S8_TO_F32 and friends. Round modes don't matter
 * because all 8-bit and 16-bit integers may be represented exactly as fp32.
 */
struct {
   enum bi_opcode inner;
   enum bi_opcode outer;
   enum bi_opcode small_replacement;
   enum bi_opcode wide_replacement;
} bi_small_int_patterns[] = {
   {BI_OPCODE_S8_TO_S32, BI_OPCODE_S32_TO_F32, BI_OPCODE_S8_TO_F32, BI_OPCODE_S32_TO_F32},
   {BI_OPCODE_U8_TO_U32, BI_OPCODE_U32_TO_F32, BI_OPCODE_U8_TO_F32, BI_OPCODE_U32_TO_F32},
   {BI_OPCODE_U8_TO_U32, BI_OPCODE_S32_TO_F32, BI_OPCODE_U8_TO_F32, BI_OPCODE_U32_TO_F32},
   {BI_OPCODE_S16_TO_S32, BI_OPCODE_S32_TO_F32, BI_OPCODE_S16_TO_F32, BI_OPCODE_S32_TO_F32},
   {BI_OPCODE_U16_TO_U32, BI_OPCODE_U32_TO_F32, BI_OPCODE_U16_TO_F32, BI_OPCODE_U32_TO_F32},
   {BI_OPCODE_U16_TO_U32, BI_OPCODE_S32_TO_F32, BI_OPCODE_U16_TO_F32, BI_OPCODE_U32_TO_F32},
};

static inline void
bi_fuse_small_int_to_f32(bi_context *ctx, bi_instr *I, bi_instr *mod)
{
   for (unsigned i = 0; i < ARRAY_SIZE(bi_small_int_patterns); ++i) {
      if (I->op != bi_small_int_patterns[i].outer)
         continue;
      if (mod->op != bi_small_int_patterns[i].inner)
         continue;

      assert(I->src[0].swizzle == BI_SWIZZLE_H01);
      I->src[0] = mod->src[0];
      I->round = BI_ROUND_NONE;

      /* On v11, All small int instructions are gone but we now can widen instead */
      if (ctx->arch >= 11)
         bi_set_opcode(I, bi_small_int_patterns[i].wide_replacement);
      else
         bi_set_opcode(I, bi_small_int_patterns[i].small_replacement);
   }
}

/*
 * Valhall: the f32 FADD / FMA / FMIN / FMAX sources can widen a 16-bit half
 * (h0 or h1) to f32 for free, so FADD.f32(F16_TO_F32(x.h0), y) needs no
 * separate conversion. Mediump-heavy shaders (Unity's mix half/float)
 * otherwise spend a large share of their FMA-pipe slots on F16_TO_F32.
 */
static bool
bi_takes_f16_widen(const bi_context *ctx, const bi_instr *I, unsigned s)
{
   if (ctx->arch < 9)
      return false;

   switch (I->op) {
   case BI_OPCODE_FADD_F32:
   case BI_OPCODE_FMIN_F32:
   case BI_OPCODE_FMAX_F32:
      return s < 2;
   case BI_OPCODE_FMA_F32:
      return s < 3;
   case BI_OPCODE_FCMP_OR_F32:
   case BI_OPCODE_FCMP_AND_F32:
      return s < 2;
   case BI_OPCODE_FROUND_F32:
      return s == 0;
   default:
      return false;
   }
}

static void
bi_fuse_f16_to_f32(bi_context *ctx, bi_instr *I, unsigned s, bi_instr *mod)
{
   if (mod->op != BI_OPCODE_F16_TO_F32 || mod->ftz || mod->round)
      return;
   if (!bi_takes_f16_widen(ctx, I, s) || I->src[s].swizzle != BI_SWIZZLE_H01)
      return;

   bi_index x = mod->src[0];

   /* A pushed uniform word (FAU) read as a half widens for free, the same
    * encoding as a register half. The single-64-bit-slot FAU constraint is
    * enforced later by va_repair_fau, which materialises a register when a
    * consumer would mix slots. */
   bool fau_unif = x.type == BI_INDEX_FAU && (x.value & BIR_FAU_UNIFORM);
   if (!bi_is_ssa(x) && !fau_unif)
      return;

   if (x.abs || x.neg ||
       (x.swizzle != BI_SWIZZLE_H0 && x.swizzle != BI_SWIZZLE_H1))
      return;

   /* Keep the consumer's own modifiers, take the half from the conversion. */
   x.abs = I->src[s].abs;
   x.neg = I->src[s].neg;
   I->src[s] = x;
}

void
bi_opt_mod_prop_forward(bi_context *ctx)
{
   bi_instr **lut = calloc(sizeof(bi_instr *), ctx->ssa_alloc);

   bi_foreach_instr_global_safe(ctx, I) {
      /* Try fusing FCMP into DISCARD.b32, building a new DISCARD.f32
       * instruction. As this is the only optimization DISCARD is
       * involved in, this shortcircuits other processing.
       */
      if (I->op == BI_OPCODE_DISCARD_B32) {
         if (bi_is_ssa(I->src[0]) &&
             bi_fuse_discard_fcmp(ctx, I, lut[I->src[0].value])) {
            bi_remove_instruction(I);
         }

         continue;
      }

      bi_foreach_dest(I, d) {
         lut[I->dest[d].value] = I;
      }

      bi_foreach_ssa_src(I, s) {
         bi_instr *mod = lut[I->src[s].value];

         if (!mod)
            continue;

         unsigned size = bi_get_opcode_props(I)->size;

         bi_fuse_small_int_to_f32(ctx, I, mod);
         bi_fuse_f16_to_f32(ctx, I, s, mod);

         if (bi_is_fabsneg(mod->op, size)) {
            if (mod->src[0].abs && !bi_takes_fabs(ctx->arch, I, mod->src[0], s))
               continue;

            if (mod->src[0].neg && !bi_takes_fneg(ctx->arch, I, s))
               continue;

            I->src[s] = bi_compose_float_index(I->src[s], mod->src[0]);
         }
      }
   }

   free(lut);
}

/* RSCALE has restrictions on how the clamp may be used, only used for
 * specialized transcendental sequences that set the clamp explicitly anyway */

static bool
bi_takes_clamp(bi_instr *I)
{
   switch (I->op) {
   case BI_OPCODE_FMA_RSCALE_F32:
   case BI_OPCODE_FMA_RSCALE_V2F16:
   case BI_OPCODE_FADD_RSCALE_F32:
      return false;
   case BI_OPCODE_FADD_V2F16:
      /* Encoding restriction */
      return !(I->src[0].abs && I->src[1].abs &&
               bi_is_word_equiv(I->src[0], I->src[1]));
   default:
      return bi_get_opcode_props(I)->clamp;
   }
}

static bool
bi_is_fclamp(enum bi_opcode op, enum bi_size size)
{
   return (size == BI_SIZE_32 && op == BI_OPCODE_FCLAMP_F32) ||
          (size == BI_SIZE_16 && op == BI_OPCODE_FCLAMP_V2F16);
}

static bool
bi_takes_f2f16_dest(unsigned arch, bi_instr *I, enum bi_round round)
{
   return arch >= 9 && va_op_dest_modifier_does_convert(I->op) &&
          I->round == round;
}

static bool
bi_optimizer_clamp(unsigned arch, bi_instr *I, bi_instr *use)
{
   if (!bi_is_fclamp(use->op, bi_get_opcode_props(I)->size))
      return false;
   if (!bi_takes_clamp(I))
      return false;

   /* swizzle != H01 converts in valhall, check if it's available */
   if (use->dest[0].swizzle != BI_SWIZZLE_H01 &&
       !bi_takes_f2f16_dest(arch, I, use->round))
      return false;

   /* Clamps are bitfields (clamp_m1_1/clamp_0_inf) so composition is OR */
   I->clamp |= use->clamp;
   I->dest[0] = use->dest[0];
   return true;
}

static bool
bi_is_f2f16(bi_instr *I)
{
   return I->op == BI_OPCODE_FADD_F32 &&
          bi_is_value_equiv(I->src[1], bi_negzero()) &&
          !I->src[0].abs && !I->src[0].neg &&
          I->src[0].swizzle == BI_SWIZZLE_NONE &&
          I->clamp == BI_CLAMP_NONE &&
          (I->dest->swizzle == BI_SWIZZLE_H0 ||
           I->dest->swizzle == BI_SWIZZLE_H1);
}

static bool
bi_takes_f2f16(bi_instr *I)
{
   return va_op_dest_modifier_does_convert(I->op) &&
          I->dest->swizzle == BI_SWIZZLE_H01;
}

static bool
bi_optimizer_f2f16(unsigned arch, bi_instr *I, bi_instr *use)
{
   /* Only available since Valhall */
   if (arch < 9 || !bi_is_f2f16(use) || !bi_takes_f2f16(I))
      return false;
   if (I->round != use->round)
      return false;
   I->dest[0] = use->dest[0];
   return true;
}

static enum bi_opcode
bi_sized_mux_op(unsigned size)
{
   switch (size) {
   case 8:
      return BI_OPCODE_MUX_V4I8;
   case 16:
      return BI_OPCODE_MUX_V2I16;
   case 32:
      return BI_OPCODE_MUX_I32;
   default:
      UNREACHABLE("invalid size");
   }
}

static bool
bi_is_fixed_mux(bi_instr *I, unsigned size, bi_index v1)
{
   return I->op == bi_sized_mux_op(size) &&
          bi_is_value_equiv(I->src[0], bi_zero()) &&
          bi_is_value_equiv(I->src[1], v1);
}

static bool
bi_takes_int_result_type(enum bi_opcode op)
{
   switch (op) {
   case BI_OPCODE_ICMP_I32:
   case BI_OPCODE_ICMP_S32:
   case BI_OPCODE_ICMP_U32:
   case BI_OPCODE_ICMP_V2I16:
   case BI_OPCODE_ICMP_V2S16:
   case BI_OPCODE_ICMP_V2U16:
   case BI_OPCODE_ICMP_V4I8:
   case BI_OPCODE_ICMP_V4S8:
   case BI_OPCODE_ICMP_V4U8:
   case BI_OPCODE_FCMP_F32:
   case BI_OPCODE_FCMP_V2F16:
      return true;
   default:
      return false;
   }
}

static bool
bi_takes_float_result_type(enum bi_opcode op)
{
   return (op == BI_OPCODE_FCMP_F32) || (op == BI_OPCODE_FCMP_V2F16);
}

/* CMP+MUX -> CMP with result type */
static bool
bi_optimizer_result_type(bi_instr *I, bi_instr *mux)
{
   if (bi_get_opcode_props(I)->size != bi_get_opcode_props(mux)->size)
      return false;

   enum bi_result_type result_type;

   if (bi_is_fixed_mux(mux, 32, bi_imm_f32(1.0)) ||
       bi_is_fixed_mux(mux, 16, bi_imm_f16(1.0))) {

      if (!bi_takes_float_result_type(I->op))
         return false;

      result_type = BI_RESULT_TYPE_F1;
   } else if (bi_is_fixed_mux(mux, 32, bi_imm_u32(1)) ||
              bi_is_fixed_mux(mux, 16, bi_imm_u16(1)) ||
              bi_is_fixed_mux(mux, 8, bi_imm_u8(1))) {

      if (!bi_takes_int_result_type(I->op))
         return false;

      result_type = BI_RESULT_TYPE_I1;
   } else {
      return false;
   }

   /* The MUX condition may have a non-identity swizzle (e.g. H10 = swap).
    * Compose that swizzle into the CMP sources so the fused CMP.f1/i1 compares
    * the right lane pairs.
    */
   enum bi_swizzle swizzle = mux->src[2].swizzle;
   if (swizzle != BI_SWIZZLE_H01) {
      if (bi_get_opcode_props(I)->size != BI_SIZE_16)
         return false;
      /* Check if swizzles are composable */
      if (swizzle > BI_SWIZZLE_H11)
         return false;

      I->src[0].swizzle = bi_compose_swizzle_16(swizzle, I->src[0].swizzle);
      I->src[1].swizzle = bi_compose_swizzle_16(swizzle, I->src[1].swizzle);
   }
   I->result_type = result_type;
   I->dest[0] = mux->dest[0];

   return true;
}

static bool
bi_is_var_tex(bi_instr *var, bi_instr *tex)
{
   return (var->op == BI_OPCODE_LD_VAR_IMM) &&
          (tex->op == BI_OPCODE_TEXS_2D_F16 ||
           tex->op == BI_OPCODE_TEXS_2D_F32) &&
          (var->register_format == BI_REGISTER_FORMAT_F32) &&
          ((var->sample == BI_SAMPLE_CENTER &&
            var->update == BI_UPDATE_STORE) ||
           (var->sample == BI_SAMPLE_NONE &&
            var->update == BI_UPDATE_RETRIEVE)) &&
          (tex->texture_index == tex->sampler_index) &&
          (tex->texture_index < 4) && (var->index < 8);
}

/*
 * Valhall v9+: fuse a varying load into the texture fetch itself
 * (VAR_TEX_BUF_SINGLE): the texture unit reads the coordinates straight from
 * the varying buffer, so the coordinate load never issues a message of its
 * own. This is the form the blob emits for `texture(tex, varying)` shaders
 * (its 82 FS: one LD_VAR for the colour + one fused fetch), and the shape
 * that closes the per-message cost gap for the texture*varying class.
 *
 * Constraints, from the ISA and the blob's validated form:
 *  - FP32 varyings only (the ISA's own note), smooth, centre-sampled.
 *  - The whole load is the coordinates: v2 feeding a 2D fetch through a
 *    split/collect pair, every intermediate single-use.
 *  - The varying offset encodes as the constant zero (the only form the
 *    blob demonstrates), so only loads at buffer offset 0 fuse.
 *  - Ordinary 2D fetch: no shadow, no array, no texel offset, no wide
 *    indices, computed or zero LOD.
 */
static bool
bi_optimizer_var_tex_buf(bi_context *ctx, bi_instr *var, bi_instr *split,
                         bi_instr *collect, bi_instr *tex)
{
   if (var->op != BI_OPCODE_LD_VAR_BUF_IMM_F32)
      return false;

   if (var->register_format != BI_REGISTER_FORMAT_F32)
      return false;

   if (var->source_format != BI_SOURCE_FORMAT_F32)
      return false;

   /* The blob's pair is (.sample.store, .retrieve): the SAMPLE position the
   * load stores is what the fetch RETRIEVEs. A CENTER + RETRIEVE pair
   * misrenders (vartexprobe fused-highp: the fetch samples a position that
   * was never stored), so the fusion also converts the load to SAMPLE. */
   if (var->sample != BI_SAMPLE_CENTER || var->update != BI_UPDATE_STORE)
      return false;

   if (var->index != 0)
      return false;

   if (split->nr_dests != 2)
      return false;

   if (!bi_is_equiv(split->src[0], var->dest[0]))
      return false;

   if (collect->op != BI_OPCODE_COLLECT_I32 || collect->nr_srcs != 2)
      return false;

   if (!bi_is_equiv(collect->src[0], split->dest[0]) ||
       !bi_is_equiv(collect->src[1], split->dest[1]))
      return false;

   if (tex->op != BI_OPCODE_TEX_SINGLE)
      return false;

   if (tex->dimension != BI_DIMENSION_2D)
      return false;

   if (tex->shadow || tex->array_enable || tex->texel_offset ||
       tex->wide_indices)
      return false;

   if (tex->va_lod_mode != BI_VA_LOD_MODE_COMPUTED_LOD &&
       tex->va_lod_mode != BI_VA_LOD_MODE_ZERO_LOD)
      return false;

   if (!bi_is_equiv(tex->src[0], collect->dest[0]))
      return false;

   /* The fused fetch has no write mask, only a register count: it returns the
    * first components. A shader that reads only alpha would get red. */
   if (tex->write_mask & (tex->write_mask + 1))
      return false;

   /* There is one hidden position per thread. An explicit or centroid one that
    * is still in flight can reach a fused fetch behind it, even if the fetch
    * computes its own (a few pixels of each picture with
    * interpolateAtOffset()). */
   bi_foreach_instr_global(ctx, other) {
      if (bi_get_opcode_props(other)->message == BIFROST_MESSAGE_VARYING &&
          other->source_format != BI_SOURCE_FORMAT_FLAT16 &&
          other->source_format != BI_SOURCE_FORMAT_FLAT32 &&
          other->sample != BI_SAMPLE_CENTER)
         return false;
   }

   /* Construct the corresponding fused instruction where the texture is,
    * so its descriptor sources dominate it. */
   bi_builder b = bi_init_builder(ctx, bi_before_instr(tex));

   bi_instr *I = bi_var_tex_buf_single_to(
      &b, tex->dest[0], tex->src[1], tex->src[2], va_lut(0), false,
      tex->dimension, false, tex->va_lod_mode);

   I->register_format = tex->register_format;
   I->write_mask = tex->write_mask;
   I->skip = tex->skip;
   /* Interpolates its own position. Reusing one that another varying load
    * stored is cheaper (the blob's form), but whether one runs before this
    * fetch is only known once the block is scheduled:
    * bi_opt_var_position_chain() decides. */
   I->update = BI_UPDATE_STORE;

   /* Dead code elimination will clean up the load, split and collect */
   return true;
}

static bool
bi_optimizer_var_tex(bi_context *ctx, bi_instr *var, bi_instr *tex)
{
   if (!bi_is_var_tex(var, tex))
      return false;

   /* Construct the corresponding VAR_TEX intruction */
   bi_builder b = bi_init_builder(ctx, bi_after_instr(var));

   bi_instr *I = bi_var_tex_f32_to(&b, tex->dest[0], tex->lod_mode, var->sample,
                                   var->update, tex->texture_index, var->index);
   I->skip = tex->skip;

   if (tex->op == BI_OPCODE_TEXS_2D_F16)
      bi_set_opcode(I, BI_OPCODE_VAR_TEX_F16);

   /* Dead code elimination will clean up for us */
   return true;
}

void
bi_opt_mod_prop_backward(bi_context *ctx)
{
   unsigned count = ctx->ssa_alloc;
   bi_instr **uses = calloc(count, sizeof(*uses));
   BITSET_WORD *multiple = BITSET_CALLOC(count);

   bi_foreach_block_rev(ctx, block) {
      /* Watch out for PHI instructions in loops!
       * PHI sources are logically read at the end of the predecessor,
       * so process our source in successor phis first
       */
      bi_foreach_successor(block, succ) {
         unsigned s = bi_predecessor_index(succ, block);
         bi_foreach_instr_in_block(succ, phi) {
            /* the PHIs are all at the start of the block, so stop
             * when we see a non-PHI
             */
            if (phi->op != BI_OPCODE_PHI)
               break;
            if (phi->src[s].type == BI_INDEX_NORMAL)
               bi_record_use(uses, multiple, phi, s);
         }
      }
      /* now go through the instructions backwards */
      bi_foreach_instr_in_block_rev(block, I) {
         /* skip PHIs, they are handled specially */
         if (I->op == BI_OPCODE_PHI)
            continue;

         /* record uses */
         bi_foreach_ssa_src(I, s) {
            bi_record_use(uses, multiple, I, s);
         }

         /* check for definitions */
         if (I->nr_dests != 1)
            continue;

         bi_instr *use = uses[I->dest[0].value];

         if (!use || BITSET_TEST(multiple, I->dest[0].value))
            continue;

         /* Destination has a single use, try to propagate */
         bool propagated =
            bi_optimizer_clamp(ctx->arch, I, use) ||
            bi_optimizer_f2f16(ctx->arch, I, use) ||
            bi_optimizer_result_type(I, use);

         if (!propagated && I->op == BI_OPCODE_LD_VAR_IMM &&
             use->op == BI_OPCODE_SPLIT_I32) {
            /* Need to see through the split in a
             * ld_var_imm/split/var_tex  sequence
             */
            bi_instr *tex = uses[use->dest[0].value];

            if (!tex || BITSET_TEST(multiple, use->dest[0].value))
               continue;

            use = tex;
            propagated = bi_optimizer_var_tex(ctx, I, use);
         }

         /* Valhall v9+: ld_var_buf_imm/split/collect/tex_single fuses into
          * VAR_TEX_BUF_SINGLE (the blob's form for varying texture
          * coordinates). Every intermediate must stay single-use, including
          * the split's second destination. */
         if (!propagated && ctx->arch >= 9 &&
             I->op == BI_OPCODE_LD_VAR_BUF_IMM_F32 &&
             use->op == BI_OPCODE_SPLIT_I32) {
            bi_instr *collect = uses[use->dest[0].value];

            if (collect && !BITSET_TEST(multiple, use->dest[0].value) &&
                !BITSET_TEST(multiple, use->dest[1].value)) {
               bi_instr *tex = uses[collect->dest[0].value];

               if (tex && !BITSET_TEST(multiple, collect->dest[0].value)) {
                  propagated = bi_optimizer_var_tex_buf(ctx, I, use, collect,
                                                        tex);

                  /* The fused instruction takes over the texture's
                   * destination; the texture itself must go, or two
                   * instructions define the same SSA value. */
                  if (propagated)
                     bi_remove_instruction(tex);
               }
            }
         }

         if (propagated) {
            bi_remove_instruction(use);
            continue;
         }
      }
   }

   free(uses);
   free(multiple);
}

void
bi_opt_var_position_chain(bi_context *ctx)
{
   /* Valhall v9 only: the sample-and-update modes used here (SAMPLE.STORE,
    * CENTER.RETRIEVE) are the forms the r54p1 blob emits and the v9 ISA
    * validates. */
   if (ctx->arch < 9)
      return;

   bi_foreach_block(ctx, block) {
      /* A varying message has a single interpolation position: the hidden
       * register the VT unit reads for every message until the next STORE.
       * The blob chains positions across plain varying loads: its 49 FS
       * emits one `.sample.store` (the position computation) followed by a
       * `.center.retrieve` on a DIFFERENT slot, so two messages share one
       * position computation (session 21). Our loads all emit
       * `.center.store` — one position per message.
       *
       * Do the same for every block: the first varying message that stores
       * keeps its store (promoted to SAMPLE, the blob's form); every later
       * store becomes a RETRIEVE. This pass runs AFTER the DAG scheduler, so
       * the IR order IS the execution order and "earlier in the block" is
       * exactly "a preceding, surviving store" (session 20's RETRIEVE rule).
       * It must run post-schedule: a RETRIEVE and a STORE share no SSA
       * values, so the scheduler will happily swap them and the RETRIEVE then
       * reads a position nobody stored (1,514 dEQP fails, session 23).
       */
      bool position_stored = false;

      bi_foreach_instr_in_block(block, I) {
         /* The fused fetch reuses a position that is already there. It must
          * not count on one that is not: a flat load stores none, and the
          * scheduler may have put the fetch first. Its own store is not
          * offered to later loads: no blob code shows that form. */
         if (I->op == BI_OPCODE_VAR_TEX_BUF_SINGLE) {
            if (position_stored)
               I->update = BI_UPDATE_RETRIEVE;
            continue;
         }

         if (bi_get_opcode_props(I)->message != BIFROST_MESSAGE_VARYING)
            continue;

         /* Flat loads do not interpolate at all — they read the attribute
          * directly and never touch the hidden position register. On v9 they
          * share this opcode with a FLAT source format, so filter by the
          * format, not by the opcode. */
         if (I->source_format == BI_SOURCE_FORMAT_FLAT16 ||
             I->source_format == BI_SOURCE_FORMAT_FLAT32)
            continue;

         /* CLOBBER also writes the position, with its own (explicit/centroid)
          * sample semantics. Any message that is not a CENTER store breaks the
          * chain: the position it leaves behind must never be reused by a
          * centre-qualified load. */
         if (I->update != BI_UPDATE_STORE || I->sample != BI_SAMPLE_CENTER) {
            position_stored = false;
            continue;
         }

         if (!position_stored) {
            /* The blob's form: SAMPLE.STORE computes the position for every
             * message in the chain (its 49 FS pairs .sample.store with
             * .center.retrieve). Safe here because this pass runs AFTER the
             * scheduler, so nothing can reorder the pair afterwards. */
            I->sample = BI_SAMPLE_SAMPLE;
            position_stored = true;
         } else {
            /* A position is already stored in this block: reuse it. The
             * sample mode is subsumed by RETRIEVE (the blob's
             * `.center.retrieve` pairs update=1 with sample=center). */
            I->update = BI_UPDATE_RETRIEVE;
         }
      }
   }
}

/*
 * Lower pseudo instructions that exist to simplify the optimizer. Returns the
 * replacement instruction, or NULL if no replacement is needed.
 */
static bool
bi_lower_opt_instruction_helper(bi_builder *b, bi_instr *I)
{
   bi_instr *repl;

   switch (I->op) {
   case BI_OPCODE_FABSNEG_F32:
   case BI_OPCODE_FCLAMP_F32:
      repl = bi_fadd_f32_to(b, I->dest[0], I->src[0], bi_negzero());
      repl->clamp = I->clamp;
      repl->round = I->round;
      return true;

   case BI_OPCODE_FABSNEG_V2F16:
   case BI_OPCODE_FCLAMP_V2F16:
      repl = bi_fadd_v2f16_to(b, I->dest[0], I->src[0], bi_negzero());
      repl->clamp = I->clamp;
      return true;

   case BI_OPCODE_DISCARD_B32: {
      bi_index src1 = bi_zero();
      /* Bifrost can only encode this if either swizzles are NONE or if both are
       * h0|h1
       */
      if (I->src[0].swizzle != BI_SWIZZLE_NONE) {
         assert(I->src[0].swizzle == BI_SWIZZLE_H0 ||
                I->src[0].swizzle == BI_SWIZZLE_H1);
         src1 = bi_half(src1, false);
      }

      bi_discard_f32(b, I->src[0], src1, BI_CMPF_NE);
      return true;
   }

   default:
      return false;
   }
}

void
bi_lower_opt_instructions(bi_context *ctx)
{
   bi_foreach_instr_global_safe(ctx, I) {
      bi_builder b = bi_init_builder(ctx, bi_before_instr(I));

      if (bi_lower_opt_instruction_helper(&b, I))
         bi_remove_instruction(I);
   }
}
