/*
 * Copyright (C) 2025 Arm Ltd.
 * Copyright (c) 2022 Amazon.com, Inc. or its affiliates.
 * Copyright (C) 2019-2022 Collabora, Ltd.
 * Copyright (C) 2019 Red Hat Inc.
 * Copyright (C) 2018 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "pan_shader.h"
#include "nir/tgsi_to_nir.h"
#include "util/u_debug.h"
#include "util/u_memory.h"
#include "util/u_prim.h"
#include "nir_builder.h"
#include "nir_serialize.h"
#include "pan_bo.h"
#include "pan_context.h"
#include "pan_compiler.h"
#include "pan_nir.h"
#include "pan_trace.h"
#include "poly/nir/poly_nir.h"  /* PATCH: libpoly geometry shaders */
#include "poly/cl/libpoly.h"   /* PATCH: poly_load_tess_coord */
#include "compiler/bifrost/bifrost_compile.h"
#include "panfrost/compiler/midgard/midgard_quirks.h"
#include "shader_enums.h"

DEBUG_GET_ONCE_BOOL_OPTION(pan_gl_mirror_offset, "PAN_GL_V9_MIRROR_OFFSET", true)

static struct panfrost_uncompiled_shader *
panfrost_alloc_shader(const nir_shader *nir)
{
   struct panfrost_uncompiled_shader *so =
      rzalloc(NULL, struct panfrost_uncompiled_shader);

   simple_mtx_init(&so->lock, mtx_plain);
   util_dynarray_init(&so->variants, so);

   so->nir = nir;

   /* Serialize the NIR to a binary blob that we can hash for the disk
    * cache. Drop unnecessary information (like variable names) so the
    * serialized NIR is smaller, and also to let us detect more isomorphic
    * shaders when hashing, increasing cache hits.
    */
   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, nir, true);
   _mesa_blake3_compute(blob.data, blob.size, so->nir_blake3);
   blob_finish(&blob);

   return so;
}

/* PATCH: replace the NIR of a graphics CSO by its serialized form (radeonsi does
 * the same). A live nir_shader costs several hundred KB after the preprocessing
 * passes, and games keep thousands of programs: Where Winds Meet held gigabytes
 * and exhausted the allocator and vm.max_map_count. The variants a program needs
 * after its default one are few, so deserializing for each is cheap. */
static void
panfrost_compact_nir(struct panfrost_uncompiled_shader *so)
{
   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, so->nir, true);

   void *data = blob.out_of_memory ? NULL : ralloc_memdup(so, blob.data, blob.size);
   size_t size = blob.size;
   blob_finish(&blob);
   if (!data)
      return;

   nir_shader *shell = nir_shader_create(so, so->nir->info.stage, so->nir->options);
   shell->info = so->nir->info;
   shell->info.name = NULL;
   shell->info.label = NULL;
   shell->info.spec = NULL;

   ralloc_free((void *)so->nir);
   so->nir = shell;
   so->nir_blob = data;
   so->nir_blob_size = size;
}

/* The NIR of a CSO, owned by the caller and free to be modified. */
static nir_shader *
panfrost_get_nir(const struct panfrost_uncompiled_shader *so)
{
   if (!so->nir_blob)
      return nir_shader_clone(NULL, so->nir);

   struct blob_reader reader;
   blob_reader_init(&reader, so->nir_blob, so->nir_blob_size);
   return nir_deserialize(NULL, so->nir->options, &reader);
}

static struct panfrost_compiled_shader *
panfrost_alloc_variant(struct panfrost_uncompiled_shader *so)
{
   return util_dynarray_grow(&so->variants, struct panfrost_compiled_shader, 1);
}

static bool
lower_load_poly_line_smooth_enabled(nir_builder *b, nir_intrinsic_instr *intrin,
                                    void *data)
{
   if (intrin->intrinsic != nir_intrinsic_load_poly_line_smooth_enabled)
      return false;

   b->cursor = nir_before_instr(&intrin->instr);
   nir_def_replace(&intrin->def, nir_imm_true(b));
   return true;
}

/* From the OpenGL 4.6 spec 14.3.1:
 *
 *    If MULTISAMPLE is disabled, multisample rasterization of all primitives
 *    is equivalent to single-sample (fragment-center) rasterization, except
 *    that the fragment coverage value is set to full coverage.
 *
 * So always use the original sample mask when multisample is disabled */
static bool
lower_sample_mask_writes(nir_builder *b, nir_intrinsic_instr *intrin,
                         void *data)
{
   if (intrin->intrinsic != nir_intrinsic_store_output)
      return false;

   if (nir_intrinsic_io_semantics(intrin).location != FRAG_RESULT_SAMPLE_MASK)
      return false;

   b->cursor = nir_before_instr(&intrin->instr);

   nir_def *orig = nir_load_sample_mask(b);
   nir_def *new =
      nir_bcsel_pan(b, nir_load_multisampled_pan(b), intrin->src[0].ssa, orig);
   nir_src_rewrite(&intrin->src[0], new);

   return true;
}

/* PATCH: layered rendering (Valhall JM). A fragment shader's gl_Layer is the
 * layer the fragment job renders into, not the value the producer wrote: a
 * layered draw runs the same geometry once per layer, so the producer's
 * gl_Layer names the layer the *primitive* belongs to and is the same for all
 * of them. The frame descriptor's frame argument carries the layer of the
 * fragment job (pan_emit_fbd writes it, and PanVK reads this exact slot for
 * gl_Layer on v9), so read that instead. */
static bool
lower_fs_layer_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   /* gl_Layer is declared flat, so a fragment read of it is a plain load. */
   if (intr->intrinsic != nir_intrinsic_load_input &&
       intr->intrinsic != nir_intrinsic_load_interpolated_input)
      return false;

   if (nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_LAYER)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *frame_arg = nir_load_frame_arg_pan(b);
   nir_def *layer = nir_extract_u8_imm(b, nir_u2u32(b, frame_arg), 0);

   nir_def_replace(&intr->def, layer);
   return true;
}

static bool
panfrost_lower_fs_layer_id(nir_shader *nir)
{
   assert(nir->info.stage == MESA_SHADER_FRAGMENT);

   if (!(nir->info.inputs_read & VARYING_BIT_LAYER))
      return false;

   return nir_shader_intrinsics_pass(nir, lower_fs_layer_id,
                                     nir_metadata_control_flow, NULL);
}

/*
 * PATCH: geometry shaders through libpoly, the design PanVK runs on this v9
 * silicon (panvk_vX_cmd_draw.c's launch_gs_v9, itself Honeykrisp's
 * hk_launch_gs_prerast). Valhall has no geometry job and no attribute buffers
 * to hand records to the tiler, and this design needs neither:
 *
 *  - the vertex shader runs as a compute job (its sw_for_gs variant) and
 *    stores its outputs to an ordinary buffer;
 *  - the geometry shader's MAIN program runs once per input primitive and
 *    instance as a compute job and writes the index buffer of the draw;
 *  - the draw itself is an ordinary MALLOC_VERTEX job whose hardware vertex
 *    shader is the RAST program: the geometry shader re-run for the one output
 *    vertex it shades, reading the vertex records back with global loads.
 */

/* libpoly intrinsics with a fixed meaning on Mali. The parameter buffers and
 * the first vertex are sysvals (pan_nir_lower_sysvals.c). */
static bool
panfrost_lower_poly_intrinsic(nir_builder *b, nir_intrinsic_instr *intr,
                              UNUSED void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *val;

   switch (intr->intrinsic) {
   case nir_intrinsic_ro_to_rw_poly:
      /* Mali has no read-only aliases of buffers. */
      val = intr->src[0].ssa;
      break;

   case nir_intrinsic_load_ro_sink_address_poly:
      val = nir_imm_int64(b, PAN_SHADER_OOB_ADDRESS);
      break;

   case nir_intrinsic_load_stat_query_address_poly:
      /* No pipeline-statistics queries yet: a sink after the parameters. */
      val = nir_iadd_imm(b, nir_load_geometry_param_buffer_poly(b),
                         sizeof(struct poly_geometry_params) +
                            PAN_POLY_GP_STATS + 8 * nir_intrinsic_base(intr));
      break;

   case nir_intrinsic_load_provoking_last: {
      /* A 1-bit value cannot be a sysval: read it from memory. */
      nir_def *addr = nir_iadd_imm(b, nir_load_geometry_param_buffer_poly(b),
                                   sizeof(struct poly_geometry_params) +
                                      PAN_POLY_GP_PROVOKING_LAST);
      nir_def *last = nir_ine_imm(
         b, nir_load_global_constant(b, 1, 32, addr, .align_mul = 4), 0);
      val = intr->def.bit_size == 1 ? last
                                    : nir_b2bN(b, last, intr->def.bit_size);
      break;
   }

   case nir_intrinsic_load_rasterization_stream:
      /* GL ES has one vertex stream. */
      val = nir_imm_intN_t(b, 0, intr->def.bit_size);
      break;

   default:
      return false;
   }

   nir_def_replace(&intr->def, val);
   return true;
}

/* libpoly writes every RAST output with base 0, but the varying layout is
 * indexed by the store's base (pan_varying_collect_formats), so give each
 * written slot its own, in location order. Same fix as PanVK's
 * panvk_v9_fix_rast_output_bases. */
static bool
panfrost_fix_rast_output_base(nir_builder *b, nir_intrinsic_instr *intr,
                              UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   const unsigned loc = nir_intrinsic_io_semantics(intr).location;
   const uint64_t written = b->shader->info.outputs_written;
   assert(loc < 64 && (written & BITFIELD64_BIT(loc)));
   nir_intrinsic_set_base(intr,
                          util_bitcount64(written & BITFIELD64_MASK(loc)));
   return true;
}

/* RAST stores every slot libpoly knows about; drop the ones the geometry
 * shader never wrote (PanVK's panvk_v9_drop_unwritten_output). */
static bool
panfrost_drop_unwritten_output(nir_builder *b, nir_intrinsic_instr *intr,
                               void *data)
{
   const uint64_t *written = data;

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   const unsigned loc = nir_intrinsic_io_semantics(intr).location;
   if (loc < 64 && (*written & BITFIELD64_BIT(loc)))
      return false;

   nir_instr_remove(&intr->instr);
   return true;
}

/* The geometry shader's and tessellation control shader's mediump float
 * outputs. The linker made them agree with the next stage's inputs
 * (nir_opt_varyings), and pan_nir_lower_mediump_io narrowed those to 16 bits
 * (flat ones read raw, with no conversion). */
static bool
panfrost_gather_mediump_outputs(nir_builder *b, nir_intrinsic_instr *intr,
                                void *data)
{
   uint64_t *mask = data;

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.medium_precision &&
       nir_alu_type_get_base_type(nir_intrinsic_src_type(intr)) ==
          nir_type_float)
      *mask |= BITFIELD64_RANGE(sem.location, sem.num_slots);

   return false;
}

/* libpoly re-emits RAST's outputs with only their location, so put the flag
 * back on the ones the geometry shader declared mediump. */
static bool
panfrost_mark_mediump_output(nir_builder *b, nir_intrinsic_instr *intr,
                             void *data)
{
   const uint64_t *mask = data;

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location >= 64 || !(*mask & BITFIELD64_BIT(sem.location)) ||
       nir_alu_type_get_base_type(nir_intrinsic_src_type(intr)) !=
          nir_type_float)
      return false;

   sem.medium_precision = 1;
   nir_intrinsic_set_io_semantics(intr, sem);
   return true;
}

/* libpoly narrows a TCS output barrier to subgroup scope; a patch larger than
 * one warp needs the workgroup barrier it was (PanVK's
 * panvk_v9_widen_tcs_barrier). */
static bool
panfrost_widen_tcs_barrier(nir_builder *b, nir_intrinsic_instr *intr,
                           UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_barrier)
      return false;

   bool progress = false;
   if (nir_intrinsic_execution_scope(intr) == SCOPE_SUBGROUP) {
      nir_intrinsic_set_execution_scope(intr, SCOPE_WORKGROUP);
      progress = true;
   }
   if (nir_intrinsic_memory_scope(intr) == SCOPE_SUBGROUP) {
      nir_intrinsic_set_memory_scope(intr, SCOPE_WORKGROUP);
      progress = true;
   }
   return progress;
}

/* PATCH: a TES that is the draw's hardware vertex shader is shaded once per
 * index of the tessellator's index buffer, and libpan's prefix sum pads that
 * buffer with 16 0xffffffff entries because IDVS shades a few indices past the
 * end of the draw. poly_nir_lower_tes(true) reads the raw id from
 * load_vertex_id and decodes patch = id / 8192, point = id % 8192 from it, so a
 * padding invocation read coord_allocs[524287] and its TCS outputs megabytes
 * past their buffers: a GPU page fault (Memory is not mapped) that killed the
 * whole draw when the neighbouring VA was unmapped (dEQP tessellation
 * shader_input_output.barrier). Clamp the raw id of a padding invocation to
 * patch 0, point 0 so every read stays in bounds (its outputs are never
 * rasterized), and drop its writes to external memory (PanVK's
 * panvk_v9_gate_side_effects drops the writes only; it detects padding by
 * the same two markers). Runs right after
 * poly_nir_lower_tes(true), where every load_vertex_id is the raw id. */
static void
panfrost_tes_guard_padding(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *raw = nir_load_vertex_id(&b);
   nir_def *pad_index = nir_ieq_imm(&b, raw, 0xffffffff);
   nir_def *raw0 = nir_bcsel(&b, pad_index, nir_imm_int(&b, 0), raw);

   /* libpoly's v9 tessellator also pads every patch's point allocation to a
    * multiple of 4 (IDVS shades vertex IDs in aligned groups of 4) and marks
    * the padding points u = v = 0xffffffff. Those invocations carry an
    * ordinary raw id, read u = 65536.0, and any TES arithmetic on it (an
    * input array index from gl_TessCoord, in dEQP's barrier case) addressed
    * the TCS outputs megabytes out of bounds. Treat them like padding
    * indices. The loaded point is the one the TES's own coordinate load
    * reads (CSE merges them). */
   nir_def *coord =
      poly_load_tess_coord(&b, nir_load_tess_param_buffer_poly(&b), raw0);
   nir_def *pad_point = nir_flt(&b, nir_imm_float(&b, 1.5),
                                    nir_channel(&b, coord, 0));
   nir_def *pad = nir_ior(&b, pad_index, pad_point);
   nir_def *safe = nir_bcsel(&b, pad_point, nir_imm_int(&b, 0), raw0);

   struct util_dynarray writes;
   util_dynarray_init(&writes, NULL);

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_vertex_id &&
             &intr->def != raw) {
            nir_def_replace(&intr->def, safe);
         } else if (nir_intrinsic_writes_external_memory(intr)) {
            util_dynarray_append(&writes, instr);
         }
      }
   }

   util_dynarray_foreach(&writes, nir_instr *, pinstr) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(*pinstr);
      const bool has_def = nir_intrinsic_infos[intr->intrinsic].has_dest;

      b.cursor = nir_before_instr(&intr->instr);
      nir_def *zero = has_def ? nir_imm_zero(&b, intr->def.num_components,
                                             intr->def.bit_size)
                              : NULL;
      nir_push_if(&b, nir_inot(&b, pad));
      nir_instr *clone = nir_instr_clone(nir, &intr->instr);
      nir_builder_instr_insert(&b, clone);
      nir_pop_if(&b, NULL);
      if (has_def) {
         nir_def *res = nir_if_phi(&b, &nir_instr_as_intrinsic(clone)->def, zero);
         nir_def_rewrite_uses(&intr->def, res);
      }
      nir_instr_remove(&intr->instr);
   }

   util_dynarray_fini(&writes);
   nir_progress(true, impl, nir_metadata_none);
}

/* PATCH: libpoly keeps tessellation IO in memory, 4 bytes per component, and
 * its loads and stores take the bit size of the intrinsic they replace. The
 * linker can still leave a mediump input or output of a TCS/TES at 16 bits
 * (and moves fragment-shader code that consumes a flat mediump varying into
 * the TES), so a 16-bit load read the low half of a 32-bit value (dEQP
 * shaders.linkage.es3x.tessellation.varying.qualifiers.flat). Do the IO at 32
 * bits and convert at the use, as pan_nir_lower_mediump_io keeps the IO of a
 * vertex shader in front of a GS/TCS at 32 bits. `data` is the modes. */
static bool
panfrost_widen_16bit_io(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const nir_variable_mode modes = *(const nir_variable_mode *)data;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_per_vertex_input:
   case nir_intrinsic_load_output:
   case nir_intrinsic_load_per_vertex_output: {
      const bool is_in = intr->intrinsic == nir_intrinsic_load_input ||
                         intr->intrinsic == nir_intrinsic_load_per_vertex_input;
      if (!(modes & (is_in ? nir_var_shader_in : nir_var_shader_out)) ||
          intr->def.bit_size != 16)
         return false;

      nir_alu_type base = nir_type_float;
      if (nir_intrinsic_has_dest_type(intr)) {
         base = nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr));
         nir_intrinsic_set_dest_type(intr, base | 32);
      }

      intr->def.bit_size = 32;
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *narrow = base == nir_type_float ? nir_f2f16(b, &intr->def)
                        : base == nir_type_int ? nir_i2i16(b, &intr->def)
                                               : nir_u2u16(b, &intr->def);
      nir_def_rewrite_uses_after(&intr->def, narrow);
      return true;
   }
   case nir_intrinsic_store_output:
   case nir_intrinsic_store_per_vertex_output: {
      if (!(modes & nir_var_shader_out) || nir_src_bit_size(intr->src[0]) != 16)
         return false;

      nir_alu_type base = nir_alu_type_get_base_type(nir_intrinsic_src_type(intr));
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *v = intr->src[0].ssa;
      nir_def *wide = base == nir_type_float ? nir_f2f32(b, v)
                      : base == nir_type_int ? nir_i2i32(b, v)
                                             : nir_u2u32(b, v);
      nir_src_rewrite(&intr->src[0], wide);
      nir_intrinsic_set_src_type(intr, base | 32);
      return true;
   }
   default:
      return false;
   }
}

static void
panfrost_widen_tess_io(nir_shader *nir, nir_variable_mode modes)
{
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, panfrost_widen_16bit_io,
            nir_metadata_control_flow, &modes);
}

/* PATCH: the transform feedback variant of a TES lowered into the hardware
 * vertex shader (panfrost_launch_tess_xfb) runs as a compute job over the
 * tessellator's index buffer in primitive order: invocation i shades the
 * domain point index_buffer[i] (libpoly's poly_load_tes_index, with its ccw
 * swap) and writes XFB vertex i. The raw id of the hardware variant is
 * load_vertex_id (panfrost_tes_guard_padding left one, at the top); this runs
 * before nir_lower_xfb_to_stores, which would rewrite it. */
static bool
panfrost_tes_xfb_raw_id(nir_builder *b, nir_intrinsic_instr *intr,
                        UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_vertex_id)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *id = poly_load_tes_index(b, nir_load_tess_param_buffer_poly(b),
                                     nir_load_raw_vertex_id(b));
   nir_def_replace(&intr->def, id);
   return true;
}

/* PATCH: the vertex shader's transform feedback variant on v9
 * (panfrost_launch_xfb). Invocation (x, y) captures vertex x of instance y.
 * The draw describes the capture in a struct panfrost_xfb_draw that the POLY
 * sysval's first pointer names (a vertex shader that captures is not in front
 * of a geometry or tessellation shader, so nothing else uses it):
 *
 *  - vertex_list: the vertex each x shades, for the draws whose captured
 *    vertices are not 0..n-1 in order (strips, fans, loops, adjacency, indexed
 *    draws: ES 3.2 captures the assembled primitives). 0 = x itself.
 *  - max_vertices: the captured vertices that fit the bound buffers, counted
 *    over every instance. A store past it goes to the memory sink. */
static nir_def *
panfrost_xfb_vertex(nir_builder *b)
{
   nir_def *x = nir_load_raw_vertex_id(b);
   nir_def *p = nir_load_vertex_param_buffer_poly(b);
   nir_def *list = nir_load_global_constant(
      b, 1, 64,
      nir_iadd_imm(b, p, offsetof(struct panfrost_xfb_draw, vertex_list)),
      .align_mul = 8);
   nir_def *none = nir_ieq_imm(b, list, 0);

   /* Without a list the load is harmless (the parameters themselves). */
   nir_def *addr = nir_bcsel(
      b, none, p, nir_iadd(b, list, nir_u2u64(b, nir_imul_imm(b, x, 4))));
   nir_def *v = nir_load_global_constant(b, 1, 32, addr, .align_mul = 4);
   return nir_bcsel(b, none, x, v);
}

/* Before nir_lower_xfb_to_stores, whose raw vertex id is the output index. */
static bool
panfrost_xfb_vertex_id(nir_builder *b, nir_intrinsic_instr *intr,
                       UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_vertex_id)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_iadd(b, panfrost_xfb_vertex(b),
                                        nir_load_raw_vertex_offset(b)));
   return true;
}

/* Right after it: every store_global is a capture (the shader's own buffer
 * stores are not lowered yet). */
static bool
panfrost_xfb_bound_store(nir_builder *b, nir_intrinsic_instr *intr,
                         UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_global)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *index = nir_iadd(
      b, nir_imul(b, nir_load_instance_id(b), nir_load_num_vertices(b)),
      nir_load_raw_vertex_id(b));
   nir_def *max = nir_load_global_constant(
      b, 1, 32,
      nir_iadd_imm(b, nir_load_vertex_param_buffer_poly(b),
                   offsetof(struct panfrost_xfb_draw, max_vertices)),
      .align_mul = 4);
   nir_src_rewrite(&intr->src[1],
                   nir_bcsel(b, nir_ult(b, index, max), intr->src[1].ssa,
                             nir_imm_int64(b, PAN_SHADER_OOB_ADDRESS)));
   return true;
}

/* After pan_nir_lower_vs_inputs: the attributes of the listed vertex. */
static bool
panfrost_xfb_vs_input(nir_builder *b, nir_intrinsic_instr *intr,
                      UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_attr_pan)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(&intr->src[0], panfrost_xfb_vertex(b));
   return true;
}

/* A load_vertex_id_zero_base already in the vertex shader keeps its draw
 * semantics: the index the software fetch reads, without the first vertex. */
static bool
panfrost_lower_sw_vs_input_vertex_id(nir_builder *b, nir_intrinsic_instr *intr,
                                     UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_vertex_id_zero_base)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *linear = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def *id = poly_nir_load_vertex_id(b, linear);
   nir_def_replace(&intr->def, nir_isub(b, id, nir_load_first_vertex(b)));
   return true;
}

/* The ones poly_nir_lower_vs_before_gs adds index the linear output array:
 * the compute grid's X. */
static bool
panfrost_lower_sw_vs_linear_vertex_id(nir_builder *b, nir_intrinsic_instr *intr,
                                      UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_vertex_id_zero_base)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   nir_channel(b, nir_load_global_invocation_id(b, 32), 0));
   return true;
}

/* The tessellation evaluation shader in front of a geometry shader, as
 * libpoly's software vertex shader: the TES computes its outputs once per
 * tessellator index and stores them to the records buffer the geometry shader
 * reads (poly_nir_lower_tes(false) + poly_nir_lower_vs_before_gs, as PanVK and
 * Honeykrisp). Runs after the resource indices and after the TES's inputs were
 * lowered by poly_nir_lower_tes (they come from the patch buffer). */
static void
panfrost_lower_sw_tes(nir_shader *s, uint64_t outputs)
{
   panfrost_widen_tess_io(s, nir_var_shader_in | nir_var_shader_out);
   NIR_PASS(_, s, poly_nir_lower_tes, false);

   /* poly_nir_lower_tes(false) added the primitive ID output the geometry
    * shader reads (the patch index): keep its slot in the record layout, or
    * its store lands on the next output's slot (VAR0's first component).
    * panfrost_prepare_gs_tess reads the records with the same mask. */
   s->info.outputs_written = outputs | VARYING_BIT_PRIMITIVE_ID;
   NIR_PASS(_, s, poly_nir_lower_vs_before_gs);

   s->info.stage = MESA_SHADER_COMPUTE;
   memset(&s->info.cs, 0, sizeof(s->info.cs));
   s->info.workgroup_size[0] = 1;
   s->info.workgroup_size[1] = 1;
   s->info.workgroup_size[2] = 1;
   s->info.workgroup_size_variable = false;
   s->xfb_info = NULL;

   NIR_PASS(_, s, poly_nir_lower_sysvals);
   nir_shader_gather_info(s, nir_shader_get_entrypoint(s));
}

/* The vertex shader in front of a geometry shader, as libpoly's software
 * vertex shader: one invocation per (index, instance) of the draw, attributes
 * fetched by explicit index (LD_ATTRIB with the vertex the index buffer names),
 * outputs stored to the vertex-output buffer at the layout of `outputs`. Must
 * run after panfrost_nir_lower_res_indices, which turns the attribute bases
 * into attribute-table handles while this is still a vertex shader; the
 * compute job runs with the vertex stage's resources. Same pass order as
 * PanVK's v9 SW variant. */
/* The software vertex shader's attribute fetch. LD_ATTR in a compute job does
 * not index instance-rate data by the instance it is given (measured: every
 * instance read element 0, glgs "divisor"), so for these draws every
 * descriptor is vertex-rate (panfrost_vertex_state::attributes_sw) and the
 * element is computed here: instance / divisor for an instance-rate
 * attribute, else the vertex. The divisors follow the vertex parameters
 * (panfrost_prepare_gs). Otherwise pan_nir_lower_vs_inputs. */
static bool
panfrost_lower_sw_vs_input(nir_builder *b, nir_intrinsic_instr *intr,
                           UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *vtx_id = nir_load_raw_vertex_id(b);
   nir_def *ins_id = nir_load_instance_id(b);
   nir_def *offset = intr->src[0].ssa;

   const unsigned component = nir_intrinsic_component(intr);
   const nir_io_semantics io = nir_intrinsic_io_semantics(intr);

   nir_alu_type dest_type = nir_intrinsic_dest_type(intr);
   if (dest_type == nir_type_uint32 || dest_type == nir_type_int32)
      dest_type = 32;

   /* The base is an attribute-table handle by now (res_indices). */
   const unsigned base = nir_intrinsic_base(intr);
   nir_def *handle = nir_iadd_imm(b, offset, base);
   nir_def *element = nir_iadd_imm(b, offset, pan_res_handle_get_index(base));

   nir_def *div_addr =
      nir_iadd(b,
               nir_iadd_imm(b, nir_load_vertex_param_buffer_poly(b),
                            sizeof(struct poly_vertex_params)),
               nir_u2u64(b, nir_imul_imm(b, element, 4)));
   nir_def *div = nir_load_global_constant(b, 1, 32, div_addr, .align_mul = 4);
   nir_def *index =
      nir_bcsel(b, nir_ieq_imm(b, div, 0), vtx_id,
                nir_udiv(b, ins_id, nir_umax(b, div, nir_imm_int(b, 1))));

   const unsigned num_components = intr->num_components + component;
   nir_def *res = nir_load_attr_pan(b, num_components, intr->def.bit_size,
                                    index, ins_id, handle,
                                    .dest_type = dest_type, .io_semantics = io);
   res = nir_shift_channels(b, res, -(int)component, intr->num_components);

   nir_def_replace(&intr->def, res);
   return true;
}

static void
panfrost_lower_sw_vs(nir_shader *s, uint64_t outputs)
{
   NIR_PASS(_, s, nir_shader_intrinsics_pass, panfrost_lower_sw_vs_input,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, s, nir_lower_idiv,
            &(const nir_lower_idiv_options){.allow_fp16 = false});
   NIR_PASS(_, s, nir_opt_cse);
   NIR_PASS(_, s, nir_shader_intrinsics_pass,
            panfrost_lower_sw_vs_input_vertex_id, nir_metadata_control_flow,
            NULL);

   /* The geometry shader reads with the mask the draw puts in the vertex
    * parameters, which is this same one (panfrost_launch_gs_prerast). */
   s->info.outputs_written = outputs;
   NIR_PASS(_, s, poly_nir_lower_vs_before_gs);
   NIR_PASS(_, s, nir_shader_intrinsics_pass,
            panfrost_lower_sw_vs_linear_vertex_id, nir_metadata_control_flow,
            NULL);

   s->info.stage = MESA_SHADER_COMPUTE;
   memset(&s->info.cs, 0, sizeof(s->info.cs));
   s->info.workgroup_size[0] = 1;
   s->info.workgroup_size[1] = 1;
   s->info.workgroup_size[2] = 1;
   s->info.workgroup_size_variable = false;
   s->xfb_info = NULL;

   NIR_PASS(_, s, poly_nir_lower_sw_vs);
   NIR_PASS(_, s, poly_nir_lower_sysvals);
   nir_shader_gather_info(s, nir_shader_get_entrypoint(s));
}

static void
panfrost_shader_compile(struct panfrost_screen *screen,
                        const struct panfrost_uncompiled_shader *uncompiled,
                        struct util_debug_callback *dbg,
                        const struct pan_varying_layout *varying_layout,
                        struct panfrost_shader_key *key, unsigned req_local_mem,
                        struct panfrost_shader_binary *out)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_SHADER);

   struct panfrost_device *dev = pan_device(&screen->base);

   nir_shader *s = panfrost_get_nir(uncompiled);

   /* While graphics shaders are preprocessed at CSO create time, compute
    * kernels are not preprocessed until they're cloned since the driver does
    * not get ownership of the NIR from compute CSOs. Do this preprocessing now.
    * Compute CSOs call this function during create time, so preprocessing
    * happens at CSO create time regardless.
    */
   if (mesa_shader_stage_is_compute(s->info.stage)) {
      pan_preprocess_nir(s, dev->arch);
   }

   struct pan_compile_inputs inputs = {
      .arch = dev->arch,
      .model = dev->model,
   };

   /* Lower this early so the backends don't have to worry about it */
   if (s->info.stage == MESA_SHADER_VERTEX) {
      /* No IDVS for internal XFB shaders */
      inputs.no_idvs = s->info.has_transform_feedback_varyings;

      if (s->info.has_transform_feedback_varyings && s->info.vs.tes_poly) {
         NIR_PASS(_, s, nir_shader_intrinsics_pass, panfrost_tes_xfb_raw_id,
                  nir_metadata_control_flow, NULL);
      } else if (s->info.has_transform_feedback_varyings && dev->arch == 9) {
         /* PATCH: see panfrost_xfb_vertex */
         NIR_PASS(_, s, nir_shader_intrinsics_pass, panfrost_xfb_vertex_id,
                  nir_metadata_control_flow, NULL);
      }

      if (s->info.has_transform_feedback_varyings) {
         static const nir_lower_xfb_to_stores_options xfb_options = {
            .address_format = nir_address_format_64bit_global,
         };

         NIR_PASS(_, s, nir_opt_constant_folding);
         NIR_PASS(_, s, nir_io_add_intrinsic_xfb_info);
         NIR_PASS(_, s, nir_lower_xfb_to_stores, &xfb_options);

         if (!s->info.vs.tes_poly && dev->arch == 9) {
            NIR_PASS(_, s, nir_shader_intrinsics_pass,
                     panfrost_xfb_bound_store, nir_metadata_control_flow, NULL);
         }
      }
   }

   inputs.varying_layout = varying_layout;

   if (s->info.stage == MESA_SHADER_FRAGMENT) {
      inputs.fragcolor_nr_cbufs = key->fs.nr_cbufs_for_fragcolor;

      if (key->fs.sprite_coord_enable) {
         NIR_PASS(_, s, nir_lower_texcoord_replace_late,
                  key->fs.sprite_coord_enable,
                  true /* point coord is sysval */);
         /* Lower load_point_coord if present */
         NIR_PASS(_, s, pan_nir_lower_var_special_pan);
      }

      if (key->fs.clip_plane_enable) {
         NIR_PASS(_, s, nir_lower_clip_fs, key->fs.clip_plane_enable,
                  false, true);
      }

      if (key->fs.line_smooth) {
         NIR_PASS(_, s, nir_lower_poly_line_smooth, true, 16);
         NIR_PASS(_, s, nir_shader_intrinsics_pass,
                  lower_load_poly_line_smooth_enabled,
                  nir_metadata_control_flow, key);
         NIR_PASS(_, s, nir_lower_alu);
      }
   }

   if (dev->arch <= 5 && s->info.stage == MESA_SHADER_FRAGMENT) {
      if (key->fs.nr_cbufs_for_fragcolor) {
         NIR_PASS(_, s, panfrost_nir_remove_fragcolor_stores,
                  key->fs.nr_cbufs_for_fragcolor);
      }

      NIR_PASS(_, s, pan_nir_lower_framebuffer, key->fs.rt_formats,
               pan_raw_format_mask_midgard(key->fs.rt_formats), 0,
               midgard_get_quirks(dev->model->gpu_prod_id) & MIDGARD_BROKEN_BLEND_LOADS);
   }

   /* Lower resource indices */
   NIR_PASS(_, s, panfrost_nir_lower_res_indices, dev->arch);

   /* PATCH v9: the texture unit gets texel offsets wider than a level wrong
    * with GL_MIRRORED_REPEAT, like in PanVK. Needs the texture and sampler
    * handles from above. PAN_GL_V9_MIRROR_OFFSET=0 skips it (control). */
   if (dev->arch == 9 && debug_get_option_pan_gl_mirror_offset())
      NIR_PASS(_, s, pan_nir_lower_tex_mirror_offset);

   /* PATCH: the transform feedback variant fetches the attributes of the
    * vertex the draw lists (panfrost_xfb_vertex). Their bases are attribute
    * table handles by now, what pan_nir_lower_vs_inputs expects. */
   if (dev->arch == 9 && s->info.stage == MESA_SHADER_VERTEX &&
       s->info.has_transform_feedback_varyings && !s->info.vs.tes_poly) {
      NIR_PASS(_, s, pan_nir_lower_vs_inputs);
      NIR_PASS(_, s, nir_shader_intrinsics_pass, panfrost_xfb_vs_input,
               nir_metadata_control_flow, NULL);
   }

   /* PATCH: libpoly geometry shaders. The vertex shader in front of one runs
    * as compute (after the resource indices: its attribute bases are vertex
    * attribute-table handles by now). Its output layout is the one the
    * uncompiled shader was created with, which the draw also uses. */
   if (s->info.stage == MESA_SHADER_VERTEX && key->vs.sw_for_gs)
      panfrost_lower_sw_vs(s, uncompiled->nir->info.outputs_written);

   if (s->info.stage == MESA_SHADER_TESS_EVAL && key->vs.sw_for_gs)
      panfrost_lower_sw_tes(s, uncompiled->nir->info.outputs_written);

   NIR_PASS(_, s, nir_shader_intrinsics_pass, panfrost_lower_poly_intrinsic,
            nir_metadata_control_flow, NULL);

   pan_postprocess_nir(s, &inputs, &out->info);

   if (s->info.stage == MESA_SHADER_VERTEX) {
      NIR_PASS(_, s, nir_inline_sysval,
               nir_intrinsic_load_noperspective_varyings_pan,
               key->vs.noperspective_varyings);
   }

   if (dev->arch >= 9 && mesa_shader_stage_is_compute(s->info.stage)) {
      out->info.cs.allow_merging_workgroups = valhall_can_merge_workgroups(s);
   }

   NIR_PASS(_, s, panfrost_nir_lower_sysvals, dev->arch, &out->sysvals);

   /* For now, we only allow pushing the default UBO 0, and the sysval UBO (if
    * present). Both of these are mapped on the CPU, but other UBOs are not.
    * When we switch to pushing UBOs with a compute kernel (or CSF instructions)
    * we can relax this. */
   assert(s->info.first_ubo_is_default_ubo);
   inputs.fau.pushable_ubos = BITFIELD_BIT(0);

   if (out->sysvals.sysval_count != 0) {
      inputs.fau.pushable_ubos |= BITFIELD_BIT(PAN_UBO_SYSVALS);
   }

   inputs.fau.promote_immediates = true;

   /* Hoist uniform-only computation (e.g. trig of uniform angles) out of
    * fragment shaders and evaluate it on the CPU at draw time. The results
    * are pushed as FAU words, mirroring the blob's preprocessing pass.
    */
   if (dev->arch >= 9)
      inputs.fau.preproc = true;

   if (dev->arch >= 9) {
      /* Always enable this for GL, it avoids crashes when using unbound
       * resources. */
      inputs.robust_descriptors = true;
   }

   out->binary = UTIL_DYNARRAY_INIT;
   screen->vtbl.compile_shader(s, &inputs, &out->binary, &out->info);

   /* Report stats only if we really got the shader compiled */
   if (out->binary.size > 0) {
      if (s->info.stage == MESA_SHADER_VERTEX &&
          out->info.vs.secondary_offset) {
         pan_stats_util_debug(dbg, "MESA_SHADER_POSITION",
                              &out->info.stats);
         pan_stats_util_debug(dbg, "MESA_SHADER_VERTEX",
                              &out->info.stats_idvs_varying);
      } else {
         pan_stats_util_debug(dbg, mesa_shader_stage_name(s->info.stage),
                              &out->info.stats);
      }
   }

   assert(req_local_mem >= out->info.wls_size);
   out->info.wls_size = req_local_mem;

   /* In both clone and tgsi_to_nir paths, the shader is ralloc'd against
    * a NULL context
    */
   ralloc_free(s);
}

static void
panfrost_shader_get(struct pipe_screen *pscreen,
                    struct panfrost_pool *shader_pool,
                    struct panfrost_pool *desc_pool,
                    struct panfrost_uncompiled_shader *uncompiled,
                    struct util_debug_callback *dbg,
                    struct panfrost_compiled_shader *state,
                    unsigned req_local_mem)
{
   struct panfrost_screen *screen = pan_screen(pscreen);
   struct panfrost_device *dev = pan_device(pscreen);

   struct panfrost_shader_binary res = {0};

   /* Try to retrieve the variant from the disk cache. If that fails,
    * compile a new variant and store in the disk cache for later reuse.
    */
   if (!panfrost_disk_cache_retrieve(screen->disk_cache, uncompiled,
                                     &state->key, &res)) {

      /* Only use the varying_layout for FS if the key agrees */
      bool use_layout = uncompiled->nir->info.stage != MESA_SHADER_FRAGMENT ||
                        state->key.fs.vs_varying_layout.known != 0;
      const struct pan_varying_layout *varying_layout =
         use_layout ? &uncompiled->vs_varying_layout : NULL;
      panfrost_shader_compile(screen, uncompiled, dbg, varying_layout,
                              &state->key, req_local_mem, &res);

      panfrost_disk_cache_store(screen->disk_cache, uncompiled, &state->key,
                                &res);
   }

   state->info = res.info;
   state->sysvals = res.sysvals;

   if (res.binary.size) {
      state->bin = panfrost_pool_take_ref(
         shader_pool,
         pan_pool_upload_aligned(&shader_pool->base, res.binary.data,
                                 res.binary.size, 128));
   }

   util_dynarray_fini(&res.binary);

   /* Don't upload RSD for fragment shaders since they need draw-time
    * merging for e.g. depth/stencil/alpha. RSDs are replaced by simpler
    * shader program descriptors on Valhall, which can be preuploaded even
    * for fragment shaders. */
   bool upload =
      !(uncompiled->nir->info.stage == MESA_SHADER_FRAGMENT && dev->arch <= 7);
   screen->vtbl.prepare_shader(state, desc_pool, upload);

   panfrost_analyze_sysvals(state);
}

static void
panfrost_build_vs_key(struct panfrost_context *ctx,
                      struct panfrost_vs_key *key,
                      struct panfrost_uncompiled_shader *uncompiled)
{
   struct panfrost_uncompiled_shader *fs = ctx->uncompiled[MESA_SHADER_FRAGMENT];

   assert(fs != NULL && "too early");

   /* PATCH: a TES lowered into the draw's hardware vertex shader
    * (panfrost_create_tess, info.vs.tes_poly) is keyed like any hardware VS.
    * The TCS bound in front of it must not select the software variant below:
    * that rule is for the API vertex shader feeding the TCS, and taking it
    * here compiled the TES as a compute program (panfrost_lower_sw_tes) that
    * the draw then ran as its position shader, whenever the TES variant was
    * re-selected with the TCS already bound (e.g. on the FS bind of a second
    * program). A TES in front of a geometry shader is never lowered, keeps
    * stage TESS_EVAL, and stays a software stage through next_stage. */
   if (uncompiled->nir->info.stage == MESA_SHADER_VERTEX &&
       uncompiled->nir->info.vs.tes_poly) {
      key->noperspective_varyings = fs->noperspective_varyings;
      return;
   }

   /* PATCH: in front of a geometry or tessellation stage the vertex shader is
    * libpoly's software vertex shader (panfrost_lower_sw_vs). A geometry
    * shader's own CSO is its RAST program, a hardware vertex shader keyed like
    * any other. One linked in front of a geometry shader is never anything
    * else, even while u_blitter has the geometry shader unbound around a blit:
    * its outputs may not even be a hardware position (panfrost_default_shader_key). */
   if (!uncompiled->gs.is_rast &&
       (ctx->uncompiled[MESA_SHADER_GEOMETRY] ||
        ctx->uncompiled[MESA_SHADER_TESS_CTRL] ||
        uncompiled->nir->info.next_stage == MESA_SHADER_GEOMETRY ||
        uncompiled->nir->info.next_stage == MESA_SHADER_TESS_CTRL)) {
      key->sw_for_gs = true;
      return;
   }

   key->noperspective_varyings = fs->noperspective_varyings;
}

static void
panfrost_build_fs_key(struct panfrost_context *ctx,
                      struct panfrost_fs_key *key,
                      struct panfrost_uncompiled_shader *uncompiled)
{
   const nir_shader *nir = uncompiled->nir;

   struct panfrost_device *dev = pan_device(ctx->base.screen);
   struct pipe_framebuffer_state *fb = &ctx->pipe_framebuffer;
   struct pipe_rasterizer_state *rast = (void *)ctx->rasterizer;

   /* gl_FragColor lowering needs the number of colour buffers */
   if (uncompiled->fragcolor_lowered) {
      key->nr_cbufs_for_fragcolor = fb->nr_cbufs;
   }

   /* Point sprite lowering needed on Bifrost and newer */
   if (dev->arch >= 6 && rast && ctx->active_prim == MESA_PRIM_POINTS) {
      key->sprite_coord_enable = rast->sprite_coord_enable;
   }

   /* User clip plane lowering needed everywhere */
   if (rast) {
      key->clip_plane_enable = rast->clip_plane_enable;

      if (u_reduced_prim(ctx->active_prim) == MESA_PRIM_LINES)
         key->line_smooth = rast->line_smooth;
   }

   if (!key->clip_plane_enable)
      key->vs_varying_layout = uncompiled->vs_varying_layout;

   if (dev->arch <= 5) {
      u_foreach_bit(i, (nir->info.outputs_read >> FRAG_RESULT_DATA0)) {
         enum pipe_format fmt = PIPE_FORMAT_R8G8B8A8_UNORM;

         if ((fb->nr_cbufs > i) && fb->cbufs[i].texture)
            fmt = fb->cbufs[i].format;

         if (pan_blendable_formats_v6[fmt].internal)
            fmt = PIPE_FORMAT_NONE;

         key->rt_formats[i] = fmt;
      }
   }
}

static void
panfrost_build_key(struct panfrost_context *ctx,
                   struct panfrost_shader_key *key,
                   struct panfrost_uncompiled_shader *uncompiled)
{
   const nir_shader *nir = uncompiled->nir;

   switch (nir->info.stage) {
   case MESA_SHADER_VERTEX:
   case MESA_SHADER_TESS_EVAL:
      /* PATCH: a TES that feeds the draw's hardware vertex shader is keyed
       * like a VS (the software one in front of a geometry shader by
       * panfrost_build_vs_key). */
      panfrost_build_vs_key(ctx, &key->vs, uncompiled);
      break;
   case MESA_SHADER_FRAGMENT:
      panfrost_build_fs_key(ctx, &key->fs, uncompiled);
      break;
   default:
      break;
   }
}

static struct panfrost_compiled_shader *
panfrost_new_variant_locked(struct panfrost_context *ctx,
                            struct panfrost_uncompiled_shader *uncompiled,
                            struct panfrost_shader_key *key)
{
   struct panfrost_device *dev = pan_device(ctx->base.screen);
   struct panfrost_compiled_shader *prog = panfrost_alloc_variant(uncompiled);

   *prog = (struct panfrost_compiled_shader){
      .key = *key,
      .stream_output = uncompiled->stream_output,
   };

   panfrost_shader_get(ctx->base.screen, &ctx->shaders, &ctx->descs, uncompiled,
                       &ctx->base.debug, prog, 0);

   prog->earlyzs = pan_earlyzs_analyze(&prog->info, dev->arch);

   return prog;
}

static void
panfrost_bind_shader_state(struct pipe_context *pctx, void *hwcso,
                           mesa_shader_stage type)
{
   struct panfrost_context *ctx = pan_context(pctx);
   ctx->uncompiled[type] = hwcso;
   ctx->prog[type] = NULL;

   ctx->dirty |= PAN_DIRTY_TLS_SIZE;
   ctx->dirty_shader[type] |= PAN_DIRTY_STAGE_SHADER;

   if (hwcso)
      panfrost_update_shader_variant(ctx, type);
}

void
panfrost_update_shader_variant(struct panfrost_context *ctx,
                               mesa_shader_stage type)
{
   /* No shader variants for compute */
   if (type == MESA_SHADER_COMPUTE)
      return;

   /* We need linking information, defer this */
   if ((type == MESA_SHADER_FRAGMENT && !ctx->uncompiled[MESA_SHADER_VERTEX]) ||
       ((type == MESA_SHADER_VERTEX || type == MESA_SHADER_GEOMETRY ||
         type == MESA_SHADER_TESS_EVAL) &&
        !ctx->uncompiled[MESA_SHADER_FRAGMENT]))
      return;

   /* Also defer, happens with GALLIUM_HUD */
   if (!ctx->uncompiled[type])
      return;

   /* Match the appropriate variant */
   struct panfrost_uncompiled_shader *uncompiled = ctx->uncompiled[type];
   struct panfrost_compiled_shader *compiled = NULL;

   simple_mtx_lock(&uncompiled->lock);

   struct panfrost_shader_key key = {0};
   panfrost_build_key(ctx, &key, uncompiled);

   util_dynarray_foreach(&uncompiled->variants, struct panfrost_compiled_shader,
                         so) {
      if (memcmp(&key, &so->key, sizeof(key)) == 0) {
         compiled = so;
         break;
      }
   }

   if (compiled == NULL)
      compiled = panfrost_new_variant_locked(ctx, uncompiled, &key);

   ctx->prog[type] = compiled;

   simple_mtx_unlock(&uncompiled->lock);
}

static void
panfrost_bind_vs_state(struct pipe_context *pctx, void *hwcso)
{
   panfrost_bind_shader_state(pctx, hwcso, MESA_SHADER_VERTEX);

   /* Fragment shaders are linked with vertex shaders */
   struct panfrost_context *ctx = pan_context(pctx);
   panfrost_update_shader_variant(ctx, MESA_SHADER_FRAGMENT);
}

static void
panfrost_bind_fs_state(struct pipe_context *pctx, void *hwcso)
{
   panfrost_bind_shader_state(pctx, hwcso, MESA_SHADER_FRAGMENT);

   /* Vertex shaders are linked with fragment shaders */
   struct panfrost_context *ctx = pan_context(pctx);
   panfrost_update_shader_variant(ctx, MESA_SHADER_VERTEX);
   panfrost_update_shader_variant(ctx, MESA_SHADER_GEOMETRY);
   panfrost_update_shader_variant(ctx, MESA_SHADER_TESS_EVAL);
   panfrost_update_shader_variant(ctx, MESA_SHADER_TESS_CTRL);
}

/* PATCH: a tessellation control/evaluation shader decides which variant of the
 * vertex shader runs (libpoly's software one in front of it) and, for a TES,
 * whose program is the draw's hardware vertex shader. */
static void
panfrost_bind_tcs_state(struct pipe_context *pctx, void *hwcso)
{
   struct panfrost_context *ctx = pan_context(pctx);
   const bool had = ctx->uncompiled[MESA_SHADER_TESS_CTRL] != NULL;

   panfrost_bind_shader_state(pctx, hwcso, MESA_SHADER_TESS_CTRL);
   ctx->dirty_shader[MESA_SHADER_TESS_CTRL] = (enum pan_dirty_shader)~0;

   if (had != (hwcso != NULL)) {
      ctx->dirty |= PAN_DIRTY_VERTEX;
      ctx->dirty_shader[MESA_SHADER_VERTEX] |= PAN_DIRTY_STAGE_SHADER;
      panfrost_update_shader_variant(ctx, MESA_SHADER_VERTEX);
   }

   panfrost_update_shader_variant(ctx, MESA_SHADER_TESS_CTRL);
   ctx->dirty_shader[MESA_SHADER_FRAGMENT] |= PAN_DIRTY_STAGE_SHADER;
}

static void
panfrost_bind_tes_state(struct pipe_context *pctx, void *hwcso)
{
   struct panfrost_context *ctx = pan_context(pctx);
   const bool had = ctx->uncompiled[MESA_SHADER_TESS_EVAL] != NULL;

   panfrost_bind_shader_state(pctx, hwcso, MESA_SHADER_TESS_EVAL);
   ctx->dirty_shader[MESA_SHADER_TESS_EVAL] = (enum pan_dirty_shader)~0;

   if (had != (hwcso != NULL)) {
      ctx->dirty |= PAN_DIRTY_VERTEX;
      ctx->dirty_shader[MESA_SHADER_VERTEX] |= PAN_DIRTY_STAGE_SHADER;
      panfrost_update_shader_variant(ctx, MESA_SHADER_VERTEX);
   }

   /* The draw's hardware vertex shader is now the TES: its varying layout is
    * what the fragment shader's descriptors follow. */
   ctx->dirty_shader[MESA_SHADER_FRAGMENT] |= PAN_DIRTY_STAGE_SHADER;
   panfrost_update_shader_variant(ctx, MESA_SHADER_TESS_EVAL);
}

/* PATCH: a geometry shader decides which variant of the vertex shader runs
 * (libpoly's software one in front of it) and whose varying layout the
 * fragment shader's descriptors follow (its RAST program's). */
static void
panfrost_bind_gs_state(struct pipe_context *pctx, void *hwcso)
{
   struct panfrost_context *ctx = pan_context(pctx);
   const bool had_gs = ctx->uncompiled[MESA_SHADER_GEOMETRY] != NULL;

   panfrost_bind_shader_state(pctx, hwcso, MESA_SHADER_GEOMETRY);

   /* Draws without a geometry shader cleared this stage's dirty bits without
    * emitting its state, so emit all of it with the next draw. */
   ctx->dirty_shader[MESA_SHADER_GEOMETRY] = (enum pan_dirty_shader)~0;

   if (had_gs != (hwcso != NULL)) {
      /* The attribute table differs (panfrost_vertex_state::attributes_sw). */
      ctx->dirty |= PAN_DIRTY_VERTEX;
      ctx->dirty_shader[MESA_SHADER_VERTEX] |= PAN_DIRTY_STAGE_SHADER;
      panfrost_update_shader_variant(ctx, MESA_SHADER_VERTEX);
   }

   ctx->dirty_shader[MESA_SHADER_FRAGMENT] |= PAN_DIRTY_STAGE_SHADER;
}

static unsigned
glsl_type_size(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

static struct panfrost_shader_key
panfrost_default_shader_key(struct panfrost_uncompiled_shader *so)
{
   struct panfrost_shader_key key = {0};

   if (so->nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* gl_FragColor lowering needs the number of colour buffers on desktop
      * GL, where it acts as an implicit broadcast to all colour buffers.
      *
      * However, gl_FragColor is a legacy feature, so assume that if
      * gl_FragColor is used, there is only a single render target. The
      * implicit broadcast is neither especially useful nor required by GLES.
      */
      if (so->fragcolor_lowered)
         key.fs.nr_cbufs_for_fragcolor = 1;

      key.fs.vs_varying_layout = so->vs_varying_layout;
   }

   /* PATCH: a vertex shader linked in front of a geometry/tessellation stage
    * only ever runs as libpoly's software vertex shader. Precompile that one:
    * its outputs are records in memory, and the linker treats them as such (it
    * may fold constant gl_Position components into the next stage and pack the
    * rest anywhere), which a hardware position store cannot take. */
   if ((so->nir->info.stage == MESA_SHADER_VERTEX ||
        so->nir->info.stage == MESA_SHADER_TESS_EVAL) &&
       !so->gs.is_rast &&
       (so->nir->info.next_stage == MESA_SHADER_GEOMETRY ||
        (so->nir->info.stage == MESA_SHADER_VERTEX &&
         so->nir->info.next_stage == MESA_SHADER_TESS_CTRL)))
      key.vs.sw_for_gs = true;

   return key;
}

/* PATCH: lower a tessellation control/evaluation shader CSO with libpoly (the
 * PanVK v9 design, see panfrost_launch_tess).
 *
 * A TCS becomes the compute program the draw launches once per patch (one
 * invocation per output vertex), so this returns a new compute NIR the caller
 * compiles in place. A TES is left alone here: panfrost_shader_compile lowers
 * it to the draw's hardware vertex shader (poly_nir_lower_tes(true)), which is
 * only possible once the resource indices are lowered. */
static nir_shader *
panfrost_create_tess(struct pipe_context *pctx,
                     struct panfrost_uncompiled_shader *so, nir_shader *nir,
                     struct panfrost_context *ctx)
{
   struct panfrost_device *dev = pan_device(pctx->screen);

   so->tess.prim = nir->info.tess._primitive_mode;
   so->tess.spacing = nir->info.tess.spacing;
   so->tess.point_mode = nir->info.tess.point_mode;
   so->tess.ccw = nir->info.tess.ccw;

   if (nir->info.stage == MESA_SHADER_TESS_EVAL) {
      /* A TES that feeds the fragment shader is the draw's hardware vertex
       * shader (PanVK's poly_nir_lower_tes(true)). Lower it here, not at
       * compile time: pan_varying_collect_formats() below only understands
       * vertex and fragment stages, and an empty layout would let the VS
       * output lowering eliminate the position store (an empty binary). A TES
       * in front of a geometry shader stays a TES; panfrost_lower_sw_tes turns
       * it into a compute program at compile time. */
      if (nir->info.next_stage != MESA_SHADER_GEOMETRY) {
         /* point_mode without gl_PointSize: poly_nir_lower_tes writes the
          * default size with nir_lower_default_point_size, whose store_output
          * carries only io_semantics.location, i.e. base 0 - gl_Position's
          * driver location. The position store then died behind it and the
          * position half of the IDVS shader stored only the point size (dEQP
          * primitive_bounding_box.points.*.vertex_tessellation_fragment).
          * Write it here with a base of its own, so that pass is a no-op. */
         if (nir->info.tess.point_mode &&
             !(nir->info.outputs_written & VARYING_BIT_PSIZ)) {
            nir_function_impl *impl = nir_shader_get_entrypoint(nir);
            unsigned base = 0;
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
                  if (st->intrinsic == nir_intrinsic_store_output)
                     base = MAX2(base, nir_intrinsic_base(st) + 1);
               }
            }
            nir_builder b = nir_builder_at(nir_after_impl(impl));
            nir_store_output(&b, nir_imm_float(&b, 1.0), nir_imm_int(&b, 0),
                             .base = base, .src_type = nir_type_float32,
                             .io_semantics.location = VARYING_SLOT_PSIZ,
                             .io_semantics.num_slots = 1);
            nir->info.outputs_written |= VARYING_BIT_PSIZ;
            nir_progress(true, impl, nir_metadata_control_flow);
         }
         panfrost_widen_tess_io(nir, nir_var_shader_in);
         NIR_PASS(_, nir, poly_nir_lower_tes, true);
         panfrost_tes_guard_padding(nir);
         NIR_PASS(_, nir, poly_nir_lower_sysvals);
         nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

      }
      return nir;
   }

   /* TCS: the compute program the draw launches once per patch. The TCS
    * output layout, which the tessellator and the TES read. */
   so->tess.output_patch_size = MAX2(nir->info.tess.tcs_vertices_out, 1);
   so->tess.per_vertex_outputs = poly_tcs_per_vertex_outputs(nir);
   so->tess.nr_patch_outputs = util_last_bit(nir->info.patch_outputs_written);
   so->tess.output_stride = poly_tcs_output_stride(nir);

   /* libpoly lowers the TCS outputs to global stores into the patch buffer.
    * A patch is one workgroup, so a barrier over the output buffer has to be
    * a real workgroup barrier when the patch spans more than one warp: Mali
    * subgroups are 16 wide, and poly_nir_lower_tcs narrows to subgroup scope
    * (AGX's 32-wide subgroup covers a patch). */
   panfrost_widen_tess_io(nir, nir_var_shader_in | nir_var_shader_out);
   NIR_PASS(_, nir, poly_nir_lower_tcs, false);
   if (so->tess.output_patch_size > pan_subgroup_size(dev->arch)) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, panfrost_widen_tcs_barrier,
               nir_metadata_all, NULL);
   }
   NIR_PASS(_, nir, poly_nir_lower_sysvals);

   nir->info.stage = MESA_SHADER_COMPUTE;
   memset(&nir->info.cs, 0, sizeof(nir->info.cs));
   nir->info.workgroup_size[0] = so->tess.output_patch_size;
   nir->info.workgroup_size[1] = 1;
   nir->info.workgroup_size[2] = 1;
   nir->info.workgroup_size_variable = false;
   nir->xfb_info = NULL;

   return nir;
}

/* PATCH: transform feedback from a geometry shader (session 37). libpoly's
 * RAST program carries the capture stores (create_gs_rast_shader emits them
 * from gs->xfb_info): every rasterization output vertex writes its XFB data
 * at xfb_base + (index * stride) + offset, with the index the pre-GS
 * program's prefix sum computed for its primitive. On Mali the hardware
 * vertex shader is split by IDVS and the draw may be culled, so the stores
 * are taken out of the hardware RAST and a copy of RAST runs as a COMPUTE
 * job over the entries of the rasterization draw instead (PanVK's
 * panvk_v9_gs_rast_to_xfb on this exact silicon):
 *
 *  - invocation x shades rasterization output vertex x: the vertex ID is the
 *    entry x of the draw's index buffer (restart entries, 0xffffffff, are
 *    skipped); the instance ID is the grid's y, the draw's instance count;
 *  - the caller strips RAST's own store_output instructions: the capture is
 *    the whole job.
 *
 * `shape` is the geometry shader's poly_gs_info::shape. */
struct panfrost_gs_xfb_ids {
   nir_def *vid, *iid;
};

static bool
panfrost_gs_xfb_replace_ids(nir_builder *b, nir_intrinsic_instr *intr,
                            void *data)
{
   const struct panfrost_gs_xfb_ids *ids = data;

   if (intr->intrinsic == nir_intrinsic_load_vertex_id)
      nir_def_replace(&intr->def, ids->vid);
   else if (intr->intrinsic == nir_intrinsic_load_instance_id)
      nir_def_replace(&intr->def, ids->iid);
   else
      return false;

   return true;
}

static bool
panfrost_strip_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const nir_intrinsic_op *op = data;

   if (intr->intrinsic != *op)
      return false;

   nir_instr_remove(&intr->instr);
   return true;
}

static void
panfrost_gs_rast_to_xfb(nir_shader *nir, enum poly_gs_shape shape)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));

   /* x walks the rasterization draw (index buffer entry or vertex), y its
    * instances, like the draw built by panfrost_prepare_gs. */
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   struct panfrost_gs_xfb_ids ids = {
      .vid = x,
      .iid = nir_channel(&b, gid, 1),
   };
   nir_def *valid = nir_imm_true(&b);

   if (poly_gs_indexed(shape)) {
      /* panfrost_prepare_gs stores the index buffer address (dynamic, or the
       * static topology) in output_index_buffer. Restart entries are not
       * vertices. */
      nir_def *p = nir_load_geometry_param_buffer_poly(&b);
      nir_def *ib = nir_load_global_constant(
         &b, 1, 64,
         nir_iadd_imm(&b, p,
                      offsetof(struct poly_geometry_params,
                               output_index_buffer)),
         .align_mul = 8);

      if (shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
         ids.vid = nir_load_global(
            &b, 1, 32, nir_iadd(&b, ib, nir_u2u64(&b, nir_imul_imm(&b, x, 4))),
            .align_mul = 4);
         valid = nir_ine_imm(&b, ids.vid, 0xffffffff);
      } else {
         nir_def *word = nir_load_global(
            &b, 1, 32,
            nir_iadd(&b, ib, nir_u2u64(&b, nir_iand_imm(&b, x, ~3u))),
            .align_mul = 4);
         ids.vid = nir_ubitfield_extract(
            &b, word, nir_imul_imm(&b, nir_iand_imm(&b, x, 3), 8),
            nir_imm_int(&b, 8));
         valid = nir_ine_imm(&b, ids.vid, 0xff);
      }
   }

   nir_push_if(&b, valid);
   nir_cf_reinsert(&body, b.cursor);
   nir_pop_if(&b, NULL);
   nir_progress(true, impl, nir_metadata_none);

   nir_shader_intrinsics_pass(nir, panfrost_gs_xfb_replace_ids,
                              nir_metadata_none, &ids);
   nir_remove_dead_variables(nir, nir_var_shader_in | nir_var_shader_out,
                             NULL);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
}

/* PATCH: lower a geometry shader CSO with libpoly (see the top of this file).
 * Returns the RAST program, which becomes so->nir; MAIN, COUNT and PRE are
 * compiled now, once: they have no key. */
static nir_shader *
panfrost_create_gs(struct pipe_context *pctx,
                   struct panfrost_uncompiled_shader *so, nir_shader *nir)
{
   struct panfrost_context *ctx = pan_context(pctx);
   struct poly_gs_info *info = rzalloc(so, struct poly_gs_info);
   const uint64_t gs_outputs = nir->info.outputs_written;

   so->gs.info = info;
   so->gs.invocations = MAX2(nir->info.gs.invocations, 1);

   uint64_t mediump_outputs = 0;
   nir_shader_intrinsics_pass(nir, panfrost_gather_mediump_outputs,
                              nir_metadata_all, &mediump_outputs);

   /* libpoly's pre-GS program iterates the geometry shader's active streams
    * (poly_pre_gs's poly_foreach_xfb(streams, i)) and does its per-stream work
    * inside that loop. GL's linker (gl_nir_linker.c's
    * validate_geometry_shader_emissions) sets active_stream_mask only for the
    * explicit EmitStreamVertex/EndStreamPrimitive form, so a program written
    * with plain EmitVertex()/EndPrimitive() ends up with an empty mask and
    * nothing would ever be counted or captured: stream 0 is active by
    * definition (EmitVertex == EmitStreamVertex(0)). Must be set before the
    * lowering, which clones the shader into its count/pre/rast programs. */
   if (!nir->info.gs.active_stream_mask)
      nir->info.gs.active_stream_mask = 1;

   nir_shader *count = NULL, *rast = NULL, *pre = NULL;
   NIR_PASS(_, nir, poly_nir_lower_gs, &count, &rast, &pre, info,
            false);

   /* RAST: the hardware vertex shader of the draw. libpoly built it after
    * this CSO was preprocessed, with variables of its own (the per-slot
    * output temporaries, shader_temp): lower them like PanVK's
    * panvk_lower_nir does, then preprocess it as the new shader it is. */
   NIR_PASS(_, rast, poly_nir_lower_sysvals);
   NIR_PASS(_, rast, nir_lower_global_vars_to_local);
   pan_preprocess_nir(rast, pan_device(pctx->screen)->arch);
   NIR_PASS(_, rast, nir_shader_intrinsics_pass, panfrost_drop_unwritten_output,
            nir_metadata_control_flow, (void *)&gs_outputs);
   NIR_PASS(_, rast, nir_opt_dce);

   /* RAST is the vertex shader the fragment shader links against. Linked
    * together with a geometry shader, that one keeps 32-bit inputs
    * (pan_nir_lower_mediump_io), and so do the outputs here. In a program of
    * its own it does not know about the geometry shader and narrows its mediump
    * inputs: do the same, or a flat mediump input reads the low half of a
    * 32-bit value. */
   if (nir->info.separate_shader) {
      NIR_PASS(_, rast, nir_shader_intrinsics_pass,
               panfrost_mark_mediump_output, nir_metadata_all,
               &mediump_outputs);
      rast->info.next_stage = MESA_SHADER_FRAGMENT;
      pan_nir_lower_mediump_io(rast);
   }

   nir_shader_gather_info(rast, nir_shader_get_entrypoint(rast));
   NIR_PASS(_, rast, nir_shader_intrinsics_pass, panfrost_fix_rast_output_base,
            nir_metadata_control_flow, NULL);
   ralloc_steal(so, rast);
   so->gs.is_rast = true;

   /* MAIN: once per input primitive and instance, one invocation per
    * workgroup so the grid is the exact primitive/instance count. */
   NIR_PASS(_, nir, poly_nir_lower_sysvals);
   nir->info.stage = MESA_SHADER_COMPUTE;
   memset(&nir->info.cs, 0, sizeof(nir->info.cs));
   nir->info.workgroup_size[0] = 1;
   nir->info.workgroup_size[1] = 1;
   nir->info.workgroup_size[2] = 1;
   nir->info.workgroup_size_variable = false;
   nir->xfb_info = NULL;

   struct panfrost_uncompiled_shader *main = panfrost_alloc_shader(nir);
   ralloc_steal(so, main);
   ralloc_steal(main, nir);
   struct panfrost_compiled_shader *v = panfrost_alloc_variant(main);
   memset(v, 0, sizeof(*v));
   panfrost_shader_get(pctx->screen, &ctx->shaders, &ctx->descs, main,
                       &ctx->base.debug, v, 0);
   ralloc_free(nir);
   main->nir = NULL;

   so->gs.main = main;
   so->gs.main_cs = v;
   so->nir = rast;

   /* PATCH: COUNT and PRE, libpoly's pre-GS programs (the primitive counters
    * and, later, transform feedback from a geometry shader). COUNT is NULL for
    * a static topology. Both are compute programs like MAIN: they need the
    * compute stage before the compile, or the backend compiles them as the
    * geometry stage with the vertex shader's sysvals and resource layout
    * (s35: the COUNT job ran with prev_stage VERTEX, 2 UBOs, and wrote
    * nothing). */
   struct {
      nir_shader *nir;
      struct panfrost_uncompiled_shader **so_out;
      struct panfrost_compiled_shader **cs_out;
   } aux[2] = {
      {count, &so->gs.count, &so->gs.count_cs},
      {pre, &so->gs.pre, &so->gs.pre_cs},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(aux); i++) {
      nir_shader *s = aux[i].nir;
      if (!s)
         continue;
      NIR_PASS(_, s, poly_nir_lower_sysvals);
      /* PRE is built from scratch and reads no uniform buffer at all */
      s->info.first_ubo_is_default_ubo = true;
      s->info.stage = MESA_SHADER_COMPUTE;
      memset(&s->info.cs, 0, sizeof(s->info.cs));
      s->info.workgroup_size[0] = 1;
      s->info.workgroup_size[1] = 1;
      s->info.workgroup_size[2] = 1;
      s->info.workgroup_size_variable = false;
      s->xfb_info = NULL;

      struct panfrost_uncompiled_shader *u = panfrost_alloc_shader(s);
      ralloc_steal(so, u);
      ralloc_steal(u, s);
      struct panfrost_compiled_shader *c = panfrost_alloc_variant(u);
      memset(c, 0, sizeof(*c));
      panfrost_shader_get(pctx->screen, &ctx->shaders, &ctx->descs, u,
                          &ctx->base.debug, c, 0);
      ralloc_free(s);
      u->nir = NULL;
      *aux[i].so_out = u;
      *aux[i].cs_out = c;
   }

   /* PATCH: the transform-feedback capture (session 37). libpoly's RAST
   * program carries the capture stores when the geometry shader has XFB
   * varyings (create_gs_rast_shader emits them from gs->xfb_info): every
   * rasterization output vertex writes its XFB data at xfb_base + (index *
   * stride) + offset, with the index the pre-GS prefix sum computed for its
   * primitive. On Mali the hardware vertex shader is split by IDVS and the
   * draw may be culled, so the stores are taken out of the hardware RAST and
   * a copy of RAST runs as a COMPUTE job over the entries of the
   * rasterization draw instead (PanVK's panvk_v9_gs_rast_to_xfb, this exact
   * silicon). */
   if (info->xfb && rast) {
      nir_shader *xfb = nir_shader_clone(NULL, rast);
      panfrost_gs_rast_to_xfb(xfb, info->shape);

      const nir_intrinsic_op store_output = nir_intrinsic_store_output;
      NIR_PASS(_, xfb, nir_shader_intrinsics_pass, panfrost_strip_intrinsic,
               nir_metadata_control_flow, (void *)&store_output);
      NIR_PASS(_, xfb, nir_opt_dce);

      /* The hardware RAST program must not capture: IDVS runs it twice per
       * vertex and it can be culled or discarded. The capture is the compute
       * copy's job alone (PanVK's panvk_v9_strip_intrinsic on RAST). */
      const nir_intrinsic_op store_global = nir_intrinsic_store_global;
      NIR_PASS(_, rast, nir_shader_intrinsics_pass, panfrost_strip_intrinsic,
               nir_metadata_control_flow, (void *)&store_global);
      NIR_PASS(_, rast, nir_opt_dce);
      nir_shader_gather_info(rast, nir_shader_get_entrypoint(rast));

      NIR_PASS(_, xfb, poly_nir_lower_sysvals);
      xfb->info.stage = MESA_SHADER_COMPUTE;
      memset(&xfb->info.cs, 0, sizeof(xfb->info.cs));
      xfb->info.workgroup_size[0] = 1;
      xfb->info.workgroup_size[1] = 1;
      xfb->info.workgroup_size[2] = 1;
      xfb->info.workgroup_size_variable = false;
      xfb->xfb_info = NULL;

      struct panfrost_uncompiled_shader *xu = panfrost_alloc_shader(xfb);
      ralloc_steal(so, xu);
      ralloc_steal(xu, xfb);
      struct panfrost_compiled_shader *xc = panfrost_alloc_variant(xu);
      memset(xc, 0, sizeof(*xc));
      panfrost_shader_get(pctx->screen, &ctx->shaders, &ctx->descs, xu,
                          &ctx->base.debug, xc, 0);
      ralloc_free(xfb);
      xu->nir = NULL;
      so->gs.xfb = xu;
      so->gs.xfb_cs = xc;
   }

   return rast;
}

static void *
panfrost_create_shader_state(struct pipe_context *pctx,
                             const struct pipe_shader_state *cso)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_SHADER);

   nir_shader *nir = (cso->type == PIPE_SHADER_IR_TGSI)
                        ? tgsi_to_nir(cso->tokens, pctx->screen, false)
                        : cso->ir.nir;

   struct panfrost_uncompiled_shader *so = panfrost_alloc_shader(nir);

   /* The driver gets ownership of the nir_shader for graphics. The NIR is
    * ralloc'd. Free the NIR when we free the uncompiled shader.
    */
   ralloc_steal(so, nir);

   so->stream_output = cso->stream_output;
   so->nir = nir;

   so->writes_memory = nir->info.writes_memory;

   /* PLS lowering is not taken care of by glsl_to_nir(), so do it here. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       nir->info.fs.accesses_pixel_local_storage) {
      /* Delete any unaccessed PLS vars.  If we never read or write it, we
       * don't need it anymore.  The data will sit in tile memory untouched.
       * This prevents us from inserting unnecessary loads and stores for
       * untouched inout PLS vars.  For untouched out PLS vars, the garbage
       * that's sitting there now is just as good as the garbage we'd write.
       *
       * This prevents nir_lower_io_vars_to_temporaries() from adding
       * redundant copies to/from unused inout vars.
       */
      NIR_PASS(_, nir, nir_remove_dead_variables,
               nir_var_mem_pixel_local, NULL);

      /* Lower PLS vars to temporaries before we lower IOs. */
      NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries,
               nir_shader_get_entrypoint(nir), nir_var_mem_pixel_local);

      /* We need to lower all the copy_deref's introduced by lower_io_to-
       * _temporaries before calling nir_lower_io.
       */
      NIR_PASS(_, nir, nir_split_var_copies);
      NIR_PASS(_, nir, nir_lower_var_copies);
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);

      /* Lower all PLS IOs. */
      NIR_PASS(_, nir, nir_lower_io, nir_var_mem_pixel_local, glsl_type_size,
               0);

      /* Lower and remove dead derefs and variables to clean up the IR. */
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);

      /* Re-run gather_info() to get the latest accesses_pixel_local_storage
       * state.
       */
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   }

   struct panfrost_device *dev = pan_device(pctx->screen);

   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       nir->info.outputs_written & BITFIELD_BIT(FRAG_RESULT_COLOR)) {
      /* Bifrost and newer handle gl_FragColor in the backend, but Midgard
       * still needs the frontend lowering.  Must happen before IO lowering
       */
      if (dev->arch <= 5) {
         assert(!nir->info.io_lowered);
         NIR_PASS(_, nir, nir_lower_fragcolor,
                  nir->info.fs.color_is_dual_source ? 1 : 8);
      }
      so->fragcolor_lowered = true;
   }

   /* Then run the suite of lowering and optimization, including I/O lowering */
   pan_preprocess_nir(nir, dev->arch);

   /* Usually IO is lowered by gallium, but TTN doesn't */
   if (!nir->info.io_lowered) {
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_shader_in | nir_var_shader_out, UINT32_MAX);
      NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
               glsl_type_size, nir_lower_io_use_interpolated_input_intrinsics);
      /* nir_lower_io just computes offsets based on the original deref and
       * lower_indirect_derefs ensures that the array derefs have a constant
       * index.  Constant-fold to get us actual constants in in load/store
       * instructions.
       */
      NIR_PASS(_, nir, nir_opt_constant_folding);
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      so->noperspective_varyings =
         pan_nir_collect_noperspective_varyings_fs(nir);

      NIR_PASS(_, nir, nir_shader_intrinsics_pass,
               lower_sample_mask_writes, nir_metadata_control_flow, NULL);

      if (nir->info.fs.accesses_pixel_local_storage)
         NIR_PASS(_, nir, panfrost_nir_lower_pls, pan_screen(pctx->screen));

      /* PATCH: layered rendering (see panfrost_lower_fs_layer_id) */
      if (dev->arch == 9)
         NIR_PASS(_, nir, panfrost_lower_fs_layer_id);
   }

   /* PATCH: a geometry shader becomes its RAST program here (a vertex
    * shader, so everything below treats it as one: the varying layout the
    * fragment shader links against, the default variant) plus its MAIN
    * compute program. A tessellation control shader becomes the compute
    * program the draw launches once per patch; a tessellation evaluation
    * shader keeps its stage (it is the draw's hardware vertex shader, lowered
    * at compile time where the resource indices are already resolved). */
   if (nir->info.stage == MESA_SHADER_GEOMETRY)
      nir = panfrost_create_gs(pctx, so, nir);
   else if (nir->info.stage == MESA_SHADER_TESS_CTRL ||
            nir->info.stage == MESA_SHADER_TESS_EVAL)
      nir = panfrost_create_tess(pctx, so, nir, pan_context(pctx));

   if (nir->info.stage == MESA_SHADER_VERTEX ||
       nir->info.stage == MESA_SHADER_TESS_EVAL) {
      /* PATCH: a lowered TES is a vertex shader by now (panfrost_create_tess),
       * so this covers both the API VS and the TES-as-HW-VS layout. */
      struct pan_varying_layout *varying_layout = &so->vs_varying_layout;
      /* PATCH: in front of a geometry or tessellation control shader the
       * outputs are memory records (no hardware slots); the fragment shader
       * links against the next stage's program instead. A TES that feeds the
       * draw's hardware vertex shader keeps a real varying layout, like any
       * VS. */
      const bool sw = !so->gs.is_rast &&
                      (nir->info.next_stage == MESA_SHADER_GEOMETRY ||
                       nir->info.next_stage == MESA_SHADER_TESS_CTRL);
      pan_varying_collect_formats(varying_layout, nir, dev->arch, sw);
      pan_build_varying_layout_compact(varying_layout, nir, dev->arch);
   }

   /* If this shader uses transform feedback, compile the transform
    * feedback program. This is a special shader variant.
    */
   struct panfrost_context *ctx = pan_context(pctx);

   if (so->nir->xfb_info) {
      so->xfb = calloc(1, sizeof(struct panfrost_compiled_shader));
      so->xfb->key.vs.is_xfb = true;

      panfrost_shader_get(ctx->base.screen, &ctx->shaders, &ctx->descs, so,
                          &ctx->base.debug, so->xfb, 0);

      /* Since transform feedback is handled via the transform
       * feedback program, the original program no longer uses XFB
       */
      pan_nir_remove_xfb(nir);
   }

   /* If we're not using separate shaders, the FS can use VS varying_layout to
    * optimize loads (LD_VAR_BUF instead of LD_VAR).  Gallium won't provide us
    * with the VS directly, so we need to delay the default variant compilation
    * until link time
    */
   if (nir->info.stage == MESA_SHADER_FRAGMENT && !nir->info.separate_shader) {
      panfrost_compact_nir(so);
      return so;
   }

   /* Compile the program. We don't use vertex shader keys, so there will
    * be no further vertex shader variants. We do have fragment shader
    * keys, but we can still compile with a default key that will work most
    * of the time.
    */
   struct panfrost_shader_key key = panfrost_default_shader_key(so);

   /* Creating a CSO is single-threaded, so it's ok to use the
    * locked function without explicitly taking the lock. Creating a
    * default variant acts as a precompile.
    */
   panfrost_new_variant_locked(ctx, so, &key);
   panfrost_compact_nir(so);

   return so;
}

static void
panfrost_delete_shader_state(struct pipe_context *pctx, void *so)
{
   struct panfrost_uncompiled_shader *cso =
      (struct panfrost_uncompiled_shader *)so;

   util_dynarray_foreach(&cso->variants, struct panfrost_compiled_shader, so) {
      panfrost_bo_unreference(so->bin.bo);
      panfrost_bo_unreference(so->state.bo);
      panfrost_bo_unreference(so->linkage.bo);
   }

   if (cso->gs.main) {
      util_dynarray_foreach(&cso->gs.main->variants,
                            struct panfrost_compiled_shader, so) {
         panfrost_bo_unreference(so->bin.bo);
         panfrost_bo_unreference(so->state.bo);
         panfrost_bo_unreference(so->linkage.bo);
      }
      simple_mtx_destroy(&cso->gs.main->lock);
   }

   struct panfrost_uncompiled_shader *gs_aux[] = {
      cso->gs.count, cso->gs.pre, cso->gs.xfb};
   for (unsigned i = 0; i < ARRAY_SIZE(gs_aux); i++) {
      struct panfrost_uncompiled_shader *aux = gs_aux[i];
      if (!aux)
         continue;
      util_dynarray_foreach(&aux->variants, struct panfrost_compiled_shader,
                            so) {
         panfrost_bo_unreference(so->bin.bo);
         panfrost_bo_unreference(so->state.bo);
         panfrost_bo_unreference(so->linkage.bo);
      }
      simple_mtx_destroy(&aux->lock);
      ralloc_free(aux);
   }

   if (cso->xfb) {
      panfrost_bo_unreference(cso->xfb->bin.bo);
      panfrost_bo_unreference(cso->xfb->state.bo);
      panfrost_bo_unreference(cso->xfb->linkage.bo);
      free(cso->xfb);
   }

   simple_mtx_destroy(&cso->lock);

   ralloc_free(so);
}

static void
panfrost_link_shader(struct pipe_context *pctx, void** handles)
{
   struct panfrost_context *ctx = pan_context(pctx);
   struct panfrost_uncompiled_shader *vs = handles[MESA_SHADER_VERTEX];
   struct panfrost_uncompiled_shader *fs = handles[MESA_SHADER_FRAGMENT];

   if (!fs || fs->nir->info.separate_shader)
      return;

   /* PATCH: with a geometry shader the fragment shader reads what its RAST
    * program writes (libpoly, see the top of this file); with tessellation it
    * reads what the TES writes, which is the draw's hardware vertex shader. */
   if (handles[MESA_SHADER_GEOMETRY])
      vs = handles[MESA_SHADER_GEOMETRY];
   else if (handles[MESA_SHADER_TESS_EVAL])
      vs = handles[MESA_SHADER_TESS_EVAL];

   for (unsigned i = 0; i < MESA_SHADER_MESH_STAGES; i++) {
      if (i != MESA_SHADER_VERTEX && i != MESA_SHADER_FRAGMENT &&
          i != MESA_SHADER_GEOMETRY && i != MESA_SHADER_TESS_CTRL &&
          i != MESA_SHADER_TESS_EVAL)
         assert(handles[i] == NULL);
   }

   /* Only copy the varying layout if we have a VS, sometimes we don't have one
    * (e.g. fixed-function VS), in those cases we just compile a default FS.
    */
   if (vs)
      fs->vs_varying_layout = vs->vs_varying_layout;

   simple_mtx_lock(&fs->lock);

   struct panfrost_shader_key key = panfrost_default_shader_key(fs);
   panfrost_new_variant_locked(ctx, fs, &key);

   simple_mtx_unlock(&fs->lock);
}

/*
 * Create a compute CSO. As compute kernels do not require variants, they are
 * precompiled, creating both the uncompiled and compiled shaders now.
 */
static void *
panfrost_create_compute_state(struct pipe_context *pctx,
                              const struct pipe_compute_state *cso)
{
   struct panfrost_context *ctx = pan_context(pctx);
   struct panfrost_uncompiled_shader *so = panfrost_alloc_shader(cso->prog);
   struct panfrost_compiled_shader *v = panfrost_alloc_variant(so);
   memset(v, 0, sizeof *v);

   assert(cso->ir_type == PIPE_SHADER_IR_NIR && "TGSI kernels unsupported");

   panfrost_shader_get(pctx->screen, &ctx->shaders, &ctx->descs, so,
                       &ctx->base.debug, v, cso->static_shared_mem);

   /* The NIR becomes invalid after this. For compute kernels, we never
    * need to access it again. Don't keep a dangling pointer around.
    */
   ralloc_free((void *)so->nir);
   so->nir = NULL;

   return so;
}

static void
panfrost_bind_compute_state(struct pipe_context *pipe, void *cso)
{
   struct panfrost_context *ctx = pan_context(pipe);
   struct panfrost_uncompiled_shader *uncompiled = cso;

   ctx->uncompiled[MESA_SHADER_COMPUTE] = uncompiled;

   ctx->prog[MESA_SHADER_COMPUTE] =
      uncompiled ? util_dynarray_begin(&uncompiled->variants) : NULL;
}

static void
panfrost_get_compute_state_info(struct pipe_context *pipe, void *cso,
                                struct pipe_compute_state_object_info *info)
{
   struct panfrost_device *dev = pan_device(pipe->screen);
   struct panfrost_uncompiled_shader *uncompiled = cso;
   struct panfrost_compiled_shader *cs =
      util_dynarray_begin(&uncompiled->variants);

   info->max_threads = pan_compute_max_thread_count(&dev->kmod.dev->props,
                                                    cs->info.work_reg_count);
   info->private_memory = cs->info.tls_size;
   info->simd_sizes = pan_subgroup_size(dev->arch);
   info->preferred_simd_size = info->simd_sizes;
}

void
panfrost_shader_context_init(struct pipe_context *pctx)
{
   pctx->create_vs_state = panfrost_create_shader_state;
   pctx->delete_vs_state = panfrost_delete_shader_state;
   pctx->bind_vs_state = panfrost_bind_vs_state;

   pctx->create_fs_state = panfrost_create_shader_state;
   pctx->delete_fs_state = panfrost_delete_shader_state;
   pctx->bind_fs_state = panfrost_bind_fs_state;

   /* PATCH: geometry shaders run through libpoly (see the top of this file).
    * Tessellation's control stage is a compute program the draw launches; its
    * evaluation stage is a vertex shader. */
   pctx->create_gs_state = panfrost_create_shader_state;
   pctx->delete_gs_state = panfrost_delete_shader_state;
   pctx->bind_gs_state = panfrost_bind_gs_state;

   pctx->create_tcs_state = panfrost_create_shader_state;
   pctx->delete_tcs_state = panfrost_delete_shader_state;
   pctx->bind_tcs_state = panfrost_bind_tcs_state;

   pctx->create_tes_state = panfrost_create_shader_state;
   pctx->delete_tes_state = panfrost_delete_shader_state;
   pctx->bind_tes_state = panfrost_bind_tes_state;

   pctx->link_shader = panfrost_link_shader;

   pctx->create_compute_state = panfrost_create_compute_state;
   pctx->bind_compute_state = panfrost_bind_compute_state;
   pctx->get_compute_state_info = panfrost_get_compute_state_info;
   pctx->delete_compute_state = panfrost_delete_shader_state;
}
