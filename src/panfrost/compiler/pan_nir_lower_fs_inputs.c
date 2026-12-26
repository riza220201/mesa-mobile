/*
 * Copyright (C) 2025 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "pan_nir.h"
#include "panfrost/lib/pan_env.h"
#include "nir_builder.h"
#include "util/hash_table.h"

/* What a fragment shader pays for is the number of varying messages
 * (LD_VAR_BUF), not the bytes they carry: on a 1612x720x4 workload each
 * message beyond the first costs ~0.6-1.2 ms (session 17).  The generic
 * varying buffer is one contiguous record per vertex and the layout aligns
 * every slot to its own size, so several slots can sit inside one message:
 * one LD_VAR_BUF carries 16 bytes of 32-bit data or 8 bytes of 16-bit data.
 * When several loads in a block target slots inside one such message, read it
 * once and extract each slot's components in registers.
 *
 * The whole window must share one format: LD_VAR_BUF interpolates in the
 * format it is given, so 16-bit data read as 32-bit (or the other way round)
 * is interpolated as garbage.  32-bit slots therefore only merge with 32-bit
 * slots, 16-bit with 16-bit.
 */
#define PAN_VAR_WINDOW_COMPS 4

struct lower_fs_inputs_ctx {
   unsigned arch;
   const struct pan_varying_layout *varying_layout;
   struct pan_shader_info *info;

   /* How many loads in a block would be served by the same message. */
   struct hash_table *dup_counts;

   /* The window reads already emitted, keyed like dup_counts. */
   struct hash_table *window_reads;

   bool debug;
   /* PAN_VAR_NO_MERGE=1 keeps every load on its own message (control arm). */
   bool no_merge;
};

/* Identifies one varying message.  Loads that agree on every field here read
 * the same bytes through the same interpolation, and differ only in which
 * components they want.  io_semantics is deliberately absent: the location and
 * component are exactly what makes NIR's CSE treat the loads as distinct.
 */
struct varying_load_key {
   const nir_block *block;
   unsigned intrinsic;
   unsigned window_base;
   unsigned bits;
   enum pan_bi_sample_loc sample_loc;
   unsigned bary_intrinsic;
   const nir_def *bary_src;
};

DERIVE_HASH_TABLE(varying_load_key)

/* Per-window bookkeeping: how many loads share it. */
struct window_use {
   unsigned count;
};

static enum pan_bi_sample_loc
sample_loc_from_bary(nir_intrinsic_instr *bary)
{
   switch (bary->intrinsic) {
   case nir_intrinsic_load_barycentric_pixel:
      return PAN_SAMPLE_LOC_CENTER;
   case nir_intrinsic_load_barycentric_centroid:
      return PAN_SAMPLE_LOC_CENTROID;
   case nir_intrinsic_load_barycentric_sample:
      return PAN_SAMPLE_LOC_SAMPLE;
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_at_offset:
      return PAN_SAMPLE_LOC_EXPLICIT;
   default:
      UNREACHABLE("Invalid load_barycentric intrinsic");
   }
}

/* Bytes one message carries for a given component size. */
static unsigned
window_bytes(unsigned bits)
{
   return PAN_VAR_WINDOW_COMPS * (bits / 8);
}

/* Resolves a fragment input load to a generic varying slot read through the
 * varying buffer.  Returns false for the loads the existing lowering handles
 * with LD_VAR/IMM (no layout, hardware sections, or offsets past the buffer).
 */
static bool
varying_load_key_init(const struct lower_fs_inputs_ctx *ctx,
                      nir_intrinsic_instr *load,
                      struct varying_load_key *key,
                      const struct pan_varying_slot **out_slot)
{
   *out_slot = NULL;

   if (load->intrinsic != nir_intrinsic_load_input &&
       load->intrinsic != nir_intrinsic_load_interpolated_input)
      return false;

   if (!ctx->varying_layout || ctx->arch < 9)
      return false;

   const nir_io_semantics sem = nir_intrinsic_io_semantics(load);

   /* Indirect array varyings are not yet supported (num_slots > 1) */
   if (sem.num_slots != 1)
      return false;

   pan_varying_layout_require_layout(ctx->varying_layout);
   const struct pan_varying_slot *slot =
      pan_varying_layout_find_slot(ctx->varying_layout, sem.location);
   if (!slot || slot->section != PAN_VARYING_SECTION_GENERIC)
      return false;

   if (slot->offset < 0 ||
       slot->offset >= pan_ld_var_buf_off_size(ctx->arch))
      return false;

   const unsigned bits = nir_alu_type_get_type_size(slot->alu_type);
   const unsigned bytes = window_bytes(bits);
   const unsigned slot_bytes = slot->ncomps * (bits / 8);

   /* Merging extracts the slot from a message read in the slot's own format, so
    * the load has to be in that format already (pan_nir_resize_varying_io
    * aligns it with the linked layout).  Anything else keeps its own message. */
   if (load->def.bit_size != bits ||
       nir_alu_type_get_type_size(nir_intrinsic_dest_type(load)) != bits)
      return false;

   /* A slot has to fit inside one message, and the message inside the buffer
    * (the layout pads the buffer up to a multiple of the message size for
    * this) and inside the range LD_VAR_BUF can address. */
   if (slot_bytes > bytes)
      return false;

   const unsigned window_base = slot->offset & ~(bytes - 1);
   if (window_base + bytes > ctx->varying_layout->generic_size_B ||
       window_base + bytes > pan_ld_var_buf_off_size(ctx->arch))
      return false;

   *key = (struct varying_load_key){
      .block = load->instr.block,
      .intrinsic = load->intrinsic,
      .window_base = window_base,
      .bits = bits,
   };

   if (load->intrinsic == nir_intrinsic_load_interpolated_input) {
      nir_intrinsic_instr *bary = nir_src_as_intrinsic(load->src[0]);
      key->sample_loc = sample_loc_from_bary(bary);
      key->bary_intrinsic = bary->intrinsic;
      key->bary_src = nir_intrinsic_infos[bary->intrinsic].num_srcs ?
                      bary->src[0].ssa : NULL;
   }

   *out_slot = slot;
   return true;
}

static bool
window_should_merge(const struct lower_fs_inputs_ctx *ctx,
                    const struct varying_load_key *key)
{
   struct hash_entry *he = _mesa_hash_table_search(ctx->dup_counts, key);
   if (!he)
      return false;

   const struct window_use *use = he->data;
   return use->count > 1;
}

static void
count_window_loads(nir_shader *shader, struct lower_fs_inputs_ctx *ctx)
{
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            struct varying_load_key key;
            const struct pan_varying_slot *slot;
            if (!varying_load_key_init(ctx, nir_instr_as_intrinsic(instr), &key,
                                       &slot))
               continue;

            struct hash_entry *he = _mesa_hash_table_search(ctx->dup_counts,
                                                            &key);
            if (he) {
               struct window_use *use = he->data;
               use->count++;
            } else {
               /* The table stores the key pointer as-is; the ralloc child
                * lives as long as the table. */
               struct varying_load_key *stored =
                  ralloc(ctx->dup_counts, struct varying_load_key);
               *stored = key;

               struct window_use *use = ralloc(ctx->dup_counts,
                                               struct window_use);
               *use = (struct window_use){ .count = 1 };
               _mesa_hash_table_insert(ctx->dup_counts, stored, use);
            }
         }
      }
   }
}

static nir_def *
interpolated_src_from_intrin(struct nir_builder *b, nir_intrinsic_instr *bary,
                             enum pan_bi_sample_loc *loc)
{
   switch (bary->intrinsic) {
      case nir_intrinsic_load_barycentric_pixel:
         *loc = PAN_SAMPLE_LOC_CENTER;
         return nir_imm_zero(b, 1, 32);
      case nir_intrinsic_load_barycentric_centroid:
         *loc = PAN_SAMPLE_LOC_CENTROID;
         return nir_load_sample_centroid_pan(b);
      case nir_intrinsic_load_barycentric_sample:
         *loc = PAN_SAMPLE_LOC_SAMPLE;
         return nir_load_sample_centroid_pan(b);
      case nir_intrinsic_load_barycentric_at_sample:
         *loc = PAN_SAMPLE_LOC_SAMPLE;

         nir_def *hi = nir_unpack_32_2x16_split_x(b, bary->src[0].ssa);
         return nir_pack_32_2x16_split(b, nir_imm_zero(b, 1, 16), hi);
      case nir_intrinsic_load_barycentric_at_offset: {
         *loc = PAN_SAMPLE_LOC_EXPLICIT;
         /* Interpret as 8:8 signed fixed point positions in pixels along X and
          * Y axes respectively, relative to top-left of pixel. In NIR, (0, 0) is
          * the center of the pixel so we first fixup and then convert. For
          * fp16 input:
          *
          * f2i16(((x, y) + (0.5, 0.5)) * 2**8) =
          * f2i16((256 * (x, y)) + (128, 128))
          */
         unsigned sz = nir_src_bit_size(bary->src[0]);
         nir_def *offset = bary->src[0].ssa;

         nir_def *res;
         if (sz == 16) {
            res = nir_ffma(b, offset, nir_imm_float16(b, 256.0),
                           nir_imm_float16(b, 128.0));
         } else {
            assert(sz == 32);
            res = nir_ffma(b, offset, nir_imm_float(b, 256.0),
                           nir_imm_float(b, 128.0));
         }
         return nir_pack_32_2x16(b, nir_f2i16(b, res));
      }
      default:
         UNREACHABLE("Invalid load_barycentric intrinsic");
   }
}

/* Reads one whole message worth of the varying buffer: all of its slots, in
 * the window's own format, so the interpolation is the one the data wants. */
static nir_def *
window_read(nir_builder *b, struct lower_fs_inputs_ctx *ctx,
            nir_intrinsic_instr *load, const struct varying_load_key *key,
            nir_def *sample_src, enum pan_bi_sample_loc sample_loc,
            bool *merged)
{
   struct hash_entry *he = _mesa_hash_table_search(ctx->window_reads, key);
   if (he) {
      *merged = true;
      return he->data;
   }
   *merged = false;

   nir_def *offset_B = nir_imm_int(b, key->window_base);
   /* Flat loads only care about the bit size, interpolated ones need a float
    * base type (which the backend asserts on). */
   const nir_alu_type src_type = nir_type_float | key->bits;
   nir_def *res;

   /* A window read is one message for several slots: it must never be narrowed
    * to the precision of one of its loads.  pan_nir_fuse_io_cvt only folds a
    * conversion into a mediump load, and a fused window would read half of
    * itself, so keep the flag off. */
   nir_io_semantics sem = nir_intrinsic_io_semantics(load);
   sem.medium_precision = 0;

   if (load->intrinsic == nir_intrinsic_load_interpolated_input) {
      res = nir_load_var_buf_pan(b, PAN_VAR_WINDOW_COMPS, key->bits, offset_B,
                                 sample_src,
                                 .src_type = src_type,
                                 .io_semantics = sem,
                                 .flags = sample_loc);
   } else {
      res = nir_load_var_buf_flat_pan(b, PAN_VAR_WINDOW_COMPS, key->bits,
                                      offset_B,
                                      .src_type = src_type,
                                      .io_semantics = sem);
   }

   /* The table stores the key pointer as-is; the ralloc child lives as long as
    * the table. */
   struct varying_load_key *stored =
      ralloc(ctx->window_reads, struct varying_load_key);
   *stored = *key;
   _mesa_hash_table_insert(ctx->window_reads, stored, res);

   if (ctx->debug) {
      fprintf(stderr, "PAN_VAR_DEBUG: window read @%u %u-bit for loc=%u\n",
              key->window_base, key->bits,
              nir_intrinsic_io_semantics(load).location);
   }

   return res;
}

static bool
lower_fs_input_load(nir_builder *b,
                    nir_intrinsic_instr *load, void *cb_data)
{
   struct lower_fs_inputs_ctx *ctx = cb_data;

   if (load->intrinsic != nir_intrinsic_load_input &&
       load->intrinsic != nir_intrinsic_load_interpolated_input)
      return false;

   const nir_io_semantics sem = nir_intrinsic_io_semantics(load);
   nir_alu_type dest_type = nir_intrinsic_dest_type(load);

   /* Indirect array varyings are not yet supported (num_slots > 1) */
   assert(sem.num_slots == 1);
   assert(nir_src_as_uint(*nir_get_io_offset_src(load)) == 0);
   /* Only used for smooth LD_VAR[_BUF] */
   enum pan_bi_sample_loc sample_loc = PAN_SAMPLE_LOC_CENTER;
   bool is_nopersp = false;

   b->cursor = nir_before_instr(&load->instr);

   nir_def *sample_src;
   switch (load->intrinsic) {
   case nir_intrinsic_load_input:
      sample_src = NULL;
      break;
   case nir_intrinsic_load_interpolated_input: {
      /* Cannot interpolate ints */
      assert(nir_alu_type_get_base_type(dest_type) == nir_type_float);
      nir_intrinsic_instr *bary = nir_src_as_intrinsic(load->src[0]);
      sample_src = interpolated_src_from_intrin(b, bary, &sample_loc);
      is_nopersp = nir_intrinsic_interp_mode(bary) == INTERP_MODE_NOPERSPECTIVE;
      break;
   }
   default:
      UNREACHABLE("Already handled");
   }

   const unsigned component = nir_intrinsic_component(load);
   const unsigned load_comps = load->num_components + component;

   const struct pan_varying_slot *slot = NULL;
   bool use_ld_var_buf = false;
   if (ctx->varying_layout && ctx->arch >= 9) {
      pan_varying_layout_require_layout(ctx->varying_layout);
      slot = pan_varying_layout_find_slot(ctx->varying_layout, sem.location);
      assert(slot);
      use_ld_var_buf = slot->offset < pan_ld_var_buf_off_size(ctx->arch);
   }

   /* Would another load in this block be served by the same message? */
   struct varying_load_key key;
   const struct pan_varying_slot *key_slot = NULL;
   const bool keyed = varying_load_key_init(ctx, load, &key, &key_slot);
   const bool one_read = keyed && !ctx->no_merge && window_should_merge(ctx, &key);

   nir_def *res;
   bool component_applied = false;
   if (one_read) {
      assert(key_slot == slot);

      const unsigned slot_bits = nir_alu_type_get_type_size(slot->alu_type);
      assert(slot_bits == key.bits);

      bool merged = false;
      nir_def *window = window_read(b, ctx, load, &key, sample_src, sample_loc,
                                    &merged);

      /* The slots of a window share its format, so the requested components are
       * a plain swizzle of the message. */
      const unsigned byte_off = slot->offset - key.window_base;
      const unsigned first = byte_off / (slot_bits / 8) + component;
      unsigned swiz[NIR_MAX_VEC_COMPONENTS];
      assert(first + load->num_components <= PAN_VAR_WINDOW_COMPS);
      for (unsigned c = 0; c < load->num_components; c++)
         swiz[c] = first + c;

      res = nir_swizzle(b, window, swiz, load->num_components);
      component_applied = true;

      if (ctx->debug) {
         fprintf(stderr, "PAN_VAR_DEBUG: loc=%u comps=%u bits=%u win=%u %s\n",
                 sem.location, load->num_components, slot_bits,
                 key.window_base, merged ? "merged" : "new");
      }
   } else if (use_ld_var_buf) {
      nir_def *offset_B = nir_imm_int(b, slot->offset);

      if (load->intrinsic == nir_intrinsic_load_interpolated_input) {
         /* The size in memory is the slot's: pan_nir_widen_coord_loads() reads
          * 16-bit slots into 32 bits. */
         const nir_alu_type src_type =
            nir_type_float | nir_alu_type_get_type_size(slot->alu_type);

         res = nir_load_var_buf_pan(b, load_comps, load->def.bit_size,
                                    offset_B, sample_src,
                                    .src_type = src_type,
                                    .io_semantics = sem,
                                    .flags = sample_loc);
      } else {
         res = nir_load_var_buf_flat_pan(b, load_comps, load->def.bit_size,
                                         offset_B,
                                         .src_type = dest_type,
                                         .io_semantics = sem);
      }
   } else {
      ctx->info->bifrost.uses_ld_var = true;
      const uint32_t base = nir_intrinsic_base(load);
      nir_def *idx = nir_imm_int(b, base);

      if (load->intrinsic == nir_intrinsic_load_interpolated_input) {
         res = nir_load_var_pan(b, load_comps, load->def.bit_size,
                                idx, sample_src,
                                .dest_type = dest_type,
                                .io_semantics = sem,
                                .flags = sample_loc);
      } else {
         /* LD_VAR_FLAT doesn't have a 16-bit int type, down-convert manually */
         bool down_conv =
            nir_alu_type_get_base_type(dest_type) != nir_type_float &&
            nir_alu_type_get_type_size(dest_type) == 16;
         uint8_t load_bit_size = down_conv ? 32 : load->def.bit_size;
         dest_type = nir_alu_type_get_base_type(dest_type) | load_bit_size;

         res = nir_load_var_flat_pan(b, load_comps, load_bit_size, idx,
                                     .dest_type = dest_type,
                                     .io_semantics = sem);

         if (down_conv)
            res = nir_u2u16(b, res);
      }
   }

   if (component > 0 && !component_applied) {
      unsigned swiz[NIR_MAX_VEC_COMPONENTS] = {0, };
      for (unsigned c = 0; c < load->num_components; c++)
         swiz[c] = component + c;

      res = nir_swizzle(b, res, swiz, load->num_components);
   }

   if (is_nopersp) {
      /* Multiply all noperspective varying loads by gl_FragCoord.w */
      struct pan_bi_var_special_flags flags = {
         .name = PAN_VARYING_NAME_FRAG_W,
         .sample_loc = sample_loc
      };
      nir_def *fragcoord_w =
         nir_load_var_special_pan(b, 1, sample_src, .flags = PAN_AS_U32(flags));
      if (res->bit_size == 16)
         fragcoord_w = nir_f2f16(b, fragcoord_w);

      res = nir_fmul(b, res, fragcoord_w);
      if (sem.location >= VARYING_SLOT_VAR0) {
         unsigned loc = sem.location - VARYING_SLOT_VAR0;
         ctx->info->varyings.noperspective |= BITFIELD_RANGE(loc, sem.num_slots);
      }
   }

   nir_def_replace(&load->def, res);
   return true;
}

bool
pan_nir_lower_fs_inputs(nir_shader *shader, unsigned arch,
                        const struct pan_varying_layout *varying_layout,
                        struct pan_shader_info *info)
{
   struct lower_fs_inputs_ctx ctx = {
      .arch = arch,
      .varying_layout = varying_layout,
      .info = info,
      .dup_counts = varying_load_key_table_create(NULL),
      .window_reads = varying_load_key_table_create(NULL),
      .debug = pan_env_flag("PAN_VAR_DEBUG") != NULL,
      .no_merge = pan_env_flag("PAN_VAR_NO_MERGE") != NULL,
   };
   info->varyings.noperspective = 0;

   /* Two passes: a message is only read as a window when another load in the
    * same block shares it, which needs the counts first. */
   count_window_loads(shader, &ctx);
   bool progress = nir_shader_intrinsics_pass(shader, lower_fs_input_load,
                                              nir_metadata_control_flow, &ctx);

   _mesa_hash_table_destroy(ctx.dup_counts, NULL);
   _mesa_hash_table_destroy(ctx.window_reads, NULL);

   return progress;
}
