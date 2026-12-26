/*
 * Copyright (C) 2026 Amazon.com, Inc. or its affiliates.
 * SPDX-License-Identifier: MIT
 */
#include "pan_nir.h"

static unsigned
nir_src_float_cvt_bits(nir_src *use, bool *is_mp)
{
   nir_instr *parent = nir_src_use_instr(use);

   if (parent->type != nir_instr_type_alu)
      return 0;

   nir_alu_instr *alu = nir_instr_as_alu(parent);

   switch (alu->op) {
      case nir_op_f2f16:
         return 16;
      case nir_op_f2fmp:
         *is_mp |= true;
         return 16;
      case nir_op_f2f32:
         return 32;
      default:
         return 0;
   }
}

static bool
uses_are_all_cvt(nir_def *def, unsigned converted_bit_size, bool *is_mp)
{
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src) ||
          nir_src_float_cvt_bits(src, is_mp) != converted_bit_size)
         return false;
   }
   return true;
}

/* nir_opt_algebraic folds f2f16 a@16 and f2f32 a@32 for us, but not f2fmp, so
 * reinsert an explicit up-convert after a mediump load.
 */
static void
reinsert_mp_cvt(nir_builder *b, nir_instr *instr, nir_def *def)
{
   b->cursor = nir_after_instr(instr);
   nir_def *up_cvt = nir_f2f32(b, def);
   nir_def_rewrite_uses_after(def, up_cvt);
}

static bool
op_supports_cvt_fusion(nir_shader *s, nir_intrinsic_instr *instr,
                       bool *is_vary)
{
   /* We might also convert LD_CVT but I haven't seen any case where it's
    * useful, maybe enable it when we have a case to check it on.
    */
   switch (instr->intrinsic) {
      case nir_intrinsic_load_var_pan:
      case nir_intrinsic_load_var_buf_pan:
         /* LD_VAR[_BUF] performs conversion BEFORE interpolation, we cannot
          * just change the interpolation semantics at highp.  mediump on the
          * other hand lets us juggle between 32 and 16 bits freely.
          */
         *is_vary = true;
         return nir_intrinsic_io_semantics(instr).medium_precision;
      case nir_intrinsic_load_var_flat_pan:
         *is_vary = true;
         return true;
      case nir_intrinsic_load_var_buf_flat_pan:
         /* TODO: v14 can even fuse flat buf conversions */
         return false;
      /* Same Panfrost vs PanVK */
      case nir_intrinsic_load_attr_pan:
         *is_vary = false;
         /* Be wary of the descriptor type, we cannot convert an int to a float
          * with different width, so a LD_ATTR.i32 + f2f16 cannot be fused.
          */
         nir_alu_type dst_type = nir_intrinsic_dest_type(instr);
         return nir_alu_type_get_base_type(dst_type) == nir_type_float;
      default:
         return false;
   }
}

static bool
fuse_io_instr(struct nir_builder *b, nir_intrinsic_instr *intr,
              const struct pan_varying_layout *layout)
{
   bool is_varying;
   if (!op_supports_cvt_fusion(b->shader, intr, &is_varying))
      return false;

   unsigned orig_bit_size = intr->def.bit_size;
   assert(orig_bit_size == 32 || orig_bit_size == 16);
   unsigned converted_bit_size = orig_bit_size == 32 ? 16 : 32;
   bool is_mp = false;

   if (!uses_are_all_cvt(&intr->def, converted_bit_size, &is_mp))
      return false;

   /* If they are, the load is always followed by conversion and we thus can
    * fuse the cvt into the load.
    */
   intr->def.bit_size = converted_bit_size;
   /* Update the dest_type.  This will not change the in-memory representation
    * of _buf intrinsics as those are stored in the src_type.
    */
   if (nir_intrinsic_has_dest_type(intr)) {
      nir_alu_type dest_type = nir_intrinsic_dest_type(intr);
      nir_alu_type base_type = nir_get_glsl_base_type_for_nir_type(dest_type);
      nir_intrinsic_set_dest_type(intr, nir_type_float | converted_bit_size);

      if (base_type != nir_type_float && is_varying) {
         const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);

         /* Right now we have int descriptors, but the loaded value is always
          * used as a float, no harm in just "promoting" it to float.  The cast
          * is to discard the const modifier, this is safe.
          */
         struct pan_varying_slot *slot = (struct pan_varying_slot *)
            pan_varying_layout_find_slot(layout, sem.location);
         slot->alu_type = nir_alu_type_get_type_size(slot->alu_type) |
                          nir_type_float;
      }
   }

   if (is_mp)
      reinsert_mp_cvt(b, &intr->instr, &intr->def);

   return true;
}

static bool
fuse_tex_instr(struct nir_builder *b, nir_tex_instr *tex)
{
   if (nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
      return false;

   unsigned orig_bit_size = tex->def.bit_size;
   assert(orig_bit_size == 32 || orig_bit_size == 16);
   unsigned converted_bit_size = orig_bit_size == 32 ? 16 : 32;
   bool is_mp = false;

   /* Only ever narrow a texture, never widen it.  Folding a widening
    * conversion into a load is a win (the cvt disappears); folding one into a
    * texture sample is a loss, because the message's destination is what costs
    * time: on Valhall a 32-bit destination fetch costs ~1.15 ms per draw more
    * than a 16-bit one, independent of TEX_DUAL pairing and of ALU work
    * (session 24: mesa 2.770 vs 1.585 on the same shader).  Widening here
    * undoes the mediump destination the GL front end had already chosen and
    * puts an f2f32 back on top, which is strictly worse.
    */
   if (orig_bit_size == 16)
      return false;

   if (!uses_are_all_cvt(&tex->def, converted_bit_size, &is_mp))
      return false;

   tex->def.bit_size = converted_bit_size;
   tex->dest_type = nir_type_float | converted_bit_size;

   if (is_mp)
      reinsert_mp_cvt(b, &tex->instr, &tex->def);

   return true;
}

static bool
fuse_instr(struct nir_builder *b, nir_instr *instr, void *data)
{
   const struct pan_varying_layout *layout = data;

   switch (instr->type) {
   case nir_instr_type_intrinsic:
      return fuse_io_instr(b, nir_instr_as_intrinsic(instr), layout);
   case nir_instr_type_tex:
      return fuse_tex_instr(b, nir_instr_as_tex(instr));
   default:
      return false;
   }
}

bool
pan_nir_fuse_io_cvt(nir_shader *nir, const struct pan_varying_layout *layout)
{
   return nir_shader_instructions_pass(nir, fuse_instr,
                                       nir_metadata_control_flow,
                                       (void *)layout);
}

/* Does the value end up as a source of a texture instruction? */
static bool
feeds_texture(nir_def *def, unsigned depth)
{
   nir_foreach_use(src, def) {
      nir_instr *instr = nir_src_use_instr(src);

      if (instr->type == nir_instr_type_tex)
         return true;

      if (instr->type != nir_instr_type_alu || depth == 0)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->def.bit_size == 32 && feeds_texture(&alu->def, depth - 1))
         return true;
   }

   return false;
}

static bool
widen_coord_load(struct nir_builder *b, nir_intrinsic_instr *load,
                 UNUSED void *data)
{
   if (load->intrinsic != nir_intrinsic_load_interpolated_input ||
       load->def.bit_size != 16 || load->def.num_components != 1)
      return false;

   bool all_widened = true, coord = false;
   nir_foreach_use_including_if(src, &load->def) {
      nir_alu_instr *alu =
         !nir_src_is_if(src) &&
               nir_src_use_instr(src)->type == nir_instr_type_alu
            ? nir_instr_as_alu(nir_src_use_instr(src))
            : NULL;

      if (alu && alu->op == nir_op_f2f32)
         coord |= feeds_texture(&alu->def, 4);
      else
         all_widened = false;
   }

   if (!coord && !all_widened)
      return false;

   b->cursor = nir_before_instr(&load->instr);
   nir_intrinsic_instr *wide =
      nir_instr_as_intrinsic(nir_instr_clone(b->shader, &load->instr));
   wide->def.bit_size = 32;
   nir_intrinsic_set_dest_type(wide, nir_type_float32);
   nir_builder_instr_insert(b, &wide->instr);

   nir_foreach_use(src, &load->def) {
      nir_instr *instr = nir_src_use_instr(src);
      if (instr->type != nir_instr_type_alu)
         continue;

      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_f2f32 &&
          (all_widened || feeds_texture(&alu->def, 4)))
         nir_def_rewrite_uses(&alu->def, &wide->def);
   }

   /* The conversions stay behind for nir_opt_dce: the pass may already hold the
    * next instruction, so none can be removed here. */
   return true;
}

/* A mediump varying is stored in 16 bits, but a texture coordinate has to be
 * interpolated in 32: 16 bits cannot tell the texels of a 2048 pixel texture
 * apart.  pan_nir_fuse_io_cvt() widens a load when all of it is converted, which
 * fails once a coordinate shares its slot with a color.  Give the coordinates a
 * load of their own while the loads are still scalar; nir_opt_vectorize_io()
 * keeps the two sizes apart.
 */
bool
pan_nir_widen_coord_loads(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, widen_coord_load,
                                     nir_metadata_control_flow, NULL);
}
