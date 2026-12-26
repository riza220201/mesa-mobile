/*
 * Copyright (C) 2026 mesa-mobile
 * SPDX-License-Identifier: MIT
 */

#include "util/half_float.h"
#include "valhall/valhall.h"
#include "bifrost_nir.h"

/* On Valhall, FMA.f32 and FADD.f32 widen 16-bit sources for free and can write a
 * 16-bit half of a register. A 16-bit addition or multiplication that only fills
 * one of its two lanes therefore costs the same in 32 bits:
 *
 *    r1.h0 = FADD.f32 u0, 0x0.neg
 *    r1    = FMA.v2f16 r1.h00, r2.h11, 0x0.neg
 *
 * is
 *
 *    r1.h0 = FMA.f32 u0, r2.h1, 0x0.neg
 *
 * r54p1 does the same with the uniforms of mediump math.
 *
 * The value is then rounded once, not twice. Mediump allows that, a conversion the
 * shader asks for itself does not. Both are f2f16 here, so the caller checks with
 * bifrost_nir_has_f2f16 before the mediump conversions (f2fmp) are lowered.
 *
 * Runs after the last nir_opt_vectorize: what is scalar here stays in one lane.
 */

static bool
has_f2f16(UNUSED nir_builder *b, nir_alu_instr *alu, void *data)
{
   *(bool *)data |= alu->op == nir_op_f2f16 || alu->op == nir_op_f2f16_rtne ||
                    alu->op == nir_op_f2f16_rtz;
   return false;
}

/* Does the shader round to 16 bits by itself, not only for mediump? */
bool
bifrost_nir_has_f2f16(nir_shader *shader)
{
   bool found = false;
   nir_shader_alu_pass(shader, has_f2f16, nir_metadata_all, &found);
   return found;
}

static bool
is_one_lane(const nir_alu_instr *alu)
{
   switch (alu->op) {
   case nir_op_fadd:
   case nir_op_fmul:
   case nir_op_ffma:
      return alu->def.bit_size == 16 && alu->def.num_components == 1 &&
             !nir_alu_instr_is_exact(alu);
   default:
      return false;
   }
}

static bool
is_source_modifier(const nir_alu_instr *alu)
{
   return alu->op == nir_op_fneg || alu->op == nir_op_fabs;
}

static bool
scalar_is_op(nir_scalar s, nir_op op)
{
   return nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == op;
}

/* The value behind fneg and fabs */
static nir_scalar
chase_modifiers(nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   while (scalar_is_op(s, nir_op_fneg) || scalar_is_op(s, nir_op_fabs))
      s = nir_scalar_chase_alu_src(s, 0);
   return s;
}

/* The backend folds this conversion into the instruction before it */
static bool
is_free_conversion(const nir_def *def)
{
   if (def->num_components != 1)
      return false;

   nir_scalar wide =
      nir_scalar_chase_alu_src(nir_get_scalar((nir_def *)def, 0), 0);

   return (scalar_is_op(wide, nir_op_fadd) || scalar_is_op(wide, nir_op_fmul) ||
           scalar_is_op(wide, nir_op_ffma) || scalar_is_op(wide, nir_op_fsat)) &&
          list_is_singular(&wide.def->uses);
}

static bool
is_immediate(nir_scalar s)
{
   const uint16_t *halves = (const uint16_t *)valhall_immediates;
   const uint16_t v = nir_scalar_as_uint(s);

   /* The sign is a source modifier */
   for (unsigned i = 0; i < 2 * ARRAY_SIZE(valhall_immediates); ++i) {
      if (halves[i] == v || halves[i] == (v ^ 0x8000))
         return true;
   }

   return false;
}

/* An instruction can only read one pair of uniforms, else the backend inserts a
 * move: no better than the conversion it replaces. */
static bool
needs_uniform_move(const nir_alu_instr *alu)
{
   int64_t slot = -1;

   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      nir_scalar s = chase_modifiers(
         nir_get_scalar(alu->src[i].src.ssa, alu->src[i].swizzle[0]));
      int64_t here = -1;

      if (nir_scalar_is_const(s)) {
         if (is_immediate(s))
            continue;
         here = INT64_MAX - nir_scalar_as_uint(s);
      } else {
         if (scalar_is_op(s, nir_op_f2f16))
            s = chase_modifiers(nir_scalar_chase_alu_src(s, 0));
         if (!nir_scalar_is_intrinsic(s))
            continue;

         nir_intrinsic_instr *intr = nir_def_as_intrinsic(s.def);
         if (intr->intrinsic == nir_intrinsic_load_push_constant &&
             nir_src_is_const(intr->src[0])) {
            here = (nir_intrinsic_base(intr) + nir_src_as_uint(intr->src[0]) +
                    s.comp * s.def->bit_size / 8) / 8;
         } else if (intr->intrinsic == nir_intrinsic_load_ubo &&
                    nir_src_is_const(intr->src[0]) &&
                    nir_src_is_const(intr->src[1])) {
            here = ((int64_t)nir_src_as_uint(intr->src[0]) << 32) +
                   (nir_src_as_uint(intr->src[1]) +
                    s.comp * s.def->bit_size / 8) / 8;
         } else {
            continue;
         }
      }

      if (slot >= 0 && slot != here)
         return true;
      slot = here;
   }

   return false;
}

static bool
all_uses_one_lane(nir_def *def, unsigned *moves)
{
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use) ||
          nir_src_use_instr(use)->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *alu = nir_instr_as_alu(nir_src_use_instr(use));

      if (is_one_lane(alu)) {
         *moves += needs_uniform_move(alu);
      } else if (!is_source_modifier(alu) ||
                 !all_uses_one_lane(&alu->def, moves)) {
         return false;
      }
   }

   return true;
}

/* A conversion that goes away when its users read the 32-bit value */
static bool
is_removable_conversion(nir_scalar s)
{
   if (!scalar_is_op(s, nir_op_f2f16) ||
       nir_scalar_chase_alu_src(s, 0).def->bit_size != 32 ||
       is_free_conversion(s.def))
      return false;

   unsigned moves = 0;
   return all_uses_one_lane(s.def, &moves) && moves <= 1;
}

static nir_def *
widen(nir_builder *b, nir_scalar s)
{
   s = nir_scalar_chase_movs(s);

   if (nir_scalar_is_const(s))
      return nir_imm_float(b, _mesa_half_to_float(nir_scalar_as_uint(s)));

   if (scalar_is_op(s, nir_op_fneg))
      return nir_fneg(b, widen(b, nir_scalar_chase_alu_src(s, 0)));

   if (scalar_is_op(s, nir_op_fabs))
      return nir_fabs(b, widen(b, nir_scalar_chase_alu_src(s, 0)));

   if (is_removable_conversion(s))
      return nir_mov_scalar(b, nir_scalar_chase_alu_src(s, 0));

   return nir_f2f32(b, nir_mov_scalar(b, s));
}

/* Clamp before the conversion: the backend folds the clamp into the instruction
 * before it and the conversion into the result. Behind the conversion the clamp
 * is an instruction of its own. */
static bool
opt_clamp(nir_builder *b, nir_alu_instr *alu)
{
   if (alu->def.num_components != 1 || alu->def.bit_size != 16 ||
       nir_alu_instr_is_exact(alu))
      return false;

   nir_scalar s = nir_scalar_chase_movs(
      nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));

   if (!scalar_is_op(s, nir_op_f2f16) || s.def->num_components != 1 ||
       !list_is_singular(&s.def->uses))
      return false;

   nir_scalar wide = nir_scalar_chase_alu_src(s, 0);
   if (wide.def->bit_size != 32)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = alu->fp_math_ctrl;
   nir_def_replace(&alu->def,
                   nir_f2f16(b, nir_fsat(b, nir_mov_scalar(b, wide))));
   return true;
}

static bool
opt_one_lane(nir_builder *b, nir_alu_instr *alu, UNUSED void *data)
{
   if (alu->op == nir_op_fsat)
      return opt_clamp(b, alu);

   if (!is_one_lane(alu))
      return false;

   const unsigned nr_srcs = nir_op_infos[alu->op].num_inputs;
   nir_def *srcs[3] = {NULL};
   bool progress = false;

   for (unsigned i = 0; i < nr_srcs; ++i) {
      progress |= is_removable_conversion(chase_modifiers(
         nir_get_scalar(alu->src[i].src.ssa, alu->src[i].swizzle[0])));
   }

   if (!progress)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   b->fp_math_ctrl = alu->fp_math_ctrl;

   for (unsigned i = 0; i < nr_srcs; ++i) {
      srcs[i] =
         widen(b, nir_get_scalar(alu->src[i].src.ssa, alu->src[i].swizzle[0]));
   }

   nir_def *wide = nir_build_alu(b, alu->op, srcs[0], srcs[1], srcs[2], NULL);
   nir_def_replace(&alu->def, nir_f2f16(b, wide));
   return true;
}

bool
bifrost_nir_opt_one_lane(nir_shader *shader)
{
   return nir_shader_alu_pass(shader, opt_one_lane, nir_metadata_control_flow,
                              NULL);
}
