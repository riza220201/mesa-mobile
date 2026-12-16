/*
 * Copyright (C) 2026 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "pan_nir.h"

#include <math.h>

#include "util/half_float.h"
#include "util/rounding.h"


/*
 * Evaluate a preprocessed uniform program (produced by
 * pan_nir_opt_preproc_uniforms) on the CPU at draw time. The GPU would have
 * evaluated the same operations per fragment; evaluating them here, once per
 * uniform change, preserves the semantics of the shader for every operation
 * the hardware implements in IEEE arithmetic. The SFU-derived operations
 * (fsin/fcos and friends) are table approximations on the GPU; libm is more
 * accurate and well within the precision the shading language guarantees.
 *
 * Booleans are represented as 0 / ~0 (NIR convention), matching both the
 * plain and the _pan comparison opcodes. The legacy slt/sge/seq/sne ops
 * produce 1.0 / 0.0 floats instead.
 */

static inline float
u2f(uint32_t u)
{
   float f;
   memcpy(&f, &u, 4);
   return f;
}

static inline uint32_t
f2u(float f)
{
   uint32_t u;
   memcpy(&u, &f, 4);
   return u;
}

/* Is the value at index v a 16-bit pattern? Most NIR input types are
 * unsized (tfloat, tint...), so the operation's declared input type does
 * not say; the value's origin does.
 */
static inline bool
pan_preproc_val_is_16(const struct pan_preproc *pp, unsigned v)
{
   if (v < pp->nr_inputs)
      return BITSET_TEST(pp->input_16, v);
   if (v < pp->nr_inputs + pp->nr_consts)
      return BITSET_TEST(pp->const_16, v - pp->nr_inputs);
   return pp->ops[v - pp->nr_inputs - pp->nr_consts].bit_size == 16;
}

/* Read source i, widened to 32 bits. 16-bit values are carried as their
 * bit patterns (zero-extended in the 32-bit value slot); the operation's
 * declared input base type says how to widen them. The operation itself is
 * then computed in 32-bit arithmetic and the result narrowed by
 * pan_preproc_op_eval, which matches the hardware for every whitelisted
 * operation (16-bit sources widen exactly and the 16-bit results of
 * +, -, * and fma are exactly representable in single precision before the
 * final round).
 */
static inline uint32_t
pan_preproc_src(const struct pan_preproc *pp, const struct pan_preproc_op *op,
                const uint32_t *vals, unsigned i)
{
   uint32_t v = vals[op->src[i]];
   const nir_alu_type type = nir_op_infos[op->op].input_types[i];

   if (pan_preproc_val_is_16(pp, op->src[i])) {
      switch (nir_alu_type_get_base_type(type)) {
      case nir_type_float:
         v = f2u(_mesa_half_to_float(v & 0xFFFF));
         break;
      case nir_type_int:
         v = (uint32_t)(int16_t)(v & 0xFFFF);
         break;
      default:
         v &= 0xFFFF;
         break;
      }
   }

   return v;
}

static uint32_t
pan_preproc_fcmp(float a, float b, nir_op op)
{
   bool res;

   switch (op) {
   case nir_op_feq: case nir_op_feq32: case nir_op_feq_pan:
      res = a == b; break;
   case nir_op_fneu: case nir_op_fneu32: case nir_op_fneu_pan:
      res = a != b; break;
   case nir_op_flt: case nir_op_flt32: case nir_op_flt_pan:
      res = a < b; break;
   case nir_op_fge: case nir_op_fge32: case nir_op_fge_pan:
      res = a >= b; break;
   case nir_op_fltu: case nir_op_fltu32: case nir_op_fltu_pan:
      res = isnan(a) || isnan(b) || a < b; break;
   case nir_op_fgeu: case nir_op_fgeu32: case nir_op_fgeu_pan:
      res = isnan(a) || isnan(b) || a >= b; break;
   case nir_op_fequ: case nir_op_fequ32: case nir_op_fequ_pan:
      res = isnan(a) || isnan(b) || a == b; break;
   case nir_op_fneo: case nir_op_fneo32: case nir_op_fneo_pan:
      res = !isnan(a) && !isnan(b) && a != b; break;
   case nir_op_funord: case nir_op_funord32: case nir_op_funord_pan:
      res = isnan(a) || isnan(b); break;
   case nir_op_ford: case nir_op_ford32: case nir_op_ford_pan:
      res = !isnan(a) && !isnan(b); break;
   default:
      UNREACHABLE("unsupported float comparison");
   }

   return res ? 0xFFFFFFFFu : 0u;
}

static uint32_t
pan_preproc_icmp(uint32_t a, uint32_t b, nir_op op)
{
   bool res;

   switch (op) {
   case nir_op_ieq: case nir_op_ieq32: case nir_op_ieq_pan:
      res = a == b; break;
   case nir_op_ine: case nir_op_ine32: case nir_op_ine_pan:
      res = a != b; break;
   case nir_op_ilt: case nir_op_ilt32: case nir_op_ilt_pan:
      res = (int32_t)a < (int32_t)b; break;
   case nir_op_ige: case nir_op_ige32: case nir_op_ige_pan:
      res = (int32_t)a >= (int32_t)b; break;
   case nir_op_ult: case nir_op_ult32: case nir_op_ult_pan:
      res = a < b; break;
   case nir_op_uge: case nir_op_uge32: case nir_op_uge_pan:
      res = a >= b; break;
   default:
      UNREACHABLE("unsupported int comparison");
   }

   return res ? 0xFFFFFFFFu : 0u;
}

static uint32_t
pan_preproc_op_eval(const struct pan_preproc *pp,
                    const struct pan_preproc_op *op, const uint32_t *vals)
{
   const uint32_t a = pan_preproc_src(pp, op, vals, 0);
   const uint32_t b = pan_preproc_src(pp, op, vals, 1);
   const uint32_t c = pan_preproc_src(pp, op, vals, 2);
   const float fa = u2f(a), fb = u2f(b);
   uint32_t r;

   switch (op->op) {
   /* Float arithmetic */
   case nir_op_fadd: r = f2u(fa + fb); break;
   case nir_op_fsub: r = f2u(fa - fb); break;
   case nir_op_fmul: r = f2u(fa * fb); break;
   case nir_op_fdiv: r = f2u(fa / fb); break;
   case nir_op_fmad:
   case nir_op_ffma: r = f2u(fmaf(fa, fb, u2f(c))); break;
   case nir_op_fmin: r = f2u(fminf(fa, fb)); break;
   case nir_op_fmax: r = f2u(fmaxf(fa, fb)); break;
   case nir_op_fpow: r = f2u(powf(fa, fb)); break;
   case nir_op_flrp: r = f2u(fmaf(fb, u2f(c), fmaf(-fa, u2f(c), fa))); break;

   /* Float unary */
   case nir_op_fneg: r = f2u(-fa); break;
   case nir_op_fabs: r = f2u(fabsf(fa)); break;
   case nir_op_fsign: r = f2u((fa > 0.0f) - (fa < 0.0f)); break;
   case nir_op_fsat: r = f2u(fminf(fmaxf(fa, 0.0f), 1.0f)); break;
   case nir_op_fsat_signed: r = f2u(fminf(fmaxf(fa, -1.0f), 1.0f)); break;
   case nir_op_fclamp_pos: r = f2u(fmaxf(fa, 0.0f)); break;
   case nir_op_fcanonicalize: r = a; break;
   case nir_op_frcp: r = f2u(1.0f / fa); break;
   case nir_op_frsq: r = f2u(1.0f / sqrtf(fa)); break;
   case nir_op_fsqrt: r = f2u(sqrtf(fa)); break;
   case nir_op_fexp2: r = f2u(exp2f(fa)); break;
   case nir_op_flog2: r = f2u(log2f(fa)); break;
   case nir_op_ftrunc: r = f2u(truncf(fa)); break;
   case nir_op_fceil: r = f2u(ceilf(fa)); break;
   case nir_op_ffloor: r = f2u(floorf(fa)); break;
   case nir_op_ffract: r = f2u(fa - floorf(fa)); break;
   case nir_op_fround_even: r = f2u(_mesa_roundevenf(fa)); break;
   case nir_op_fsin: r = f2u(sinf(fa)); break;
   case nir_op_fcos: r = f2u(cosf(fa)); break;
   case nir_op_ftanh: r = f2u(tanhf(fa)); break;
   case nir_op_fquantize2f16:
      r = f2u(_mesa_half_to_float(_mesa_float_to_half(fa)));
      break;

   /* Integer arithmetic */
   case nir_op_iadd: r = a + b; break;
   case nir_op_isub: r = a - b; break;
   case nir_op_imul: r = a * b; break;
   case nir_op_imul_high: r = (uint32_t)(((int64_t)(int32_t)a * (int32_t)b) >> 32); break;
   case nir_op_umul_high: r = (uint32_t)(((uint64_t)a * b) >> 32); break;
   case nir_op_iand: r = a & b; break;
   case nir_op_ior: r = a | b; break;
   case nir_op_ixor: r = a ^ b; break;
   case nir_op_inot: r = ~a; break;
   case nir_op_ineg: r = (uint32_t)(-(int32_t)a); break;
   case nir_op_iabs: r = (uint32_t)abs((int32_t)a); break;
   case nir_op_imin: r = (uint32_t)MIN2((int32_t)a, (int32_t)b); break;
   case nir_op_imax: r = (uint32_t)MAX2((int32_t)a, (int32_t)b); break;
   case nir_op_umin: r = MIN2(a, b); break;
   case nir_op_umax: r = MAX2(a, b); break;
   case nir_op_ishl: r = a << (b & 31); break;
   case nir_op_ishr: r = (uint32_t)((int32_t)a >> (b & 31)); break;
   case nir_op_ushr: r = a >> (b & 31); break;
   case nir_op_ldexp: r = f2u(ldexpf(fa, (int32_t)b)); break;

   /* Conversions. 16-bit sources are already widened by pan_preproc_src,
    * so the 16-to-32-bit conversions are moves; the 32-to-16-bit ones
    * narrow. 16-bit values are carried as their bit patterns,
    * zero-extended in the 32-bit value slot.
    */
   case nir_op_f2f32: r = a; break;
   case nir_op_f2f16:
   case nir_op_f2f16_rtne: r = _mesa_float_to_half(fa); break;
   case nir_op_i2f32: r = f2u((float)(int32_t)a); break;
   case nir_op_u2f32: r = f2u((float)a); break;
   case nir_op_f2i32: r = (uint32_t)(int32_t)fa; break;
   case nir_op_f2u32: r = (uint32_t)fa; break;
   case nir_op_i2i32: r = a; break;
   case nir_op_u2u32: r = a; break;
   case nir_op_i2i16: r = (uint32_t)(int16_t)a; break;
   case nir_op_u2u16: r = a & 0xFFFF; break;

   /* Selection. NIR booleans are 0 / ~0 but any nonzero is true. */
   case nir_op_bcsel: r = a ? b : c; break;

   /* Comparisons. The plain, 32 and _pan variants share semantics; the
    * _pan spelling exists because the hardware produces ~0 for true.
    */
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
      r = pan_preproc_fcmp(fa, fb, op->op); break;

   case nir_op_ilt: case nir_op_ilt32: case nir_op_ilt_pan:
   case nir_op_ige: case nir_op_ige32: case nir_op_ige_pan:
   case nir_op_ieq: case nir_op_ieq32: case nir_op_ieq_pan:
   case nir_op_ine: case nir_op_ine32: case nir_op_ine_pan:
   case nir_op_ult: case nir_op_ult32: case nir_op_ult_pan:
   case nir_op_uge: case nir_op_uge32: case nir_op_uge_pan:
      r = pan_preproc_icmp(a, b, op->op); break;

   /* Legacy oneselect ops producing 1.0 / 0.0 floats */
   case nir_op_seq: r = f2u(fa == fb ? 1.0f : 0.0f); break;
   case nir_op_sne: r = f2u(fa != fb ? 1.0f : 0.0f); break;
   case nir_op_slt: r = f2u(fa < fb ? 1.0f : 0.0f); break;
   case nir_op_sge: r = f2u(fa >= fb ? 1.0f : 0.0f); break;

   default:
      UNREACHABLE("unsupported operation in preprocessed uniform program");
   }

   /* Round the result to the operation's precision. The GPU computes each
    * 16-bit operation in half precision; computing in single precision and
    * rounding once is identical for every operation whitelisted here (the
    * 16-bit sources widen exactly and the 16-bit results of +, -, * and fma
    * are exactly representable in single precision before the final round).
    */
   if (op->bit_size == 16) {
      switch (nir_alu_type_get_base_type(nir_op_infos[op->op].output_type)) {
      case nir_type_float:
         if (op->op != nir_op_f2f16 && op->op != nir_op_f2f16_rtne)
            r = _mesa_float_to_half(u2f(r));
         break;
      default:
         r &= 0xFFFF;
         break;
      }
   }

   return r;
}

void
pan_preproc_eval(const struct pan_preproc *pp,
                 const uint8_t *const ubos[], const size_t ubo_sizes[],
                 unsigned nr_ubos, uint32_t *fau)
{
   uint32_t vals[PAN_MAX_PREPROC_INPUTS + PAN_MAX_PREPROC_CONSTS +
                 PAN_MAX_PREPROC_OPS];

   for (unsigned i = 0; i < pp->nr_inputs; ++i) {
      uint32_t v = 0;

      unsigned ubo = pp->input_ubo[i];
      const uint8_t *storage = ubo < nr_ubos ? ubos[ubo] : NULL;

      if (storage &&
          (pp->input_offs[i] + (BITSET_TEST(pp->input_16, i) ? 2 : 4))
          <= ubo_sizes[ubo]) {
         if (BITSET_TEST(pp->input_16, i)) {
            uint16_t h;
            memcpy(&h, storage + pp->input_offs[i], 2);
            v = h;
         } else {
            memcpy(&v, storage + pp->input_offs[i], 4);
         }
      }

      vals[i] = v;
   }

   for (unsigned i = 0; i < pp->nr_consts; ++i)
      vals[pp->nr_inputs + i] = pp->consts[i];

   for (unsigned i = 0; i < pp->nr_ops; ++i) {
      const struct pan_preproc_op *op = &pp->ops[i];

      assert(op->dst == pp->nr_inputs + pp->nr_consts + i);
      vals[op->dst] = pan_preproc_op_eval(pp, op, vals);
   }

   for (unsigned i = 0; i < pp->nr_ops; ++i) {
      unsigned word = pan_preproc_fau_word(i);

      assert(word < PAN_MAX_PUSH);
      if (word < PAN_MAX_PUSH)
         fau[word] = vals[pp->nr_inputs + pp->nr_consts + i];
   }

}
