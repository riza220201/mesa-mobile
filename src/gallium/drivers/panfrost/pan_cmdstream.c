/*
 * Copyright (C) 2025 Arm Ltd.
 * Copyright (C) 2023 Amazon.com, Inc. or its affiliates.
 * Copyright (C) 2018 Alyssa Rosenzweig
 * Copyright (C) 2020 Collabora Ltd.
 * Copyright (C) 2026 NXP
 * Copyright © 2017 Intel Corporation
 * SPDX-License-Identifier: MIT
 */

#include "gallium/auxiliary/util/u_blend.h"
#include "pipe/p_defines.h"
#include "pipe/p_state.h"
#include "util/macros.h"
#include "util/u_draw.h"
#include "util/u_helpers.h"
#include "util/u_memory.h"
#include "util/u_prim.h"
#include "util/u_sample_positions.h"
#include "util/u_vbuf.h"
#include "util/u_viewport.h"

#include "decode.h"

#include "genxml/gen_macros.h"

#include "pan_afbc.h"
#include "pan_mod_conv_cso.h"
#include "pan_blend.h"
#include "pan_bo.h"
#include "pan_buffer.h"
#include "pan_cmdstream.h"
#include "pan_context.h"
#include "pan_csf.h"
#include "pan_fb_preload.h"
#include "pan_format.h"
#include "pan_jm.h"
#include "pan_job.h"
#include "pan_pool.h"
#include "libpan_copy.h"
#include "pan_resource.h"
#include "pan_samples.h"
#include "pan_shader.h"
#include "pan_texture.h"
#include "pan_util.h"
#include "pan_desc.h"
#include "pan_trace.h"
#include "panfrost_tracepoints.h"
#include "panfrost_perfetto.h"

#if PAN_ARCH >= 6
#include "pan_precomp.h"
#endif

#include "poly/geometry.h"   /* PATCH: libpoly geometry/tessellation shaders */
#include "poly/prim.h"       /* PATCH: poly_vertex_id_for_topology */
#include "poly/nir/poly_nir.h"
#include "poly/tessellator.h"
#include "libpan/geometry_helper.h" /* PATCH: panlib_tes_xfb_params */

/* JOBX() is used to select the job backend helpers to call from generic
 * functions. */
#if PAN_ARCH <= 9
#define JOBX(__suffix) GENX(jm_##__suffix)
#elif PAN_ARCH <= 14
#define JOBX(__suffix) GENX(csf_##__suffix)
#else
#error "Unsupported arch"
#endif

struct panfrost_sampler_state {
   struct pipe_sampler_state base;
   struct mali_sampler_packed hw;
};

/* Misnomer: Sampler view corresponds to textures, not samplers */
struct mali_buffer_packed;
struct panfrost_sampler_view {
   struct pipe_sampler_view base;
   struct panfrost_pool_ref state;
#if PAN_ARCH >= 9
   union {
      struct mali_buffer_packed bifrost_buf_descriptor;
      struct mali_texture_packed bifrost_tex_descriptor;
   };
#else
   union {
      uint64_t texel_buffer_base_ptr;
      struct mali_texture_packed bifrost_tex_descriptor;
   };
#endif
   uint64_t texture_bo;
   uint64_t texture_size;
   uint64_t modifier;

   /* Pool used to allocate the descriptor. If NULL, defaults to the global
    * descriptor pool. Can be set for short lived descriptors, useful for
    * shader images on Valhall.
    */
   struct panfrost_pool *pool;
};

/* Statically assert that PIPE_* enums match the hardware enums.
 * (As long as they match, we don't need to translate them.)
 */
static_assert((int)PIPE_FUNC_NEVER == MALI_FUNC_NEVER, "must match");
static_assert((int)PIPE_FUNC_LESS == MALI_FUNC_LESS, "must match");
static_assert((int)PIPE_FUNC_EQUAL == MALI_FUNC_EQUAL, "must match");
static_assert((int)PIPE_FUNC_LEQUAL == MALI_FUNC_LEQUAL, "must match");
static_assert((int)PIPE_FUNC_GREATER == MALI_FUNC_GREATER, "must match");
static_assert((int)PIPE_FUNC_NOTEQUAL == MALI_FUNC_NOT_EQUAL, "must match");
static_assert((int)PIPE_FUNC_GEQUAL == MALI_FUNC_GEQUAL, "must match");
static_assert((int)PIPE_FUNC_ALWAYS == MALI_FUNC_ALWAYS, "must match");

static unsigned
translate_tex_wrap(enum pipe_tex_wrap w, bool using_nearest)
{
   /* CLAMP is only supported on Midgard, where it is broken for nearest
    * filtering. Use CLAMP_TO_EDGE in that case.
    */

   switch (w) {
   case PIPE_TEX_WRAP_REPEAT:
      return MALI_WRAP_MODE_REPEAT;
   case PIPE_TEX_WRAP_CLAMP_TO_EDGE:
      return MALI_WRAP_MODE_CLAMP_TO_EDGE;
   case PIPE_TEX_WRAP_CLAMP_TO_BORDER:
      return MALI_WRAP_MODE_CLAMP_TO_BORDER;
   case PIPE_TEX_WRAP_MIRROR_REPEAT:
      return MALI_WRAP_MODE_MIRRORED_REPEAT;
   case PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE:
      return MALI_WRAP_MODE_MIRRORED_CLAMP_TO_EDGE;
   case PIPE_TEX_WRAP_MIRROR_CLAMP_TO_BORDER:
      return MALI_WRAP_MODE_MIRRORED_CLAMP_TO_BORDER;

#if PAN_ARCH <= 5
   case PIPE_TEX_WRAP_CLAMP:
      return using_nearest ? MALI_WRAP_MODE_CLAMP_TO_EDGE
                           : MALI_WRAP_MODE_CLAMP;
   case PIPE_TEX_WRAP_MIRROR_CLAMP:
      return using_nearest ? MALI_WRAP_MODE_MIRRORED_CLAMP_TO_EDGE
                           : MALI_WRAP_MODE_MIRRORED_CLAMP;
#endif

   default:
      UNREACHABLE("Invalid wrap");
   }
}

/* The hardware compares in the wrong order order, so we have to flip before
 * encoding. Yes, really. */

static enum mali_func
panfrost_sampler_compare_func(const struct pipe_sampler_state *cso)
{
   return !cso->compare_mode
             ? MALI_FUNC_NEVER
             : pan_flip_compare_func((enum mali_func)cso->compare_func);
}

static enum mali_mipmap_mode
pan_pipe_to_mipmode(enum pipe_tex_mipfilter f, bool use_perf_trilinear)
{
   switch (f) {
   case PIPE_TEX_MIPFILTER_NEAREST:
      return MALI_MIPMAP_MODE_NEAREST;
   case PIPE_TEX_MIPFILTER_LINEAR:
      return use_perf_trilinear ? MALI_MIPMAP_MODE_PERFORMANCE_TRILINEAR :
                                  MALI_MIPMAP_MODE_TRILINEAR;
#if PAN_ARCH >= 6
   case PIPE_TEX_MIPFILTER_NONE:
      return MALI_MIPMAP_MODE_NONE;
#else
   case PIPE_TEX_MIPFILTER_NONE:
      return MALI_MIPMAP_MODE_NEAREST;
#endif
   default:
      UNREACHABLE("Invalid");
   }
}

#if PAN_ARCH == 7
static void
pan_afbc_reswizzle_border_color(const struct pipe_sampler_state *cso,
                                struct panfrost_sampler_state *so)
{
   if (!pan_afbc_supports_format(PAN_ARCH, cso->border_color_format))
      return;

   /* On v7, pan_texture.c composes the API swizzle with a bijective
    * swizzle derived from the format, to allow more formats than the
    * hardware otherwise supports. When packing border colours, we need to
    * undo this bijection, by swizzling with its inverse.
    */
   unsigned mali_format =
      GENX(pan_format_from_pipe_format)(cso->border_color_format)->hw;
   enum mali_rgb_component_order order = mali_format & BITFIELD_MASK(12);

   unsigned char inverted_swizzle[4];
   pan_invert_swizzle(GENX(pan_decompose_swizzle)(order).post,
                      inverted_swizzle);

   util_format_apply_color_swizzle(&so->base.border_color, &cso->border_color,
                                   inverted_swizzle,
                                   false /* is_integer (irrelevant) */);
}
#endif

static void *
panfrost_create_sampler_state(struct pipe_context *pctx,
                              const struct pipe_sampler_state *cso)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_CMDSTREAM);

   struct panfrost_sampler_state *so = CALLOC_STRUCT(panfrost_sampler_state);
   so->base = *cso;

#if PAN_ARCH == 7
   pan_afbc_reswizzle_border_color(cso, so);
#endif

   bool using_nearest = cso->min_img_filter == PIPE_TEX_MIPFILTER_NEAREST;

   pan_pack(&so->hw, SAMPLER, cfg) {
      cfg.magnify_nearest = cso->mag_img_filter == PIPE_TEX_FILTER_NEAREST;
      cfg.minify_nearest = cso->min_img_filter == PIPE_TEX_FILTER_NEAREST;

      cfg.normalized_coordinates = !cso->unnormalized_coords;
      cfg.lod_bias = cso->lod_bias;
      cfg.minimum_lod = cso->min_lod;
      cfg.maximum_lod = cso->max_lod;

      cfg.wrap_mode_s = translate_tex_wrap(cso->wrap_s, using_nearest);
      cfg.wrap_mode_t = translate_tex_wrap(cso->wrap_t, using_nearest);
      cfg.wrap_mode_r = translate_tex_wrap(cso->wrap_r, using_nearest);

      cfg.mipmap_mode = pan_pipe_to_mipmode(cso->min_mip_filter,
                                            cso->max_anisotropy > 1);

      cfg.compare_function = panfrost_sampler_compare_func(cso);
      cfg.seamless_cube_map = cso->seamless_cube_map;

      cfg.border_color_r = so->base.border_color.ui[0];
      cfg.border_color_g = so->base.border_color.ui[1];
      cfg.border_color_b = so->base.border_color.ui[2];
      cfg.border_color_a = so->base.border_color.ui[3];

#if PAN_ARCH >= 6
      /*
       * Disabling round_to_nearest_even for NEAREST filters ensures proper
       * floor() behavior as required by OpenCL_C spec section 8.2.
       */
      if (cso->mag_img_filter == PIPE_TEX_FILTER_NEAREST &&
          cso->min_img_filter == PIPE_TEX_FILTER_NEAREST)
         cfg.round_to_nearest_even = false;

      if (cso->max_anisotropy > 1) {
         cfg.maximum_anisotropy = cso->max_anisotropy;
         cfg.lod_algorithm = MALI_LOD_ALGORITHM_ANISOTROPIC;
      }
#else
      /* Emulate disabled mipmapping by clamping the LOD as tight as
       * possible (from 0 to epsilon = 1/256) */
      if (cso->min_mip_filter == PIPE_TEX_MIPFILTER_NONE)
         cfg.maximum_lod = cfg.minimum_lod + (1.0 / 256.0);
#endif
   }

   return so;
}

/* Get pointers to the blend shaders bound to each active render target. Used
 * to emit the blend descriptors, as well as the fragment renderer state
 * descriptor.
 */
static void
panfrost_get_blend_shaders(struct panfrost_batch *batch,
                           uint64_t *blend_shaders)
{
   bool used = false;

   for (unsigned c = 0; c < batch->key.nr_cbufs; ++c) {
      if (batch->key.cbufs[c].texture) {
         blend_shaders[c] = panfrost_get_blend(batch, c);
         if (blend_shaders[c])
            used = true;
      }
   }

   if (used)
      perf_debug(batch->ctx, "Blend shader use");
}

#if PAN_ARCH >= 5
static void
panfrost_emit_blend(struct panfrost_batch *batch, void *rts,
                    uint64_t *blend_shaders)
{
   unsigned rt_count = batch->key.nr_cbufs;
   struct panfrost_context *ctx = batch->ctx;
   const struct panfrost_blend_state *so = ctx->blend;
   bool dithered = so->base.dither;

   /* Always have at least one render target for depth-only passes */
   for (unsigned i = 0; i < MAX2(rt_count, 1); ++i) {
      struct mali_blend_packed *packed = rts + (i * pan_size(BLEND));

      /* Disable blending for unbacked render targets */
      if (rt_count == 0 || !batch->key.cbufs[i].texture || !so->info[i].enabled) {
         pan_pack(packed, BLEND, cfg) {
            cfg.enable = false;
#if PAN_ARCH >= 6
            cfg.internal.mode = MALI_BLEND_MODE_OFF;
#endif
         }

         continue;
      }

      struct pan_blend_info info = so->info[i];
      enum pipe_format format = batch->key.cbufs[i].format;
      float cons =
         pan_blend_get_constant(info.constant_mask, ctx->blend_color.color);
      const struct pipe_rt_blend_state *rtso = &so->base.rt[i];
      /*
       * a fixed function blend with DST_ALPHA on a destination without
       * alpha will actually be opaque (since alpha=1). The fixed function
       * hardware doesn't handle this correctly, so force it to be opaque.
       */
      if (!blend_shaders[i] && rtso->blend_enable &&
          rtso->rgb_src_factor == PIPE_BLENDFACTOR_DST_ALPHA &&
          rtso->rgb_dst_factor == PIPE_BLENDFACTOR_INV_DST_ALPHA &&
          rtso->rgb_func == PIPE_BLEND_ADD &&
          !util_format_has_alpha(format))
      {
         info.opaque = true;
      }

      /* Word 0: Flags and constant */
      pan_pack(packed, BLEND, cfg) {
         cfg.srgb = util_format_is_srgb(format);
         cfg.load_destination = info.load_dest;
         cfg.round_to_fb_precision = !dithered;
         cfg.alpha_to_one = ctx->blend->base.alpha_to_one;
#if PAN_ARCH >= 6
         if (info.constant_mask && !blend_shaders[i])
            cfg.blend_constant = pan_pack_blend_constant(format, cons);
#else
         cfg.blend_shader = (blend_shaders[i] != 0);

         if (blend_shaders[i])
            cfg.shader_pc = blend_shaders[i];
         else
            cfg.blend_constant = cons;
#endif
      }

      if (!blend_shaders[i]) {
         /* Word 1: Blend Equation */
         STATIC_ASSERT(pan_size(BLEND_EQUATION) == 4);
         packed->opaque[PAN_ARCH >= 6 ? 1 : 2] =
            util_format_is_float(format) ? so->float_equation[i]
                                         : so->equation[i];
      }

#if PAN_ARCH >= 6
#if PAN_ARCH <= 7
      struct panfrost_compiled_shader *fs = ctx->prog[MESA_SHADER_FRAGMENT];
#endif
      struct mali_internal_blend_packed *internal_blend_packed =
         (struct mali_internal_blend_packed *)&packed->opaque[2];

      /* Words 2 and 3: Internal blend */
      if (blend_shaders[i]) {
#if PAN_ARCH <= 7
         /* The blend shader's address needs to be at
          * the same top 32 bit as the fragment shader.
          * TODO: Ensure that's always the case.
          */
         assert(!fs->bin.bo || (blend_shaders[i] & (0xffffffffull << 32)) ==
                                  (fs->bin.gpu & (0xffffffffull << 32)));
#endif

         pan_pack(internal_blend_packed, INTERNAL_BLEND, cfg) {
            cfg.mode = MALI_BLEND_MODE_SHADER;
            cfg.shader.pc = (uint32_t)blend_shaders[i];

#if PAN_ARCH <= 7
            unsigned ret_offset = fs->info.bifrost.blend[i].return_offset;
            assert(!(ret_offset & 0x7));

            cfg.shader.return_value = ret_offset ? fs->bin.gpu + ret_offset : 0;
#endif
         }
      } else {
         pan_pack(internal_blend_packed, INTERNAL_BLEND, cfg) {
            cfg.mode = info.opaque ? MALI_BLEND_MODE_OPAQUE
                                   : MALI_BLEND_MODE_FIXED_FUNCTION;

            /* If we want the conversion to work properly,
             * num_comps must be set to 4
             */
            cfg.fixed_function.num_comps = 4;
            cfg.fixed_function.conversion.memory_format =
               GENX(pan_dithered_format_from_pipe_format)(format, dithered);
            cfg.fixed_function.rt = i;

#if PAN_ARCH >= 7
            if (cfg.mode == MALI_BLEND_MODE_FIXED_FUNCTION &&
                (cfg.fixed_function.conversion.memory_format & 0xff) ==
                   MALI_RGB_COMPONENT_ORDER_RGB1) {
               /* fixed function does not like RGB1 as the component order */
               /* force this field to be the default 0 (RGBA) */
               cfg.fixed_function.conversion.memory_format &= ~0xff;
               cfg.fixed_function.conversion.memory_format |=
                  MALI_RGB_COMPONENT_ORDER_RGBA;
            }
#endif
#if PAN_ARCH <= 7
            if (!info.opaque) {
               cfg.fixed_function.alpha_zero_nop = info.alpha_zero_nop;
               cfg.fixed_function.alpha_one_store = info.alpha_one_store;
            }

            if (fs->info.fs.untyped_color_outputs) {
               cfg.fixed_function.conversion.register_format = GENX(
                  pan_fixup_blend_type)(fs->info.bifrost.blend[i].type, format);
            } else {
               cfg.fixed_function.conversion.register_format =
                  pan_blend_type_from_nir(fs->info.bifrost.blend[i].type);
            }
#endif
         }
      }
#endif
   }
}
#endif

static uint64_t
panfrost_emit_compute_shader_meta(struct panfrost_batch *batch,
                                  mesa_shader_stage stage)
{
   struct panfrost_compiled_shader *ss = batch->ctx->prog[stage];

   panfrost_batch_add_bo(batch, ss->bin.bo);
   panfrost_batch_add_bo(batch, ss->state.bo);

   return ss->state.gpu;
}

static float
panfrost_z_depth_offset(struct panfrost_context *ctx, float offset_units)
{
   if (ctx->pipe_framebuffer.zsbuf.texture) {
      if (util_format_is_float(ctx->pipe_framebuffer.zsbuf.format)) {
         /* no scaling necessary, hw will do this at run time */
         return offset_units;
      }
   }
   /* if fixed point, apply the minimum resolvable difference scaling here */
   return 2.0f * offset_units;
}

#if PAN_ARCH <= 7
/* Construct a partial RSD corresponding to no executed fragment shader, and
 * merge with the existing partial RSD. */

static void
pan_merge_empty_fs(struct mali_renderer_state_packed *rsd)
{
   struct mali_renderer_state_packed empty_rsd;

   pan_pack(&empty_rsd, RENDERER_STATE, cfg) {
#if PAN_ARCH >= 6
      cfg.properties.shader_modifies_coverage = true;
      cfg.properties.allow_forward_pixel_to_kill = true;
      cfg.properties.allow_forward_pixel_to_be_killed = true;
      cfg.properties.zs_update_operation = MALI_PIXEL_KILL_FORCE_EARLY;

      /* Alpha isn't written so these are vacuous */
      cfg.multisample_misc.overdraw_alpha0 = true;
      cfg.multisample_misc.overdraw_alpha1 = true;
#else
      cfg.shader.shader = 0x1;
      cfg.properties.work_register_count = 1;
      cfg.properties.depth_source = MALI_DEPTH_SOURCE_FIXED_FUNCTION;
      cfg.properties.force_early_z = true;
#endif
   }

   pan_merge(rsd, &empty_rsd, RENDERER_STATE);
}

static void
panfrost_prepare_fs_state(struct panfrost_context *ctx, uint64_t *blend_shaders,
                          struct mali_renderer_state_packed *rsd)
{
   struct pipe_rasterizer_state *rast = &ctx->rasterizer->base;
   const struct panfrost_zsa_state *zsa = ctx->depth_stencil;
   struct panfrost_compiled_shader *fs = ctx->prog[MESA_SHADER_FRAGMENT];
   struct panfrost_blend_state *so = ctx->blend;
   bool alpha_to_coverage = ctx->blend->base.alpha_to_coverage;
   bool msaa = rast->multisample;

   unsigned rt_count = ctx->pipe_framebuffer.nr_cbufs;

   bool has_blend_shader = false;

   for (unsigned c = 0; c < rt_count; ++c)
      has_blend_shader |= (blend_shaders[c] != 0);

   bool has_oq = panfrost_occlusion_query_active(ctx);

   pan_pack(rsd, RENDERER_STATE, cfg) {
      if (panfrost_fs_required(fs, so, &ctx->pipe_framebuffer, zsa)) {
#if PAN_ARCH >= 6
         struct pan_earlyzs_state earlyzs = pan_earlyzs_get(
            fs->earlyzs, ctx->depth_stencil->writes_zs || has_oq,
            ctx->blend->base.alpha_to_coverage,
            ctx->depth_stencil->zs_always_passes,
            PAN_EARLYZS_ZS_TILEBUF_NOT_READ);

         cfg.properties.pixel_kill_operation = earlyzs.kill;
         cfg.properties.zs_update_operation = earlyzs.update;

         cfg.properties.allow_forward_pixel_to_kill =
            pan_allow_forward_pixel_to_kill(ctx, fs);
#else
         cfg.properties.force_early_z =
            fs->info.fs.can_early_z && !alpha_to_coverage &&
            ((enum mali_func)zsa->base.alpha_func == MALI_FUNC_ALWAYS);

         /* TODO: Reduce this limit? */
         if (has_blend_shader)
            cfg.properties.work_register_count =
               MAX2(fs->info.work_reg_count, 8);
         else
            cfg.properties.work_register_count = fs->info.work_reg_count;

         /* Hardware quirks around early-zs forcing without a
          * depth buffer. Note this breaks occlusion queries. */
         bool force_ez_with_discard = !zsa->enabled && !has_oq;

         cfg.properties.shader_reads_tilebuffer =
            force_ez_with_discard && fs->info.fs.can_discard;
         cfg.properties.shader_contains_discard =
            !force_ez_with_discard && fs->info.fs.can_discard;
#endif
      }

#if PAN_ARCH == 4
      if (rt_count > 0) {
         cfg.multisample_misc.load_destination = so->info[0].load_dest;
         cfg.multisample_misc.blend_shader = (blend_shaders[0] != 0);
         cfg.stencil_mask_misc.write_enable = so->info[0].enabled;
         cfg.stencil_mask_misc.srgb =
            util_format_is_srgb(ctx->pipe_framebuffer.cbufs[0].format);
         cfg.stencil_mask_misc.dither_disable = !so->base.dither;
         cfg.stencil_mask_misc.alpha_to_one = so->base.alpha_to_one;

         if (blend_shaders[0]) {
            cfg.blend_shader = blend_shaders[0];
         } else {
            cfg.blend_constant = pan_blend_get_constant(
               so->info[0].constant_mask, ctx->blend_color.color);
         }
      } else {
         /* If there is no colour buffer, leaving fields default is
          * fine, except for blending which is nonnullable */
         cfg.blend_equation.color_mask = 0xf;
         cfg.blend_equation.rgb.a = MALI_BLEND_OPERAND_A_SRC;
         cfg.blend_equation.rgb.b = MALI_BLEND_OPERAND_B_SRC;
         cfg.blend_equation.rgb.c = MALI_BLEND_OPERAND_C_ZERO;
         cfg.blend_equation.alpha.a = MALI_BLEND_OPERAND_A_SRC;
         cfg.blend_equation.alpha.b = MALI_BLEND_OPERAND_B_SRC;
         cfg.blend_equation.alpha.c = MALI_BLEND_OPERAND_C_ZERO;
      }
#elif PAN_ARCH == 5
      /* Workaround */
      cfg.legacy_blend_shader = pan_last_nonnull(blend_shaders, rt_count);
#endif

      cfg.multisample_misc.sample_mask = msaa ? ctx->sample_mask : 0xFFFF;

      cfg.multisample_misc.evaluate_per_sample = msaa && (ctx->min_samples > 1);

#if PAN_ARCH >= 6
      /* MSAA blend shaders need to pass their sample ID to
       * LD_TILE/ST_TILE, so we must preload it. Additionally, we
       * need per-sample shading for the blend shader, accomplished
       * by forcing per-sample shading for the whole program. */

      if (msaa && has_blend_shader) {
         cfg.multisample_misc.evaluate_per_sample = true;
         cfg.preload.fragment.sample_mask_id = true;
      }

      /* Bifrost does not have native point sprites. Point sprites are
       * lowered in the driver to gl_PointCoord reads. This field
       * actually controls the orientation of gl_PointCoord. Both
       * orientations are controlled with sprite_coord_mode in
       * Gallium.
       */
      cfg.properties.point_sprite_coord_origin_max_y =
         (rast->sprite_coord_mode == PIPE_SPRITE_COORD_LOWER_LEFT);

      cfg.multisample_misc.overdraw_alpha0 = panfrost_overdraw_alpha(ctx, 0);
      cfg.multisample_misc.overdraw_alpha1 = panfrost_overdraw_alpha(ctx, 1);
#endif

      cfg.stencil_mask_misc.alpha_to_coverage = alpha_to_coverage;
      cfg.depth_units = panfrost_z_depth_offset(ctx, rast->offset_units);
      cfg.depth_factor = rast->offset_scale;
      cfg.depth_bias_clamp = rast->offset_clamp;

      bool back_enab = zsa->base.stencil[1].enabled;
      cfg.stencil_front.reference_value = ctx->stencil_ref.ref_value[0];
      cfg.stencil_back.reference_value =
         ctx->stencil_ref.ref_value[back_enab ? 1 : 0];

#if PAN_ARCH <= 5
      /* v6+ fits register preload here, no alpha testing */
      cfg.alpha_reference = zsa->base.alpha_ref_value;
#endif
   }
}

static void
panfrost_emit_frag_shader(struct panfrost_context *ctx,
                          struct mali_renderer_state_packed *fragmeta,
                          uint64_t *blend_shaders)
{
   const struct panfrost_zsa_state *zsa = ctx->depth_stencil;
   const struct panfrost_rasterizer *rast = ctx->rasterizer;
   struct panfrost_compiled_shader *fs = ctx->prog[MESA_SHADER_FRAGMENT];

   /* We need to merge several several partial renderer state descriptors,
    * so stage to temporary storage rather than reading back write-combine
    * memory, which will trash performance. */
   struct mali_renderer_state_packed rsd;
   panfrost_prepare_fs_state(ctx, blend_shaders, &rsd);

#if PAN_ARCH == 4
   if (ctx->pipe_framebuffer.nr_cbufs > 0 && !blend_shaders[0]) {
      /* Word 14: SFBD Blend Equation */
      STATIC_ASSERT(pan_size(BLEND_EQUATION) == 4);
      rsd.opaque[14] = ctx->blend->equation[0];
   }
#endif

   /* Merge with CSO state and upload */
   if (panfrost_fs_required(fs, ctx->blend, &ctx->pipe_framebuffer, zsa)) {
      struct mali_renderer_state_packed *partial_rsd =
         (struct mali_renderer_state_packed *)&fs->partial_rsd;
      STATIC_ASSERT(sizeof(fs->partial_rsd) == sizeof(*partial_rsd));
      pan_merge(&rsd, partial_rsd, RENDERER_STATE);
   } else {
      pan_merge_empty_fs(&rsd);
   }

   /* Word 8, 9 Misc state */
   rsd.opaque[8] |= zsa->rsd_depth.opaque[0] | rast->multisample.opaque[0];

   rsd.opaque[9] |= zsa->rsd_stencil.opaque[0] | rast->stencil_misc.opaque[0];

   /* late patching of the merged RSD in case of line-smoothing */
   if (u_reduced_prim(ctx->active_prim) == MESA_PRIM_LINES &&
       rast->base.line_smooth) {
      rsd.opaque[8] |= (1u << 16); // multisample_enable = 1
   }

   /* Word 10, 11 Stencil Front and Back */
   rsd.opaque[10] |= zsa->stencil_front.opaque[0];
   rsd.opaque[11] |= zsa->stencil_back.opaque[0];

   memcpy(fragmeta, &rsd, sizeof(rsd));
}

static uint64_t
panfrost_emit_frag_shader_meta(struct panfrost_batch *batch)
{
   struct panfrost_context *ctx = batch->ctx;
   struct panfrost_compiled_shader *ss = ctx->prog[MESA_SHADER_FRAGMENT];

   panfrost_batch_add_bo(batch, ss->bin.bo);
   panfrost_batch_add_bo(batch, ss->state.bo);

   struct pan_ptr xfer;

#if PAN_ARCH == 4
   xfer = pan_pool_alloc_desc(&batch->pool.base, RENDERER_STATE);
#else
   unsigned rt_count = MAX2(ctx->pipe_framebuffer.nr_cbufs, 1);

   xfer =
      pan_pool_alloc_desc_aggregate(&batch->pool.base, PAN_DESC(RENDERER_STATE),
                                    PAN_DESC_ARRAY(rt_count, BLEND));
#endif

   if (!xfer.cpu)
      return 0;

   uint64_t blend_shaders[PIPE_MAX_COLOR_BUFS] = {0};
   panfrost_get_blend_shaders(batch, blend_shaders);

   panfrost_emit_frag_shader(ctx, (struct mali_renderer_state_packed *)xfer.cpu,
                             blend_shaders);

#if PAN_ARCH >= 5
   panfrost_emit_blend(batch, xfer.cpu + pan_size(RENDERER_STATE),
                       blend_shaders);
#endif

   return xfer.gpu;
}
#endif

#if PAN_ARCH >= 12
static uint64_t
panfrost_emit_viewport(struct panfrost_batch *batch)
{
   struct panfrost_context *ctx = batch->ctx;
   const struct pipe_viewport_state *vp = &ctx->pipe_viewport;
   const struct pipe_scissor_state *ss = &ctx->scissor;
   const struct pipe_rasterizer_state *rast = &ctx->rasterizer->base;

   /* Derive min/max from translate/scale. Note since |x| >= 0 by
    * definition, we have that -|x| <= |x| hence translate - |scale| <=
    * translate + |scale|, so the ordering is correct here. */
   float vp_minx = vp->translate[0] - fabsf(vp->scale[0]);
   float vp_maxx = vp->translate[0] + fabsf(vp->scale[0]);
   float vp_miny = vp->translate[1] - fabsf(vp->scale[1]);
   float vp_maxy = vp->translate[1] + fabsf(vp->scale[1]);

   float minz, maxz;
   util_viewport_zmin_zmax(vp, rast->clip_halfz, &minz, &maxz);

   /* Viewport clamped to the framebuffer */
   unsigned minx = MIN2(batch->key.width, MAX2((int)vp_minx, 0));
   unsigned maxx = MIN2(batch->key.width, MAX2((int)vp_maxx, 0));
   unsigned miny = MIN2(batch->key.height, MAX2((int)vp_miny, 0));
   unsigned maxy = MIN2(batch->key.height, MAX2((int)vp_maxy, 0));

   if (ss && rast->scissor) {
      minx = MAX2(ss->minx, minx);
      miny = MAX2(ss->miny, miny);
      maxx = MIN2(ss->maxx, maxx);
      maxy = MIN2(ss->maxy, maxy);
   }

   /* Set the range to [1, 1) so max values don't wrap round */
   if (maxx == 0 || maxy == 0)
      maxx = maxy = minx = miny = 1;

   panfrost_batch_union_scissor(batch, minx, miny, maxx, maxy);
   batch->scissor_culls_everything = (minx >= maxx || miny >= maxy);

   pan_cast_and_pack(&batch->fifthgen_viewport, VIEWPORT, cfg) {
      /* Clamp viewport to valid range */
      cfg.min_x = CLAMP(minx, 0, UINT16_MAX);
      cfg.min_y = CLAMP(miny, 0, UINT16_MAX);
      cfg.max_x = CLAMP(maxx, 0, UINT16_MAX);
      cfg.max_y = CLAMP(maxy, 0, UINT16_MAX);

      cfg.min_depth = CLAMP(minz, 0.0f, 1.0f);
      cfg.max_depth = CLAMP(maxz, 0.0f, 1.0f);
   }

   /* [minx, maxx) and [miny, maxy) are exclusive ranges for scissors in the hardware */
   maxx--;
   maxy--;

   pan_cast_and_pack(&batch->scissor, SCISSOR, cfg) {
      cfg.scissor_minimum_x = minx;
      cfg.scissor_minimum_y = miny;
      cfg.scissor_maximum_x = maxx;
      cfg.scissor_maximum_y = maxy;
   }

   return 0;
}
#else
static uint64_t
panfrost_emit_viewport(struct panfrost_batch *batch)
{
   struct panfrost_context *ctx = batch->ctx;
   const struct pipe_viewport_state *vp = &ctx->pipe_viewport;
   const struct pipe_scissor_state *ss = &ctx->scissor;
   const struct pipe_rasterizer_state *rast = &ctx->rasterizer->base;

   /* Derive min/max from translate/scale. Note since |x| >= 0 by
    * definition, we have that -|x| <= |x| hence translate - |scale| <=
    * translate + |scale|, so the ordering is correct here. */
   float vp_minx = vp->translate[0] - fabsf(vp->scale[0]);
   float vp_maxx = vp->translate[0] + fabsf(vp->scale[0]);
   float vp_miny = vp->translate[1] - fabsf(vp->scale[1]);
   float vp_maxy = vp->translate[1] + fabsf(vp->scale[1]);

   float minz, maxz;
   util_viewport_zmin_zmax(vp, rast->clip_halfz, &minz, &maxz);
   /* Hardware requires a clamped depth ranges, but util_viewport_zmin_zmax
    * may return bounds outside [0,1] when the translate/scale fields are set
    * directly instead of through _mesa_set_depth_range. This occurs in
    * u_blitter. */
   minz = SATURATE(minz);
   maxz = SATURATE(maxz);

   /* Scissor to the intersection of viewport and to the scissor, clamped
    * to the framebuffer */

   unsigned minx = MIN2(batch->key.width, MAX2((int)vp_minx, 0));
   unsigned maxx = MIN2(batch->key.width, MAX2((int)vp_maxx, 0));
   unsigned miny = MIN2(batch->key.height, MAX2((int)vp_miny, 0));
   unsigned maxy = MIN2(batch->key.height, MAX2((int)vp_maxy, 0));

   if (ss && rast->scissor) {
      minx = MAX2(ss->minx, minx);
      miny = MAX2(ss->miny, miny);
      maxx = MIN2(ss->maxx, maxx);
      maxy = MIN2(ss->maxy, maxy);
   }

   /* Set the range to [1, 1) so max values don't wrap round */
   if (maxx == 0 || maxy == 0)
      maxx = maxy = minx = miny = 1;

   panfrost_batch_union_scissor(batch, minx, miny, maxx, maxy);
   batch->scissor_culls_everything = (minx >= maxx || miny >= maxy);

   /* [minx, maxx) and [miny, maxy) are exclusive ranges in the hardware */
   maxx--;
   maxy--;

   batch->minimum_z = minz;
   batch->maximum_z = maxz;

#if PAN_ARCH <= 7
   struct pan_ptr T = pan_pool_alloc_desc(&batch->pool.base, VIEWPORT);

   if (!T.cpu)
      return 0;

   pan_cast_and_pack(T.cpu, VIEWPORT, cfg) {
      cfg.scissor_minimum_x = minx;
      cfg.scissor_minimum_y = miny;
      cfg.scissor_maximum_x = maxx;
      cfg.scissor_maximum_y = maxy;

      cfg.minimum_z = batch->minimum_z;
      cfg.maximum_z = batch->maximum_z;
   }

   return T.gpu;
#else
   pan_cast_and_pack(&batch->scissor, SCISSOR, cfg) {
      cfg.scissor_minimum_x = minx;
      cfg.scissor_minimum_y = miny;
      cfg.scissor_maximum_x = maxx;
      cfg.scissor_maximum_y = maxy;
   }

   return 0;
#endif
}
#endif

#if PAN_ARCH >= 9
/**
 * Emit a Valhall depth/stencil descriptor at draw-time. The bulk of the
 * descriptor corresponds to a pipe_depth_stencil_alpha CSO and is packed at
 * CSO create time. However, the stencil reference values and shader
 * interactions are dynamic state. Pack only the dynamic state here and OR
 * together.
 */
static uint64_t
panfrost_emit_depth_stencil(struct panfrost_batch *batch)
{
   struct panfrost_context *ctx = batch->ctx;
   const struct panfrost_zsa_state *zsa = ctx->depth_stencil;
   struct panfrost_rasterizer *rast = ctx->rasterizer;
   struct panfrost_compiled_shader *fs = ctx->prog[MESA_SHADER_FRAGMENT];
   bool back_enab = zsa->base.stencil[1].enabled;

   struct pan_ptr T = pan_pool_alloc_desc(&batch->pool.base, DEPTH_STENCIL);

   if (!T.cpu)
      return 0;

   struct mali_depth_stencil_packed dynamic;
   pan_pack(&dynamic, DEPTH_STENCIL, cfg) {
      cfg.front_reference_value = ctx->stencil_ref.ref_value[0];
      cfg.back_reference_value = ctx->stencil_ref.ref_value[back_enab ? 1 : 0];

      cfg.stencil_from_shader = fs->info.fs.writes_stencil;
      cfg.depth_source = pan_depth_source(&fs->info);

      cfg.depth_bias_enable = rast->base.offset_tri;
      cfg.depth_units = panfrost_z_depth_offset(ctx, rast->base.offset_units);
      cfg.depth_factor = rast->base.offset_scale;
      cfg.depth_bias_clamp = rast->base.offset_clamp;

      assert(rast->base.depth_clip_near == rast->base.depth_clip_far);
      cfg.depth_cull_enable = rast->base.depth_clip_near;
      cfg.depth_clamp_mode = rast->base.depth_clamp
                                ? MALI_DEPTH_CLAMP_MODE_BOUNDS
                                : MALI_DEPTH_CLAMP_MODE_0_1;
   }

   pan_merge(&dynamic, &zsa->desc, DEPTH_STENCIL);
   memcpy(T.cpu, &dynamic, pan_size(DEPTH_STENCIL));

   return T.gpu;
}

/**
 * Emit Valhall blend descriptor at draw-time. The descriptor itself is shared
 * with Bifrost, but the container data structure is simplified.
 */
static uint64_t
panfrost_emit_blend_valhall(struct panfrost_batch *batch)
{
   unsigned rt_count = MAX2(batch->key.nr_cbufs, 1);

   struct pan_ptr T =
      pan_pool_alloc_desc_array(&batch->pool.base, rt_count, BLEND);

   if (!T.cpu)
      return 0;

   uint64_t blend_shaders[PIPE_MAX_COLOR_BUFS] = {0};
   panfrost_get_blend_shaders(batch, blend_shaders);

   panfrost_emit_blend(batch, T.cpu, blend_shaders);

   /* Precalculate for the per-draw path */
   bool has_blend_shader = false;

   for (unsigned i = 0; i < rt_count; ++i)
      has_blend_shader |= !!blend_shaders[i];

   batch->ctx->valhall_has_blend_shader = has_blend_shader;

   return T.gpu;
}

/**
 * Emit Valhall buffer descriptors for bound vertex buffers at draw-time.
 */
static uint64_t
panfrost_emit_vertex_buffers(struct panfrost_batch *batch)
{
   struct panfrost_context *ctx = batch->ctx;
   unsigned buffer_count = util_last_bit(ctx->vb_mask);
   struct pan_ptr T =
      pan_pool_alloc_desc_array(&batch->pool.base, buffer_count, BUFFER);

   if (!T.cpu)
      return 0;

   struct mali_buffer_packed *buffers = T.cpu;

   memset(buffers, 0, sizeof(*buffers) * buffer_count);

   u_foreach_bit(i, ctx->vb_mask) {
      struct pipe_vertex_buffer vb = ctx->vertex_buffers[i];
      struct pipe_resource *prsrc = vb.buffer.resource;
      struct panfrost_resource *rsrc = pan_resource(prsrc);
      assert(!vb.is_user_buffer);

      panfrost_batch_read_rsrc(batch, rsrc);

      pan_pack(buffers + i, BUFFER, cfg) {
         cfg.address = rsrc->plane.base + vb.buffer_offset;

         cfg.size = prsrc->width0 - vb.buffer_offset;
      }
   }

   return T.gpu;
}

static uint64_t
panfrost_emit_vertex_data(struct panfrost_batch *batch)
{
   struct panfrost_context *ctx = batch->ctx;
   struct panfrost_vertex_state *vtx = ctx->vertex;

   /* PATCH: behind a geometry shader the vertex shader runs as compute and
    * fetches instance-rate attributes by an index it computes. */
   const void *attributes = ctx->uncompiled[MESA_SHADER_GEOMETRY]
                               ? vtx->attributes_sw
                               : vtx->attributes;

   return pan_pool_upload_aligned(&batch->pool.base, attributes,
                                  vtx->num_elements * pan_size(ATTRIBUTE),
                                  pan_alignment(ATTRIBUTE));
}

static void panfrost_update_sampler_view(struct panfrost_sampler_view *view,
                                         struct pipe_context *pctx);

static uint64_t
panfrost_emit_images(struct panfrost_batch *batch, mesa_shader_stage stage)
{
   struct panfrost_context *ctx = batch->ctx;
   unsigned last_bit = util_last_bit(ctx->image_mask[stage]);

   struct pan_ptr T =
      pan_pool_alloc_desc_array(&batch->pool.base, last_bit, TEXTURE);

   struct mali_texture_packed *out = (struct mali_texture_packed *)T.cpu;

   for (int i = 0; i < last_bit; ++i) {
      struct pipe_image_view *image = &ctx->images[stage][i];

      if (!(ctx->image_mask[stage] & BITFIELD_BIT(i))) {
         memset(&out[i], 0, sizeof(out[i]));
         continue;
      }

      /* Construct a synthetic sampler view so we can use our usual
       * sampler view code for the actual descriptor packing.
       *
       * Use the batch pool for a transient allocation, rather than
       * allocating a long-lived descriptor.
       */
      struct panfrost_sampler_view view = {
         .base = util_image_to_sampler_view(image),
         .pool = &batch->pool,
      };

      panfrost_update_sampler_view(&view, &ctx->base);
      out[i] = view.bifrost_tex_descriptor;

      panfrost_track_image_access(batch, image);
   }

   return T.gpu;
}
#endif

static uint64_t
panfrost_map_constant_buffer_gpu(struct panfrost_batch *batch,
                                 struct panfrost_constant_buffer *buf,
                                 unsigned index)
{
   struct pipe_constant_buffer *cb = &buf->cb[index];
   struct panfrost_resource *rsrc = pan_resource(cb->buffer);

   if (rsrc) {
      panfrost_batch_read_rsrc(batch, rsrc);

      /* Alignment gauranteed by
       * pipe_caps.constant_buffer_offset_alignment */
      return rsrc->plane.base + cb->buffer_offset;
   } else if (cb->user_buffer) {
      return pan_pool_upload_aligned(&batch->pool.base,
                                     cb->user_buffer + cb->buffer_offset,
                                     cb->buffer_size, 16);
   } else {
      UNREACHABLE("No constant buffer");
   }
}

struct sysval_uniform {
   union {
      float f[4];
      int32_t i[4];
      uint32_t u[4];
      uint64_t du[2];
   };
};

static void
panfrost_upload_viewport_scale_sysval(struct panfrost_batch *batch,
                                      struct sysval_uniform *uniform)
{
   struct panfrost_context *ctx = batch->ctx;
   const struct pipe_viewport_state *vp = &ctx->pipe_viewport;

   uniform->f[0] = vp->scale[0];
   uniform->f[1] = vp->scale[1];
   uniform->f[2] = vp->scale[2];
}

static void
panfrost_upload_viewport_offset_sysval(struct panfrost_batch *batch,
                                       struct sysval_uniform *uniform)
{
   struct panfrost_context *ctx = batch->ctx;
   const struct pipe_viewport_state *vp = &ctx->pipe_viewport;

   uniform->f[0] = vp->translate[0];
   uniform->f[1] = vp->translate[1];
   uniform->f[2] = vp->translate[2];
}

static void
panfrost_upload_txs_sysval(struct panfrost_batch *batch,
                           mesa_shader_stage st, unsigned int sysvalid,
                           struct sysval_uniform *uniform)
{
   struct panfrost_context *ctx = batch->ctx;
   unsigned texidx = PAN_SYSVAL_ID_TO_TXS_TEX_IDX(sysvalid);
   unsigned dim = PAN_SYSVAL_ID_TO_TXS_DIM(sysvalid);
   bool is_array = PAN_SYSVAL_ID_TO_TXS_IS_ARRAY(sysvalid);
   struct pipe_sampler_view *tex = &ctx->sampler_views[st][texidx]->base;

   assert(dim);

   if (tex->target == PIPE_BUFFER) {
      assert(dim == 1);
      unsigned buf_size = tex->u.buf.size / util_format_get_blocksize(tex->format);
      uniform->i[0] =
         MIN2(buf_size, pan_get_max_texel_buffer_elements(PAN_ARCH));
      return;
   }

   uniform->i[0] = u_minify(tex->texture->width0, tex->u.tex.first_level);

   if (dim > 1)
      uniform->i[1] = u_minify(tex->texture->height0, tex->u.tex.first_level);

   if (dim > 2)
      uniform->i[2] = u_minify(tex->texture->depth0, tex->u.tex.first_level);

   if (is_array) {
      unsigned size = tex->texture->array_size;

      /* Internally, we store the number of 2D images (faces * array
       * size). Externally, we report the array size in terms of
       * complete cubes. So divide by the # of faces per cube.
       */
      if (tex->target == PIPE_TEXTURE_CUBE_ARRAY)
         size /= 6;

      uniform->i[dim] = size;
   }
}

static void
panfrost_upload_image_samples_sysval(struct panfrost_batch *batch,
                                     mesa_shader_stage st,
                                     unsigned int sysvalid,
                                     struct sysval_uniform *uniform)
{
   struct panfrost_context *ctx = batch->ctx;
   unsigned idx = PAN_SYSVAL_ID_TO_TXS_TEX_IDX(sysvalid);

   struct pipe_image_view *image = &ctx->images[st][idx];

   if (image->resource->target == PIPE_BUFFER) {
      uniform->i[0] = 0;
      return;
   }

   uniform->i[0] = image->resource->nr_samples;
}

static void
panfrost_upload_image_size_sysval(struct panfrost_batch *batch,
                                  mesa_shader_stage st,
                                  unsigned int sysvalid,
                                  struct sysval_uniform *uniform)
{
   struct panfrost_context *ctx = batch->ctx;
   unsigned idx = PAN_SYSVAL_ID_TO_TXS_TEX_IDX(sysvalid);
   unsigned dim = PAN_SYSVAL_ID_TO_TXS_DIM(sysvalid);
   unsigned is_array = PAN_SYSVAL_ID_TO_TXS_IS_ARRAY(sysvalid);

   assert(dim && dim < 4);

   struct pipe_image_view *image = &ctx->images[st][idx];

   if (image->resource->target == PIPE_BUFFER) {
      unsigned blocksize = util_format_get_blocksize(image->format);
      uniform->i[0] =
         MIN2(image->u.buf.size / blocksize,
              pan_get_max_texel_buffer_elements(PAN_ARCH));
      return;
   }

   uniform->i[0] = u_minify(image->resource->width0, image->u.tex.level);

   if (dim > 1)
      uniform->i[1] = u_minify(image->resource->height0, image->u.tex.level);

   if (dim > 2)
      uniform->i[2] = u_minify(image->resource->depth0, image->u.tex.level);

   if (is_array)
      uniform->i[dim] = image->resource->array_size;
}

static void
panfrost_upload_ssbo_sysval(struct panfrost_batch *batch,
                            mesa_shader_stage st, unsigned ssbo_id,
                            struct sysval_uniform *uniform)
{
   struct panfrost_context *ctx = batch->ctx;

   assert(ctx->ssbo_mask[st] & (1 << ssbo_id));
   struct pipe_shader_buffer sb = ctx->ssbo[st][ssbo_id];

   /* Compute address */
   struct panfrost_resource *rsrc = pan_resource(sb.buffer);
   struct panfrost_bo *bo = rsrc->bo;

   panfrost_batch_write_rsrc(batch, rsrc);

   util_range_add(&rsrc->base, &rsrc->valid_buffer_range, sb.buffer_offset,
                  sb.buffer_size);

   /* Upload address and size as sysval */
   uniform->du[0] = bo->ptr.gpu + sb.buffer_offset;
   uniform->u[2] = sb.buffer_size;
}

static void
panfrost_upload_sampler_sysval(struct panfrost_batch *batch,
                               mesa_shader_stage st, unsigned samp_idx,
                               struct sysval_uniform *uniform)
{
   struct panfrost_context *ctx = batch->ctx;
   struct pipe_sampler_state *sampl = &ctx->samplers[st][samp_idx]->base;

   uniform->f[0] = sampl->min_lod;
   uniform->f[1] = sampl->max_lod;
   uniform->f[2] = sampl->lod_bias;

   /* Even without any errata, Midgard represents "no mipmapping" as
    * fixing the LOD with the clamps; keep behaviour consistent. c.f.
    * panfrost_create_sampler_state which also explains our choice of
    * epsilon value (again to keep behaviour consistent) */

   if (sampl->min_mip_filter == PIPE_TEX_MIPFILTER_NONE)
      uniform->f[1] = uniform->f[0] + (1.0 / 256.0);
}

static void
panfrost_upload_num_work_groups_sysval(struct panfrost_batch *batch,
                                       struct sysval_uniform *uniform)
{
   struct panfrost_context *ctx = batch->ctx;

   uniform->u[0] = ctx->compute_grid->grid[0];
   uniform->u[1] = ctx->compute_grid->grid[1];
   uniform->u[2] = ctx->compute_grid->grid[2];
}

static void
panfrost_upload_local_group_size_sysval(struct panfrost_batch *batch,
                                        struct sysval_uniform *uniform)
{
   struct panfrost_context *ctx = batch->ctx;

   uniform->u[0] = ctx->compute_grid->block[0];
   uniform->u[1] = ctx->compute_grid->block[1];
   uniform->u[2] = ctx->compute_grid->block[2];
}

static void
panfrost_upload_work_dim_sysval(struct panfrost_batch *batch,
                                struct sysval_uniform *uniform)
{
   struct panfrost_context *ctx = batch->ctx;

   uniform->u[0] = ctx->compute_grid->work_dim;
}

/* Sample positions are pushed in a Bifrost specific format on Bifrost. On
 * Midgard, we emulate the Bifrost path with some extra arithmetic in the
 * shader, to keep the code as unified as possible. */

static void
panfrost_upload_sample_positions_sysval(struct panfrost_batch *batch,
                                        struct sysval_uniform *uniform)
{
   struct panfrost_context *ctx = batch->ctx;
   struct panfrost_device *dev = pan_device(ctx->base.screen);

   unsigned samples = util_framebuffer_get_num_samples(&batch->key);
   uniform->du[0] =
      dev->sample_positions->ptr.gpu +
      pan_sample_positions_offset(pan_sample_pattern(samples));
}

static void
panfrost_upload_multisampled_sysval(struct panfrost_batch *batch,
                                    struct sysval_uniform *uniform)
{
   unsigned samples = util_framebuffer_get_num_samples(&batch->key);
   uniform->u[0] = (samples > 1) ? ~0 : 0;
}

static void
panfrost_upload_blend_constants_sysval(struct panfrost_batch *batch,
                                       struct sysval_uniform *uniform)
{
   struct panfrost_context *ctx = batch->ctx;
   for (unsigned i = 0; i < 4; i++)
      uniform->f[i] = ctx->blend_color.color[i];
}

#if PAN_ARCH >= 6
static void
panfrost_upload_rt_conversion_sysval(struct panfrost_batch *batch,
                                     unsigned size_and_rt,
                                     struct sysval_uniform *uniform)
{
   unsigned rt = size_and_rt & 0xF;
   unsigned size = size_and_rt >> 4;

   if (rt < batch->key.nr_cbufs && batch->key.cbufs[rt].texture) {
      enum pipe_format format = batch->key.cbufs[rt].format;
      uniform->u[0] =
         GENX(pan_blend_get_internal_desc)(format, rt, size, false) >> 32;
   } else {
      pan_cast_and_pack(&uniform->u[0], INTERNAL_CONVERSION, cfg)
         cfg.memory_format =
            GENX(pan_format_from_pipe_format)(PIPE_FORMAT_NONE)->hw;
   }
}
#endif

static unsigned
panfrost_xfb_offset(unsigned stride, struct pipe_stream_output_target *target)
{
   return target->buffer_offset + (pan_so_target(target)->offset * stride);
}

static void
panfrost_upload_sysvals(struct panfrost_batch *batch, void *ptr_cpu,
                        uint64_t ptr_gpu, struct panfrost_compiled_shader *ss,
                        mesa_shader_stage st)
{
   struct sysval_uniform *uniforms = ptr_cpu;

   for (unsigned i = 0; i < ss->sysvals.sysval_count; ++i) {
      int sysval = ss->sysvals.sysvals[i];

      switch (PAN_SYSVAL_TYPE(sysval)) {
      case PAN_SYSVAL_VIEWPORT_SCALE:
         panfrost_upload_viewport_scale_sysval(batch, &uniforms[i]);
         break;
      case PAN_SYSVAL_VIEWPORT_OFFSET:
         panfrost_upload_viewport_offset_sysval(batch, &uniforms[i]);
         break;
      case PAN_SYSVAL_TEXTURE_SIZE:
         panfrost_upload_txs_sysval(batch, st, PAN_SYSVAL_ID(sysval),
                                    &uniforms[i]);
         break;
      case PAN_SYSVAL_SSBO:
         panfrost_upload_ssbo_sysval(batch, st, PAN_SYSVAL_ID(sysval),
                                     &uniforms[i]);
         break;

      case PAN_SYSVAL_XFB: {
         unsigned buf = PAN_SYSVAL_ID(sysval);
         /* PATCH: the shader being uploaded (the VS's or the TES's XFB
          * variant), not whatever is bound as the vertex shader. */
         struct pipe_stream_output_info *so = &ss->stream_output;
         unsigned stride = so->stride[buf] * 4;

         struct pipe_stream_output_target *target = NULL;
         if (buf < batch->ctx->streamout.num_targets)
            target = batch->ctx->streamout.targets[buf];

         if (!target) {
            /* Memory sink */
            uniforms[i].du[0] = 0x8ull << 60;
            break;
         }

         struct panfrost_resource *rsrc = pan_resource(target->buffer);
         unsigned offset = panfrost_xfb_offset(stride, target);

         util_range_add(&rsrc->base, &rsrc->valid_buffer_range, offset,
                        target->buffer_size - offset);

         panfrost_batch_write_rsrc(batch, rsrc);

         uniforms[i].du[0] = rsrc->plane.base + offset;
         break;
      }

      case PAN_SYSVAL_NUM_VERTICES:
         uniforms[i].u[0] = batch->ctx->vertex_count;
         break;

      case PAN_SYSVAL_NUM_WORK_GROUPS:
         for (unsigned j = 0; j < 3; j++) {
            batch->num_wg_sysval[j] =
               ptr_gpu + (i * sizeof(*uniforms)) + (j * 4);
         }
         panfrost_upload_num_work_groups_sysval(batch, &uniforms[i]);
         break;
      case PAN_SYSVAL_LOCAL_GROUP_SIZE:
         panfrost_upload_local_group_size_sysval(batch, &uniforms[i]);
         break;
      case PAN_SYSVAL_WORK_DIM:
         panfrost_upload_work_dim_sysval(batch, &uniforms[i]);
         break;
      case PAN_SYSVAL_SAMPLER:
         panfrost_upload_sampler_sysval(batch, st, PAN_SYSVAL_ID(sysval),
                                        &uniforms[i]);
         break;
      case PAN_SYSVAL_IMAGE_SIZE:
         panfrost_upload_image_size_sysval(batch, st, PAN_SYSVAL_ID(sysval),
                                           &uniforms[i]);
         break;
      case PAN_SYSVAL_IMAGE_SAMPLES:
         panfrost_upload_image_samples_sysval(batch, st, PAN_SYSVAL_ID(sysval),
                                              &uniforms[i]);
         break;
      case PAN_SYSVAL_SAMPLE_POSITIONS:
         panfrost_upload_sample_positions_sysval(batch, &uniforms[i]);
         break;
      case PAN_SYSVAL_MULTISAMPLED:
         panfrost_upload_multisampled_sysval(batch, &uniforms[i]);
         break;
      case PAN_SYSVAL_BLEND_CONSTANTS:
         panfrost_upload_blend_constants_sysval(batch, &uniforms[i]);
         break;
#if PAN_ARCH >= 6
      case PAN_SYSVAL_RT_CONVERSION:
         panfrost_upload_rt_conversion_sysval(batch, PAN_SYSVAL_ID(sysval),
                                              &uniforms[i]);
         break;
#endif
      case PAN_SYSVAL_VERTEX_INSTANCE_OFFSETS:
         uniforms[i].u[0] = batch->ctx->offset_start;
         uniforms[i].u[1] = batch->ctx->base_vertex;
         uniforms[i].u[2] = batch->ctx->base_instance;
         break;
      case PAN_SYSVAL_DRAWID:
         uniforms[i].u[0] = batch->ctx->drawid;
         break;
      case PAN_SYSVAL_PRINTF_BUFFER:
         uniforms[i].du[0] = batch->ctx->printf.bo->ptr.gpu;
         break;
      case PAN_SYSVAL_POLY:
         uniforms[i].du[0] = batch->ctx->poly.vertex_params;
         uniforms[i].du[1] = batch->ctx->poly.geometry_params;
         break;
      case PAN_SYSVAL_POLY_TESS:
         uniforms[i].du[0] = batch->ctx->poly.tess_params;
         break;
      case PAN_SYSVAL_POLY_DRAW:
         uniforms[i].u[0] = batch->ctx->poly.first_vertex;
         break;
      default:
         assert(0);
      }
   }
}

/* Emit a single UBO record. On Valhall, UBOs are dumb buffers and are
 * implemented with buffer descriptors in the resource table, sized in terms of
 * bytes. On Bifrost and older, UBOs have special uniform buffer data
 * structure, sized in terms of entries.
 */
static void
panfrost_emit_ubo(void *base, unsigned index, uint64_t address, size_t size)
{
#if PAN_ARCH >= 9
   struct mali_buffer_packed *out = base;

   pan_pack(out + index, BUFFER, cfg) {
      cfg.size = size;
      cfg.address = address;
   }
#else
   struct mali_uniform_buffer_packed *out = base;

   /* Issue (57) for the ARB_uniform_buffer_object spec says that
    * the buffer can be larger than the uniform data inside it,
    * so clamp ubo size to what hardware supports. */

   pan_pack(out + index, UNIFORM_BUFFER, cfg) {
      cfg.entries = MIN2(DIV_ROUND_UP(size, 16), 1 << 12);
      cfg.pointer = address;
   }
#endif
}

#if PAN_ARCH >= 9
static uint64_t
panfrost_emit_ssbos(struct panfrost_batch *batch, mesa_shader_stage st)
{
   struct panfrost_context *ctx = batch->ctx;
   unsigned ssbo_count = util_last_bit(ctx->ssbo_mask[st]);

   if (!ssbo_count)
      return 0;

   struct pan_ptr ssbos =
      pan_pool_alloc_desc_array(&batch->pool.base, ssbo_count, BUFFER);
   struct mali_buffer_packed *bufs = ssbos.cpu;

   memset(bufs, 0, sizeof(bufs[0]) * ssbo_count);

   u_foreach_bit(ssbo_id, ctx->ssbo_mask[st]) {
      struct pipe_shader_buffer sb = ctx->ssbo[st][ssbo_id];
      struct panfrost_resource *rsrc = pan_resource(sb.buffer);
      struct panfrost_bo *bo = rsrc->bo;

      if (st == MESA_SHADER_FRAGMENT)
         panfrost_batch_write_rsrc_fs(batch, rsrc);
      else
         panfrost_batch_write_rsrc(batch, rsrc);

      util_range_add(&rsrc->base, &rsrc->valid_buffer_range, sb.buffer_offset,
                     sb.buffer_size);
      pan_pack(&bufs[ssbo_id], BUFFER, cfg) {
         cfg.size = sb.buffer_size;
         cfg.address = bo->ptr.gpu + sb.buffer_offset;
      }
   }

   return ssbos.gpu;
}
#endif

static uint64_t
panfrost_emit_const_buf(struct panfrost_batch *batch,
                        mesa_shader_stage stage, unsigned *buffer_count,
                        uint64_t *push_constants, unsigned *pushed_words)
{
   struct panfrost_context *ctx = batch->ctx;
   struct panfrost_constant_buffer *buf = &ctx->constant_buffer[stage];
   struct panfrost_compiled_shader *ss = ctx->prog[stage];

   if (!ss)
      return 0;

   /* Allocate room for the sysval and the uniforms */
   size_t sys_size = sizeof(float) * 4 * ss->sysvals.sysval_count;
   struct pan_ptr transfer =
      pan_pool_alloc_aligned(&batch->pool.base, sys_size, 16);

   if (!transfer.cpu)
      return 0;

   /* Upload sysvals requested by the shader */
   uint8_t *sysvals = alloca(sys_size);
   panfrost_upload_sysvals(batch, sysvals, transfer.gpu, ss, stage);
   memcpy(transfer.cpu, sysvals, sys_size);


   /* Next up, attach UBOs. UBO count includes gaps but no sysval UBO */
   struct panfrost_compiled_shader *shader = ctx->prog[stage];
   unsigned ubo_count = shader->info.ubo_count - (sys_size ? 1 : 0);
   unsigned sysval_ubo = sys_size ? PAN_UBO_SYSVALS : ~0;
   unsigned desc_size;
   struct pan_ptr ubos = {0};

#if PAN_ARCH >= 9
   desc_size = sizeof(struct mali_buffer_packed);
   ubos = pan_pool_alloc_desc_array(&batch->pool.base, ubo_count + 1, BUFFER);
#else
   desc_size = sizeof(struct mali_uniform_buffer_packed);
   ubos = pan_pool_alloc_desc_array(&batch->pool.base, ubo_count + 1,
                                    UNIFORM_BUFFER);
#endif

   if (!ubos.cpu)
      return 0;

   memset(ubos.cpu, 0, desc_size * (ubo_count + 1));

   assert(buffer_count);
   *buffer_count = ubo_count + (sys_size ? 1 : 0);

   /* If sysvals are present, panfrost_nir_lower_sysvals assigns UBO1 to
    * sysvals and remaps UBOs from the original shader up by one to make
    * space. Applications use the original UBO indices, which we call
    * "adjusted" UBOs here to distinguish them from the actual indices we are
    * using on the hardware. */

   /* Upload sysvals to UBO1 */
   if (sys_size)
      panfrost_emit_ubo(ubos.cpu, PAN_UBO_SYSVALS, transfer.gpu, sys_size);

   /* The rest are honest-to-goodness UBOs */

   unsigned user_ubo_mask =
      ss->info.ubo_mask & BITFIELD_MASK(shader->info.ubo_count);

   unsigned user_ubo_mask_adj = user_ubo_mask;
   /* Shift remapped bits to convert to a mask of adjusted indices */
   if (sys_size)
      user_ubo_mask_adj = (user_ubo_mask & BITFIELD_MASK(PAN_UBO_SYSVALS)) |
         ((user_ubo_mask & ~BITFIELD_MASK(PAN_UBO_SYSVALS + 1)) >> 1);

   u_foreach_bit(ubo_adj, user_ubo_mask_adj & buf->enabled_mask) {
      assert(ubo_adj < ARRAY_SIZE(buf->cb));
      unsigned ubo = ubo_adj + (ubo_adj >= sysval_ubo ? 1 : 0);
      assert(ubo < shader->info.ubo_count);

      size_t usz = buf->cb[ubo_adj].buffer_size;
      uint64_t address = 0;

      if (usz > 0) {
         address =
            panfrost_map_constant_buffer_gpu(batch, buf, ubo_adj);
      }

      panfrost_emit_ubo(ubos.cpu, ubo, address, usz);
   }

   const struct pan_fau_layout *fau = &ss->info.fau;

   assert(pushed_words);
   *pushed_words = fau->count;

   if (fau->count == 0)
      return ubos.gpu;

   /* Copy push constants required by the shader */
   struct pan_ptr push_transfer =
      pan_pool_alloc_aligned(&batch->pool.base, fau->count * 4, 16);

   if (!push_transfer.cpu)
      return 0;

   uint32_t *push_cpu = (uint32_t *)push_transfer.cpu;
   *push_constants = push_transfer.gpu;

   pan_fau_foreach_reloc(fau, i) {
      struct pan_ubo_relocation src = fau->words[i].relocation;

      if (src.ubo == sysval_ubo) {
         unsigned sysval_idx = src.offset / 16;
         unsigned sysval_comp = (src.offset % 16) / 4;
         unsigned sysval_type =
            PAN_SYSVAL_TYPE(ss->sysvals.sysvals[sysval_idx]);
         uint64_t ptr = push_transfer.gpu + (4 * i);

         if (sysval_type == PAN_SYSVAL_NUM_WORK_GROUPS &&
             sysval_comp < ARRAY_SIZE(batch->num_wg_sysval))
            batch->num_wg_sysval[sysval_comp] = ptr;
      }

      /* Grab the mapped memory. We only do this path for sysvals & user
       * buffers, which are already CPU mapped. We do not use this path for
       * "real" UBOs for a few reasons. First, real UBOs are generally mapped
       * write-combine, so reading them here is very expensive. Second, real
       * UBOs may be written from the GPU, which would require a full stall to
       * get the results fro m the GPU. Third, it may happen that *this* batch
       * is writing the UBO which would require us to split the batch *and*
       * stall, which we lack the batch tracking primitives to do correctly.
       *
       * The "proper" way to push true UBOs is on-device. Either we would
       * dispatch a small compute kernel to run this logic at the start of the
       * draw, or we would wire up nir_opt_preamble to compute kernels to the
       * same effect. We will likely do this for Vulkan.
       *
       * For now, use the straightforward correct implementation.
       */
      const void *mapped_ubo;
      if (src.ubo == sysval_ubo) {
         mapped_ubo = sysvals;
      } else {
         unsigned ubo_adj = src.ubo - (src.ubo > sysval_ubo ? 1 : 0);

         struct pipe_constant_buffer *cb = &buf->cb[ubo_adj];
         assert(!cb->buffer && cb->user_buffer &&
                "only user buffers use this path");

         mapped_ubo = cb->user_buffer + cb->buffer_offset;
      }

      if (!mapped_ubo)
         return 0;

      /* TODO: Is there any benefit to combining ranges */
      memcpy(push_cpu + i, (uint8_t *)mapped_ubo + src.offset, 4);
   }

   /* Promoted immediates are copied directly */
   pan_fau_foreach_imm(fau, i)
      push_cpu[i] = fau->words[i].constant;

   /* Uniform-only computation hoisted out of the fragment shader by
    * pan_nir_opt_preproc_uniforms is evaluated here, once per uniform
    * change, from the CPU-resident uniform buffers. UBO 0 is the default
    * uniform storage, always a user buffer in OpenGL; the Unity-style
    * uniform blocks are user buffers too. Buffers that are not CPU
    * mapped (real GPU UBOs, unbound blocks) read as zero, which is what
    * the GPU returns for them.
    */
   if (ss->info.preproc.nr_ops) {
      unsigned nr_ubos = MIN2(ss->info.ubo_count, 32);
      const uint8_t *ubos[32] = {0};
      size_t ubo_sizes[32] = {0};

      for (unsigned u = 0; u < nr_ubos; ++u) {
         /* Hardware UBO 1 is the sysval block when present; the rest map to
          * cb[] with the same shift the UBO table above uses. */
         if (sys_size && u == PAN_UBO_SYSVALS) {
            ubos[u] = sysvals;
            ubo_sizes[u] = sys_size;
            continue;
         }

         unsigned adj = u - (sys_size && u > PAN_UBO_SYSVALS ? 1 : 0);
         const struct pipe_constant_buffer *cb = &buf->cb[adj];

         if (cb->user_buffer && !cb->buffer) {
            ubos[u] = (const uint8_t *)cb->user_buffer + cb->buffer_offset;
            ubo_sizes[u] = cb->buffer_size;
         } else if (cb->buffer) {
            /* A real buffer object: read its CPU mapping. The GPU could have
             * written it (the same caveat the push-word path refuses), but
             * uniform buffers are CPU-written in GL and the UBO tests, and
             * refusing them would forfeit the whole optimization. */
            struct panfrost_resource *rsrc = pan_resource(cb->buffer);

            if (rsrc && rsrc->bo && rsrc->bo->ptr.cpu) {
               panfrost_batch_read_rsrc(batch, rsrc);
               ubos[u] = (const uint8_t *)rsrc->bo->ptr.cpu + cb->buffer_offset;
               ubo_sizes[u] = cb->buffer_size;
            }
         }
      }

      pan_preproc_eval(&ss->info.preproc, ubos, ubo_sizes, nr_ubos,
                       push_cpu);
   }

   return ubos.gpu;
}

static uint64_t
panfrost_emit_shared_memory(struct panfrost_batch *batch,
                            const struct pipe_grid_info *grid)
{
   struct panfrost_context *ctx = batch->ctx;
   struct panfrost_device *dev = pan_device(ctx->base.screen);
   struct panfrost_compiled_shader *ss = ctx->prog[MESA_SHADER_COMPUTE];
   struct pan_ptr t = pan_pool_alloc_desc(&batch->pool.base, LOCAL_STORAGE);

   struct pan_compute_dim local_size = {grid->block[0], grid->block[1],
                                        grid->block[2]};
   struct pan_compute_dim dim = {grid->grid[0], grid->grid[1], grid->grid[2]};

   struct pan_tls_info info = {
      .tls.size = ss->info.tls_size,
      .wls.size = ss->info.wls_size + grid->variable_shared_mem,
      .wls.instances = pan_calc_wls_instances(
         &local_size, &dev->kmod.dev->props, grid->indirect ? NULL : &dim),
   };

   if (ss->info.tls_size) {
      struct panfrost_bo *bo = panfrost_batch_get_scratchpad(
         batch, ss->info.tls_size, dev->thread_tls_alloc, dev->core_id_range);

      if (!bo)
         return 0;

      info.tls.ptr = bo->ptr.gpu;
   }

   if (info.wls.size) {
      unsigned size = pan_calc_total_wls_size(info.wls.size, info.wls.instances,
                                              dev->core_id_range);

      struct panfrost_bo *bo = panfrost_batch_get_shared_memory(batch, size, 1);

      if (!bo)
         return 0;

      info.wls.ptr = bo->ptr.gpu;
   }

   GENX(pan_emit_tls)(&info, t.cpu);
   return t.gpu;
}

#if PAN_ARCH <= 5
static uint64_t
panfrost_get_tex_desc(struct panfrost_batch *batch,
                      struct panfrost_sampler_view *view)
{
   if (!view)
      return (uint64_t)0;

   struct pipe_sampler_view *pview = &view->base;
   struct panfrost_resource *rsrc = pan_resource(pview->texture);

   panfrost_batch_read_rsrc(batch, rsrc);
   panfrost_batch_add_bo(batch, view->state.bo);

   return view->state.gpu;
}
#endif

static void
panfrost_create_sampler_view_bo(struct panfrost_sampler_view *so,
                                struct pipe_context *pctx,
                                struct pipe_resource *texture)
{
   struct panfrost_device *device = pan_device(pctx->screen);
   struct panfrost_context *ctx = pan_context(pctx);
   struct panfrost_resource *prsrc = (struct panfrost_resource *)texture;
   enum pipe_format format = so->base.format;
   assert(prsrc->bo);

   bool is_shadow = false;
   /* Format to access the stencil/depth portion of a Z32_S8 texture */
   if (format == PIPE_FORMAT_X32_S8X24_UINT) {
      assert(prsrc->separate_stencil);
      texture = &prsrc->separate_stencil->base;
      prsrc = (struct panfrost_resource *)texture;
      format = texture->format;
   } else if (format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
      format = PIPE_FORMAT_Z32_FLOAT;
   } else if (prsrc->shadow_image) {
      prsrc = prsrc->shadow_image;
      texture = &prsrc->base;
      format = texture->format;
      is_shadow = true;
   }

   so->texture_bo = prsrc->plane.base;
   so->texture_size = prsrc->plane.layout.data_size_B;
   so->modifier = prsrc->modifier;

   /* MSAA only supported for 2D textures */

   assert(texture->nr_samples <= 1 || so->base.target == PIPE_TEXTURE_2D ||
          so->base.target == PIPE_TEXTURE_2D_ARRAY);

   enum mali_texture_dimension type =
      panfrost_translate_texture_dimension(so->base.target);

   if (so->base.target == PIPE_BUFFER) {
#if PAN_ARCH >= 9
      struct pan_buffer_view bview = {
         .format = format,
         .width_el =
            MIN2(so->base.u.buf.size / util_format_get_blocksize(format),
                 pan_get_max_texel_buffer_elements(PAN_ARCH)),
         .base = prsrc->plane.base + so->base.u.buf.offset,
      };

      void *tex = &so->bifrost_buf_descriptor;
      GENX(pan_buffer_texture_emit)(&bview, tex);
#elif PAN_ARCH >= 6
      /* For Bifrost, we'll generate the Attribute Buffer Descriptor when
       * setting up attributes, so only store the base pointer at this point. */
      so->texel_buffer_base_ptr = prsrc->plane.base;
#else
      struct pan_buffer_view bview = {
         .format = format,
         .width_el =
            MIN2(so->base.u.buf.size / util_format_get_blocksize(format),
                 pan_get_max_texel_buffer_elements(PAN_ARCH)),
         .base = prsrc->plane.base + so->base.u.buf.offset,
      };

      const struct util_format_description *desc =
         util_format_description(format);
      if (desc->layout == UTIL_FORMAT_LAYOUT_ASTC) {
         bview.astc.narrow =
            so->base.astc_decode_format == PIPE_ASTC_DECODE_FORMAT_UNORM8;
         bview.astc.hdr = util_format_is_astc_hdr(format);
      }

      unsigned payload_size = pan_size(TEXTURE) + pan_size(SURFACE_WITH_STRIDE);

      struct panfrost_pool *pool = so->pool ?: &ctx->descs;
      struct pan_ptr payload =
         pan_pool_alloc_aligned(&pool->base, payload_size, 64);

      if (!payload.cpu) {
         mesa_loge("panfrost_create_sampler_view_bo failed");
         return;
      }

      so->state = panfrost_pool_take_ref(pool, payload.gpu);

      void *tex = payload.cpu;
      payload.cpu += pan_size(TEXTURE);
      payload.gpu += pan_size(TEXTURE);

      GENX(pan_buffer_texture_emit)(&bview, tex, &payload);
#endif
      return;
   }

   unsigned first_level = so->base.u.tex.first_level;
   unsigned last_level = so->base.u.tex.last_level;
   unsigned first_layer_or_z_slice = so->base.u.tex.first_layer;
   unsigned last_layer_or_z_slice = so->base.u.tex.last_layer;

   if (so->base.target == PIPE_TEXTURE_3D) {
      unsigned depth = prsrc->image.props.extent_px.depth;
      assert(first_layer_or_z_slice < depth && last_layer_or_z_slice < depth);
      first_layer_or_z_slice = 0;
      last_layer_or_z_slice = depth - 1;
   }

   struct pan_image_view iview = {
      .format = format,
      .dim = type,
      .first_level = first_level,
      .last_level = last_level,
      .first_layer_or_z_slice = first_layer_or_z_slice,
      .last_layer_or_z_slice = last_layer_or_z_slice,
      .swizzle =
         {
            so->base.swizzle_r,
            so->base.swizzle_g,
            so->base.swizzle_b,
            so->base.swizzle_a,
         },
   };

#if PAN_ARCH >= 7
   /* v7+ doesn't have an _RRRR component order. */
   if (util_format_is_depth_or_stencil(format))
      GENX(pan_texture_swizzle_replicate_x)(&iview);
#endif
#if PAN_ARCH == 7
   /* v7 requires AFBC reswizzle */
   if (!util_format_is_depth_or_stencil(format) && !pan_format_is_yuv(format) &&
       pan_afbc_supports_format(PAN_ARCH, format))
      GENX(pan_texture_afbc_reswizzle)(&iview);
#endif

   panfrost_set_image_view_planes(&iview, texture);

   unsigned size = (PAN_ARCH <= 5 ? pan_size(TEXTURE) : 0) +
                   GENX(pan_texture_estimate_payload_size)(&iview);

   struct panfrost_pool *pool = so->pool ?: &ctx->descs;
   struct pan_ptr payload = pan_pool_alloc_aligned(&pool->base, size, 64);

   if (!payload.cpu) {
      mesa_loge("panfrost_create_sampler_view_bo failed");
      return;
   }

   so->state = panfrost_pool_take_ref(pool, payload.gpu);

   void *tex = (PAN_ARCH >= 6) ? &so->bifrost_tex_descriptor : payload.cpu;

   if (PAN_ARCH <= 5) {
      payload.cpu += pan_size(TEXTURE);
      payload.gpu += pan_size(TEXTURE);
   }

   const struct util_format_description *desc =
      util_format_description(format);

   if ((device->debug & PAN_DBG_YUV) && pan_format_is_yuv(format) &&
       !(is_shadow && panfrost_format_supports_mtk_tiled(format))) {
      if (desc->layout == UTIL_FORMAT_LAYOUT_SUBSAMPLED) {
         iview.swizzle[1] = PIPE_SWIZZLE_0;
         iview.swizzle[2] = PIPE_SWIZZLE_1;
      } else if (desc->layout == UTIL_FORMAT_LAYOUT_PLANAR2) {
         iview.swizzle[1] = PIPE_SWIZZLE_0;
         iview.swizzle[2] = PIPE_SWIZZLE_0;
      }
   }

   if (desc->layout == UTIL_FORMAT_LAYOUT_ASTC) {
      iview.astc.narrow =
         so->base.astc_decode_format == PIPE_ASTC_DECODE_FORMAT_UNORM8;
      iview.astc.hdr = util_format_is_astc_hdr(format);
   }

   GENX(pan_sampled_texture_emit)(&iview, tex, &payload);
}

static void
panfrost_update_sampler_view(struct panfrost_sampler_view *view,
                             struct pipe_context *pctx)
{
   struct panfrost_resource *rsrc = pan_resource(view->base.texture);
   if (view->texture_bo != rsrc->plane.base ||
       view->texture_size != rsrc->plane.layout.data_size_B ||
       view->modifier != rsrc->modifier) {
      panfrost_bo_unreference(view->state.bo);
      panfrost_create_sampler_view_bo(view, pctx, &rsrc->base);
   }
}

#if PAN_ARCH >= 6
static void
panfrost_emit_null_texture(struct mali_texture_packed *out)

{
   /* Annoyingly, an all zero texture descriptor is not valid and will raise
    * a DATA_INVALID_FAULT if you try to texture it, instead of returning
    * 0000s! Fill in with sometthing that will behave robustly.
    */
   pan_pack(out, TEXTURE, cfg) {
      cfg.dimension = MALI_TEXTURE_DIMENSION_2D;
      cfg.width = 1;
      cfg.height = 1;
      cfg.depth = 1;
      cfg.array_size = 1;
      cfg.format = MALI_PACK_FMT(CONSTANT, 0000, L);
#if PAN_ARCH <= 7
      cfg.texel_ordering = MALI_TEXTURE_LAYOUT_LINEAR;
#endif
   }
}
#endif

static uint64_t
panfrost_emit_texture_descriptors(struct panfrost_batch *batch,
                                  mesa_shader_stage stage)
{
   struct panfrost_context *ctx = batch->ctx;

   unsigned actual_count = ctx->sampler_view_count[stage];
   unsigned needed_count = ctx->prog[stage]->info.texture_count;
   unsigned alloc_count = MAX2(actual_count, needed_count);

   if (!alloc_count)
      return 0;

#if PAN_ARCH >= 6
   struct pan_ptr T =
      pan_pool_alloc_desc_array(&batch->pool.base, alloc_count, TEXTURE);

   if (!T.cpu)
      return 0;

   struct mali_texture_packed *out = (struct mali_texture_packed *)T.cpu;

   for (int i = 0; i < actual_count; ++i) {
      struct panfrost_sampler_view *view = ctx->sampler_views[stage][i];

      if (!view) {
         panfrost_emit_null_texture(&out[i]);
         continue;
      }

      struct pipe_sampler_view *pview = &view->base;
      struct panfrost_resource *rsrc = pan_resource(pview->texture);

      panfrost_update_sampler_view(view, &ctx->base);

#if PAN_ARCH < 9
      if (pview->target == PIPE_BUFFER)
         /* Texel buffers will be emitted as attributes */
         panfrost_emit_null_texture(&out[i]);
      else
         out[i] = view->bifrost_tex_descriptor;
#else
      out[i] = view->bifrost_tex_descriptor;
#endif

      if (stage == MESA_SHADER_FRAGMENT)
         panfrost_batch_read_rsrc_fs(batch, rsrc);
      else
         panfrost_batch_read_rsrc(batch, rsrc);
      panfrost_batch_add_bo(batch, view->state.bo);
   }

   for (int i = actual_count; i < needed_count; ++i)
      panfrost_emit_null_texture(&out[i]);

   return T.gpu;
#else
   uint64_t trampolines[PIPE_MAX_SHADER_SAMPLER_VIEWS];

   for (int i = 0; i < actual_count; ++i) {
      struct panfrost_sampler_view *view = ctx->sampler_views[stage][i];

      if (!view) {
         trampolines[i] = 0;
         continue;
      }

      panfrost_update_sampler_view(view, &ctx->base);

      trampolines[i] = panfrost_get_tex_desc(batch, view);
   }

   for (int i = actual_count; i < needed_count; ++i)
      trampolines[i] = 0;

   return pan_pool_upload_aligned(&batch->pool.base, trampolines,
                                  sizeof(uint64_t) * alloc_count,
                                  sizeof(uint64_t));
#endif
}

static uint64_t
panfrost_upload_wa_sampler(struct panfrost_batch *batch)
{
   struct pan_ptr T = pan_pool_alloc_desc(&batch->pool.base, SAMPLER);
   pan_cast_and_pack(T.cpu, SAMPLER, cfg)
      ;
   return T.gpu;
}

static uint64_t
panfrost_emit_sampler_descriptors(struct panfrost_batch *batch,
                                  mesa_shader_stage stage)
{
   struct panfrost_context *ctx = batch->ctx;

   /* We always need at least 1 sampler for txf to work */
   if (!ctx->sampler_count[stage])
      return panfrost_upload_wa_sampler(batch);

   struct pan_ptr T = pan_pool_alloc_desc_array(
      &batch->pool.base, ctx->sampler_count[stage], SAMPLER);

   if (!T.cpu)
      return 0;

   struct mali_sampler_packed *out = (struct mali_sampler_packed *)T.cpu;

   for (unsigned i = 0; i < ctx->sampler_count[stage]; ++i) {
      struct panfrost_sampler_state *st = ctx->samplers[stage][i];

      out[i] = st ? st->hw : (struct mali_sampler_packed){0};
   }

   return T.gpu;
}

#if PAN_ARCH <= 7
/* Packs all image attribute descs and attribute buffer descs.
 * `first_image_buf_index` must be the index of the first image attribute buffer
 * descriptor.
 */
static void
emit_image_attribs(struct panfrost_context *ctx, mesa_shader_stage shader,
                   struct mali_attribute_packed *attribs, uint64_t image_mask,
                   unsigned first_image_buf_index)
{
   unsigned last_bit = util_last_bit(image_mask);

   for (unsigned i = 0; i < last_bit; ++i) {
      enum pipe_format format = ctx->images[shader][i].format;

      pan_pack(attribs + i, ATTRIBUTE, cfg) {
         /* Continuation record means 2 buffers per image */
         cfg.buffer_index = first_image_buf_index + (i * 2);
         cfg.offset_enable = (PAN_ARCH <= 5);
         cfg.format = GENX(pan_format_from_pipe_format)(format)->hw;
      }
   }
}

#if PAN_ARCH >= 6
static void
emit_texbuf_attribs(struct panfrost_context *ctx, mesa_shader_stage shader,
                    struct mali_attribute_packed *attribs,
                    unsigned first_texel_buf_index)
{
   unsigned last_bit = BITSET_LAST_BIT(ctx->texture_buffer[shader].mask);

   for (unsigned i = 0; i < last_bit; ++i) {
      if (BITSET_TEST(ctx->texture_buffer[shader].mask, i)) {
         struct panfrost_sampler_view *view = ctx->sampler_views[shader][i];
         assert(view);

         enum pipe_format format = view->base.format;
         pan_pack(attribs + i, ATTRIBUTE, cfg) {
            cfg.buffer_index = first_texel_buf_index + i;
            cfg.offset_enable = false;
            cfg.format = GENX(pan_format_from_pipe_format)(format)->hw;
         }
      } else {
         pan_pack(attribs + i, ATTRIBUTE, cfg)
            cfg.format = MALI_PACK_FMT(CONSTANT, 0000, L);
      }
   }
}
#endif

static enum mali_attribute_type
pan_modifier_to_attr_type(uint64_t modifier)
{
   switch (modifier) {
   case DRM_FORMAT_MOD_LINEAR:
      return MALI_ATTRIBUTE_TYPE_3D_LINEAR;
   case DRM_FORMAT_MOD_ARM_16X16_BLOCK_U_INTERLEAVED:
      return MALI_ATTRIBUTE_TYPE_3D_INTERLEAVED;
   default:
      UNREACHABLE("Invalid modifier for attribute record");
   }
}

static void
emit_image_bufs(struct panfrost_batch *batch, mesa_shader_stage shader,
                struct mali_attribute_buffer_packed *bufs, uint64_t image_mask)
{
   struct panfrost_context *ctx = batch->ctx;
   unsigned last_bit = util_last_bit(image_mask);

   for (unsigned i = 0; i < last_bit; ++i) {
      struct pipe_image_view *image = &ctx->images[shader][i];

      if (!(ctx->image_mask[shader] & (1 << i)) ||
          !(image->shader_access & PIPE_IMAGE_ACCESS_READ_WRITE)) {
         /* Unused image bindings */
         pan_pack(bufs + (i * 2), ATTRIBUTE_BUFFER, cfg)
            ;
         pan_pack(bufs + (i * 2) + 1, ATTRIBUTE_BUFFER, cfg)
            ;
         continue;
      }

      struct panfrost_resource *rsrc = pan_resource(image->resource);

      bool is_msaa = image->resource->nr_samples > 1;

      bool is_3d = rsrc->base.target == PIPE_TEXTURE_3D;
      bool is_buffer = rsrc->base.target == PIPE_BUFFER;

      unsigned offset;

      if (is_buffer) {
         offset = image->u.buf.offset;
      } else {
         const struct pan_image_layout *layout = &rsrc->plane.layout;
         const struct pan_image_slice_layout *slayout =
            &layout->slices[image->u.tex.level];

         offset = slayout->offset_B +
                  (image->u.tex.first_layer *
                   (is_3d || is_msaa ? slayout->tiled_or_linear.surface_stride_B
                                     : layout->array_stride_B));
      }

      panfrost_track_image_access(batch, image);

#if PAN_ARCH >= 6
      if (is_buffer) {
         pan_pack(bufs + (i * 2), ATTRIBUTE_BUFFER, cfg) {
            cfg.type = MALI_ATTRIBUTE_TYPE_1D;
            cfg.pointer = rsrc->plane.base + offset;
            cfg.stride = util_format_get_blocksize(image->format);
            cfg.size = rsrc->base.width0;
         }
         continue;
      }
#endif

      pan_pack(bufs + (i * 2), ATTRIBUTE_BUFFER, cfg) {
         cfg.type = pan_modifier_to_attr_type(rsrc->image.props.modifier);
         cfg.pointer = rsrc->plane.base + offset;
         cfg.stride = util_format_get_blocksize(image->format);
         cfg.size = pan_image_mip_level_size(
            &rsrc->image, pan_resource_plane_index(rsrc),
            is_buffer ? 0 : image->u.tex.level);
      }

#if PAN_ARCH <= 5
      if (is_buffer) {
         pan_cast_and_pack(&bufs[(i * 2) + 1], ATTRIBUTE_BUFFER_CONTINUATION_3D,
                           cfg) {
            cfg.s_dimension =
               rsrc->base.width0 / util_format_get_blocksize(image->format);
            cfg.t_dimension = cfg.r_dimension = 1;
         }

         continue;
      }
#endif

      pan_cast_and_pack(&bufs[(i * 2) + 1], ATTRIBUTE_BUFFER_CONTINUATION_3D,
                        cfg) {
         unsigned level = image->u.tex.level;
         unsigned samples = rsrc->image.props.nr_samples;
         unsigned slice_stride = is_3d ? rsrc->plane.layout.slices[level]
                                            .tiled_or_linear.surface_stride_B
                                       : rsrc->plane.layout.array_stride_B;

         cfg.s_dimension = u_minify(rsrc->base.width0, level);
         cfg.t_dimension = u_minify(rsrc->base.height0, level);
         cfg.r_dimension =
            is_3d ? u_minify(rsrc->image.props.extent_px.depth, level)
                  : (image->u.tex.last_layer - image->u.tex.first_layer + 1);

         cfg.row_stride =
            rsrc->plane.layout.slices[level].tiled_or_linear.row_stride_B;
         if (cfg.r_dimension > 1)
            cfg.slice_stride = slice_stride;

         if (is_msaa) {
            /* scale up the R dimension by the number of samples */
            cfg.r_dimension *= samples;
            cfg.slice_stride = slice_stride / samples;
         }
      }
   }
}

#if PAN_ARCH >= 6
static void
emit_texbuf_bufs(struct panfrost_context *ctx, mesa_shader_stage shader,
                 struct mali_attribute_buffer_packed *bufs)
{
   unsigned i;
   BITSET_FOREACH_SET(i, ctx->texture_buffer[shader].mask,
                      PIPE_MAX_SHADER_SAMPLER_VIEWS) {
      struct panfrost_sampler_view *view = ctx->sampler_views[shader][i];
      assert(view);
      struct pipe_sampler_view *pview = &view->base;

      pan_pack(bufs + i, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.pointer = view->texel_buffer_base_ptr + pview->u.buf.offset;
         cfg.stride = util_format_get_blocksize(pview->format);
         cfg.size = pview->u.buf.size;
      }
   }
}
#endif

static uint64_t
panfrost_emit_image_texbuf_attribs(struct panfrost_batch *batch,
                                   uint64_t *buffers, mesa_shader_stage type)
{
   struct panfrost_context *ctx = batch->ctx;
   struct panfrost_compiled_shader *shader = ctx->prog[type];

   if (!shader->info.attribute_count) {
      *buffers = 0;
      return 0;
   }

#if PAN_ARCH >= 6
   /* For Bifrost, we can only output images if they are used in the shader to
    * ensure the offset for texel buffers is correct. Therefore, we check the
    * mask here and ensure we emit attribs if the shader changes. */
   uint64_t image_mask = ctx->image_mask[type] & shader->info.images_used;
   unsigned texbuf_count = BITSET_LAST_BIT(ctx->texture_buffer[type].mask);
#else
   uint64_t image_mask = ctx->image_mask[type];
   unsigned texbuf_count = 0;
#endif
   unsigned image_count = util_last_bit(image_mask);
   /* Images always need a MALI_ATTRIBUTE_BUFFER_CONTINUATION_3D, so we need to
    * use two buffers per image. */
   unsigned buf_count =
      (image_count * 2) + texbuf_count + (PAN_ARCH >= 6 ? 1 : 0);
   unsigned bound_attrib_count = image_count + texbuf_count;
   unsigned attrib_array_size =
      MAX2(shader->info.attribute_count, bound_attrib_count);

   struct pan_ptr bufs =
      pan_pool_alloc_desc_array(&batch->pool.base, buf_count, ATTRIBUTE_BUFFER);

   struct pan_ptr attribs = pan_pool_alloc_desc_array(
      &batch->pool.base, attrib_array_size, ATTRIBUTE);

   emit_image_attribs(ctx, type, attribs.cpu, image_mask, 0);
   emit_image_bufs(batch, type, bufs.cpu, image_mask);

#if PAN_ARCH >= 6
   struct mali_attribute_packed *attr_array = attribs.cpu;
   struct mali_attribute_buffer_packed *attrib_bufs = bufs.cpu;
   /* Texel buffers come after the images, which require two buffers per image. */
   unsigned image_buf_offset = image_count * 2;
   emit_texbuf_attribs(ctx, type, attr_array + image_count, image_buf_offset);
   emit_texbuf_bufs(ctx, type, attrib_bufs + image_buf_offset);

   /* We need an empty attrib buf to stop the prefetching on Bifrost */
   pan_pack(&attrib_bufs[buf_count - 1], ATTRIBUTE_BUFFER, cfg)
      ;

   /* Ensure any shader read attributes that are not bound behave properly */
   for (unsigned i = bound_attrib_count; i < attrib_array_size; ++i) {
      pan_pack(&attr_array[i], ATTRIBUTE, cfg)
         cfg.format = MALI_PACK_FMT(CONSTANT, 0000, L);
   }
#endif

   *buffers = bufs.gpu;
   return attribs.gpu;
}

static uint64_t
panfrost_emit_vertex_data(struct panfrost_batch *batch, uint64_t *buffers)
{
   struct panfrost_context *ctx = batch->ctx;
   struct panfrost_vertex_state *so = ctx->vertex;
   struct panfrost_compiled_shader *vs = ctx->prog[MESA_SHADER_VERTEX];
   bool instanced = ctx->instance_count > 1;

   unsigned nr_texbuf;
#if PAN_ARCH >= 6
   /* For Bifrost, we can only output images if they are used in the shader to
    * ensure the offset for texel buffers is correct. Therefore, we check the
    * mask here and ensure we emit attribs if the shader changes. */
   uint64_t image_mask =
      ctx->image_mask[MESA_SHADER_VERTEX] & vs->info.images_used;
   nr_texbuf = BITSET_LAST_BIT(ctx->texture_buffer[MESA_SHADER_VERTEX].mask);
#else
   uint64_t image_mask = ctx->image_mask[MESA_SHADER_VERTEX];
   nr_texbuf = 0;
#endif
   unsigned nr_images = util_last_bit(image_mask);

   /* Worst case: everything is NPOT, which is only possible if instancing
    * is enabled. Otherwise single record is guaranteed. */
   unsigned attrib_bufs =
      instanced ? so->nr_bufs * 2 : ALIGN_POT(so->nr_bufs, 2);
   /* Images always use two buffer descriptors. */
   unsigned nr_bufs =
      attrib_bufs + (nr_images * 2) + nr_texbuf + (PAN_ARCH >= 6 ? 1 : 0);

   unsigned bound_attrib_count = so->num_elements + nr_images + nr_texbuf;
   unsigned attrib_array_size =
      MAX2(vs->info.attribute_count, bound_attrib_count);

   struct panfrost_compiled_shader *xfb =
      ctx->uncompiled[MESA_SHADER_VERTEX]->xfb;

   if (xfb)
      attrib_array_size = MAX2(attrib_array_size, xfb->info.attribute_count);

#if PAN_ARCH <= 5
   /* Midgard needs vertexid/instanceid handled specially */
   bool special_vbufs = attrib_array_size >= PAN_VERTEX_ID;

   if (special_vbufs)
      nr_bufs += 2;
#endif

   if (!nr_bufs) {
      *buffers = 0;
      return 0;
   }

   struct pan_ptr S =
      pan_pool_alloc_desc_array(&batch->pool.base, nr_bufs, ATTRIBUTE_BUFFER);
   struct pan_ptr T = pan_pool_alloc_desc_array(&batch->pool.base,
                                                attrib_array_size, ATTRIBUTE);

   struct mali_attribute_buffer_packed *bufs =
      (struct mali_attribute_buffer_packed *)S.cpu;

   struct mali_attribute_packed *out = (struct mali_attribute_packed *)T.cpu;

   unsigned attrib_to_buffer[PIPE_MAX_ATTRIBS] = {0};
   unsigned k = 0;

   for (unsigned i = 0; i < so->nr_bufs; ++i) {
      unsigned vbi = so->buffers[i].vbi;
      unsigned divisor = so->buffers[i].divisor;
      attrib_to_buffer[i] = k;

      if (!(ctx->vb_mask & (1 << vbi)))
         continue;

      struct pipe_vertex_buffer *buf = &ctx->vertex_buffers[vbi];
      struct panfrost_resource *rsrc;

      rsrc = pan_resource(buf->buffer.resource);
      if (!rsrc)
         continue;

      panfrost_batch_read_rsrc(batch, rsrc);

      /* Mask off lower bits, see offset fixup below */
      uint64_t raw_addr = rsrc->plane.base + buf->buffer_offset;
      uint64_t addr = raw_addr & ~63;

      /* Since we advanced the base pointer, we shrink the buffer
       * size, but add the offset we subtracted */
      unsigned size =
         rsrc->base.width0 + (raw_addr - addr) - buf->buffer_offset;

      /* When there is a divisor, the hardware-level divisor is
       * the product of the instance divisor and the padded count */
      unsigned stride = so->strides[vbi];
      unsigned hw_divisor = ctx->padded_count * divisor;

      if (ctx->instance_count <= 1) {
         /* Per-instance would be every attribute equal */
         if (divisor)
            stride = 0;

         pan_pack(bufs + k, ATTRIBUTE_BUFFER, cfg) {
            cfg.pointer = addr;
            cfg.stride = stride;
            cfg.size = size;
         }
      } else if (!divisor) {
         pan_pack(bufs + k, ATTRIBUTE_BUFFER, cfg) {
            cfg.type = MALI_ATTRIBUTE_TYPE_1D_MODULUS;
            cfg.pointer = addr;
            cfg.stride = stride;
            cfg.size = size;
            cfg.divisor = ctx->padded_count;
         }
      } else if (util_is_power_of_two_or_zero(hw_divisor)) {
         pan_pack(bufs + k, ATTRIBUTE_BUFFER, cfg) {
            cfg.type = MALI_ATTRIBUTE_TYPE_1D_POT_DIVISOR;
            cfg.pointer = addr;
            cfg.stride = stride;
            cfg.size = size;
            cfg.divisor_r = hw_divisor ? __builtin_ctz(hw_divisor) : 0;
         }

      } else {
         unsigned divisor_r = 0, divisor_e = 0;

         unsigned divisor_d =
            pan_compute_npot_divisor(hw_divisor, &divisor_r, &divisor_e);

         /* Records with continuations must be aligned */
         k = ALIGN_POT(k, 2);
         attrib_to_buffer[i] = k;

         pan_pack(bufs + k, ATTRIBUTE_BUFFER, cfg) {
            cfg.type = MALI_ATTRIBUTE_TYPE_1D_NPOT_DIVISOR;
            cfg.pointer = addr;
            cfg.stride = stride;
            cfg.size = size;

            cfg.divisor_r = divisor_r;
            cfg.divisor_e = divisor_e;
         }

         pan_cast_and_pack(&bufs[k + 1], ATTRIBUTE_BUFFER_CONTINUATION_NPOT,
                           cfg) {
            cfg.divisor_numerator = divisor_d;
            cfg.divisor = divisor;
         }

         ++k;
      }

      ++k;
   }

#if PAN_ARCH <= 5
   /* Add special gl_VertexID/gl_InstanceID buffers */
   if (special_vbufs) {
      pan_vertex_id(ctx->padded_count,
                    (struct mali_attribute_vertex_id_packed *)&bufs[k],
                    ctx->instance_count > 1);

      pan_pack(out + PAN_VERTEX_ID, ATTRIBUTE, cfg) {
         cfg.buffer_index = k++;
         cfg.format = so->formats[PAN_VERTEX_ID];
      }

      pan_instance_id(ctx->padded_count,
                      (struct mali_attribute_instance_id_packed *)&bufs[k],
                      ctx->instance_count > 1);

      pan_pack(out + PAN_INSTANCE_ID, ATTRIBUTE, cfg) {
         cfg.buffer_index = k++;
         cfg.format = so->formats[PAN_INSTANCE_ID];
      }
   }
#endif

   if (nr_images) {
      k = ALIGN_POT(k, 2);
      emit_image_attribs(ctx, MESA_SHADER_VERTEX, out + so->num_elements,
                         image_mask, k);
      emit_image_bufs(batch, MESA_SHADER_VERTEX, bufs + k, image_mask);
      k += (nr_images * 2);
   }

#if PAN_ARCH >= 6
   if (nr_texbuf) {
      emit_texbuf_attribs(ctx, MESA_SHADER_VERTEX,
                          out + so->num_elements + nr_images, k);
      emit_texbuf_bufs(ctx, MESA_SHADER_VERTEX, bufs + k);
      k += nr_texbuf;
   }

   /* We need an empty attrib buf to stop the prefetching on Bifrost */
   pan_pack(&bufs[k], ATTRIBUTE_BUFFER, cfg)
      ;

   /* Ensure any shader read attributes that are not bound behave properly */
   for (unsigned i = bound_attrib_count; i < attrib_array_size; ++i) {
      pan_pack(out + i, ATTRIBUTE, cfg)
         cfg.format = MALI_PACK_FMT(CONSTANT, 0000, L);
   }
#endif

   /* Attribute addresses require 64-byte alignment, so let:
    *
    *      base' = base & ~63 = base - (base & 63)
    *      offset' = offset + (base & 63)
    *
    * Since base' + offset' = base + offset, these are equivalent
    * addressing modes and now base is 64 aligned.
    */

   /* While these are usually equal, they are not required to be. In some
    * cases, u_blitter passes too high a value for num_elements.
    */
   assert(vs->info.attributes_read_count <= so->num_elements);

   for (unsigned i = 0; i < vs->info.attributes_read_count; ++i) {
      unsigned vbi = so->pipe[i].vertex_buffer_index;
      struct pipe_vertex_buffer *buf = &ctx->vertex_buffers[vbi];

      /* BOs are aligned; just fixup for buffer_offset */
      signed src_offset = so->pipe[i].src_offset;
      src_offset += (buf->buffer_offset & 63);

      /* Base instance offset */
      if (ctx->base_instance && so->pipe[i].instance_divisor) {
         src_offset += (ctx->base_instance * so->pipe[i].src_stride) /
                       so->pipe[i].instance_divisor;
      }

      /* Also, somewhat obscurely per-instance data needs to be
       * offset in response to a delayed start in an indexed draw */

      if (so->pipe[i].instance_divisor && ctx->instance_count > 1)
         src_offset -= so->pipe[i].src_stride * ctx->offset_start;

      pan_pack(out + i, ATTRIBUTE, cfg) {
         cfg.buffer_index = attrib_to_buffer[so->element_buffer[i]];
         cfg.format = so->formats[i];
         cfg.offset = src_offset;
      }
   }

   *buffers = S.gpu;
   return T.gpu;
}

static uint64_t
panfrost_bi_emit_varyings_buffer(
      struct panfrost_batch *batch,
      struct mali_attribute_buffer_packed *slot,
      unsigned stride, unsigned count)
{
   unsigned size = stride * count;
   uint64_t ptr =
      pan_pool_alloc_aligned(&batch->invisible_pool.base, size, 64).gpu;

   pan_pack(slot, ATTRIBUTE_BUFFER, cfg) {
      cfg.stride = stride;
      cfg.size = size;
      cfg.pointer = ptr;
   }

   return ptr;
}

/* Given a varying, figure out which index it corresponds to */

static inline unsigned
pan_varying_index(unsigned present, enum pan_special_varying v)
{
   return util_bitcount(present & BITFIELD_MASK(v));
}

/* Determines which varying buffers are required */

static inline unsigned
panfrost_bi_varying_present(const struct panfrost_device *dev,
                    const struct panfrost_compiled_shader *producer,
                    const struct panfrost_compiled_shader *consumer,
                    uint16_t point_coord_mask)
{
   /* At the moment we always emit general and position buffers. Not
    * strictly necessary but usually harmless */

   unsigned present =
      BITFIELD_BIT(PAN_VARY_GENERAL) | BITFIELD_BIT(PAN_VARY_POSITION);

   const struct pan_shader_info *prod_info = &producer->info;

   /* Enable special buffers by the shader info */

   if (prod_info->vs.writes_point_size)
      present |= BITFIELD_BIT(PAN_VARY_PSIZ);

#if PAN_ARCH <= 5
   /* On Midgard, these exist as real varyings. Later architectures use
    * LD_VAR_SPECIAL reads instead. */
   const struct pan_shader_info *cons_info = &consumer->info;

   if (cons_info->fs.reads_point_coord)
      present |= BITFIELD_BIT(PAN_VARY_PNTCOORD);

   if (cons_info->fs.reads_face)
      present |= BITFIELD_BIT(PAN_VARY_FACE);

   if (cons_info->fs.reads_frag_coord)
      present |= BITFIELD_BIT(PAN_VARY_FRAGCOORD);

   /* Also, if we have a point sprite, we need a point coord buffer */

   const struct pan_varying_layout *layout = &consumer->info.varyings.formats;
   for (unsigned i = 0; i < layout->count; i++) {
      const struct pan_varying_slot *slot =
         pan_varying_layout_slot_at(layout, i);
      if (!slot) continue;
      gl_varying_slot loc = slot->location;

      if (util_varying_is_point_coord(loc, point_coord_mask))
         present |= BITFIELD_BIT(PAN_VARY_PNTCOORD);
   }
#endif

   return present;
}

/* Emitters for varying records */

static void
pan_emit_vary(const struct panfrost_device *dev,
              struct mali_attribute_packed *out, unsigned buffer_index,
              mali_pixel_format format, unsigned offset)
{
   pan_pack(out, ATTRIBUTE, cfg) {
      cfg.buffer_index = buffer_index;
      cfg.offset_enable = (PAN_ARCH <= 5);
      cfg.format = format;
      cfg.offset = offset;
   }
}

/* Special records */

/* clang-format off */
static const struct {
   unsigned components;
   enum mali_format format;
} pan_varying_formats[PAN_VARY_MAX] = {
   [PAN_VARY_POSITION]  = { 4, MALI_SNAP_4   },
   [PAN_VARY_PSIZ]      = { 1, MALI_R16F     },
   [PAN_VARY_PNTCOORD]  = { 4, MALI_RGBA32F  },
   [PAN_VARY_FACE]      = { 1, MALI_R32I     },
   [PAN_VARY_FRAGCOORD] = { 4, MALI_RGBA32F  },
};
/* clang-format on */

static mali_pixel_format
pan_special_format(const struct panfrost_device *dev,
                   enum pan_special_varying buf)
{
   assert(buf < PAN_VARY_MAX);
   mali_pixel_format format = (pan_varying_formats[buf].format << 12);

#if PAN_ARCH <= 6
   unsigned nr = pan_varying_formats[buf].components;
   format |= pan_get_default_swizzle(nr);
#endif

   return format;
}

static void
pan_emit_vary_special(const struct panfrost_device *dev,
                      struct mali_attribute_packed *out, unsigned present,
                      enum pan_special_varying buf)
{
   pan_emit_vary(dev, out, pan_varying_index(present, buf),
                 pan_special_format(dev, buf), 0);
}

/* Negative indicates a varying is not found */

static signed
pan_find_vary(const struct pan_shader_varying *vary, unsigned vary_count,
              unsigned loc)
{
   for (unsigned i = 0; i < vary_count; ++i) {
      if (vary[i].location == loc)
         return i;
   }

   return -1;
}

/* Emitter for a single varying (attribute) descriptor */

static void
panfrost_bi_emit_varying(const struct panfrost_device *dev,
                         struct mali_attribute_packed *out,
                         gl_varying_slot loc,
                         enum pipe_format pipe_format, unsigned present,
                         uint16_t point_sprite_mask, unsigned offset,
                         enum pan_special_varying pos_varying)
{
   /* Note: varying.format != pipe_format in some obscure cases due to a
    * limitation of the NIR linker. This should be fixed in the future to
    * eliminate the additional lookups. See:
    * dEQP-GLES3.functional.shaders.conditionals.if.sequence_statements_vertex
    */
   mali_pixel_format format =
      GENX(pan_format_from_pipe_format)(pipe_format)->hw;

   if (util_varying_is_point_coord(loc, point_sprite_mask)) {
      pan_emit_vary_special(dev, out, present, PAN_VARY_PNTCOORD);
   } else if (loc == VARYING_SLOT_POS) {
      pan_emit_vary_special(dev, out, present, pos_varying);
   } else if (loc == VARYING_SLOT_PSIZ) {
      pan_emit_vary_special(dev, out, present, PAN_VARY_PSIZ);
   } else if (loc == VARYING_SLOT_FACE) {
      pan_emit_vary_special(dev, out, present, PAN_VARY_FACE);
   } else if (pipe_format == PIPE_FORMAT_NONE) {
      pan_emit_vary(dev, out, 0, (MALI_CONSTANT << 12), 0);
   } else {
      STATIC_ASSERT(PAN_VARY_GENERAL == 0);
      pan_emit_vary(dev, out, 0, format, offset);
   }
}

/* Links varyings and uploads ATTRIBUTE descriptors. Can execute at link time,
 * rather than draw time (under good conditions). */

static void
panfrost_bi_emit_varying_descs(struct panfrost_pool *pool,
                               struct panfrost_compiled_shader *producer,
                               struct panfrost_compiled_shader *consumer,
                               uint16_t point_coord_mask, struct pan_linkage *out)
{
   assert(producer->info.stage == MESA_SHADER_VERTEX);
   assert(consumer->info.stage == MESA_SHADER_FRAGMENT);
   struct panfrost_device *dev = pool->dev;

   bool loc_matched[VARYING_SLOT_MAX] = {false};

   /* Offsets within the general varying buffer, indexed by location */
   const struct pan_varying_layout *vs_layout = &producer->info.varyings.formats;
   /* These do not contain any layout, but contain the format */
   const struct pan_varying_layout *fs_layout = &consumer->info.varyings.formats;

   pan_varying_layout_require_layout(vs_layout);
   pan_varying_layout_require_format(fs_layout);

   const unsigned vs_count = vs_layout->count;
   const unsigned fs_count = fs_layout->count;

   /* Allocate enough descriptors for both shader stages */
   struct pan_ptr T = pan_pool_alloc_desc_array(
      &pool->base, vs_count + fs_count, ATTRIBUTE);

   /* Take a reference if we're being put on the CSO */
   if (!pool->owned) {
      out->bo = pool->transient_bo;
      panfrost_bo_reference(out->bo);
   }

   struct mali_attribute_packed *descs = T.cpu;
   out->producer = vs_count ? T.gpu : 0;
   out->consumer = fs_count ? T.gpu + (pan_size(ATTRIBUTE) * vs_count) : 0;

   /* Count the required buffers */
   out->present = panfrost_bi_varying_present(
      dev, producer, consumer, point_coord_mask);

   out->stride = vs_layout->generic_size_B;

   for (unsigned i = 0; i < fs_count; i++) {
      const struct pan_varying_slot *fs_slot =
         pan_varying_layout_slot_at(fs_layout, i);
      if (!fs_slot)
         continue;

      unsigned offset = 0;
      enum pipe_format format = PIPE_FORMAT_NONE;

      const struct pan_varying_slot *vs_slot =
         pan_varying_layout_find_slot(vs_layout, fs_slot->location);

      if (vs_slot) {
         offset = vs_slot->offset;
         /* Trust the bit-size from VS */
         nir_alu_type base_type = nir_alu_type_get_base_type(fs_slot->alu_type);
         nir_alu_type bit_size = nir_alu_type_get_type_size(vs_slot->alu_type);
         if (vs_slot->section == PAN_VARYING_SECTION_GENERIC)
            format = pan_varying_format(base_type | bit_size, vs_slot->ncomps);

         loc_matched[fs_slot->location] = true;
      }

      panfrost_bi_emit_varying(
         dev, descs + vs_count + i, fs_slot->location, format, out->present,
         point_coord_mask, offset, PAN_VARY_FRAGCOORD);
   }

   /* Now just write the computed formats and offsets in the right order */
   for (unsigned i = 0; i < vs_count; ++i) {
      const struct pan_varying_slot *slot =
         pan_varying_layout_slot_at(vs_layout, i);
      if (!slot)
         continue;
      enum pipe_format format = PIPE_FORMAT_NONE;
      if (loc_matched[slot->location] && slot->section == PAN_VARYING_SECTION_GENERIC)
         format = pan_varying_format(slot->alu_type, slot->ncomps);

      panfrost_bi_emit_varying(
         dev, descs + i, slot->location, format, out->present,
         0, slot->offset, PAN_VARY_POSITION);
   }
}

#if PAN_ARCH <= 5
static void
panfrost_mid_emit_special_input(struct mali_attribute_buffer_packed *out,
                                unsigned present, enum pan_special_varying v,
                                unsigned special)
{
   if (present & BITFIELD_BIT(v)) {
      unsigned idx = pan_varying_index(present, v);

      pan_pack(out + idx, ATTRIBUTE_BUFFER, cfg) {
         cfg.special = special;
         cfg.type = 0;
      }
   }
}
#endif

static void
panfrost_bi_emit_varying_descriptor(struct panfrost_batch *batch,
                                    unsigned vertex_count,
                                    bool point_coord_replace)
{
   struct panfrost_context *ctx = batch->ctx;
   struct panfrost_compiled_shader *vs = ctx->prog[MESA_SHADER_VERTEX];
   struct panfrost_compiled_shader *fs = ctx->prog[MESA_SHADER_FRAGMENT];

   uint16_t point_coord_mask = 0;

   memset(&batch->varyings, 0, sizeof(batch->varyings));

#if PAN_ARCH <= 5
   struct pipe_rasterizer_state *rast = &ctx->rasterizer->base;

   /* Point sprites are lowered on Bifrost and newer */
   if (point_coord_replace)
      point_coord_mask = ctx->rasterizer->base.sprite_coord_enable;
#endif

   /* In good conditions, we only need to link varyings once */
   bool prelink =
      (point_coord_mask == 0) && !vs->info.separable && !fs->info.separable;

   /* Try to reduce copies */
   struct pan_linkage _linkage;
   struct pan_linkage *linkage = prelink ? &vs->linkage : &_linkage;

   /* Emit ATTRIBUTE descriptors if needed */
   if (!prelink || vs->linkage.bo == NULL) {
      struct panfrost_pool *pool = prelink ? &ctx->descs : &batch->pool;

      panfrost_bi_emit_varying_descs(pool, vs, fs, point_coord_mask, linkage);
   }

   unsigned present = linkage->present, stride = linkage->stride;
   unsigned count = util_bitcount(present);
   struct pan_ptr T =
      pan_pool_alloc_desc_array(&batch->pool.base, count + 1, ATTRIBUTE_BUFFER);

   if (!T.cpu) {
      mesa_loge("panfrost_emit_varying_descriptor failed");
      return;
   }

   struct mali_attribute_buffer_packed *varyings =
      (struct mali_attribute_buffer_packed *)T.cpu;

   batch->varyings.nr_bufs = count;

#if PAN_ARCH >= 6
   /* Suppress prefetch on Bifrost */
   memset(varyings + count, 0, sizeof(*varyings));
#endif

   if (stride) {
      panfrost_bi_emit_varyings_buffer(
         batch, &varyings[pan_varying_index(present, PAN_VARY_GENERAL)], stride,
         vertex_count);
   } else {
      /* The indirect draw code reads the stride field, make sure
       * that it is initialised */
      memset(varyings + pan_varying_index(present, PAN_VARY_GENERAL), 0,
             sizeof(*varyings));
   }

   /* fp32 vec4 gl_Position */
   batch->varyings.pos = panfrost_bi_emit_varyings_buffer(
      batch, &varyings[pan_varying_index(present, PAN_VARY_POSITION)],
      sizeof(float) * 4, vertex_count);

   if (present & BITFIELD_BIT(PAN_VARY_PSIZ)) {
      batch->varyings.psiz = panfrost_bi_emit_varyings_buffer(
         batch, &varyings[pan_varying_index(present, PAN_VARY_PSIZ)], 2,
         vertex_count);
   }

#if PAN_ARCH <= 5
   panfrost_mid_emit_special_input(
      varyings, present, PAN_VARY_PNTCOORD,
      (rast->sprite_coord_mode == PIPE_SPRITE_COORD_LOWER_LEFT)
         ? MALI_ATTRIBUTE_SPECIAL_POINT_COORD_MAX_Y
         : MALI_ATTRIBUTE_SPECIAL_POINT_COORD_MIN_Y);
   panfrost_mid_emit_special_input(varyings, present, PAN_VARY_FACE,
                                   MALI_ATTRIBUTE_SPECIAL_FRONT_FACING);
   panfrost_mid_emit_special_input(varyings, present, PAN_VARY_FRAGCOORD,
                                   MALI_ATTRIBUTE_SPECIAL_FRAG_COORD);
#endif

   batch->varyings.bufs = T.gpu;
   batch->varyings.vs = linkage->producer;
   batch->varyings.fs = linkage->consumer;
}
#endif

static struct pan_tls_info
get_tls_info(struct panfrost_device *dev, struct panfrost_batch *batch)
{
   struct panfrost_bo *tls_bo = NULL;
   if (batch->stack_size) {
      tls_bo = panfrost_batch_get_scratchpad(
         batch, batch->stack_size, dev->thread_tls_alloc, dev->core_id_range);
      if (!tls_bo)
         mesa_loge("failed to allocate scratch-pad memory for stack");
   }

   return (struct pan_tls_info){
      .tls =
         {
            .ptr = tls_bo ? tls_bo->ptr.gpu : 0,
            .size = batch->stack_size,
         },
   };
}

static void
emit_tls(struct panfrost_batch *batch)
{
   struct panfrost_device *dev = pan_device(batch->ctx->base.screen);

   /* Emitted with the FB descriptor on Midgard. */
   if (PAN_ARCH <= 5 && batch->framebuffer.gpu)
      return;

   struct pan_tls_info tls = get_tls_info(dev, batch);

   assert(batch->tls.cpu);
   GENX(pan_emit_tls)(&tls, batch->tls.cpu);
}

static void
emit_fbd(struct panfrost_batch *batch, struct pan_fb_info *fb)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_CMDSTREAM);

   struct panfrost_device *dev = pan_device(batch->ctx->base.screen);

   struct pan_tls_info tls = get_tls_info(dev, batch);

#if PAN_ARCH >= 6
   fb->sample_positions =
      dev->sample_positions->ptr.gpu +
      pan_sample_positions_offset(pan_sample_pattern(fb->nr_samples));
#endif

   JOBX(emit_fbds)(batch, fb, &tls);
}

/* Mark a surface as written */

static void
panfrost_initialize_surface(struct panfrost_batch *batch,
                            struct pipe_surface *surf)
{
   if (surf->texture) {
      struct panfrost_resource *rsrc = pan_resource(surf->texture);
      BITSET_SET(rsrc->valid.data, surf->level);
      if (rsrc->separate_stencil)
         BITSET_SET(rsrc->separate_stencil->valid.data, surf->level);
      if (rsrc->shadow_image)
         BITSET_SET(rsrc->shadow_image->valid.data, surf->level);
   }
}

/* Generate a fragment job. This should be called once per frame. (Usually,
 * this corresponds to eglSwapBuffers or one of glFlush, glFinish)
 */
static void
emit_fragment_job(struct panfrost_batch *batch, const struct pan_fb_info *pfb)
{
   /* Mark the affected buffers as initialized, since we're writing to it.
    * Also, add the surfaces we're writing to to the batch */

   struct pipe_framebuffer_state *fb = &batch->key;

   for (unsigned i = 0; i < fb->nr_cbufs; ++i)
      panfrost_initialize_surface(batch, &fb->cbufs[i]);

   panfrost_initialize_surface(batch, &fb->zsbuf);

   /* The passed tile coords can be out of range in some cases, so we need
    * to clamp them to the framebuffer size to avoid a TILE_RANGE_FAULT.
    * Theoretically we also need to clamp the coordinates positive, but we
    * avoid that edge case as all four values are unsigned. Also,
    * theoretically we could clamp the minima, but if that has to happen
    * the asserts would fail anyway (since the maxima would get clamped
    * and then be smaller than the minima). An edge case of sorts occurs
    * when no scissors are added to draw, so by default min=~0 and max=0.
    * But that can't happen if any actual drawing occurs (beyond a
    * wallpaper reload), so this is again irrelevant in practice. */

   batch->maxx = MIN2(batch->maxx, fb->width);
   batch->maxy = MIN2(batch->maxy, fb->height);

   /* Rendering region must be at least 1x1; otherwise, there is nothing
    * to do and the whole job chain should have been discarded. */

   assert(batch->maxx > batch->minx);
   assert(batch->maxy > batch->miny);

   JOBX(emit_fragment_job)(batch, pfb);
}

/* Count generated primitives (when there is no geom/tess shaders) for
 * transform feedback */

static void
panfrost_statistics_record(struct panfrost_context *ctx,
                           const struct pipe_draw_info *info,
                           const struct pipe_draw_start_count_bias *draw)
{
   if (!ctx->active_queries)
      return;

#if PAN_ARCH == 9
   /* PATCH: with a geometry shader the input primitives are counted by
    * libpoly's pre-GS program (its counter covers the whole draw, including
    * every instance); without one the CPU counts them. A tessellated draw's
    * primitives are counted when its results are read back
    * (panfrost_tess_resolve). */
   if (ctx->uncompiled[MESA_SHADER_GEOMETRY])
      return;
#endif

   uint32_t prims = u_prims_for_vertices(info->mode, draw->count);
   ctx->prims_generated += prims;

   if (!ctx->streamout.num_targets)
      return;

   ctx->tf_prims_generated += prims;
   ctx->dirty |= PAN_DIRTY_SO;
}

static void
panfrost_update_streamout_offsets(struct panfrost_context *ctx)
{
   unsigned count =
      u_stream_outputs_for_vertices(ctx->active_prim, ctx->vertex_count);

   for (unsigned i = 0; i < ctx->streamout.num_targets; ++i) {
      if (!ctx->streamout.targets[i])
         continue;

      struct panfrost_streamout_target *so =
         pan_so_target(ctx->streamout.targets[i]);

      /* A capture that would overrun the bound buffer is truncated to whole
       * primitives (panfrost_xfb_capture_clamp does the same for the capture
       * job itself), so the counter the state tracker reports matches the
       * bytes actually written. */
      unsigned stride =
         ctx->uncompiled[MESA_SHADER_VERTEX]
            ? ctx->uncompiled[MESA_SHADER_VERTEX]->stream_output.stride[i] * 4
            : 0;
      uint64_t room = so->base.buffer_size - so->offset;
      unsigned count_here = count;

      if (stride && room < (uint64_t)count * stride) {
         count_here = room / stride;
         ctx->tf_overflowed = true;
      }

      so->offset += count_here;
   }
}

/* On Bifrost and older, the Renderer State Descriptor aggregates many pieces of
 * 3D state. In particular, it groups the fragment shader descriptor with
 * depth/stencil, blend, polygon offset, and multisampling state. These pieces
 * of state are dirty tracked independently for the benefit of newer GPUs that
 * separate the descriptors. FRAGMENT_RSD_DIRTY_MASK contains the list of 3D
 * dirty flags that trigger re-emits of the fragment RSD.
 *
 * Obscurely, occlusion queries are included. Occlusion query state is nominally
 * specified in the draw call descriptor, but must be considered when determing
 * early-Z state which is part of the RSD.
 */
#define FRAGMENT_RSD_DIRTY_MASK                                                \
   (PAN_DIRTY_ZS | PAN_DIRTY_BLEND | PAN_DIRTY_MSAA | PAN_DIRTY_RASTERIZER |   \
    PAN_DIRTY_OQ)

#if PAN_ARCH >= 9
static uint64_t
panfrost_val_emit_varying_descriptors(struct panfrost_batch *batch)
{
   /* PATCH: the layout of the hardware vertex shader, a geometry shader's
    * RAST program when one is bound. */
   struct panfrost_compiled_shader *vs = panfrost_hw_vs(batch->ctx);
   struct panfrost_compiled_shader *fs =
      batch->ctx->prog[MESA_SHADER_FRAGMENT];

   const struct pan_varying_layout *vs_layout = &vs->info.varyings.formats;
   const struct pan_varying_layout *fs_format = &fs->info.varyings.formats;
   pan_varying_layout_require_layout(vs_layout);
   pan_varying_layout_require_format(fs_format);

   const uint32_t fs_in_slots = fs_format->count;

   struct pan_ptr bufs =
      pan_pool_alloc_desc_array(&batch->pool.base, fs_in_slots, ATTRIBUTE);
   struct mali_attribute_packed *descs = bufs.cpu;

   batch->nr_varying_attribs[MESA_SHADER_FRAGMENT] = fs_in_slots;

   const bool fullscreen = batch->fullscreen_texcoord_buf != 0;

   for (uint32_t i = 0; i < fs_in_slots; i++) {
      const struct pan_varying_slot *fs_slot =
         pan_varying_layout_slot_at(fs_format, i);

      if (!fs_slot || fs_slot->section != PAN_VARYING_SECTION_GENERIC)
         continue;

      unsigned offset = 0;
      enum pipe_format format = PIPE_FORMAT_NONE;

      const struct pan_varying_slot *vs_slot =
         pan_varying_layout_find_slot(vs_layout, fs_slot->location);
      if (vs_slot) {
         offset = vs_slot->offset;
         /* Trust the bit-size from VS */
         nir_alu_type base_type = nir_alu_type_get_base_type(fs_slot->alu_type);
         nir_alu_type bit_size = nir_alu_type_get_type_size(vs_slot->alu_type);
         format = pan_varying_format(base_type | bit_size, vs_slot->ncomps);
      }

      pan_pack(&descs[i], ATTRIBUTE, cfg) {
         cfg.attribute_type = MALI_ATTRIBUTE_TYPE_VERTEX_PACKET;
         cfg.offset_enable = false;
         cfg.format = GENX(pan_format_from_pipe_format)(format)->hw;
         /* Fullscreen on CSF uses a const buffer, everything else uses HCBs. */
         cfg.table = fullscreen ? PAN_TABLE_ATTRIBUTE_BUFFER : 61;
         cfg.frequency = MALI_ATTRIBUTE_FREQUENCY_VERTEX;
         cfg.offset = 1024 + offset;
         /* On v12+, the hardware-controlled buffer is at index 1 for varyings.
          * Fullscreen texcoords are on index 0 of ATTR_BUF. */
         cfg.buffer_index = (PAN_ARCH >= 12 && !fullscreen) ? 1 : 0;
         cfg.attribute_stride = vs_layout->generic_size_B;
         cfg.packet_stride = vs_layout->generic_size_B + 16;
      }
   }

   return bufs.gpu;
}
#endif

static inline void
panfrost_update_shader_state(struct panfrost_batch *batch,
                             mesa_shader_stage st)
{
   struct panfrost_context *ctx = batch->ctx;
   struct panfrost_compiled_shader *ss = ctx->prog[st];

   bool frag = (st == MESA_SHADER_FRAGMENT);
   unsigned dirty_3d = ctx->dirty;
   unsigned dirty = ctx->dirty_shader[st];

   if (ss->info.has_shader_clk_instr)
      batch->need_job_req_cycle_count = true;

   if (dirty & (PAN_DIRTY_STAGE_TEXTURE | PAN_DIRTY_STAGE_SHADER)) {
      batch->textures[st] = panfrost_emit_texture_descriptors(batch, st);
   }

   if (dirty & PAN_DIRTY_STAGE_SAMPLER) {
      batch->samplers[st] = panfrost_emit_sampler_descriptors(batch, st);
   }

   /* On Bifrost and older, the fragment shader descriptor is fused
    * together with the renderer state; the combined renderer state
    * descriptor is emitted below. Otherwise, the shader descriptor is
    * standalone and is emitted here.
    */
   if ((dirty & PAN_DIRTY_STAGE_SHADER) && !((PAN_ARCH <= 7) && frag)) {
      batch->rsd[st] = panfrost_emit_compute_shader_meta(batch, st);
   }

#if PAN_ARCH >= 9
   if ((dirty & PAN_DIRTY_STAGE_SHADER) && frag)
      batch->attribs[st] = panfrost_val_emit_varying_descriptors(batch);

   if (dirty & PAN_DIRTY_STAGE_IMAGE) {
      batch->images[st] =
         ctx->image_mask[st] ? panfrost_emit_images(batch, st) : 0;
   }

   if (dirty & PAN_DIRTY_STAGE_SSBO)
      batch->ssbos[st] = panfrost_emit_ssbos(batch, st);
#endif

   if ((dirty & ss->dirty_shader) || (dirty_3d & ss->dirty_3d)) {
      batch->uniform_buffers[st] = panfrost_emit_const_buf(
         batch, st, &batch->nr_uniform_buffers[st], &batch->push_uniforms[st],
         &batch->nr_push_uniforms[st]);
   }

#if PAN_ARCH <= 7
   /* On Bifrost and older, if the fragment shader changes OR any renderer
    * state specified with the fragment shader, the whole renderer state
    * descriptor is dirtied and must be reemited.
    */
   if (frag && ((dirty & PAN_DIRTY_STAGE_SHADER) ||
                (dirty_3d & FRAGMENT_RSD_DIRTY_MASK))) {

      batch->rsd[st] = panfrost_emit_frag_shader_meta(batch);
   }

#if PAN_ARCH >= 6
   /* Bifrost needs to place texel buffers after the image attributes, so we
    * need to emit them if textures or the shader is dirty. */
   unsigned attribs_dirty_mask =
      PAN_DIRTY_STAGE_IMAGE | PAN_DIRTY_STAGE_TEXTURE | PAN_DIRTY_STAGE_SHADER;
#else
   unsigned attribs_dirty_mask = PAN_DIRTY_STAGE_IMAGE;
#endif
   /* Vertex shaders need to mix vertex data and image descriptors in the
    * attribute array. This is taken care of in panfrost_update_state_3d().
    */
   if (st != MESA_SHADER_VERTEX && (dirty & attribs_dirty_mask)) {
      batch->attribs[st] =
         panfrost_emit_image_texbuf_attribs(batch, &batch->attrib_bufs[st], st);
   }
#endif
}

static inline void
panfrost_update_state_3d(struct panfrost_batch *batch)
{
   struct panfrost_context *ctx = batch->ctx;
   unsigned dirty = ctx->dirty;

   if (dirty & PAN_DIRTY_TLS_SIZE)
      panfrost_batch_adjust_stack_size(batch);

   if (dirty & PAN_DIRTY_BLEND)
      panfrost_set_batch_masks_blend(batch);

   if (dirty & PAN_DIRTY_ZS)
      panfrost_set_batch_masks_zs(batch);

#if PAN_ARCH >= 9
   if ((dirty & (PAN_DIRTY_ZS | PAN_DIRTY_RASTERIZER)) ||
       (ctx->dirty_shader[MESA_SHADER_FRAGMENT] & PAN_DIRTY_STAGE_SHADER))
      batch->depth_stencil = panfrost_emit_depth_stencil(batch);

   if (dirty & PAN_DIRTY_BLEND)
      batch->blend = panfrost_emit_blend_valhall(batch);

   if (dirty & PAN_DIRTY_VERTEX) {
      batch->attribs[MESA_SHADER_VERTEX] = panfrost_emit_vertex_data(batch);

      batch->attrib_bufs[MESA_SHADER_VERTEX] =
         panfrost_emit_vertex_buffers(batch);
   }
#else
   /* Always re-emit vertex attributes, in midgard and bifrost they depend on
    * per-draw parameters (e.g. vertex_count, instancing, images and textures),
    * which are likely to change every draw, so don't bother trying to save an
    * attribute[_buffer] re-emission.
    */
   batch->attribs[MESA_SHADER_VERTEX] = panfrost_emit_vertex_data(
      batch, &batch->attrib_bufs[MESA_SHADER_VERTEX]);
#endif
}

static void
panfrost_launch_xfb(struct panfrost_batch *batch,
                    const struct pipe_draw_info *info, unsigned count)
{
   struct panfrost_context *ctx = batch->ctx;

   /* Nothing to do */
   if (batch->ctx->streamout.num_targets == 0)
      return;

   /* TODO: XFB with index buffers */
   // assert(info->index_size == 0);

   if (!u_trim_pipe_prim(info->mode, &count))
      return;

   perf_debug(batch->ctx, "Emulating transform feedback");

   struct panfrost_uncompiled_shader *vs_uncompiled =
      ctx->uncompiled[MESA_SHADER_VERTEX];

   /* PATCH: never capture past a bound stream. The capture job writes
    * (instance * count + vertex) * stride, so the clamp covers every instance
    * of the draw and rounds down to whole primitives: no primitive is written
    * partially, and the last primitive that does not fit entirely is not
    * written at all (the GL transform-feedback overflow rule). */
   {
      const struct pipe_stream_output_info *so = &vs_uncompiled->stream_output;
      const unsigned vpp = mesa_vertices_per_prim(info->mode);
      const unsigned fitted = panfrost_xfb_capture_clamp(ctx, so, count, vpp);

      if (fitted < count) {
         ctx->tf_overflowed = true;
         count = fitted;
         if (!count)
            return;
      }
   }

   struct panfrost_compiled_shader *vs = ctx->prog[MESA_SHADER_VERTEX];

   vs_uncompiled->xfb->stream_output = vs->stream_output;

   uint64_t saved_rsd = batch->rsd[MESA_SHADER_VERTEX];
   uint64_t saved_ubo = batch->uniform_buffers[MESA_SHADER_VERTEX];
   uint64_t saved_push = batch->push_uniforms[MESA_SHADER_VERTEX];
   unsigned saved_nr_push_uniforms =
      batch->nr_push_uniforms[MESA_SHADER_VERTEX];
   unsigned saved_nr_ubos =
      batch->nr_uniform_buffers[MESA_SHADER_VERTEX];

   ctx->uncompiled[MESA_SHADER_VERTEX] = NULL; /* should not be read */
   ctx->prog[MESA_SHADER_VERTEX] = vs_uncompiled->xfb;
   batch->rsd[MESA_SHADER_VERTEX] =
      panfrost_emit_compute_shader_meta(batch, MESA_SHADER_VERTEX);

   batch->uniform_buffers[MESA_SHADER_VERTEX] =
      panfrost_emit_const_buf(batch, MESA_SHADER_VERTEX,
                              &batch->nr_uniform_buffers[MESA_SHADER_VERTEX],
                              &batch->push_uniforms[MESA_SHADER_VERTEX],
                              &batch->nr_push_uniforms[MESA_SHADER_VERTEX]);

   JOBX(launch_xfb)(batch, info, count);
   batch->compute_count++;

   ctx->uncompiled[MESA_SHADER_VERTEX] = vs_uncompiled;
   ctx->prog[MESA_SHADER_VERTEX] = vs;
   batch->rsd[MESA_SHADER_VERTEX] = saved_rsd;
   batch->uniform_buffers[MESA_SHADER_VERTEX] = saved_ubo;
   batch->push_uniforms[MESA_SHADER_VERTEX] = saved_push;
   batch->nr_push_uniforms[MESA_SHADER_VERTEX] = saved_nr_push_uniforms;
   batch->nr_uniform_buffers[MESA_SHADER_VERTEX] = saved_nr_ubos;
}

/* PATCH: the primitive the tiler draws: a geometry shader's output primitive
 * when one is bound, else the tessellated primitive when tessellation is (the
 * index buffer the tessellator wrote covers domain points). */
static enum mesa_prim
panfrost_rast_prim(struct panfrost_context *ctx, enum mesa_prim prim)
{
   struct panfrost_uncompiled_shader *gs = ctx->uncompiled[MESA_SHADER_GEOMETRY];

   if (gs)
      return ((const struct poly_gs_info *)gs->gs.info)->mode;

   struct panfrost_uncompiled_shader *tes = ctx->uncompiled[MESA_SHADER_TESS_EVAL];
   if (tes) {
      if (tes->tess.point_mode)
         return MESA_PRIM_POINTS;
      if (tes->tess.prim == TESS_PRIMITIVE_ISOLINES)
         return MESA_PRIM_LINES;
      return MESA_PRIM_TRIANGLES;
   }

   return prim;
}

#if PAN_ARCH == 9
/*
 * PATCH: geometry shaders through libpoly (pan_shader.c), the direct-draw path
 * of PanVK's launch_gs_v9 on the same silicon. This half allocates the vertex
 * records, the geometry parameters and the output index buffer, fills in the
 * parameters and points the POLY sysvals at them; it runs before the stages'
 * state is emitted so their sysvals pick the pointers up. out_info and
 * out_draw become the rasterization draw over out_indices. Returns false when there is
 * nothing to draw.
 */
/* PATCH: primitive restart in front of a geometry shader. libpoly assembles
 * the GS input primitives straight from the index buffer and ignores restart
 * indices, so an indexed strip with restarts gave the GS wrong primitives and
 * primitive IDs (dEQP geometry_shading.basic.primitive_id_in_restarted). The
 * fix is what PanVK's unroll_restart_v9 does with panlib_unroll_restart: turn
 * the strip into a decomposed list without restarts first, one primitive
 * stream running across the segments so gl_PrimitiveIDIn keeps counting
 * (splitting into several draws would restart it). The GPU kernel is not
 * needed here: GL's index data is CPU-visible, so the rewrite happens on the
 * host and lands in the batch pool. */
static bool
panfrost_gs_unroll_restart(struct panfrost_batch *batch,
                           const struct pipe_draw_info *info,
                           const struct pipe_draw_start_count_bias *draw,
                           enum mesa_prim *out_mode, unsigned *out_count,
                           uint64_t *out_indices)
{
   struct panfrost_context *ctx = batch->ctx;
   const enum mesa_prim mode = info->mode;
   const enum mesa_prim decomp = u_decomposed_prim(mode);
   const unsigned per_prim = mesa_vertices_per_prim(decomp);
   const unsigned isz = info->index_size;
   const unsigned restart = info->restart_index;
   const bool flatshade_first = ctx->rasterizer->base.flatshade_first;

   if (!isz || !info->primitive_restart || !per_prim)
      return false;

   struct pipe_transfer *transfer = NULL;
   const void *map;
   if (info->has_user_indices) {
      map = (const uint8_t *)info->index.user + draw->start * isz;
   } else {
      map = pipe_buffer_map_range(&ctx->base, info->index.resource,
                                  (unsigned)(draw->start * isz),
                                  (unsigned)(draw->count * isz), PIPE_MAP_READ,
                                  &transfer);
      if (!map)
         return false;
   }

   const unsigned count = draw->count;
   /* The rewritten draw is a list without restarts: each segment decomposes
    * into at most the primitives the whole vertex count yields. */
   const unsigned max_indices =
      u_decomposed_prims_for_vertices(mode, count) * per_prim;
   struct pan_ptr out = pan_pool_alloc_aligned(
      &batch->pool.base, (size_t)MAX2(max_indices * isz, isz), isz);
   if (!out.cpu) {
      if (transfer)
         pipe_buffer_unmap(&ctx->base, transfer);
      return false;
   }

   unsigned n_out = 0;
   unsigned start = 0;
   for (unsigned i = 0; i <= count; i++) {
      bool cut = i == count;
      if (!cut) {
         uint32_t v = isz == 1   ? ((const uint8_t *)map)[i]
                      : isz == 2 ? ((const uint16_t *)map)[i]
                                 : ((const uint32_t *)map)[i];
         cut = v == restart;
      }
      if (!cut)
         continue;

      const unsigned subcount = i - start;
      /* A restart ends a line loop: the segments between restarts are line
       * strips, not closed loops (GL 4.6 10.1.2). */
      const enum mesa_prim seg_mode =
         mode == MESA_PRIM_LINE_LOOP ? MESA_PRIM_LINE_STRIP : mode;
      const unsigned subprims =
         u_decomposed_prims_for_vertices(seg_mode, subcount);
      for (unsigned p_ = 0; p_ < subprims; p_++) {
         for (unsigned vtx = 0; vtx < per_prim; vtx++) {
            unsigned id = poly_vertex_id_for_topology(
               seg_mode, flatshade_first, p_, vtx, subprims);
            unsigned seg_idx = start + id;
            uint32_t v = isz == 1   ? ((const uint8_t *)map)[seg_idx]
                         : isz == 2 ? ((const uint16_t *)map)[seg_idx]
                                    : ((const uint32_t *)map)[seg_idx];
            unsigned dst = n_out + p_ * per_prim + vtx;
            if (isz == 1)
               ((uint8_t *)out.cpu)[dst] = v;
            else if (isz == 2)
               ((uint16_t *)out.cpu)[dst] = v;
            else
               ((uint32_t *)out.cpu)[dst] = v;
         }
      }
      n_out += subprims * per_prim;
      start = i + 1;
   }

   if (transfer)
      pipe_buffer_unmap(&ctx->base, transfer);

   *out_mode = decomp;
   *out_count = n_out;
   *out_indices = out.gpu;
   return true;
}

static bool
panfrost_prepare_gs(struct panfrost_batch *batch,
                    const struct pipe_draw_info *info,
                    const struct pipe_draw_start_count_bias *draw,
                    struct pipe_draw_info *out_info,
                    struct pipe_draw_start_count_bias *out_draw,
                    uint64_t *out_indices,
                    struct pipe_draw_start_count_bias *out_in_draw,
                    enum mesa_prim *out_in_mode)
{
   struct panfrost_context *ctx = batch->ctx;
   const struct panfrost_uncompiled_shader *vs =
      ctx->uncompiled[MESA_SHADER_VERTEX];
   const struct panfrost_uncompiled_shader *gs =
      ctx->uncompiled[MESA_SHADER_GEOMETRY];
   const struct poly_gs_info *gsi = gs->gs.info;
   enum mesa_prim in_prim = info->mode;

   /* PATCH: primitive restart in front of a geometry shader is unrolled into
    * a decomposed list by the CPU (panfrost_gs_unroll_restart above). The
    * unrolled indices and draw replace the caller's for everything below. */
   struct pipe_draw_start_count_bias unrolled_draw = *draw;
   uint64_t unrolled_indices = 0;
   if (panfrost_gs_unroll_restart(batch, info, draw, &in_prim,
                                  &unrolled_draw.count, &unrolled_indices)) {
      draw = &unrolled_draw;
      batch->indices = unrolled_indices;
   }
   *out_in_draw = *draw;
   *out_in_mode = in_prim;

   if (!u_decomposed_prims_for_vertices(in_prim, draw->count))
      return false;

   /* The vertex records: written by the software vertex shader at the layout
    * of these outputs (panfrost_lower_sw_vs), read by MAIN and RAST. */
   const uint32_t one[3] = {1, 1, 1};
   const uint64_t vs_outputs = vs->nir->info.outputs_written;
   struct poly_vertex_params vp;
   poly_vertex_params_init(&vp, vs_outputs, one);

   if (info->index_size) {
      /* panfrost_draw_get_vertex_count put the draw's first index here. */
      vp.index_buffer = batch->indices;
      vp.index_size_B = info->index_size;
      vp.index_buffer_range_el = draw->count;
   }

   poly_vertex_params_set_draw(&vp, draw->count, info->instance_count);

   const uint64_t records_size =
      poly_tcs_in_size(draw->count * info->instance_count, vs_outputs);
   struct pan_ptr records =
      pan_pool_alloc_aligned(&batch->pool.base, MAX2(records_size, 16), 16);
   if (!records.cpu)
      return false;
   vp.output_buffer = records.gpu;

   /* The vertex parameters, then the instance divisor of every vertex
    * element (0 = per vertex) for panfrost_lower_sw_vs_input. */
   struct pan_ptr vp_ptr = pan_pool_alloc_aligned(
      &batch->pool.base, sizeof(vp) + 4 * PIPE_MAX_ATTRIBS, 8);
   if (!vp_ptr.cpu)
      return false;
   memcpy(vp_ptr.cpu, &vp, sizeof(vp));
   uint32_t *divisors = (uint32_t *)((uint8_t *)vp_ptr.cpu + sizeof(vp));
   for (unsigned i = 0; i < PIPE_MAX_ATTRIBS; i++)
      divisors[i] = i < ctx->vertex->num_elements
                       ? ctx->vertex->pipe[i].instance_divisor
                       : 0;
   const uint64_t vp_gpu = vp_ptr.gpu;

   /* The geometry parameters, then the provoking-vertex word and the sink. */
   const size_t gp_size =
      sizeof(struct poly_geometry_params) + PAN_POLY_GP_EXTRA_SIZE;
   struct pan_ptr gp_ptr = pan_pool_alloc_aligned(&batch->pool.base, gp_size, 16);
   if (!gp_ptr.cpu)
      return false;
   memset(gp_ptr.cpu, 0, gp_size);

   const uint64_t extra = gp_ptr.gpu + sizeof(struct poly_geometry_params);
   const uint64_t sink = extra + PAN_POLY_GP_STATS;

   /* PATCH: transform feedback from the geometry shader (session 37). The
    * pre-GS program (PRE) reads the bound streams' base addresses, sizes and
    * byte offsets, clamps the capture to what fits (whole output primitives,
    * the GL overflow rule) and bumps the per-stream captured-primitive
    * counters, which panfrost_gs_resolve() folds into the CPU state. Without
    * bound targets everything stays at the scratch sink. The capture job only
    * exists when libpoly's lowering built its capture stores (so->gs.xfb). */
   const bool gs_xfb = gs->gs.xfb && gs->gs.xfb_cs && gs->gs.xfb_cs->bin.gpu &&
                       ctx->streamout.num_targets;

   struct poly_geometry_params params;
   poly_geometry_params_init(&params, in_prim, one);
   params.flat_outputs = 0;
   for (unsigned i = 0; i < POLY_MAX_SO_BUFFERS; ++i) {
      params.xfb_offs_ptrs[i] = sink;
      params.xfb_base_original[i] = sink;
      params.xfb_size[i] = 0;
   }
   if (gs_xfb) {
      for (unsigned i = 0; i < MIN2(POLY_MAX_SO_BUFFERS,
                                    ctx->streamout.num_targets); ++i) {
         struct pipe_stream_output_target *target =
            ctx->streamout.targets[i];
         if (!target)
            continue;

         /* PRE reads the current byte offset through this pointer and
          * advances it by what the capture wrote; the word lives in the batch
          * pool, zeroed (panfrost_gs_resolve reads the CPU's copy back from
          * the readback slot, not this one). */
         struct pan_ptr off = pan_pool_alloc_aligned(&batch->pool.base, 16, 4);
         if (!off.cpu)
            return false;
         memset(off.cpu, 0, 16);
         *(uint32_t *)off.cpu =
            pan_so_target(target)->offset *
            (gs->stream_output.stride[i] * 4);
         params.xfb_offs_ptrs[i] = off.gpu;

         params.xfb_base_original[i] =
            pan_resource(target->buffer)->plane.base + target->buffer_offset;
         params.xfb_size[i] = target->buffer_size;
      }
   }
   for (unsigned i = 0; i < POLY_MAX_VERTEX_STREAMS; ++i) {
      params.xfb_prims_generated_counter[i] = sink + 32;
      params.prims_generated_counter[i] = sink + 40;
      params.xfb_overflow[i] = sink + 48;
   }
   params.xfb_any_overflow = sink + 56;
   params.count_buffer_stride = gsi->count_words * 4;

   /* PATCH: the primitives-generated counters are GPU-written by libpoly's
    * pre-GS program. With a primitive query running, send them to this draw's
    * CPU-visible readback slot so panfrost_gs_resolve() can add them to
    * ctx->prims_generated; otherwise the scratch sink. Each stream has its own
    * word (poly_pre_gs bumps prims_generated_counter[i]). */
   if ((ctx->active_queries && ctx->gs_rb.prim_queries) || gs_xfb) {
      uint64_t slot;
      if (panfrost_gs_rb_alloc(ctx, batch,
                               ctx->active_queries && ctx->gs_rb.prim_queries,
                               gs_xfb,
                               mesa_vertices_per_prim(gsi->mode), &slot)) {
         for (unsigned i = 0; i < POLY_MAX_VERTEX_STREAMS; ++i)
            params.prims_generated_counter[i] = slot + 4 * i;
         if (gs_xfb) {
            for (unsigned i = 0; i < POLY_MAX_VERTEX_STREAMS; ++i)
               params.xfb_prims_generated_counter[i] =
                  slot + PAN_GS_RB_XFB_PRIMS + 4 * i;
            for (unsigned i = 0; i < POLY_MAX_VERTEX_STREAMS; ++i)
               params.xfb_overflow[i] = slot + PAN_GS_RB_OVERFLOW + 4 * i;
            params.xfb_any_overflow =
               slot + PAN_GS_RB_OVERFLOW + 4 * POLY_MAX_VERTEX_STREAMS;
         }
      }
   }

   poly_geometry_params_set_draw(&params, in_prim, gsi->shape,
                                 gsi->max_indices, draw->count,
                                 info->instance_count);

   if (params.count_buffer_stride) {
      /* MAIN, COUNT and the prefix sum share the count buffer. The capture
       * needs the whole per-primitive counts, prefix-summed: one entry per
       * input primitive. */
      const size_t cb_size =
         gsi->prefix_sum
            ? (size_t)params.input_primitives * params.count_buffer_stride
            : 16;
      struct pan_ptr cb =
         pan_pool_alloc_aligned(&batch->pool.base, MAX2(cb_size, 16), 16);
      if (!cb.cpu)
         return false;
      memset(cb.cpu, 0, MAX2(cb_size, 16));
      params.count_buffer = cb.gpu;
   }

   const uint32_t index_count = params.draw.index_count;
   const uint32_t instance_count = params.draw.instance_count;
   if (!index_count || !instance_count)
      return false;

   uint64_t ib = 0;
   const unsigned index_size = poly_gs_index_size(gsi->shape);
   if (gsi->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
      struct pan_ptr p = pan_pool_alloc_aligned(&batch->pool.base,
                                                (size_t)index_count * 4, 64);
      if (!p.cpu)
         return false;
      ib = p.gpu;
      params.output_index_buffer = ib;
   } else if (gsi->shape == POLY_GS_SHAPE_STATIC_INDEXED) {
      struct pan_ptr p = pan_pool_alloc_aligned(&batch->pool.base,
                                                sizeof(gsi->topology), 64);
      if (!p.cpu)
         return false;
      memcpy(p.cpu, gsi->topology, sizeof(gsi->topology));
      ib = p.gpu;
      params.output_index_buffer = ib;
   }

   memcpy(gp_ptr.cpu, &params, sizeof(params));
   *(uint32_t *)((uint8_t *)gp_ptr.cpu + sizeof(params) +
                 PAN_POLY_GP_PROVOKING_LAST) =
      !ctx->rasterizer->base.flatshade_first;

   ctx->poly.vertex_params = vp_gpu;
   ctx->poly.geometry_params = gp_ptr.gpu;

   *out_info = (struct pipe_draw_info){
      .mode = gsi->mode,
      .index_size = ib ? index_size : 0,
      .primitive_restart = ib != 0,
      .restart_index = index_size == 1 ? 0xff : 0xffffffff,
      .instance_count = instance_count,
   };
   *out_draw = (struct pipe_draw_start_count_bias){
      .start = 0,
      .count = index_count,
      .index_bias = 0,
   };
   *out_indices = ib;
   return true;
}

/* PATCH: the other half: the vertex shader (its software variant, whose
 * descriptor and sysvals panfrost_update_shader_state already emitted) and
 * MAIN as compute jobs, each behind a job barrier. MAIN runs with the geometry
 * stage's resources, swapped in for the RAST program the way panfrost_launch_xfb
 * swaps the transform feedback program in, then RAST's state comes back for the
 * draw. */
static void
panfrost_launch_gs_prerast(struct panfrost_batch *batch,
                           const struct pipe_draw_info *info,
                           const struct pipe_draw_start_count_bias *draw)
{
   struct panfrost_context *ctx = batch->ctx;
   const mesa_shader_stage st = MESA_SHADER_GEOMETRY;
   struct panfrost_uncompiled_shader *gs = ctx->uncompiled[st];
   const struct poly_gs_info *gsi = gs->gs.info;
   const bool gs_xfb = gs->gs.xfb && gs->gs.xfb_cs && gs->gs.xfb_cs->bin.gpu &&
                       ctx->streamout.num_targets;
   const bool prefix_sum = gs_xfb && gsi->prefix_sum && gsi->count_words;

   /* Either program can be empty (no binary, no descriptor): a vertex shader
    * whose outputs the linker folded into the geometry shader, a MAIN with a
    * static output topology and no index buffer to write. Nothing to run. */
   if (batch->rsd[MESA_SHADER_VERTEX]) {
      JOBX(launch_gfx_compute)(batch, MESA_SHADER_VERTEX, draw->count,
                               info->instance_count);
      batch->compute_count++;
   }

   struct panfrost_compiled_shader *rast = ctx->prog[st];
   uint64_t saved_rsd = batch->rsd[st];
   uint64_t saved_ubo = batch->uniform_buffers[st];
   uint64_t saved_push = batch->push_uniforms[st];
   unsigned saved_nr_push = batch->nr_push_uniforms[st];
   unsigned saved_nr_ubos = batch->nr_uniform_buffers[st];

   /* PATCH: libpoly's pre-GS programs run between the vertex shader and MAIN,
    * with the geometry stage's resources (their sysvals carry the geometry
    * parameters, the readback slot included). COUNT (only when the output
    * topology is not statically known) writes the per-uniform count buffer;
    * PRE bumps the primitives-generated counter and sets up the output draw.
    * Both are skipped when empty (a static topology has no count buffer). */
   if (gs->gs.count_cs && gs->gs.count_cs->bin.gpu) {
      ctx->prog[st] = gs->gs.count_cs;
      batch->rsd[st] = panfrost_emit_compute_shader_meta(batch, st);
      batch->uniform_buffers[st] = panfrost_emit_const_buf(
         batch, st, &batch->nr_uniform_buffers[st], &batch->push_uniforms[st],
         &batch->nr_push_uniforms[st]);
      JOBX(launch_gfx_compute)(batch, st,
                               u_decomposed_prims_for_vertices(info->mode,
                                                               draw->count),
                               info->instance_count);
      batch->compute_count++;

      /* PATCH: the capture needs whole counts: prefix-sum them before PRE. */
      if (prefix_sum) {
         panlib_prefix_sum_geom(batch, panlib_1d(1),
                                PANLIB_BARRIER_JM_BARRIER,
                                ctx->poly.geometry_params);
         batch->compute_count++;
      }
   }

   if (gs->gs.pre_cs && gs->gs.pre_cs->bin.gpu) {
      ctx->prog[st] = gs->gs.pre_cs;
      batch->rsd[st] = panfrost_emit_compute_shader_meta(batch, st);
      batch->uniform_buffers[st] = panfrost_emit_const_buf(
         batch, st, &batch->nr_uniform_buffers[st], &batch->push_uniforms[st],
         &batch->nr_push_uniforms[st]);
      JOBX(launch_gfx_compute)(batch, st, 1, 1);
      batch->compute_count++;
   }

   if (!gs->gs.main_cs->bin.gpu) {
      ctx->prog[st] = rast;
      batch->rsd[st] = saved_rsd;
      batch->uniform_buffers[st] = saved_ubo;
      batch->push_uniforms[st] = saved_push;
      batch->nr_push_uniforms[st] = saved_nr_push;
      batch->nr_uniform_buffers[st] = saved_nr_ubos;
      return;
   }

   ctx->prog[st] = gs->gs.main_cs;
   batch->rsd[st] = panfrost_emit_compute_shader_meta(batch, st);
   batch->uniform_buffers[st] = panfrost_emit_const_buf(
      batch, st, &batch->nr_uniform_buffers[st], &batch->push_uniforms[st],
      &batch->nr_push_uniforms[st]);

   JOBX(launch_gfx_compute)(batch, st,
                            u_decomposed_prims_for_vertices(info->mode,
                                                            draw->count),
                            info->instance_count);
   batch->compute_count++;

   if (gs_xfb) {
      /* PATCH: the transform-feedback capture of the geometry shader, over
       * the rasterization draw's entries (one invocation per index). Runs
       * after MAIN wrote the index buffer and before the rasterization draw,
       * with the geometry stage's resources (same sysvals as MAIN). */
      const uint32_t prims = u_decomposed_prims_for_vertices(info->mode,
                                                             draw->count);
      ctx->prog[st] = gs->gs.xfb_cs;
      batch->rsd[st] = panfrost_emit_compute_shader_meta(batch, st);
      batch->uniform_buffers[st] = panfrost_emit_const_buf(
         batch, st, &batch->nr_uniform_buffers[st], &batch->push_uniforms[st],
         &batch->nr_push_uniforms[st]);
      JOBX(launch_gfx_compute)(
         batch, st,
         poly_gs_rast_vertices(gsi->shape, gsi->max_indices, prims,
                               info->instance_count),
         poly_gs_rast_instances(gsi->shape, gsi->max_indices, prims,
                                info->instance_count));
      batch->compute_count++;
   }

   ctx->prog[st] = rast;
   batch->rsd[st] = saved_rsd;
   batch->uniform_buffers[st] = saved_ubo;
   batch->push_uniforms[st] = saved_push;
   batch->nr_push_uniforms[st] = saved_nr_push;
   batch->nr_uniform_buffers[st] = saved_nr_ubos;
}
/* PATCH: a geometry shader after tessellation (PanVK's launch_gs_v9 with the
 * tessellator's draw as its input). Its input is only known on the GPU: the
 * TES runs as libpoly's software vertex shader once per index of the
 * tessellator's index buffer (panfrost_lower_sw_tes; raw ids through
 * poly_load_tes_index), so the GS input is that many vertices, not indexed, of
 * the tessellated primitive. panlib_gs_setup_indirect reads the tessellator's
 * draw, fills the vertex/geometry parameters, allocates the vertex records and
 * the GS index buffer from the heap and promotes the parked SW TES and MAIN
 * jobs with their grids; the RAST draw then reads poly_geometry_params::draw
 * as an indirect command. Same buffers as panfrost_prepare_gs otherwise. */
struct panfrost_gs_tess {
   uint64_t args_gpu;
   struct panlib_gs_indirect_params *args;
   uint64_t draw_cmd;   /* the RAST draw's indirect command */
   uint64_t index_base; /* 0: not indexed */
   unsigned index_size;
};

static bool
panfrost_prepare_gs_tess(struct panfrost_batch *batch, uint64_t tess_draw,
                         struct pipe_draw_info *out_info,
                         struct pipe_draw_start_count_bias *out_draw,
                         struct panfrost_gs_tess *out)
{
   struct panfrost_context *ctx = batch->ctx;
   struct panfrost_device *dev = pan_device(ctx->base.screen);
   const struct panfrost_uncompiled_shader *tes =
      ctx->uncompiled[MESA_SHADER_TESS_EVAL];
   const struct panfrost_uncompiled_shader *gs =
      ctx->uncompiled[MESA_SHADER_GEOMETRY];
   const struct poly_gs_info *gsi = gs->gs.info;
   const enum mesa_prim in_prim =
      tes->tess.point_mode                        ? MESA_PRIM_POINTS
      : tes->tess.prim == TESS_PRIMITIVE_ISOLINES ? MESA_PRIM_LINES
                                                  : MESA_PRIM_TRIANGLES;

   /* The TES's outputs are the records the GS reads, plus the primitive ID
    * slot the software TES writes for it (panfrost_lower_sw_tes). */
   const uint32_t one[3] = {1, 1, 1};
   const uint64_t vs_outputs =
      tes->nir->info.outputs_written | VARYING_BIT_PRIMITIVE_ID;
   struct poly_vertex_params vp;
   poly_vertex_params_init(&vp, vs_outputs, one);
   struct pan_ptr vp_ptr = pan_pool_alloc_aligned(
      &batch->pool.base, sizeof(vp) + 4 * PIPE_MAX_ATTRIBS, 8);
   if (!vp_ptr.cpu)
      return false;
   memset(vp_ptr.cpu, 0, sizeof(vp) + 4 * PIPE_MAX_ATTRIBS);
   memcpy(vp_ptr.cpu, &vp, sizeof(vp));

   const size_t gp_size =
      sizeof(struct poly_geometry_params) + PAN_POLY_GP_EXTRA_SIZE;
   struct pan_ptr gp_ptr = pan_pool_alloc_aligned(&batch->pool.base, gp_size, 16);
   if (!gp_ptr.cpu)
      return false;
   memset(gp_ptr.cpu, 0, gp_size);

   const uint64_t extra = gp_ptr.gpu + sizeof(struct poly_geometry_params);
   const uint64_t sink = extra + PAN_POLY_GP_STATS;

   /* PATCH: transform feedback from the geometry shader after tessellation.
    * Same wiring as panfrost_prepare_gs: the bound streams' bases, sizes and
    * offsets, the captured-primitive counters and the overflow words into the
    * readback slot, and a count buffer big enough for the prefix sum. */
   const bool gs_xfb = gs->gs.xfb && gs->gs.xfb_cs && gs->gs.xfb_cs->bin.gpu &&
                       ctx->streamout.num_targets;

   struct poly_geometry_params params;
   poly_geometry_params_init(&params, in_prim, one);
   params.flat_outputs = 0;
   for (unsigned i = 0; i < POLY_MAX_SO_BUFFERS; ++i) {
      params.xfb_offs_ptrs[i] = sink;
      params.xfb_base_original[i] = sink;
      params.xfb_size[i] = 0;
   }
   if (gs_xfb) {
      for (unsigned i = 0; i < MIN2(POLY_MAX_SO_BUFFERS,
                                    ctx->streamout.num_targets); ++i) {
         struct pipe_stream_output_target *target =
            ctx->streamout.targets[i];
         if (!target)
            continue;

         struct pan_ptr off = pan_pool_alloc_aligned(&batch->pool.base, 16, 4);
         if (!off.cpu)
            return false;
         memset(off.cpu, 0, 16);
         *(uint32_t *)off.cpu =
            pan_so_target(target)->offset *
            (gs->stream_output.stride[i] * 4);
         params.xfb_offs_ptrs[i] = off.gpu;

         params.xfb_base_original[i] =
            pan_resource(target->buffer)->plane.base + target->buffer_offset;
         params.xfb_size[i] = target->buffer_size;
      }
   }
   for (unsigned i = 0; i < POLY_MAX_VERTEX_STREAMS; ++i) {
      params.xfb_prims_generated_counter[i] = sink + 32;
      params.prims_generated_counter[i] = sink + 40;
      params.xfb_overflow[i] = sink + 48;
   }
   params.xfb_any_overflow = sink + 56;
   params.count_buffer_stride = gsi->count_words * 4;

   /* The geometry shader's pre-GS program bumps prims_generated_counter even
    * without XFB (a primitive query running); route it to a readback slot
    * too, exactly as panfrost_prepare_gs does. */
   const bool gs_queries = ctx->active_queries && ctx->gs_rb.prim_queries;
   if (gs_xfb || gs_queries) {
      uint64_t slot;
      if (panfrost_gs_rb_alloc(ctx, batch, gs_queries, gs_xfb,
                               mesa_vertices_per_prim(gsi->mode), &slot)) {
         if (gs_queries) {
            for (unsigned i = 0; i < POLY_MAX_VERTEX_STREAMS; ++i)
               params.prims_generated_counter[i] = slot + 4 * i;
         }
         if (gs_xfb) {
            for (unsigned i = 0; i < POLY_MAX_VERTEX_STREAMS; ++i) {
               params.xfb_prims_generated_counter[i] =
                  slot + PAN_GS_RB_XFB_PRIMS + 4 * i;
               params.xfb_overflow[i] = slot + PAN_GS_RB_OVERFLOW + 4 * i;
            }
            params.xfb_any_overflow =
               slot + PAN_GS_RB_OVERFLOW + 4 * POLY_MAX_VERTEX_STREAMS;
         }
      }
   }

   if (params.count_buffer_stride) {
      /* With transform feedback the prefix sum needs one entry per input
       * primitive; the indices are only known on the GPU after the indirect
       * setup, so poly_gs_setup_indirect allocates the buffer from the heap
       * (a->prefix_sum). Without XFB MAIN alone writes into a scratch slot. */
      if (!gs_xfb) {
         struct pan_ptr cb = pan_pool_alloc_aligned(&batch->pool.base, 16, 16);
         if (!cb.cpu)
            return false;
         memset(cb.cpu, 0, 16);
         params.count_buffer = cb.gpu;
      }
   }

   out->index_base = 0;
   out->index_size = poly_gs_index_size(gsi->shape);
   if (gsi->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
      /* Allocated from the heap by the setup; draw.first_index is relative to
       * the heap base. */
      out->index_base = dev->poly_heap->ptr.gpu;
   } else if (gsi->shape == POLY_GS_SHAPE_STATIC_INDEXED) {
      struct pan_ptr p = pan_pool_alloc_aligned(&batch->pool.base,
                                                sizeof(gsi->topology), 64);
      if (!p.cpu)
         return false;
      memcpy(p.cpu, gsi->topology, sizeof(gsi->topology));
      out->index_base = p.gpu;
      params.output_index_buffer = p.gpu;
   }
   if (!out->index_base)
      out->index_size = 0;

   memcpy(gp_ptr.cpu, &params, sizeof(params));
   *(uint32_t *)((uint8_t *)gp_ptr.cpu + sizeof(params) +
                 PAN_POLY_GP_PROVOKING_LAST) =
      !ctx->rasterizer->base.flatshade_first;

   struct pan_ptr args = pan_pool_alloc_aligned(
      &batch->pool.base, sizeof(struct panlib_gs_indirect_params), 16);
   if (!args.cpu)
      return false;
   struct panlib_gs_indirect_params *a = args.cpu;
   memset(a, 0, sizeof(*a));
   a->draw = tess_draw;
   
   a->vp = vp_ptr.gpu;
   a->p = gp_ptr.gpu;
   a->heap = dev->poly_heap_state->ptr.gpu;
   a->vs_outputs = vs_outputs;
   a->prim = in_prim;
   a->prefix_sum = gs_xfb && gsi->prefix_sum;
   a->max_indices = gsi->max_indices;
   a->shape = gsi->shape;

   out->args = a;
   out->args_gpu = args.gpu;
   out->draw_cmd = gp_ptr.gpu + offsetof(struct poly_geometry_params, draw);

   /* The TES (software) and the GS read these from here on; the API vertex
    * shader and the TCS had theirs emitted with the tessellation's. */
   ctx->poly.vertex_params = vp_ptr.gpu;
   ctx->poly.geometry_params = gp_ptr.gpu;

   *out_info = (struct pipe_draw_info){
      .mode = gsi->mode,
      .index_size = out->index_size,
      .primitive_restart = out->index_size != 0,
      .restart_index = out->index_size == 1 ? 0xff : 0xffffffff,
      .instance_count = 1,
   };
   *out_draw = (struct pipe_draw_start_count_bias){.start = 0, .count = 0};
   return true;
}

/* PATCH: the compute half of a geometry shader after tessellation: the setup,
 * then the TES (software) and MAIN parked behind it. MAIN runs with the
 * geometry stage's resources swapped in, as in panfrost_launch_gs_prerast. */
static void
panfrost_launch_gs_tess(struct panfrost_batch *batch,
                        struct panfrost_gs_tess *gt)
{
   struct panfrost_context *ctx = batch->ctx;
   const mesa_shader_stage st = MESA_SHADER_GEOMETRY;
   struct panfrost_uncompiled_shader *gs = ctx->uncompiled[st];
   const struct poly_gs_info *gsi = gs->gs.info;
   const bool gs_xfb = gs->gs.xfb && gs->gs.xfb_cs && gs->gs.xfb_cs->bin.gpu &&
                       ctx->streamout.num_targets;
   const bool gs_queries = ctx->active_queries && ctx->gs_rb.prim_queries;
   const bool gs_pre = (gs_xfb || gs_queries) && gs->gs.pre_cs &&
                       gs->gs.pre_cs->bin.gpu;
   const bool gs_count = (gs_xfb || gs_queries) && gs->gs.count_cs &&
                         gs->gs.count_cs->bin.gpu;
   const bool prefix_sum = (gs_xfb || gs_queries) && gsi->prefix_sum &&
                           gsi->count_words;

   panlib_gs_setup_indirect(batch, panlib_1d(1),
                            (enum panlib_barrier)(PANLIB_BARRIER_JM_BARRIER |
                                                  PANLIB_BARRIER_JM_SUPPRESS_PREFETCH),
                            gt->args_gpu);
   batch->compute_count++;

   /* Save the geometry stage's state (the RAST program's RSD, UBOs, push
    * uniforms) before the pre-GS stages and MAIN overwrite it. */
   struct panfrost_compiled_shader *rast = ctx->prog[st];
   uint64_t saved_rsd = batch->rsd[st];
   uint64_t saved_ubo = batch->uniform_buffers[st];
   uint64_t saved_push = batch->push_uniforms[st];
   unsigned saved_nr_push = batch->nr_push_uniforms[st];
   unsigned saved_nr_ubos = batch->nr_uniform_buffers[st];

   gt->args->jobs[PANLIB_GS_JOB_VS] =
      JOBX(launch_gfx_compute_parked)(batch, MESA_SHADER_TESS_EVAL);

   /* PATCH: with transform feedback or a primitive query running, libpoly's
    * pre-GS stages run in front of MAIN (PanVK's launch_gs_v9): COUNT (when
    * the topology is dynamic, grid patched by the setup), the serial prefix
    * sum, PRE (the offsets, clamp and counters), then MAIN and the capture
    * copy. */
   if (gs_count || gs_pre) {
      if (gs->gs.count_cs && gs->gs.count_cs->bin.gpu) {
         ctx->prog[st] = gs->gs.count_cs;
         batch->rsd[st] = panfrost_emit_compute_shader_meta(batch, st);
         batch->uniform_buffers[st] = panfrost_emit_const_buf(
            batch, st, &batch->nr_uniform_buffers[st],
            &batch->push_uniforms[st], &batch->nr_push_uniforms[st]);
         gt->args->jobs[PANLIB_GS_JOB_COUNT] =
            JOBX(launch_gfx_compute_parked)(batch, st);
      }
      if (prefix_sum) {
            panlib_prefix_sum_geom(batch, panlib_1d(1),
                                   PANLIB_BARRIER_JM_BARRIER,
                                   gt->args->p);
            batch->compute_count++;
      }

      if (gs_pre) {
               ctx->prog[st] = gs->gs.pre_cs;
         batch->rsd[st] = panfrost_emit_compute_shader_meta(batch, st);
         batch->uniform_buffers[st] = panfrost_emit_const_buf(
            batch, st, &batch->nr_uniform_buffers[st],
            &batch->push_uniforms[st], &batch->nr_push_uniforms[st]);
         JOBX(launch_gfx_compute)(batch, st, 1, 1);
         batch->compute_count++;
      }
   }

   if (!gs->gs.main_cs->bin.gpu)
   {
      ctx->prog[st] = rast;
      batch->rsd[st] = saved_rsd;
      batch->uniform_buffers[st] = saved_ubo;
      batch->push_uniforms[st] = saved_push;
      batch->nr_push_uniforms[st] = saved_nr_push;
      batch->nr_uniform_buffers[st] = saved_nr_ubos;
      return;
   }

   ctx->prog[st] = gs->gs.main_cs;
   batch->rsd[st] = panfrost_emit_compute_shader_meta(batch, st);
   batch->uniform_buffers[st] = panfrost_emit_const_buf(
      batch, st, &batch->nr_uniform_buffers[st], &batch->push_uniforms[st],
      &batch->nr_push_uniforms[st]);

   gt->args->jobs[PANLIB_GS_JOB_MAIN] =
      JOBX(launch_gfx_compute_parked)(batch, st);

   if (gs_xfb) {
      /* PATCH: the transform-feedback capture (PanVK's PANLIB_GS_JOB_XFB),
      * parked behind the indirect setup like MAIN: its grid is the
      * rasterization draw's entry count, only known on the GPU. The prefix
      * sum runs in the setup when it is needed (a->prefix_sum). */
      ctx->prog[st] = gs->gs.xfb_cs;
      batch->rsd[st] = panfrost_emit_compute_shader_meta(batch, st);
      batch->uniform_buffers[st] = panfrost_emit_const_buf(
         batch, st, &batch->nr_uniform_buffers[st], &batch->push_uniforms[st],
         &batch->nr_push_uniforms[st]);
      gt->args->jobs[PANLIB_GS_JOB_XFB] =
         JOBX(launch_gfx_compute_parked)(batch, st);
   }

   ctx->prog[st] = rast;
   batch->rsd[st] = saved_rsd;
   batch->uniform_buffers[st] = saved_ubo;
   batch->push_uniforms[st] = saved_push;
   batch->nr_push_uniforms[st] = saved_nr_push;
   batch->nr_uniform_buffers[st] = saved_nr_ubos;
}
#endif

#if PAN_ARCH == 9
/*
 * PATCH: tessellation through libpoly, the v9 JM port of PanVK's
 * launch_tess_v9 (panvk/jm/panvk_vX_cmd_draw.c). The API vertex shader (its
 * software variant) and the TCS run as COMPUTE jobs, then the libpoly
 * tessellator counts, prefix-sums and writes the domain points plus an index
 * buffer and one indexed indirect draw, and that draw runs the TES as its
 * hardware vertex shader. Every job carries the JM job barrier. Indirect draws
 * with tessellation are not supported (the CPU expands them into direct draws
 * before this).
 *
 * This half allocates the per-draw storage (TCS patch buffer, coord
 * allocations, per-patch counts, the out draw, the TES records), fills in the
 * tessellation parameters and points the POLY/POLY_TESS sysvals at them. It
 * runs before the stage state is emitted so their sysvals pick the pointers up.
 */
static bool
panfrost_prepare_tess(struct panfrost_batch *batch,
                      const struct pipe_draw_info *info,
                      const struct pipe_draw_start_count_bias *draw,
                      struct pipe_draw_info *out_info,
                      struct pipe_draw_start_count_bias *out_draw,
                      uint64_t *out_draws, int *out_rb_slot)
{
   struct panfrost_context *ctx = batch->ctx;
   struct panfrost_device *dev = pan_device(batch->ctx->base.screen);
   struct panfrost_uncompiled_shader *vs = ctx->uncompiled[MESA_SHADER_VERTEX];
   struct panfrost_uncompiled_shader *tcs = ctx->uncompiled[MESA_SHADER_TESS_CTRL];
   struct panfrost_uncompiled_shader *tes = ctx->uncompiled[MESA_SHADER_TESS_EVAL];
   if (!tes)
      return false;

   /* The poly heap (tessellator allocations live in it). */
   if (!dev->poly_heap && !panfrost_device_init_poly_heap(dev))
      return false;

   panfrost_batch_write_bo(batch, dev->poly_heap);
   panfrost_batch_write_bo(batch, dev->poly_heap_state);

   /* Reset the bump pointer once per batch, before its first tessellated
    * draw: a GPU write, so it is ordered against every job of the previous
    * batch still reading the heap (PanVK's reset_poly_heap_once). */
   if (!batch->reset_poly_heap) {
      panlib_fill_scalar(batch, panlib_1d(1), PANLIB_BARRIER_JM_BARRIER,
                         dev->poly_heap_state->ptr.gpu + 8, 0);
      batch->compute_count++;
      batch->reset_poly_heap = true;
   }

   const unsigned patch_size = ctx->patch_vertices;
   if (!patch_size)
      return false;

   const unsigned in_patches = draw->count / patch_size;
   if (!in_patches)
      return false;

   const unsigned unrolled_patches = in_patches * info->instance_count;

   /* Tessellation parameters. A TES may be linked without a TCS in GL, where
    * the state tracker fills in the defaults; the TCS, when there is one,
    * writes the patch. */
   const unsigned tcs_output_patch_size =
      tcs ? tcs->tess.output_patch_size : patch_size;
   const unsigned tcs_stride_el =
      tcs ? tcs->tess.output_stride / 4 : 0;
   const unsigned output_patch_size =
      tcs ? tcs->tess.output_patch_size
          : MAX2(tes->tess.output_patch_size, patch_size);

   /* Per-patch storage: the TCS output buffer (patch constants and per-vertex
    * outputs), the coord allocations, the per-patch counts and the out draw. */
   uint64_t alloc = 0;
   const uint64_t tcs_out_offs = alloc;
   alloc += (uint64_t)unrolled_patches * tcs_stride_el * 4;
   const uint64_t coord_allocs_offs = alloc;
   alloc += (uint64_t)unrolled_patches * sizeof(uint32_t);
   const uint64_t counts_offs = alloc;
   alloc += (uint64_t)unrolled_patches * sizeof(uint32_t);
   const uint64_t draw_offs = alloc;
   alloc += sizeof(struct poly_indirect_draw);
   alloc = ALIGN_POT(alloc, 64);

   struct pan_ptr storage =
      pan_pool_alloc_aligned(&batch->pool.base, alloc, 64);
   if (!storage.cpu)
      return false;
   memset(storage.cpu, 0, alloc);

   /* The software vertex shader's records, read by the TCS (or, with no TCS,
    * by nothing: the TES reads the patch buffer). */
   const uint64_t vs_outputs = vs->nir->info.outputs_written;
   const uint64_t vs_output_size =
      poly_tcs_in_size(draw->count * info->instance_count, vs_outputs);
   struct pan_ptr vs_output =
      pan_pool_alloc_aligned(&batch->pool.base, MAX2(vs_output_size, 16), 16);
   if (!vs_output.cpu)
      return false;

   const uint32_t one[3] = {1, 1, 1};
   struct poly_vertex_params vp;
   poly_vertex_params_init(&vp, vs_outputs, one);

   if (info->index_size) {
      /* panfrost_draw_get_vertex_count put the draw's first index here. */
      vp.index_buffer = batch->indices;
      vp.index_size_B = info->index_size;
      vp.index_buffer_range_el = draw->count;
   }

   poly_vertex_params_set_draw(&vp, draw->count, info->instance_count);
   vp.output_buffer = vs_output.gpu;

   /* The vertex parameters, then the instance divisor of every vertex element
    * (0 = per vertex) for panfrost_lower_sw_vs_input. */
   struct pan_ptr vp_ptr = pan_pool_alloc_aligned(
      &batch->pool.base, sizeof(vp) + 4 * PIPE_MAX_ATTRIBS, 8);
   if (!vp_ptr.cpu)
      return false;
   memcpy(vp_ptr.cpu, &vp, sizeof(vp));
   uint32_t *divisors = (uint32_t *)((uint8_t *)vp_ptr.cpu + sizeof(vp));
   for (unsigned i = 0; i < PIPE_MAX_ATTRIBS; i++)
      divisors[i] = i < ctx->vertex->num_elements
                       ? ctx->vertex->pipe[i].instance_divisor
                       : 0;

   /* The tessellation parameters. */
   struct poly_tess_params tp = {
      .tcs_per_vertex_outputs = tcs ? tcs->tess.per_vertex_outputs : 0,
      .input_patch_size = patch_size,
      .output_patch_size = output_patch_size,
      .tcs_patch_constants = tcs ? tcs->tess.nr_patch_outputs : 0,
      .patches_per_instance = in_patches,
      .tcs_stride_el = tcs_stride_el,
      .nr_patches = unrolled_patches,
      .partitioning = POLY_TESS_PARTITIONING_FRACTIONAL_EVEN,
      .points_mode = tes->tess.point_mode,
      .isolines = tes->tess.prim == TESS_PRIMITIVE_ISOLINES,
      .ccw = 0,
   };

   /* The tessellator always emits its triangles in one order. libpoly reads
    * ccw only in poly_load_tes_index, i.e. when the TES runs as compute in
    * front of a geometry shader; GL's lower-left domain origin inverts it
    * (asahi: !ccw, PanVK: ccw ^ LOWER_LEFT). When the TES is the hardware
    * vertex shader the winding is a front-face flip in jm_emit_tiler_draw. */
   if (!tp.points_mode && tes->tess.prim != TESS_PRIMITIVE_ISOLINES)
      tp.ccw = !tes->tess.ccw;

   switch (tes->tess.spacing) {
   case TESS_SPACING_EQUAL:
      tp.partitioning = POLY_TESS_PARTITIONING_INTEGER;
      break;
   case TESS_SPACING_FRACTIONAL_ODD:
      tp.partitioning = POLY_TESS_PARTITIONING_FRACTIONAL_ODD;
      break;
   default:
      tp.partitioning = POLY_TESS_PARTITIONING_FRACTIONAL_EVEN;
      break;
   }

   /* Default levels for the no-TCS case (GL_PATCH_DEFAULT_*), which the
    * passthrough would produce. */
   memcpy(tp.tess_level_outer_default, ctx->default_outer_level,
          sizeof(tp.tess_level_outer_default));
   memcpy(tp.tess_level_inner_default, ctx->default_inner_level,
          sizeof(tp.tess_level_inner_default));

   /* poly_tess_params::heap points at the host-visible struct poly_heap
    * (base/bottom/size); the domain points the tessellator allocates from it
    * are indexed off that heap's base. */
   tp.heap = dev->poly_heap_state->ptr.gpu;
   tp.patch_coord_buffer = dev->poly_heap->ptr.gpu;
   tp.tcs_buffer = storage.gpu + tcs_out_offs;
   tp.coord_allocs = storage.gpu + coord_allocs_offs;
   tp.counts = storage.gpu + counts_offs;
   tp.out_draws = storage.gpu + draw_offs;
   tp.index_buffer = 0; /* the prefix sum allocates it in the heap */

   /* The CPU needs this draw's results (transform feedback offsets, primitive
    * queries): keep its out draw, and the XFB parameters, in a readback slot
    * (panfrost_tess_resolve). */
   *out_rb_slot = -1;
   const bool xfb = ctx->streamout.num_targets && tes->xfb;
   /* A geometry shader after the TES counts the primitives it emits itself
    * (its pre-GS program), not the tessellator's input to it. */
   const bool queries = ctx->active_queries && ctx->tess_rb.prim_queries &&
                        !ctx->uncompiled[MESA_SHADER_GEOMETRY];
   if (xfb || queries) {
      const uint8_t vpp = tp.points_mode ? 1 : tp.isolines ? 2 : 3;
      *out_rb_slot = panfrost_tess_rb_alloc(ctx, batch, vpp, queries, xfb);
      if (*out_rb_slot >= 0)
         tp.out_draws = ctx->tess_rb.bo->ptr.gpu +
                        *out_rb_slot * PAN_TESS_RB_SLOT_SIZE + PAN_TESS_RB_DRAW;
   }
   tp.statistic = 0;

   struct pan_ptr tp_ptr =
      pan_pool_alloc_aligned(&batch->pool.base, sizeof(tp), 8);
   if (!tp_ptr.cpu)
      return false;
   memcpy(tp_ptr.cpu, &tp, sizeof(tp));

   ctx->poly.vertex_params = vp_ptr.gpu;
   ctx->poly.tess_params = tp_ptr.gpu;
   ctx->poly.first_vertex = info->index_size ? draw->index_bias : draw->start;

   /* The TES reads its inputs from the patch buffer through the tess params,
    * and is shaded once per index the tessellator wrote. */
   *out_info = (struct pipe_draw_info){
      .mode = tp.points_mode ? MESA_PRIM_POINTS
              : tp.isolines    ? MESA_PRIM_LINES
                               : MESA_PRIM_TRIANGLES,
      .index_size = 4,
      .instance_count = 1,
   };
   *out_draw = (struct pipe_draw_start_count_bias){.start = 0, .count = 0};
   *out_draws = tp.out_draws;
   return true;
}

/* PATCH: transform feedback from the TES (PanVK's launch_tes_xfb_v9): its
 * XFB variant, as a compute job over the tessellator's index buffer whose
 * size the GPU patches in (GENX(jm_launch_tess_xfb)). The buffers' byte
 * offsets at this draw go to panlib_tes_xfb_setup with their sizes, so the
 * count is clamped to what fits; the CPU target offsets advance by that count
 * when panfrost_tess_resolve reads it back. Run with the XFB variant bound in
 * place of the TES, as panfrost_launch_xfb does with the vertex shader. */
static void
panfrost_launch_tess_xfb(struct panfrost_batch *batch, int rb_slot)
{
   struct panfrost_context *ctx = batch->ctx;
   struct panfrost_uncompiled_shader *tes_u =
      ctx->uncompiled[MESA_SHADER_TESS_EVAL];
   struct panfrost_compiled_shader *tes = ctx->prog[MESA_SHADER_TESS_EVAL];

   if (rb_slot < 0 || !ctx->tess_rb.slot[rb_slot].xfb || !tes_u->xfb ||
       !tes_u->xfb->bin.gpu)
      return;

   STATIC_ASSERT(offsetof(struct panlib_tes_xfb_params, count) +
                    PAN_TESS_RB_XFB == PAN_TESS_RB_XFB_COUNT);
   STATIC_ASSERT(PAN_TESS_RB_XFB + sizeof(struct panlib_tes_xfb_params) <=
                 PAN_TESS_RB_OFFSETS);

   uint8_t *cpu = (uint8_t *)ctx->tess_rb.bo->ptr.cpu +
                  rb_slot * PAN_TESS_RB_SLOT_SIZE;
   const uint64_t gpu =
      ctx->tess_rb.bo->ptr.gpu + rb_slot * PAN_TESS_RB_SLOT_SIZE;
   struct panlib_tes_xfb_params *p =
      (struct panlib_tes_xfb_params *)(cpu + PAN_TESS_RB_XFB);
   uint32_t *offsets = (uint32_t *)(cpu + PAN_TESS_RB_OFFSETS);
   const struct pipe_stream_output_info *so = &tes->stream_output;

   p->draw = gpu + PAN_TESS_RB_DRAW;
   p->offsets = gpu + PAN_TESS_RB_OFFSETS;
   p->verts_per_prim = ctx->tess_rb.slot[rb_slot].vpp;
   for (unsigned b = 0; b < 4; b++) {
      struct pipe_stream_output_target *target =
         b < ctx->streamout.num_targets ? ctx->streamout.targets[b] : NULL;
      if (!target || !so->stride[b])
         continue;

      p->stride[b] = so->stride[b] * 4;
      offsets[b] = pan_so_target(target)->offset * p->stride[b];
      p->size[b] = target->buffer_size;
   }

   const mesa_shader_stage st = MESA_SHADER_TESS_EVAL;
   uint64_t saved_rsd = batch->rsd[st];
   uint64_t saved_ubo = batch->uniform_buffers[st];
   uint64_t saved_push = batch->push_uniforms[st];
   unsigned saved_nr_push = batch->nr_push_uniforms[st];
   unsigned saved_nr_ubos = batch->nr_uniform_buffers[st];

   tes_u->xfb->stream_output = tes->stream_output;
   ctx->prog[st] = tes_u->xfb;
   batch->rsd[st] = panfrost_emit_compute_shader_meta(batch, st);
   batch->uniform_buffers[st] = panfrost_emit_const_buf(
      batch, st, &batch->nr_uniform_buffers[st], &batch->push_uniforms[st],
      &batch->nr_push_uniforms[st]);

   p->job = JOBX(launch_tess_xfb)(batch, gpu + PAN_TESS_RB_XFB);

   ctx->prog[st] = tes;
   batch->rsd[st] = saved_rsd;
   batch->uniform_buffers[st] = saved_ubo;
   batch->push_uniforms[st] = saved_push;
   batch->nr_push_uniforms[st] = saved_nr_push;
   batch->nr_uniform_buffers[st] = saved_nr_ubos;
}

/* PATCH: the compute side of a tessellated draw, right after
 * panfrost_prepare_tess: the software VS, then the TCS once per patch, then the
 * tessellator's count / prefix-sum / with-counts passes. Each job is behind a
 * job barrier, so the chain is ordered; the draw that follows waits on the last
 * of them. */
static void
panfrost_launch_tess(struct panfrost_batch *batch,
                     const struct pipe_draw_info *info,
                     const struct pipe_draw_start_count_bias *draw)
{
   struct panfrost_context *ctx = batch->ctx;
   struct panfrost_uncompiled_shader *tcs = ctx->uncompiled[MESA_SHADER_TESS_CTRL];
   struct panfrost_uncompiled_shader *tes = ctx->uncompiled[MESA_SHADER_TESS_EVAL];
   const unsigned patch_size = ctx->patch_vertices;
   const unsigned in_patches = draw->count / patch_size;
   const unsigned patches = in_patches * info->instance_count;
   const uint64_t params = ctx->poly.tess_params;

   /* The vertex shader: libpoly's software one, one invocation per vertex and
    * instance. Nothing to run when the linker folded every output into the
    * TCS (no binary, no descriptor). */
   if (batch->rsd[MESA_SHADER_VERTEX]) {
      JOBX(launch_gfx_compute)(batch, MESA_SHADER_VERTEX, draw->count,
                               info->instance_count);
      batch->compute_count++;
   }

   /* The TCS: a compute program, one workgroup per patch (one invocation per
    * output vertex). ctx->prog[TCS] already is the compute program
    * (panfrost_create_tess turned the CSO into one), and
    * panfrost_update_shader_state emitted its descriptor and sysvals. */
   if (batch->rsd[MESA_SHADER_TESS_CTRL]) {
      JOBX(launch_gfx_compute_wg)(batch, MESA_SHADER_TESS_CTRL,
                                  tcs->tess.output_patch_size, in_patches,
                                  info->instance_count);
      batch->compute_count++;
   }

   /* The tessellator: count the domain points per patch, prefix-sum them into
    * an index allocation, then tessellate with the counts. */
   const uint32_t tess_grid = DIV_ROUND_UP(patches, 64);

   switch (tes->tess.prim) {
   case TESS_PRIMITIVE_ISOLINES:
      panlib_tess_isoline(batch, panlib_1d(tess_grid),
                          PANLIB_BARRIER_JM_BARRIER, params,
                          POLY_TESS_MODE_COUNT);
      break;
   case TESS_PRIMITIVE_TRIANGLES:
      panlib_tess_tri(batch, panlib_1d(tess_grid), PANLIB_BARRIER_JM_BARRIER,
                      params, POLY_TESS_MODE_COUNT);
      break;
   case TESS_PRIMITIVE_QUADS:
      panlib_tess_quad(batch, panlib_1d(tess_grid), PANLIB_BARRIER_JM_BARRIER,
                       params, POLY_TESS_MODE_COUNT);
      break;
   default:
      UNREACHABLE("invalid tessellation primitive mode");
   }
   batch->compute_count++;

   panlib_prefix_sum_tess(batch, panlib_1d(1), PANLIB_BARRIER_JM_BARRIER, params);
   batch->compute_count++;

   switch (tes->tess.prim) {
   case TESS_PRIMITIVE_ISOLINES:
      panlib_tess_isoline(batch, panlib_1d(tess_grid),
                          PANLIB_BARRIER_JM_BARRIER, params,
                          POLY_TESS_MODE_WITH_COUNTS);
      break;
   case TESS_PRIMITIVE_TRIANGLES:
      panlib_tess_tri(batch, panlib_1d(tess_grid), PANLIB_BARRIER_JM_BARRIER,
                      params, POLY_TESS_MODE_WITH_COUNTS);
      break;
   case TESS_PRIMITIVE_QUADS:
      panlib_tess_quad(batch, panlib_1d(tess_grid), PANLIB_BARRIER_JM_BARRIER,
                       params, POLY_TESS_MODE_WITH_COUNTS);
      break;
   default:
      UNREACHABLE("invalid tessellation primitive mode");
   }
   batch->compute_count++;
}
#endif

/*
 * Increase the vertex count on the batch using a saturating add, and hope the
 * compiler can use the machine instruction here...
 */
static inline void
panfrost_increase_vertex_count(struct panfrost_batch *batch, uint32_t increment)
{
   uint32_t sum = batch->vertex_count + increment;

   if (sum >= batch->vertex_count)
      batch->vertex_count = sum;
   else
      batch->vertex_count = UINT32_MAX;

#if PAN_ARCH <= 5
   batch->tiler_ctx.midgard.vertex_count = batch->vertex_count;
#endif
}

/*
 * If we change whether we're drawing points, or whether point sprites are
 * enabled (specified in the rasterizer), we may need to rebind shaders
 * accordingly. This implicitly covers the case of rebinding framebuffers,
 * because all dirty flags are set there.
 */
static void
panfrost_update_active_prim(struct panfrost_context *ctx, enum mesa_prim prim)
{
   const enum mesa_prim prev_prim = u_reduced_prim(ctx->active_prim);
   const enum mesa_prim new_prim = u_reduced_prim(prim);

   ctx->active_prim = prim;

   if ((ctx->dirty & PAN_DIRTY_RASTERIZER) ||
       (prev_prim != new_prim)) {
      panfrost_update_shader_variant(ctx, MESA_SHADER_FRAGMENT);
   }
}

static unsigned
panfrost_draw_get_vertex_count(struct panfrost_batch *batch,
                               const struct pipe_draw_info *info,
                               const struct pipe_draw_start_count_bias *draw,
                               bool idvs)
{
   struct panfrost_context *ctx = batch->ctx;
   unsigned vertex_count = ctx->vertex_count;
   unsigned min_index = 0, max_index = 0;

   batch->indices = 0;
   if (info->index_size && PAN_ARCH >= 9) {
      batch->indices = panfrost_get_index_buffer(batch, info, draw);

      /* Use index count to estimate vertex count */
      panfrost_increase_vertex_count(batch, draw->count);
   } else if (info->index_size) {
      batch->indices = panfrost_get_index_buffer_bounded(
         batch, info, draw, &min_index, &max_index);

      /* Use the corresponding values */
      vertex_count = max_index - min_index + 1;
      ctx->offset_start = min_index + draw->index_bias;
      panfrost_increase_vertex_count(batch, vertex_count);
   } else {
      ctx->offset_start = draw->start;
      panfrost_increase_vertex_count(batch, vertex_count);
   }

   if (PAN_ARCH <= 9 && info->instance_count > 1) {
      unsigned count = vertex_count;

      /* Index-Driven Vertex Shading requires different instances to
       * have different cache lines for position results. Each vertex
       * position is 16 bytes and the Mali cache line is 64 bytes, so
       * the instance count must be aligned to 4 vertices.
       */
      if (idvs)
         count = ALIGN_POT(count, 4);

      ctx->padded_count = pan_padded_vertex_count(count);
   } else {
      ctx->padded_count = vertex_count;
   }

   return vertex_count;
}

static void
panfrost_single_draw_direct(struct panfrost_batch *batch,
                            const struct pipe_draw_info *info,
                            unsigned drawid_offset,
                            const struct pipe_draw_start_count_bias *draw)
{
   if (!draw->count || !info->instance_count)
      return;

   struct panfrost_context *ctx = batch->ctx;

   panfrost_update_active_prim(ctx, panfrost_rast_prim(ctx, info->mode));

   /* Take into account a negative bias */
   ctx->vertex_count =
      draw->count + (info->index_size ? abs(draw->index_bias) : 0);
   ctx->instance_count = info->instance_count;
   ctx->base_vertex = info->index_size ? draw->index_bias : 0;
   ctx->base_instance = info->start_instance;
   ctx->drawid = drawid_offset;

   struct panfrost_compiled_shader *vs = ctx->prog[MESA_SHADER_VERTEX];
   bool idvs = vs->info.vs.idvs;

   unsigned vertex_count =
      panfrost_draw_get_vertex_count(batch, info, draw, idvs);

   /* PATCH: the first vertex of libpoly's software index fetch, the value
    * Valhall's hardware vertex ID carries (base_vertex_offset). */
   ctx->poly.first_vertex = info->index_size ? draw->index_bias : draw->start;

#if PAN_ARCH == 9
   /* PATCH: a geometry shader turns the draw into two compute jobs plus the
    * rasterization draw of its output (panfrost_prepare_gs). With tessellation
    * (and no geometry shader) the draw becomes the software VS and TCS compute
    * jobs, the tessellator, and the TES as the hardware VS over the index
    * buffer the tessellator wrote (panfrost_prepare_tess). */
   const bool gs = ctx->uncompiled[MESA_SHADER_GEOMETRY] != NULL;
   const bool has_tes = ctx->uncompiled[MESA_SHADER_TESS_EVAL] != NULL;
   /* tess: the TES is the draw's hardware vertex shader; gs_tess: a geometry
    * shader follows it (the TES runs as compute, panfrost_prepare_gs_tess). */
   const bool tess = !gs && has_tes;
   const bool gs_tess = gs && has_tes;
   struct panfrost_gs_tess gt = {0};
   struct pipe_draw_info gs_info;
   struct pipe_draw_start_count_bias gs_draw;
   uint64_t gs_indices = 0;
   uint64_t tess_out_draws = 0;
   int tess_rb_slot = -1;
   struct pipe_draw_start_count_bias gs_in_draw = *draw;
   enum mesa_prim gs_in_mode = info->mode;
   if (gs && !gs_tess &&
       !panfrost_prepare_gs(batch, info, draw, &gs_info, &gs_draw, &gs_indices,
                            &gs_in_draw, &gs_in_mode))
      return;
   struct pipe_draw_info gs_in_info = *info;
   gs_in_info.mode = gs_in_mode;
   if (has_tes &&
       !panfrost_prepare_tess(batch, info, draw, &gs_info, &gs_draw,
                              &tess_out_draws, &tess_rb_slot))
      return;

   /* A tessellated draw's primitives are counted when its results are read
    * back (panfrost_tess_resolve), and it advances no XFB offset here. */
   if (!has_tes)
#endif
   panfrost_statistics_record(ctx, info, draw);

   panfrost_update_state_3d(batch);
   panfrost_update_shader_state(batch, MESA_SHADER_VERTEX);
#if PAN_ARCH == 9
   if (has_tes)
      panfrost_update_shader_state(batch, MESA_SHADER_TESS_CTRL);
   /* The API vertex shader and the TCS have the tessellation's vertex
    * parameters; from here on the TES and GS read the geometry shader's. */
   if (gs_tess &&
       !panfrost_prepare_gs_tess(batch, tess_out_draws, &gs_info, &gs_draw, &gt))
      return;
   if (has_tes)
      panfrost_update_shader_state(batch, MESA_SHADER_TESS_EVAL);
   if (gs)
      panfrost_update_shader_state(batch, MESA_SHADER_GEOMETRY);
#endif
   panfrost_update_shader_state(batch, MESA_SHADER_FRAGMENT);
   panfrost_clean_state_3d(ctx);

   if (ctx->uncompiled[MESA_SHADER_VERTEX]->xfb) {
      panfrost_launch_xfb(batch, info, draw->count);
   }

   /* Increment transform feedback offsets. A geometry shader's capture
    * advances them itself (the pre-GS program's byte offsets, folded into the
    * CPU state by panfrost_gs_resolve); the VS's capture job does not cover
    * it. */
#if PAN_ARCH == 9
   if (!has_tes && !gs)
#endif
   panfrost_update_streamout_offsets(ctx);

   /* Any side effects must be handled by the XFB shader, so we only need
    * to run vertex shaders if we need rasterization.
    */
   if (panfrost_batch_skip_rasterization(batch))
      return;

#if PAN_ARCH <= 7
   /* Emit all sort of descriptors. */
   panfrost_bi_emit_varying_descriptor(batch,
                                    ctx->padded_count * ctx->instance_count,
                                    info->mode == MESA_PRIM_POINTS);
#endif

#if PAN_ARCH >= 10
   if (batch->draw_count == 0)
      trace_panfrost_start_vertex_tiler(&batch->trace,
                               &(struct panfrost_trace_cs_info){ .batch = batch });
#endif

#if PAN_ARCH == 9
   if (gs_tess) {
      /* Tessellator, then the TES (software) and MAIN behind the indirect GS
       * setup, then RAST over the draw the setup wrote. */
      panfrost_launch_tess(batch, info, draw);
      panfrost_launch_gs_tess(batch, &gt);
      JOBX(launch_tess_draw)(batch, &gs_info, drawid_offset, &gs_draw, 0,
                             gt.draw_cmd, gt.index_base, gt.index_size);
      batch->draw_count++;
      return;
   } else if (gs) {
      panfrost_launch_gs_prerast(batch, &gs_in_info, &gs_in_draw);

      /* The rasterization draw: RAST over the index buffer MAIN wrote. */
      info = &gs_info;
      draw = &gs_draw;
      batch->indices = gs_indices;
      vertex_count = gs_draw.count;
      panfrost_increase_vertex_count(batch, vertex_count);
   } else if (tess) {
      panfrost_launch_tess(batch, info, draw);
      panfrost_launch_tess_xfb(batch, tess_rb_slot);

      /* The tessellated draw: an indexed indirect draw over the poly heap's
       * index buffer, the TES as the hardware VS. Its count is only known on
       * the GPU, so the job is parked and patched at execution time. */
      JOBX(launch_tess_draw)(batch, &gs_info, drawid_offset, &gs_draw, 0,
                             tess_out_draws,
                             pan_device(ctx->base.screen)->poly_heap->ptr.gpu,
                             4);
      batch->draw_count++;
      return;
   }
#endif

   if (vertex_count > 0)
      JOBX(launch_draw)(batch, info, drawid_offset, draw, vertex_count);
   batch->draw_count++;
}

static bool
panfrost_compatible_batch_state(struct panfrost_batch *batch,
                                enum mesa_prim reduced_prim)
{
   struct panfrost_context *ctx = batch->ctx;
   struct pipe_rasterizer_state *rast = &ctx->rasterizer->base;

   if (reduced_prim == MESA_PRIM_LINES &&
       !u_tristate_set(&batch->line_smoothing, rast->line_smooth))
      return false;

   /* Only applies on Valhall */
   if (PAN_ARCH < 9)
      return true;

   bool coord = (rast->sprite_coord_mode == PIPE_SPRITE_COORD_LOWER_LEFT);
   bool first = rast->flatshade_first;

   /* gl_PointCoord orientation only matters when drawing points, but
    * provoking vertex doesn't matter for points.
    */
   if (reduced_prim == MESA_PRIM_POINTS)
      return u_tristate_set(&batch->sprite_coord_origin, coord);
   else
      return u_tristate_set(&batch->first_provoking_vertex, first);
}

static struct panfrost_batch *
prepare_draw(struct pipe_context *pipe, enum mesa_prim prim)
{
   struct panfrost_context *ctx = pan_context(pipe);
   struct panfrost_device *dev = pan_device(pipe->screen);

   /* Do some common setup */
   struct panfrost_batch *batch = panfrost_get_render_batch(ctx);
   if (!batch)
      return NULL;

   /* Don't add too many jobs to a single batch. Job manager hardware has a
    * hard limit of 65536 jobs per job chain. Given a draw issues a maximum
    * of 3 jobs (a vertex, a tiler and a compute job is XFB is enabled), we
    * could use 65536 / 3 as a limit, but we choose a smaller soft limit
    * (arbitrary) to avoid the risk of timeouts. This might not be a good
    * idea. */
   if (unlikely(batch->draw_count > 10000)) {
      batch = panfrost_get_fresh_render_batch(ctx, "Too many draws");
      if (!batch)
         return NULL;
   }

   enum mesa_prim reduced_prim = u_reduced_prim(panfrost_rast_prim(ctx, prim));

   if (unlikely(!panfrost_compatible_batch_state(batch, reduced_prim))) {
      batch = panfrost_get_fresh_render_batch(ctx, "State change");
      if (!batch)
         return NULL;

      ASSERTED bool succ = panfrost_compatible_batch_state(batch, reduced_prim);
      assert(succ && "must be able to set state for a fresh batch");
   }

   /* panfrost_batch_skip_rasterization reads
    * batch->scissor_culls_everything, which is set by
    * panfrost_emit_viewport, so call that first.
    */
   if (ctx->dirty & (PAN_DIRTY_VIEWPORT | PAN_DIRTY_SCISSOR))
      batch->viewport = panfrost_emit_viewport(batch);

   /* Mark everything dirty when debugging */
   if (unlikely(dev->debug & PAN_DBG_DIRTY))
      panfrost_dirty_state_all(ctx);

   /* Conservatively assume draw parameters always change */
   ctx->dirty |= PAN_DIRTY_PARAMS | PAN_DIRTY_DRAWID;

   return batch;
}

static void
panfrost_draw_indirect(struct pipe_context *pipe,
                       const struct pipe_draw_info *info,
                       unsigned drawid_offset,
                       const struct pipe_draw_indirect_info *indirect)
{
   struct panfrost_context *ctx = pan_context(pipe);

   if (!PAN_GPU_SUPPORTS_DRAW_INDIRECT ||
       panfrost_occlusion_query_active(ctx) ||
       ctx->streamout.num_targets) {
      util_draw_indirect(pipe, info, drawid_offset, indirect);
      perf_debug(ctx, "Emulating indirect draw on the CPU");
      return;
   }

   struct panfrost_batch *batch = prepare_draw(pipe, info->mode);
   if (!batch) {
      mesa_loge("prepare_draw failed");
      return;
   }

   struct pipe_draw_info tmp_info = *info;

   panfrost_batch_read_rsrc(batch, pan_resource(indirect->buffer));

   panfrost_update_active_prim(ctx, info->mode);

   ctx->drawid = drawid_offset;

   batch->indices = 0;
   if (info->index_size) {
      struct panfrost_resource *index_buffer =
         pan_resource(info->index.resource);
      panfrost_batch_read_rsrc(batch, index_buffer);
      batch->indices = index_buffer->plane.base;
   }

   panfrost_update_state_3d(batch);
   panfrost_update_shader_state(batch, MESA_SHADER_VERTEX);
   panfrost_update_shader_state(batch, MESA_SHADER_FRAGMENT);
   panfrost_clean_state_3d(ctx);

   /* Increment transform feedback offsets */
   panfrost_update_streamout_offsets(ctx);

   /* Any side effects must be handled by the XFB shader, so we only need
    * to run vertex shaders if we need rasterization.
    */
   if (panfrost_batch_skip_rasterization(batch))
      return;

#if PAN_ARCH >= 10
   if (batch->draw_count == 0)
      trace_panfrost_start_vertex_tiler(&batch->trace,
                               &(struct panfrost_trace_cs_info){ .batch = batch });
#endif

   JOBX(launch_draw_indirect)(batch, &tmp_info, drawid_offset, indirect);
   batch->draw_count++;
}

static void
panfrost_multi_draw_direct(struct pipe_context *pipe,
                           const struct pipe_draw_info *info,
                           unsigned drawid_offset,
                           const struct pipe_draw_start_count_bias *draws,
                           unsigned num_draws)
{
   struct panfrost_context *ctx = pan_context(pipe);
   struct panfrost_batch *batch = prepare_draw(pipe, info->mode);
   if (!batch) {
      mesa_loge("prepare_draw failed");
      return;
   }

   struct pipe_draw_info tmp_info = *info;
   unsigned drawid = drawid_offset;

   for (unsigned i = 0; i < num_draws; i++) {
      panfrost_single_draw_direct(batch, &tmp_info, drawid, &draws[i]);

      if (tmp_info.increment_draw_id) {
         ctx->dirty |= PAN_DIRTY_DRAWID;
         drawid++;
      }
   }
}

static void
panfrost_draw_vbo(struct pipe_context *pipe, const struct pipe_draw_info *info,
                  unsigned drawid_offset,
                  const struct pipe_draw_indirect_info *indirect,
                  const struct pipe_draw_start_count_bias *draws,
                  unsigned num_draws)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_CMDSTREAM);

   struct panfrost_context *ctx = pan_context(pipe);

   if (!panfrost_render_condition_check(ctx))
      return;

   ctx->draw_calls++;

   /* PATCH: a draw writing transform feedback starts where the pending
    * tessellated draws left the targets. */
   if (ctx->tess_rb.num_slots && ctx->streamout.num_targets)
      panfrost_tess_resolve(ctx);

   if (indirect && indirect->buffer) {
      assert(num_draws == 1);
      panfrost_draw_indirect(pipe, info, drawid_offset, indirect);
   } else {
      panfrost_multi_draw_direct(pipe, info, drawid_offset, draws, num_draws);
   }
}

static void
panfrost_draw_fullscreen(struct panfrost_context *ctx,
                         struct panfrost_uncompiled_shader *vs,
                         enum blitter_attrib_type type,
                         const struct blitter_attrib *attrib)
{
   assert(!ctx->active_queries);
   assert(!ctx->streamout.num_targets);

   PAN_TRACE_FUNC(PAN_TRACE_GL_CMDSTREAM);

   ctx->draw_calls++;

   struct panfrost_batch *batch = prepare_draw(&ctx->base, MESA_PRIM_QUADS);
   if (!batch) {
      mesa_loge("prepare_draw failed");
      return;
   }

   /* Fullscreen draw calls don't configure any position or varying shader but
    * link info is needed. The active primitive update takes care of the
    * fragment shader variant update. */
   ctx->uncompiled[MESA_SHADER_VERTEX] = vs;
   panfrost_update_shader_variant(ctx, MESA_SHADER_VERTEX);
   panfrost_update_active_prim(ctx, MESA_PRIM_QUADS);

#if PAN_ARCH >= 10
   /* On CSF, emit texcoord varyings as a constant buffer. */
   struct pan_ptr texcoord_array =
      panfrost_emit_fullscreen_vertex_array(batch, type, attrib);
   struct pan_ptr texcoord_buf_desc =
      pan_pool_alloc_desc_array(&batch->pool.base, 1, BUFFER);
   batch->fullscreen_texcoord_buf = texcoord_buf_desc.gpu;
   panfrost_emit_ubo(texcoord_buf_desc.cpu, 0, texcoord_array.gpu,
                     PAN_RUN_FULLSCREEN_ARRAY_SIZE);
#endif

   /* Clear the dirty vertex flag to ensure the shader state update doesn't
    * emit any vertex info. */
   ctx->dirty &= ~PAN_DIRTY_VERTEX;
   panfrost_update_state_3d(batch);
   panfrost_update_shader_state(batch, MESA_SHADER_FRAGMENT);
   panfrost_clean_state_3d(ctx);

   JOBX(launch_draw_fullscreen)(batch, type, attrib);

   batch->fullscreen_texcoord_buf = 0;

   batch->draw_count++;
}

/* Launch grid is the compute equivalent of draw_vbo, so in this routine, we
 * construct the COMPUTE job and some of its payload.
 */

static void
panfrost_launch_grid_on_batch(struct pipe_context *pipe,
                              struct panfrost_batch *batch,
                              const struct pipe_grid_info *info)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_CMDSTREAM);

   struct panfrost_context *ctx = pan_context(pipe);

   util_dynarray_foreach(&ctx->global_buffers, struct pipe_resource *, res) {
      if (!*res)
         continue;

      struct panfrost_resource *buffer = pan_resource(*res);
      panfrost_batch_write_rsrc(batch, buffer);
   }

   if (info->indirect && !PAN_GPU_SUPPORTS_DISPATCH_INDIRECT) {
      struct pipe_transfer *transfer;
      uint32_t *params =
         pipe_buffer_map_range(pipe, info->indirect, info->indirect_offset,
                               3 * sizeof(uint32_t), PIPE_MAP_READ, &transfer);

      struct pipe_grid_info direct = *info;
      direct.indirect = NULL;
      direct.grid[0] = params[0];
      direct.grid[1] = params[1];
      direct.grid[2] = params[2];
      pipe_buffer_unmap(pipe, transfer);

      if (params[0] && params[1] && params[2])
         panfrost_launch_grid_on_batch(pipe, batch, &direct);

      return;
   }

   ctx->compute_grid = info;

   /* Conservatively assume workgroup size changes every launch */
   ctx->dirty |= PAN_DIRTY_PARAMS;

   panfrost_update_shader_state(batch, MESA_SHADER_COMPUTE);

   /* We want our compute thread descriptor to be per job.
    * Save the global one, and restore it when we're done emitting
    * the job.
    */
   uint64_t saved_tls = batch->tls.gpu;
   batch->tls.gpu = panfrost_emit_shared_memory(batch, info);

   /* if indirect, mark the indirect buffer as being read */
   if (info->indirect)
      panfrost_batch_read_rsrc(batch, pan_resource(info->indirect));

   /* launch it */
#if PAN_ARCH >= 10
   struct panfrost_trace_cs_info start_tcs = { .batch = batch };
   if (info->indirect)
      trace_panfrost_start_compute_indirect(&batch->trace, &start_tcs);
   else
      trace_panfrost_start_compute(&batch->trace, &start_tcs);
#endif

   JOBX(launch_grid)(batch, info);
   batch->compute_count++;

   /* On CSF, defer the end timestamp until the compute scoreboard slot
    * signals.
    */
#if PAN_ARCH >= 10
   const uint16_t compute_end_wait = BITFIELD_BIT(PANFROST_SB_COMPUTE);
   struct panfrost_trace_cs_info end_tcs = { .batch = batch,
                                             .sb_wait_mask = compute_end_wait };
   if (info->indirect) {
      const uint64_t base = pan_resource(info->indirect)->plane.base +
                            info->indirect_offset;
      trace_panfrost_end_compute_indirect(&batch->trace, &end_tcs,
         info->block[0], info->block[1], info->block[2],
         (struct u_trace_address){ .bo = NULL, .offset = base },
         (struct u_trace_address){ .bo = NULL, .offset = base + sizeof(uint32_t) },
         (struct u_trace_address){ .bo = NULL, .offset = base + 2 * sizeof(uint32_t) });
   } else {
      trace_panfrost_end_compute(&batch->trace, &end_tcs,
         info->block[0], info->block[1], info->block[2],
         info->grid[0], info->grid[1], info->grid[2]);
   }
#endif

   batch->tls.gpu = saved_tls;
}

static void
panfrost_launch_grid(struct pipe_context *pipe,
                     const struct pipe_grid_info *info)
{
   struct panfrost_context *ctx = pan_context(pipe);

   /* XXX - shouldn't be necessary with working memory barriers. Affected
    * test: KHR-GLES31.core.compute_shader.pipeline-post-xfb */
   panfrost_flush_all_batches(ctx, "Launch grid pre-barrier");

   struct panfrost_batch *batch = panfrost_get_compute_batch(ctx);
   if (!batch) {
      mesa_loge("panfrost_launch_grid failed");
      return;
   }

   panfrost_launch_grid_on_batch(pipe, batch, info);

   panfrost_flush_all_batches(ctx, "Launch grid post-barrier");
}

#define AFBC_BLOCK_ALIGN 16

static void
panfrost_launch_afbc_conv_shader(struct panfrost_batch *batch, void *cso,
                                 struct pipe_constant_buffer *cbuf,
                                 unsigned nr_blocks)
{
   struct pipe_context *pctx = &batch->ctx->base;
   void *saved_cso = NULL;
   struct pipe_constant_buffer saved_const = {};
   struct pipe_grid_info grid = {
      .block[0] = 1,
      .block[1] = 1,
      .block[2] = 1,
      .grid[0] = nr_blocks,
      .grid[1] = 1,
      .grid[2] = 1,
   };

   struct panfrost_constant_buffer *pbuf =
      &batch->ctx->constant_buffer[MESA_SHADER_COMPUTE];
   saved_cso = batch->ctx->uncompiled[MESA_SHADER_COMPUTE];
   util_copy_constant_buffer(&pbuf->cb[0], &saved_const);

   pctx->bind_compute_state(pctx, cso);
   pctx->set_constant_buffer(pctx, MESA_SHADER_COMPUTE, 0, cbuf);

   panfrost_launch_grid_on_batch(pctx, batch, &grid);

   pctx->bind_compute_state(pctx, saved_cso);
   pctx->set_constant_buffer(pctx, MESA_SHADER_COMPUTE, 0, &saved_const);
}

#define LAUNCH_AFBC_CONV_SHADER(name, batch, rsrc, consts, nr_blocks)          \
   struct pan_mod_convert_shader_data *shaders =                               \
      panfrost_get_afbc_pack_shaders(batch->ctx, rsrc, AFBC_BLOCK_ALIGN);      \
   struct pipe_constant_buffer constant_buffer = {                             \
      .buffer_size = sizeof(consts),                                           \
      .user_buffer = &consts,                                                  \
   };                                                                          \
   panfrost_launch_afbc_conv_shader(batch, shaders->afbc.name##_cso,           \
                                    &constant_buffer, nr_blocks);

static void
panfrost_afbc_size(struct panfrost_batch *batch, struct panfrost_resource *src,
                   struct panfrost_bo *layout, unsigned offset,
                   unsigned level)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_CMDSTREAM);

   struct pan_image_slice_layout *slice = &src->plane.layout.slices[level];
   struct panfrost_afbc_size_info consts = {
      .src = src->plane.base + slice->offset_B,
      .layout = layout->ptr.gpu + offset,
   };
   unsigned stride_sb = pan_afbc_stride_blocks(src->image.props.format,
                                               src->image.props.modifier,
                                               slice->afbc.header.row_stride_B);
   unsigned nr_sblocks =
      stride_sb * pan_afbc_height_blocks(src->image.props.format,
                     src->image.props.modifier,
                     u_minify(src->image.props.extent_px.height, level));

   panfrost_batch_read_rsrc(batch, src);
   panfrost_batch_write_bo(batch, layout);

   LAUNCH_AFBC_CONV_SHADER(size, batch, src, consts, nr_sblocks);
}

static void
panfrost_afbc_pack(struct panfrost_batch *batch, struct panfrost_resource *src,
                   struct panfrost_bo *dst,
                   struct pan_image_slice_layout *dst_slice,
                   struct panfrost_bo *layout, unsigned layout_offset_B,
                   unsigned level)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_CMDSTREAM);

   struct panfrost_device *dev = pan_device(src->base.screen);
   struct pan_image_slice_layout *src_slice = &src->plane.layout.slices[level];
   unsigned src_stride_sb = pan_afbc_stride_blocks(src->image.props.format,
      src->image.props.modifier, src_slice->afbc.header.row_stride_B);
   unsigned dst_stride_sb = pan_afbc_stride_blocks(src->image.props.format,
      src->image.props.modifier, dst_slice->afbc.header.row_stride_B);
   unsigned nr_sblocks =
      src_stride_sb * pan_afbc_height_blocks(src->image.props.format,
                         src->image.props.modifier,
                         u_minify(src->image.props.extent_px.height, level));
   struct panfrost_afbc_pack_info consts = {
      .src = src->plane.base + src_slice->offset_B,
      .dst = dst->ptr.gpu + dst_slice->offset_B,
      .layout = layout->ptr.gpu + layout_offset_B,
      .header_size =
         pan_afbc_body_offset(dev->arch, src->image.props.modifier,
                              src_slice->afbc.header.surface_size_B),
      .src_stride = src_stride_sb,
      .dst_stride = dst_stride_sb,
   };

   panfrost_batch_read_rsrc(batch, src);
   panfrost_batch_write_bo(batch, dst);
   panfrost_batch_add_bo(batch, layout);

   LAUNCH_AFBC_CONV_SHADER(pack, batch, src, consts, nr_sblocks);
}

#if PAN_ARCH >= 6
static void
panfrost_compute_copy_buffer(struct pipe_context *pctx,
                             struct panfrost_resource *dst,
                             unsigned dst_offset,
                             struct panfrost_resource *src,
                             unsigned src_offset, unsigned size)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_CMDSTREAM);

   struct panfrost_context *ctx = pan_context(pctx);

   uint64_t src_addr = src->plane.base + src_offset;
   uint64_t dst_addr = dst->plane.base + dst_offset;

   /* The caller guarantees at least 4-byte alignment of both offsets and the
    * size, and buffer allocations are at least 4-byte aligned. */
   assert((size % 4) == 0 && (src_addr % 4) == 0 && (dst_addr % 4) == 0);

   /* The kernel copies PANLIB_COPY_MEM_CHUNK_SIZE bytes per thread plus an
    * up-to-3 word tail, and each thread strides over the buffer, so a capped
    * workgroup count still covers the whole copy. */
   uint32_t chunks = DIV_ROUND_UP(size, PANLIB_COPY_MEM_CHUNK_SIZE);
   uint32_t wgs = DIV_ROUND_UP(chunks, PANLIB_COPY_MEM_WG_SIZE);

   /* Mirror panfrost_launch_grid's barrier semantics: flush pending work
    * before and after so the copy is ordered against other batches. */
   panfrost_flush_all_batches(ctx, "Compute buffer copy pre-barrier");

   struct panfrost_batch *batch = panfrost_get_compute_batch(ctx);
   if (!batch) {
      mesa_loge("panfrost_compute_copy_buffer failed");
      return;
   }

   panfrost_batch_read_rsrc(batch, src);
   panfrost_batch_write_rsrc(batch, dst);

   /* PANLIB_BARRIER_JM_BARRIER only takes effect on the JM path (v6-v9);
    * panfrost_launch_precomp ignores the barrier argument on CSF (v10+).
    * Ordering against other batches is guaranteed on all archs by the
    * panfrost_flush_all_batches() pre/post-barriers around this dispatch, so
    * the copy is correct regardless of whether the flag is honored. */
   panlib_copy_mem(batch, panlib_1d(wgs), PANLIB_BARRIER_JM_BARRIER, dst_addr,
                   src_addr, size);

   /* panfrost_launch_precomp only queues the job into the batch's job chain;
    * the caller must account for the compute work so panfrost_batch_submit
    * does not treat the batch as empty and skip it (mirrors what
    * panfrost_launch_grid_on_batch does). */
   batch->compute_count++;

   panfrost_flush_all_batches(ctx, "Compute buffer copy post-barrier");
}
#endif

static void
panfrost_mtk_detile_compute(struct panfrost_context *ctx, struct pipe_blit_info *info)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_CMDSTREAM);

   struct pipe_context *pipe = &ctx->base;
   struct pipe_resource *y_src = info->src.resource;
   struct pipe_resource *uv_src = y_src->next;
   struct pipe_resource *y_dst = info->dst.resource;
   struct pipe_resource *uv_dst = y_dst->next;

   unsigned width = info->src.box.width;
   unsigned height = info->src.box.height;

   /* 4 images: y_src, uv_src, y_dst, uv_dst */
   struct pipe_image_view image[4] = { 0 };

   if (!uv_src) {
      /* single plane conversion; this must be R8 or R8G8 */
      assert(!uv_dst);
      if (y_src->format == PIPE_FORMAT_R8G8_UNORM) {
         /* R8G8 would be the single chroma plane of an image */
         /* adjust for dimensions of original luma plane */
         width *= 2;
         height *= 2;
         uv_src = y_src;
         uv_dst = y_dst;
         y_src = y_dst = NULL;
      }
   }

   /* We're not supposed to create views with a format whose size doesn't match
    * the image format. */
   struct panfrost_resource y_src_save;
   struct panfrost_resource uv_src_save;
   struct panfrost_resource y_dst_save;
   struct panfrost_resource uv_dst_save;

   panfrost_resource_change_format(pan_resource(y_src),
                                   PIPE_FORMAT_R8G8B8A8_UINT, &y_src_save);
   panfrost_resource_change_format(pan_resource(uv_src),
                                   PIPE_FORMAT_R8G8B8A8_UINT, &uv_src_save);
   panfrost_resource_change_format(pan_resource(y_dst),
                                   PIPE_FORMAT_R8G8B8A8_UINT, &y_dst_save);
   panfrost_resource_change_format(pan_resource(uv_dst),
                                   PIPE_FORMAT_R8G8B8A8_UINT, &uv_dst_save);

   struct panfrost_mtk_detile_info consts = {
      .height = height,
      /* The copy width is expressed for an R8_UNORM resource, but we
       * changed the format into RGBA8_UINT, so we need to adjust the width if
       * we want the shader-side bound check to do its job. */
      .width = width / 4,
   };

   if (y_src) {
      consts.src_y_row_stride_tl =
         pan_resource(y_src)->image.props.extent_px.height /
         DIV_ROUND_UP(y_src->height0, 32);
   }

   if (uv_src) {
      consts.src_uv_row_stride_tl =
         pan_resource(uv_src)->image.props.extent_px.height /
         DIV_ROUND_UP(uv_src->height0, 16);
   }

   image[0].resource = y_src;
   image[0].format = PIPE_FORMAT_R8G8B8A8_UINT;
   image[0].shader_access = image[0].access = PIPE_IMAGE_ACCESS_READ;
   image[0].u.tex.level = info->src.level;
   image[0].u.tex.first_layer = 0;
   image[0].u.tex.last_layer = y_src ? (unsigned)(y_src->array_size - 1) : 0;

   image[1].resource = uv_src;
   image[1].format = PIPE_FORMAT_R8G8B8A8_UINT;
   image[1].shader_access = image[1].access = PIPE_IMAGE_ACCESS_READ;
   image[1].u.tex.level = info->src.level;
   image[1].u.tex.first_layer = 0;
   image[1].u.tex.last_layer = uv_src ? (unsigned)(uv_src->array_size - 1) : 0;

   image[2].resource = y_dst;
   image[2].format = PIPE_FORMAT_R8G8B8A8_UINT;
   image[2].shader_access = image[2].access = PIPE_IMAGE_ACCESS_WRITE;
   image[2].u.tex.level = info->dst.level;
   image[2].u.tex.first_layer = 0;
   image[2].u.tex.last_layer = y_dst ? (unsigned)(y_dst->array_size - 1) : 0;

   image[3].resource = uv_dst;
   image[3].format = PIPE_FORMAT_R8G8B8A8_UINT;
   image[3].shader_access = image[3].access = PIPE_IMAGE_ACCESS_WRITE;
   image[3].u.tex.level = info->dst.level;
   image[3].u.tex.first_layer = 0;
   image[3].u.tex.last_layer = uv_dst ? (unsigned)(uv_dst->array_size - 1) : 0;

   panfrost_flush_all_batches(ctx, "mtk_detile pre-barrier");

   struct panfrost_batch *batch = panfrost_get_compute_batch(ctx);
   if (!batch) {
      mesa_loge("panfrost_mtk_detile_compute failed");
      goto out_restore_res;
   }

   pipe->set_shader_images(pipe, MESA_SHADER_COMPUTE, 0, 4, 0, image);

   /* launch the compute shader */
   struct pan_mod_convert_shader_data *shader =
      panfrost_get_mtk_detile_shader(ctx, y_src != NULL, uv_src != NULL);
   struct pipe_constant_buffer cbuf = {
      .buffer_size = sizeof(consts),
      .user_buffer = &consts};

   struct pipe_grid_info grid_info = {
      .block[0] = 4,
      .last_block[0] = (width / 4) % 4,
      .block[1] = 16,
      .last_block[1] = (height / 2) % 16,
      .block[2] = 1,
      .last_block[2] = 0,
      .grid[0] = DIV_ROUND_UP(width / 4, 4),
      .grid[1] = DIV_ROUND_UP(height / 2, 16),
      .grid[2] = 1,
   };

   struct pipe_constant_buffer saved_const = {};
   struct panfrost_constant_buffer *pbuf =
      &batch->ctx->constant_buffer[MESA_SHADER_COMPUTE];
   void *saved_cso = batch->ctx->uncompiled[MESA_SHADER_COMPUTE];
   void *cso = shader->mtk_tiled.detile_cso;
   util_copy_constant_buffer(&pbuf->cb[0], &saved_const);

   pipe->bind_compute_state(pipe, cso);
   pipe->set_constant_buffer(pipe, MESA_SHADER_COMPUTE, 0, &cbuf);

   panfrost_launch_grid_on_batch(pipe, batch, &grid_info);

   pipe->bind_compute_state(pipe, saved_cso);
   pipe->set_constant_buffer(pipe, MESA_SHADER_COMPUTE, 0, &saved_const);

out_restore_res:
   panfrost_resource_restore_format(pan_resource(y_src), &y_src_save);
   panfrost_resource_restore_format(pan_resource(uv_src), &uv_src_save);
   panfrost_resource_restore_format(pan_resource(y_dst), &y_dst_save);
   panfrost_resource_restore_format(pan_resource(uv_dst), &uv_dst_save);
}

static void *
panfrost_create_rasterizer_state(struct pipe_context *pctx,
                                 const struct pipe_rasterizer_state *cso)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_CMDSTREAM);

   struct panfrost_rasterizer *so = CALLOC_STRUCT(panfrost_rasterizer);

   so->base = *cso;

#if PAN_ARCH <= 7
   pan_pack(&so->multisample, MULTISAMPLE_MISC, cfg) {
      cfg.multisample_enable = cso->multisample;
      cfg.fixed_function_near_discard = cso->depth_clip_near;
      cfg.fixed_function_far_discard = cso->depth_clip_far;
      cfg.fixed_function_depth_range_fixed = !cso->depth_clamp;
      cfg.shader_depth_range_fixed = true;
   }

   pan_pack(&so->stencil_misc, STENCIL_MASK_MISC, cfg) {
      cfg.front_facing_depth_bias = cso->offset_tri;
      cfg.back_facing_depth_bias = cso->offset_tri;
      cfg.aligned_line_ends = !cso->line_rectangular;
   }
#endif

   return so;
}

#if PAN_ARCH >= 9
/*
 * Given a pipe_vertex_element, pack the corresponding Valhall attribute
 * descriptor. This function is called at CSO create time.
 */
static void
panfrost_pack_attribute(struct panfrost_device *dev,
                        const struct pipe_vertex_element el,
                        struct mali_attribute_packed *out)
{
   pan_pack(out, ATTRIBUTE, cfg) {
      cfg.table = PAN_TABLE_ATTRIBUTE_BUFFER;
      cfg.frequency = (el.instance_divisor > 0)
                         ? MALI_ATTRIBUTE_FREQUENCY_INSTANCE
                         : MALI_ATTRIBUTE_FREQUENCY_VERTEX;
      cfg.format = GENX(pan_format_from_pipe_format)(el.src_format)->hw;
      cfg.offset = el.src_offset;
      cfg.buffer_index = el.vertex_buffer_index;
      cfg.stride = el.src_stride;

      if (el.instance_divisor == 0) {
         /* Per-vertex */
         cfg.attribute_type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.frequency = MALI_ATTRIBUTE_FREQUENCY_VERTEX;
         cfg.offset_enable = true;
      } else if (util_is_power_of_two_or_zero(el.instance_divisor)) {
         /* Per-instance, POT divisor */
         cfg.attribute_type = MALI_ATTRIBUTE_TYPE_1D_POT_DIVISOR;
         cfg.frequency = MALI_ATTRIBUTE_FREQUENCY_INSTANCE;
         cfg.divisor_r = __builtin_ctz(el.instance_divisor);
      } else {
         /* Per-instance, NPOT divisor */
         cfg.attribute_type = MALI_ATTRIBUTE_TYPE_1D_NPOT_DIVISOR;
         cfg.frequency = MALI_ATTRIBUTE_FREQUENCY_INSTANCE;

         cfg.divisor_d = pan_compute_npot_divisor(
            el.instance_divisor, &cfg.divisor_r, &cfg.divisor_e);
      }
   }
}
#endif

static void *
panfrost_create_vertex_elements_state(struct pipe_context *pctx,
                                      unsigned num_elements,
                                      const struct pipe_vertex_element *elements)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_CMDSTREAM);

   struct panfrost_vertex_state *so = CALLOC_STRUCT(panfrost_vertex_state);
   UNUSED struct panfrost_device *dev = pan_device(pctx->screen);

   so->num_elements = num_elements;
   memcpy(so->pipe, elements, sizeof(*elements) * num_elements);

   for (unsigned i = 0; i < num_elements; ++i)
      so->strides[elements[i].vertex_buffer_index] = elements[i].src_stride;
#if PAN_ARCH >= 9
   for (unsigned i = 0; i < num_elements; ++i) {
      panfrost_pack_attribute(dev, elements[i], &so->attributes[i]);

      /* PATCH: see panfrost_vertex_state::attributes_sw */
      struct pipe_vertex_element per_vertex = elements[i];
      per_vertex.instance_divisor = 0;
      panfrost_pack_attribute(dev, per_vertex, &so->attributes_sw[i]);
   }
#else
   /* Assign attribute buffers corresponding to the vertex buffers, keyed
    * for a particular divisor since that's how instancing works on Mali */
   for (unsigned i = 0; i < num_elements; ++i) {
      so->element_buffer[i] = pan_assign_vertex_buffer(
         so->buffers, &so->nr_bufs, elements[i].vertex_buffer_index,
         elements[i].instance_divisor);
   }

   for (int i = 0; i < num_elements; ++i) {
      enum pipe_format fmt = elements[i].src_format;
      so->formats[i] = GENX(pan_format_from_pipe_format)(fmt)->hw;

      assert(MALI_EXTRACT_INDEX(so->formats[i]) && "format must be supported");
   }

   /* Let's also prepare vertex builtins */
   so->formats[PAN_VERTEX_ID] =
      GENX(pan_format_from_pipe_format)(PIPE_FORMAT_R32_UINT)->hw;
   so->formats[PAN_INSTANCE_ID] =
      GENX(pan_format_from_pipe_format)(PIPE_FORMAT_R32_UINT)->hw;
#endif

   return so;
}

static inline unsigned
pan_pipe_to_stencil_op(enum pipe_stencil_op in)
{
   switch (in) {
   case PIPE_STENCIL_OP_KEEP:
      return MALI_STENCIL_OP_KEEP;
   case PIPE_STENCIL_OP_ZERO:
      return MALI_STENCIL_OP_ZERO;
   case PIPE_STENCIL_OP_REPLACE:
      return MALI_STENCIL_OP_REPLACE;
   case PIPE_STENCIL_OP_INCR:
      return MALI_STENCIL_OP_INCR_SAT;
   case PIPE_STENCIL_OP_DECR:
      return MALI_STENCIL_OP_DECR_SAT;
   case PIPE_STENCIL_OP_INCR_WRAP:
      return MALI_STENCIL_OP_INCR_WRAP;
   case PIPE_STENCIL_OP_DECR_WRAP:
      return MALI_STENCIL_OP_DECR_WRAP;
   case PIPE_STENCIL_OP_INVERT:
      return MALI_STENCIL_OP_INVERT;
   default:
      UNREACHABLE("Invalid stencil op");
   }
}

#if PAN_ARCH <= 7
static inline void
pan_pipe_to_stencil(const struct pipe_stencil_state *in,
                    struct mali_stencil_packed *out)
{
   pan_pack(out, STENCIL, s) {
      s.mask = in->valuemask;
      s.compare_function = (enum mali_func)in->func;
      s.stencil_fail = pan_pipe_to_stencil_op(in->fail_op);
      s.depth_fail = pan_pipe_to_stencil_op(in->zfail_op);
      s.depth_pass = pan_pipe_to_stencil_op(in->zpass_op);
   }
}
#endif

static bool
pipe_zs_always_passes(const struct pipe_depth_stencil_alpha_state *zsa)
{
   if (zsa->depth_enabled && zsa->depth_func != PIPE_FUNC_ALWAYS)
      return false;

   if (zsa->stencil[0].enabled && zsa->stencil[0].func != PIPE_FUNC_ALWAYS)
      return false;

   if (zsa->stencil[1].enabled && zsa->stencil[1].func != PIPE_FUNC_ALWAYS)
      return false;

   return true;
}

static void *
panfrost_create_depth_stencil_state(
   struct pipe_context *pipe, const struct pipe_depth_stencil_alpha_state *zsa)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_CMDSTREAM);

   struct panfrost_zsa_state *so = CALLOC_STRUCT(panfrost_zsa_state);
   so->base = *zsa;

   const struct pipe_stencil_state front = zsa->stencil[0];
   const struct pipe_stencil_state back =
      zsa->stencil[1].enabled ? zsa->stencil[1] : front;

   enum mali_func depth_func =
      zsa->depth_enabled ? (enum mali_func)zsa->depth_func : MALI_FUNC_ALWAYS;

   /* Normalize (there's no separate enable) */
   if (PAN_ARCH <= 5 && !zsa->alpha_enabled)
      so->base.alpha_func = MALI_FUNC_ALWAYS;

#if PAN_ARCH <= 7
   /* Prepack relevant parts of the Renderer State Descriptor. They will
    * be ORed in at draw-time */
   pan_pack(&so->rsd_depth, MULTISAMPLE_MISC, cfg) {
      cfg.depth_function = depth_func;
      cfg.depth_write_mask = zsa->depth_writemask;
   }

   pan_pack(&so->rsd_stencil, STENCIL_MASK_MISC, cfg) {
      cfg.stencil_enable = front.enabled;
      cfg.stencil_mask_front = front.writemask;
      cfg.stencil_mask_back = back.writemask;

#if PAN_ARCH <= 5
      cfg.alpha_test_compare_function = (enum mali_func)so->base.alpha_func;
#endif
   }

   /* Stencil tests have their own words in the RSD */
   pan_pipe_to_stencil(&front, &so->stencil_front);
   pan_pipe_to_stencil(&back, &so->stencil_back);
#else
   /* Pack with nodefaults so only explicitly set fields affect pan_merge() when
    * emitting depth stencil descriptor */
   pan_cast_and_pack_nodefaults(&so->desc, DEPTH_STENCIL, cfg) {
      cfg.front_compare_function = (enum mali_func)front.func;
      cfg.front_stencil_fail = pan_pipe_to_stencil_op(front.fail_op);
      cfg.front_depth_fail = pan_pipe_to_stencil_op(front.zfail_op);
      cfg.front_depth_pass = pan_pipe_to_stencil_op(front.zpass_op);

      cfg.back_compare_function = (enum mali_func)back.func;
      cfg.back_stencil_fail = pan_pipe_to_stencil_op(back.fail_op);
      cfg.back_depth_fail = pan_pipe_to_stencil_op(back.zfail_op);
      cfg.back_depth_pass = pan_pipe_to_stencil_op(back.zpass_op);

      cfg.stencil_test_enable = front.enabled;
      cfg.front_write_mask = front.writemask;
      cfg.back_write_mask = back.writemask;
      cfg.front_value_mask = front.valuemask;
      cfg.back_value_mask = back.valuemask;

      cfg.depth_write_enable = zsa->depth_writemask;
      cfg.depth_function = depth_func;
   }
#endif

   so->enabled = zsa->stencil[0].enabled ||
                 (zsa->depth_enabled && zsa->depth_func != PIPE_FUNC_ALWAYS);

   so->zs_always_passes = pipe_zs_always_passes(zsa);
   so->writes_zs = util_writes_depth_stencil(zsa);

   /* TODO: Bounds test should be easy */
   assert(!zsa->depth_bounds_test);

   return so;
}

static struct pipe_sampler_view *
panfrost_create_sampler_view(struct pipe_context *pctx,
                             struct pipe_resource *texture,
                             const struct pipe_sampler_view *template)
{
   struct panfrost_context *ctx = pan_context(pctx);
   struct panfrost_sampler_view *so =
      rzalloc(pctx, struct panfrost_sampler_view);
   struct panfrost_resource *ptexture = pan_resource(texture);

   pan_resource_modifier_legalize(ctx, ptexture, template->format, false,
                                  false);
   pipe_reference(NULL, &texture->reference);

   so->base = *template;
   so->base.texture = texture;
   so->base.reference.count = 1;
   so->base.context = pctx;

   panfrost_create_sampler_view_bo(so, pctx, texture);

   return (struct pipe_sampler_view *)so;
}

/* A given Gallium blend state can be encoded to the hardware in numerous,
 * dramatically divergent ways due to the interactions of blending with
 * framebuffer formats. Conceptually, there are two modes:
 *
 * - Fixed-function blending (for suitable framebuffer formats, suitable blend
 *   state, and suitable blend constant)
 *
 * - Blend shaders (for everything else)
 *
 * A given Gallium blend configuration will compile to exactly one
 * fixed-function blend state, if it compiles to any, although the constant
 * will vary across runs as that is tracked outside of the Gallium CSO.
 *
 * However, that same blend configuration will compile to many different blend
 * shaders, depending on the framebuffer formats active. The rationale is that
 * blend shaders override not just fixed-function blending but also
 * fixed-function format conversion, so blend shaders are keyed to a particular
 * framebuffer format. As an example, the tilebuffer format is identical for
 * RG16F and RG16UI -- both are simply 32-bit raw pixels -- so both require
 * blend shaders.
 *
 * All of this state is encapsulated in the panfrost_blend_state struct
 * (our subclass of pipe_blend_state).
 */

/* Create a blend CSO. Essentially, try to compile a fixed-function
 * expression and initialize blend shaders */

static void *
panfrost_create_blend_state(struct pipe_context *pipe,
                            const struct pipe_blend_state *blend)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_CMDSTREAM);

   struct panfrost_blend_state *so = CALLOC_STRUCT(panfrost_blend_state);
   so->base = *blend;

   so->pan.logicop_enable = blend->logicop_enable;
   so->pan.logicop_func = blend->logicop_func;
   so->pan.rt_count = blend->max_rt + 1;
   so->pan.alpha_to_one = blend->alpha_to_one;

   for (unsigned c = 0; c < so->pan.rt_count; ++c) {
      unsigned g = blend->independent_blend_enable ? c : 0;
      const struct pipe_rt_blend_state pipe = blend->rt[g];
      struct pan_blend_equation equation = {0};

      equation.color_mask = pipe.colormask;
      equation.blend_enable = pipe.blend_enable;

      if (pipe.blend_enable) {
         equation.rgb_func = pipe.rgb_func;
         equation.rgb_src_factor = pipe.rgb_src_factor;
         equation.rgb_dst_factor = pipe.rgb_dst_factor;
         equation.alpha_func = pipe.alpha_func;
         equation.alpha_src_factor = pipe.alpha_src_factor;
         equation.alpha_dst_factor = pipe.alpha_dst_factor;
      }

      struct pan_blend_equation float_equation = equation;
      float_equation.is_float = true;

      /* Determine some common properties */
      unsigned constant_mask = pan_blend_constant_mask(equation);
      const bool supports_2src = pan_blend_supports_2src(PAN_ARCH);
      so->info[c] = (struct pan_blend_info){
         .enabled = (equation.color_mask != 0) &&
                    !(blend->logicop_enable &&
                      blend->logicop_func == PIPE_LOGICOP_NOOP),
         .opaque = !blend->logicop_enable && pan_blend_is_opaque(equation),
         .constant_mask = constant_mask,

         /* TODO: check the dest for the logicop */
         .load_dest = blend->logicop_enable || pan_blend_reads_dest(equation),

         /* Could this possibly be fixed-function? */
         .fixed_function =
            !blend->logicop_enable &&
            pan_blend_can_fixed_function(PAN_ARCH, equation, supports_2src) &&
            (!constant_mask || pan_blend_supports_constant(PAN_ARCH, c)),

         .fixed_function_float =
            !blend->logicop_enable &&
            pan_blend_can_fixed_function(PAN_ARCH, float_equation, supports_2src) &&
            (!constant_mask || pan_blend_supports_constant(PAN_ARCH, c)),

         .alpha_zero_nop = pan_blend_alpha_zero_nop(equation),
         .alpha_one_store = pan_blend_alpha_one_store(equation),
      };

      so->pan.rts[c].equation = equation;

      /* Bifrost needs to know if any render target loads its
       * destination in the hot draw path, so precompute this */
      if (so->info[c].load_dest)
         so->load_dest_mask |= BITFIELD_BIT(c);

      /* Bifrost needs to know if any render target loads its
       * destination in the hot draw path, so precompute this */
      if (so->info[c].enabled)
         so->enabled_mask |= BITFIELD_BIT(c);

      /* Converting equations to Mali style is expensive, do it at
       * CSO create time instead of draw-time */
      if (so->info[c].fixed_function)
         so->equation[c] = pan_pack_blend(equation);
      if (so->info[c].fixed_function_float)
         so->float_equation[c] = pan_pack_blend(float_equation);
   }

   return so;
}

#if PAN_ARCH >= 9
static enum mali_flush_to_zero_mode
panfrost_ftz_mode(struct pan_shader_info *info)
{
   if (info->ftz_fp32) {
      if (info->ftz_fp16)
         return MALI_FLUSH_TO_ZERO_MODE_ALWAYS;
      else
         return MALI_FLUSH_TO_ZERO_MODE_DX11;
   } else {
      /* We don't have a "flush FP16, preserve FP32" mode, but APIs
       * should not be able to generate that.
       */
      assert(!info->ftz_fp16 && !info->ftz_fp32);
      return MALI_FLUSH_TO_ZERO_MODE_PRESERVE_SUBNORMALS;
   }
}
#endif

static void
prepare_shader(struct panfrost_compiled_shader *state,
               struct panfrost_pool *pool, bool upload)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_CMDSTREAM);

#if PAN_ARCH <= 7
   struct mali_renderer_state_packed *out =
      (struct mali_renderer_state_packed *)&state->partial_rsd;

   if (upload) {
      struct pan_ptr ptr = pan_pool_alloc_desc(&pool->base, RENDERER_STATE);

      state->state = panfrost_pool_take_ref(pool, ptr.gpu);
      out = ptr.cpu;
   }

   pan_pack(out, RENDERER_STATE, cfg) {
      pan_shader_prepare_rsd(&state->info, state->bin.gpu, &cfg);
   }
#else
   assert(upload);

   /* The address in the shader program descriptor must be non-null, but
    * the entire shader program descriptor may be omitted.
    *
    * See dEQP-GLES31.functional.compute.basic.empty
    */
   if (!state->bin.gpu)
      return;

   bool vs = (state->info.stage == MESA_SHADER_VERTEX);

#if PAN_ARCH >= 12
   unsigned nr_variants = vs ? 2 : 1;
#else
   bool secondary_enable = (vs && state->info.vs.secondary_enable);
   unsigned nr_variants = secondary_enable ? 3 : vs ? 2 : 1;
#endif

   struct pan_ptr ptr =
      pan_pool_alloc_desc_array(&pool->base, nr_variants, SHADER_PROGRAM);

   state->state = panfrost_pool_take_ref(pool, ptr.gpu);

   struct mali_shader_program_packed *programs = ptr.cpu;

   /* Generic, or IDVS/points */
   pan_cast_and_pack(&programs[0], SHADER_PROGRAM, cfg) {
      cfg.stage = pan_shader_stage(&state->info);

      if (cfg.stage == MALI_SHADER_STAGE_FRAGMENT)
         cfg.fragment_coverage_bitmask_type = MALI_COVERAGE_BITMASK_TYPE_GL;
#if PAN_ARCH < 12
      else if (vs)
         cfg.vertex_warp_limit = MALI_WARP_LIMIT_HALF;
#endif

      cfg.register_allocation =
         pan_register_allocation(state->info.work_reg_count);
      cfg.binary = state->bin.gpu;
      cfg.preload.r48_r63 = (state->info.preload >> 48);
      cfg.flush_to_zero_mode = panfrost_ftz_mode(&state->info);

      if (cfg.stage == MALI_SHADER_STAGE_FRAGMENT)
         cfg.requires_helper_threads = state->info.contains_barrier;
   }

   if (!vs)
      return;

   /* IDVS/triangles */
   pan_pack(&programs[1], SHADER_PROGRAM, cfg) {
      cfg.stage = pan_shader_stage(&state->info);
#if PAN_ARCH < 12
      cfg.vertex_warp_limit = MALI_WARP_LIMIT_HALF;
#endif
      cfg.register_allocation =
         pan_register_allocation(state->info.work_reg_count);
      cfg.binary = state->bin.gpu + state->info.vs.no_psiz_offset;
      cfg.preload.r48_r63 = (state->info.preload >> 48);
      cfg.flush_to_zero_mode = panfrost_ftz_mode(&state->info);
   }

#if PAN_ARCH < 12
   if (!secondary_enable)
      return;

   pan_pack(&programs[2], SHADER_PROGRAM, cfg) {
      unsigned work_count = state->info.vs.secondary_work_reg_count;

      cfg.stage = pan_shader_stage(&state->info);
      cfg.vertex_warp_limit = MALI_WARP_LIMIT_FULL;
      cfg.register_allocation = pan_register_allocation(work_count);
      cfg.binary = state->bin.gpu + state->info.vs.secondary_offset;
      cfg.preload.r48_r63 = (state->info.vs.secondary_preload >> 48);
      cfg.flush_to_zero_mode = panfrost_ftz_mode(&state->info);
   }
#endif
#endif
}

static void
screen_destroy(struct pipe_screen *pscreen)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_CMDSTREAM);

   struct panfrost_device *dev = pan_device(pscreen);
   GENX(pan_fb_preload_cache_cleanup)(&dev->fb_preload_cache);
   pan_blend_shader_cache_cleanup(&dev->blend_shaders);
#if PAN_ARCH >= 6
   if (dev->precomp_cache)
      GENX(panfrost_precomp_cache_cleanup)(dev->precomp_cache);
#endif
}

static void
panfrost_sampler_view_destroy(struct pipe_context *pctx,
                              struct pipe_sampler_view *pview)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_CMDSTREAM);

   struct panfrost_sampler_view *view = (struct panfrost_sampler_view *)pview;

   pipe_resource_reference(&pview->texture, NULL);
   panfrost_bo_unreference(view->state.bo);
   ralloc_free(view);
}

static void
context_populate_vtbl(struct pipe_context *pipe)
{
   pipe->draw_vbo = panfrost_draw_vbo;
   pipe->draw_vbo_buffers = util_draw_vbo_buffers;
   pipe->launch_grid = panfrost_launch_grid;

   pipe->create_vertex_elements_state = panfrost_create_vertex_elements_state;
   pipe->create_rasterizer_state = panfrost_create_rasterizer_state;
   pipe->create_depth_stencil_alpha_state = panfrost_create_depth_stencil_state;
   pipe->create_sampler_view = panfrost_create_sampler_view;
   pipe->sampler_view_destroy = panfrost_sampler_view_destroy;
   pipe->sampler_view_release = u_default_sampler_view_release;
   pipe->resource_release = u_default_resource_release;
   pipe->create_sampler_state = panfrost_create_sampler_state;
   pipe->create_blend_state = panfrost_create_blend_state;

   pipe->get_sample_position = u_default_get_sample_position;
}

static void
context_init(struct panfrost_context *ctx)
{
}

static void
context_cleanup(struct panfrost_context *ctx)
{
}

#if PAN_ARCH <= 5

/* Returns the polygon list's GPU address if available, or otherwise allocates
 * the polygon list.  It's perfectly fast to use allocate/free BO directly,
 * since we'll hit the BO cache and this is one-per-batch anyway. */

static uint64_t
batch_get_polygon_list(struct panfrost_batch *batch)
{
   struct panfrost_device *dev = pan_device(batch->ctx->base.screen);

   if (!batch->tiler_ctx.midgard.polygon_list) {
      bool has_draws = batch->draw_count > 0;
      unsigned size = pan_tiler_get_polygon_list_size(
         batch->key.width, batch->key.height, batch->vertex_count,
         !dev->model->quirks.no_hierarchical_tiling);

      /* Create the BO as invisible if we can. If there are no draws,
       * we need to write the polygon list manually because there's
       * no WRITE_VALUE job in the chain
       */
      bool init_polygon_list = !has_draws;
      batch->polygon_list_bo = panfrost_batch_create_bo(
         batch, size, init_polygon_list ? 0 : PAN_BO_INVISIBLE,
         MESA_SHADER_VERTEX, "Polygon list");

      if (!batch->polygon_list_bo) {
         mesa_loge("failed to allocate memory for polygon-list");
         return 0;
      }

      batch->tiler_ctx.midgard.polygon_list = batch->polygon_list_bo->ptr.gpu;
      panfrost_batch_add_bo(batch, batch->polygon_list_bo);

      if (init_polygon_list && dev->model->quirks.no_hierarchical_tiling) {
         assert(batch->polygon_list_bo->ptr.cpu);
         uint32_t *polygon_list_body =
            batch->polygon_list_bo->ptr.cpu +
            MALI_MIDGARD_TILER_MINIMUM_HEADER_SIZE;

         /* Magic for Mali T720 */
         polygon_list_body[0] = 0xa0000000;
      } else if (init_polygon_list) {
         assert(batch->polygon_list_bo->ptr.cpu);
         uint32_t *header = batch->polygon_list_bo->ptr.cpu;
         memset(header, 0, size);
      }

      batch->tiler_ctx.midgard.disable = !has_draws;
      batch->tiler_ctx.midgard.no_hierarchical_tiling =
         dev->model->quirks.no_hierarchical_tiling;
      batch->tiler_ctx.midgard.heap.start = dev->tiler_heap->ptr.gpu;
      batch->tiler_ctx.midgard.heap.size = panfrost_bo_size(dev->tiler_heap);
   }

   return batch->tiler_ctx.midgard.polygon_list;
}
#endif

static void
init_polygon_list(struct panfrost_batch *batch)
{
#if PAN_ARCH <= 5
   uint64_t polygon_list = batch_get_polygon_list(batch);
   if (polygon_list)
      pan_jc_initialize_tiler(&batch->pool.base, &batch->jm.jobs.vtc_jc,
                              polygon_list);
#endif
}

static int
submit_batch(struct panfrost_batch *batch, struct pan_fb_info *fb)
{
   JOBX(prepare_tiler)(batch, fb);
   JOBX(preload_fb)(batch, fb);
   init_polygon_list(batch);

   /* Now that all jobs are in, we can finally prepare the batch. */

   emit_tls(batch);

#if PAN_ARCH >= 10
   struct panfrost_context *ctx = batch->ctx;

   if (batch->draw_count > 0)
      trace_panfrost_end_vertex_tiler(&batch->trace,
                             &(struct panfrost_trace_cs_info){ .batch = batch,
                                                               .sb_wait_mask = BITFIELD_BIT(PANFROST_SB_RENDER) },
                             batch->draw_count);

#ifdef HAVE_PERFETTO
   panfrost_perfetto_submit(ctx);
#endif
#endif

   if (panfrost_has_fragment_job(batch)) {
#if PAN_ARCH >= 10
      struct pipe_framebuffer_state *pfb = &batch->key;
      uint32_t submit_id = ++ctx->submit_count;
      enum pipe_format cbuf0_fmt = pfb->nr_cbufs > 0 && pfb->cbufs[0].texture
                                      ? pfb->cbufs[0].format
                                      : PIPE_FORMAT_NONE;
      enum pipe_format zs_fmt = pfb->zsbuf.texture ? pfb->zsbuf.format
                                                    : PIPE_FORMAT_NONE;
      uint16_t width = pfb->width;
      uint16_t height = pfb->height;
      uint8_t mrts = pfb->nr_cbufs;
      uint8_t samples = MAX2(pfb->samples, 1);

      struct panfrost_trace_cs_info _tcs = { .batch = batch };
      /* Defer start_fragment until tiling completes (using at that moment the
       * render scoreboard slot), matching end_vertex_tiler, so the two
       * stages don't overlap in Perfetto.
       */
      trace_panfrost_start_fragment(&batch->trace,
                           &(struct panfrost_trace_cs_info){ .batch = batch,
                                                             .sb_wait_mask = BITFIELD_BIT(PANFROST_SB_RENDER) });
#endif

      emit_fbd(batch, fb);
      emit_fragment_job(batch, fb);

#if PAN_ARCH >= 10
      trace_panfrost_end_fragment(&batch->trace, &_tcs, submit_id, cbuf0_fmt,
                         zs_fmt, width, height, mrts, samples);
#endif
   }

   return JOBX(submit_batch)(batch);
}

static void
emit_write_timestamp(struct panfrost_batch *batch,
                     struct panfrost_resource *dst, unsigned offset)
{
   batch->need_job_req_cycle_count = true;
   batch->has_time_query = true;

#if PAN_ARCH >= 10
   GENX(csf_emit_write_timestamp)(batch, dst, offset, 0);
#else
   GENX(jm_emit_write_timestamp)(batch, dst, offset);
#endif
}

static void
emit_trace_ts(struct panfrost_batch *batch,
              struct panfrost_resource *dst, uint64_t offset,
              uint16_t sb_wait_mask)
{
#if PAN_ARCH >= 10
   GENX(csf_emit_write_timestamp)(batch, dst, offset, sb_wait_mask);
#else
   UNREACHABLE("u_trace and Perfetto render stages only supported on CSF");
#endif
}

static void
emit_trace_copy(struct panfrost_batch *batch,
                struct panfrost_resource *dst, uint64_t dst_offset_B,
                uint64_t src_gpu_addr, uint32_t size_B)
{
#if PAN_ARCH >= 10
   GENX(csf_emit_copy_data)(batch, dst, dst_offset_B, src_gpu_addr, size_B);
#else
   UNREACHABLE("GPU-side trace copy only supported on CSF (arch >= 10)");
#endif
}

static uint64_t
get_conv_desc(enum pipe_format fmt, unsigned rt,
              unsigned force_size, bool dithered)
{
#if PAN_ARCH >= 6
   return GENX(pan_blend_get_internal_desc)(fmt, rt, force_size, dithered) >> 32;
#else
   return 0;
#endif
}

void
GENX(panfrost_cmdstream_screen_init)(struct panfrost_screen *screen)
{
   struct panfrost_device *dev = &screen->dev;

   screen->vtbl.prepare_shader = prepare_shader;
   screen->vtbl.screen_destroy = screen_destroy;
   screen->vtbl.context_populate_vtbl = context_populate_vtbl;
   screen->vtbl.context_init = JOBX(init_context);
   screen->vtbl.context_cleanup = JOBX(cleanup_context);
   screen->vtbl.init_batch = JOBX(init_batch);
   screen->vtbl.cleanup_batch = JOBX(cleanup_batch);
   screen->vtbl.submit_batch = submit_batch;
   screen->vtbl.get_blend_shader = GENX(pan_blend_get_shader_locked);
   screen->vtbl.compile_shader = pan_shader_compile;
   screen->vtbl.afbc_size = panfrost_afbc_size;
   screen->vtbl.afbc_pack = panfrost_afbc_pack;
   screen->vtbl.mtk_detile = panfrost_mtk_detile_compute;
#if PAN_ARCH >= 6
   screen->vtbl.compute_copy_buffer = panfrost_compute_copy_buffer;
#endif
   screen->vtbl.emit_write_timestamp = emit_write_timestamp;
   screen->vtbl.emit_trace_ts = emit_trace_ts;
#if PAN_ARCH >= 10
   screen->vtbl.emit_trace_copy = emit_trace_copy;
#endif
   screen->vtbl.select_tile_size = GENX(pan_select_tile_size);
   screen->vtbl.get_conv_desc = get_conv_desc;
   screen->vtbl.draw_fullscreen = panfrost_draw_fullscreen;

   pan_blend_shader_cache_init(&dev->blend_shaders, dev->model,
                               &screen->mempools.bin.base);

   GENX(pan_fb_preload_cache_init)
   (&dev->fb_preload_cache, dev->model, &dev->blend_shaders,
    &screen->mempools.bin.base, &screen->mempools.desc.base);

#if PAN_ARCH >= 6
   dev->precomp_cache = GENX(panfrost_precomp_cache_init)(screen);
#endif
}
