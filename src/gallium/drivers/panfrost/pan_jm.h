/*
 * Copyright (C) 2023 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef __PAN_JM_H__
#define __PAN_JM_H__

#include "pan_jc.h"

struct panfrost_jm_context {
   uint32_t handle;
};

struct panfrost_jm_batch {
   /* Job related fields. */
   struct {
      /* Vertex/tiler/compute job chain. */
      struct pan_jc vtc_jc;

      /* Fragment job chain. One job for an ordinary batch, one per layer for
       * a layered framebuffer (see pan_job.h's fb_layer_count). */
      struct pan_jc frag_jc;
   } jobs;
};

#if defined(PAN_ARCH) && PAN_ARCH < 10

#include "genxml/gen_macros.h"
#include "util/u_blitter.h"

struct panfrost_batch;
struct panfrost_context;
struct panfrost_resource;
struct pan_fb_info;
struct pan_tls_info;
struct pipe_draw_info;
struct pipe_grid_info;
struct pipe_draw_start_count_bias;

int GENX(jm_init_context)(struct panfrost_context *ctx);

void GENX(jm_cleanup_context)(struct panfrost_context *ctx);

int
GENX(jm_init_batch)(struct panfrost_batch *batch);

static inline void
GENX(jm_cleanup_batch)(struct panfrost_batch *batch)
{
}

int GENX(jm_submit_batch)(struct panfrost_batch *batch);

static inline void
GENX(jm_prepare_tiler)(struct panfrost_batch *batch, struct pan_fb_info *fb)
{
}

void GENX(jm_preload_fb)(struct panfrost_batch *batch, struct pan_fb_info *fb);
void GENX(jm_emit_fbds)(struct panfrost_batch *batch, struct pan_fb_info *fb,
                        struct pan_tls_info *tls);
void GENX(jm_emit_fragment_job)(struct panfrost_batch *batch,
                                const struct pan_fb_info *pfb);

/* PATCH: run the compute program currently bound to a graphics stage's slot
 * (libpoly's software vertex shader, a geometry shader's MAIN program) as a
 * COMPUTE job in the vertex/tiler chain, x * y one-invocation workgroups,
 * with that stage's resources. Valhall only. */
void GENX(jm_launch_gfx_compute)(struct panfrost_batch *batch,
                                 mesa_shader_stage stage, unsigned x,
                                 unsigned y);
/* PATCH: the same with a non-1 workgroup size (a tessellation control shader's
 * patch). */
void GENX(jm_launch_gfx_compute_wg)(struct panfrost_batch *batch,
                                    mesa_shader_stage stage, unsigned wg_x,
                                    unsigned x, unsigned y);

/* PATCH: the indexed indirect draw a tessellated draw ends in: a
 * MALLOC_VERTEX job parked as NOT_STARTED, patched at execution time by
 * panlib_draw_indexed_indirect_helper from the command the tessellator wrote.
 * `index_size` is the heap index size (4) and `indices` the heap base. */
void GENX(jm_launch_tess_draw)(struct panfrost_batch *batch,
                               const struct pipe_draw_info *info,
                               unsigned drawid_offset,
                               const struct pipe_draw_start_count_bias *draw,
                               unsigned vertex_count, uint64_t out_draw,
                               uint64_t index_base, unsigned index_size);

/* PATCH: a graphics-stage compute job parked for an indirect GS setup. */
uint64_t GENX(jm_launch_gfx_compute_parked)(struct panfrost_batch *batch,
                                            mesa_shader_stage stage);

/* PATCH: the TES transform-feedback compute job, parked and patched by
 * panlib_tes_xfb_setup (queued here, in front of it). Returns the job. */
uint64_t GENX(jm_launch_tess_xfb)(struct panfrost_batch *batch,
                                  uint64_t xfb_params);

void GENX(jm_launch_xfb)(struct panfrost_batch *batch,
                         const struct pipe_draw_info *info, unsigned count);

void GENX(jm_launch_grid)(struct panfrost_batch *batch,
                          const struct pipe_grid_info *info);

void GENX(jm_launch_draw)(struct panfrost_batch *batch,
                          const struct pipe_draw_info *info,
                          unsigned drawid_offset,
                          const struct pipe_draw_start_count_bias *draw,
                          unsigned vertex_count);
void GENX(jm_launch_draw_indirect)(struct panfrost_batch *batch,
                                   const struct pipe_draw_info *info,
                                   unsigned drawid_offset,
                                   const struct pipe_draw_indirect_info *indirect);
void GENX(jm_launch_draw_fullscreen)(struct panfrost_batch *batch,
                                     enum blitter_attrib_type type,
                                     const struct blitter_attrib *attrib);

void GENX(jm_emit_write_timestamp)(struct panfrost_batch *batch,
                                   struct panfrost_resource *dst,
                                   unsigned offset);

#endif /* PAN_ARCH < 10 */

#endif
