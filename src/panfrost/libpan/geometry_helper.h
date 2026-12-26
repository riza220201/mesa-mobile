/*
 * Copyright 2026 panvk-g99-jm contributors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdint.h>
#include "compiler/libcl/libcl.h"

/* Compute jobs of a geometry shader draw whose grid comes from the GPU. */
enum panlib_gs_job {
   PANLIB_GS_JOB_VS = 0,
   PANLIB_GS_JOB_COUNT = 1,
   PANLIB_GS_JOB_MAIN = 2,
   PANLIB_GS_JOB_XFB = 3,
   PANLIB_GS_JOBS = 4,
};

/* Parameters of panlib_gs_setup_indirect(), written by the CPU per draw. */
struct panlib_gs_indirect_params {
   /* VkDrawIndirectCommand or VkDrawIndexedIndirectCommand. */
   uint64_t draw;
   /* u32 draw count of vkCmdDraw*IndirectCount, 0 otherwise. */
   uint64_t draw_count;
   uint64_t index_buffer;
   /* struct poly_vertex_params, poly_geometry_params, poly_heap. */
   uint64_t vp;
   uint64_t p;
   uint64_t heap;
   /* Output mask of the stage before the GS (VS or TES). */
   uint64_t vs_outputs;
   /* COMPUTE jobs parked as NOT_STARTED, 0 when not queued. */
   uint64_t jobs[PANLIB_GS_JOBS];
   /* gl_BaseVertex / gl_BaseInstance sysvals of the software VS push
    * uniforms, 0 when unused. */
   uint64_t first_vertex_sysval;
   uint64_t base_instance_sysval;
   uint32_t index_size_B;
   uint32_t index_buffer_range_el;
   uint32_t prim;
   uint32_t prefix_sum;
   uint32_t max_indices;
   uint32_t shape;
   uint32_t draw_index;
   /* poly_gs_info::atomic_log_words */
   uint32_t atomic_log_words;
};

/* Parameters of panlib_unroll_restart(), written by the CPU per draw. */
struct panlib_unroll_restart_params {
   /* struct poly_heap, the new index buffer is allocated from it. */
   uint64_t heap;
   /* Bound index buffer (without the first index) and its size. */
   uint64_t index_buffer;
   /* VkDrawIndexedIndirectCommand in, and the one the GS draw reads. */
   uint64_t in_draw;
   uint64_t out_draw;
   /* u32 draw count of vkCmdDrawIndexedIndirectCount, 0 otherwise. */
   uint64_t draw_count;
   uint32_t index_buffer_range_el;
   uint32_t index_size_B;
   uint32_t restart_index;
   uint32_t flatshade_first;
   uint32_t prim;
   uint32_t draw_index;
};

/* Parameters of panlib_stats_add(): one draw or dispatch inside a pipeline
 * statistics query. counter[] holds the address of each statistic, indexed
 * by its VkQueryPipelineStatisticFlagBits bit, 0 when not counted. */
#define PANLIB_STATS 11
struct panlib_stats_params {
   uint64_t counter[PANLIB_STATS];
   /* Indirect command (draw, indexed draw or dispatch), 0 when direct. */
   uint64_t cmd;
   /* u32 draw count of vkCmdDraw*IndirectCount, 0 otherwise. */
   uint64_t draw_count;
   /* Indexed indirect draw the tessellator wrote (index count, instances),
    * and the draw a GS wrote, 0 when there is none or it is CPU-known. */
   uint64_t tess_draw;
   uint64_t gs_draw;
   uint64_t cs_invocations;
   uint32_t vertex_count;
   uint32_t instance_count;
   uint32_t prim;
   uint32_t patch_size;
   uint32_t tess_verts_per_prim;
   uint32_t gs_invocations;
   uint32_t gs_count;
   uint32_t gs_instances;
   uint32_t cs_local_size;
   uint32_t compute;
   uint32_t draw_index;
   uint32_t pad;
};

/* Compute jobs of a tessellated draw whose grid comes from the GPU. */
enum panlib_tess_job {
   PANLIB_TESS_JOB_VS = 0,
   PANLIB_TESS_JOB_TCS = 1,
   PANLIB_TESS_JOBS = 2,
};

/* Parameters of panlib_tess_setup_indirect(), written by the CPU per draw. */
struct panlib_tess_indirect_params {
   /* VkDrawIndirectCommand or VkDrawIndexedIndirectCommand. */
   uint64_t draw;
   /* u32 draw count of vkCmdDraw*IndirectCount, 0 otherwise. */
   uint64_t draw_count;
   uint64_t index_buffer;
   /* struct poly_tess_params, poly_vertex_params. */
   uint64_t tess;
   uint64_t vp;
   uint64_t vs_outputs;
   uint64_t jobs[PANLIB_TESS_JOBS];
   uint64_t first_vertex_sysval;
   uint64_t base_instance_sysval;
   uint32_t index_size_B;
   uint32_t index_buffer_range_el;
   uint32_t draw_index;
   uint32_t pad;
};

struct panlib_tes_xfb_params {
   uint64_t draw;
   uint64_t offsets;
   uint64_t job;
   uint32_t stride[4];
   uint32_t size[4];
   uint32_t verts_per_prim;
   uint32_t count;
};

/* Transform feedback of a vertex shader draw. panlib_xfb_draw_setup() works out
 * how many vertices fit in the buffers, panlib_tes_xfb_add() (this is its first
 * member) advances the offsets by that. With primitive restart
 * panlib_xfb_unroll_restart() first writes a list without restarts, and the
 * setup gives the parked capture job its grid. */
struct panlib_xfb_draw_params {
   struct panlib_tes_xfb_params xfb;
   /* Of the draw, the first index applied */
   uint64_t index_buffer;
   /* uint32_t[], room for the draw without any restart */
   uint64_t out_indices;
   /* xfb.num_vertices in the push uniforms of the capture job, or 0 */
   uint64_t num_vertices_sysval;
   /* xfb.limit there, or 0 */
   uint64_t limit_sysval;
   uint32_t index_range_el;
   uint32_t index_size_B;
   uint32_t index_count;
   uint32_t instances;
   /* enum panlib_xfb_topology, or -1: independent primitives */
   int32_t topology;
   /* Captured vertices per instance, by the unrolling with restart */
   uint32_t out_count;
   /* Primitive restart is enabled */
   uint32_t restart;
   uint32_t pad;
};

/* Transform feedback of an indirect vertex shader draw:
 * panlib_xfb_unroll_indirect() reads the command, allocates the index list from
 * the heap and fills what the CPU could not know. */
struct panlib_xfb_indirect_params {
   /* struct panlib_xfb_draw_params; index_buffer and index_range_el are the
    * bound ones there, without the first index */
   uint64_t draw_params;
   /* VkDrawIndirectCommand or VkDrawIndexedIndirectCommand */
   uint64_t draw;
   /* u32 draw count of vkCmdDraw*IndirectCount, 0 otherwise */
   uint64_t draw_count;
   /* struct poly_heap */
   uint64_t heap;
   /* Push uniforms of the capture job, 0 when not used */
   uint64_t index_buffer_sysval;
   uint64_t first_vertex_sysval;
   uint64_t base_instance_sysval;
   /* Attribute descriptors of the capture job (its own copy) and the stride of
    * each one that attrib_mask marks as instance-rate */
   uint64_t attribs;
   uint64_t attrib_strides;
   uint32_t attrib_mask;
   uint32_t draw_index;
};
