/*
 * Copyright © 2021 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_CMD_BUFFER_H
#define PANVK_CMD_BUFFER_H

#ifndef PAN_ARCH
#error "PAN_ARCH must be defined"
#endif

#include <stdint.h>

#include "vulkan/runtime/vk_command_buffer.h"

#include "panvk_cmd_desc_state.h"
#include "panvk_cmd_dispatch.h"
#include "panvk_cmd_draw.h"
#include "panvk_cmd_push_constant.h"
#include "panvk_descriptor_set.h"
#include "panvk_descriptor_set_layout.h"
#include "panvk_device.h"
#include "panvk_macros.h"
#include "panvk_mempool.h"
#include "panvk_shader.h"

#include "pan_jc.h"

#include "util/list.h"

#include "genxml/gen_macros.h"

struct panvk_batch {
   struct list_head node;
   struct util_dynarray jobs;
   struct util_dynarray event_ops;
   struct pan_jc vtc_jc;
   struct pan_jc frag_jc;
   struct panvk_batch *query_batch;
   struct {
      struct pan_ptr desc;
      uint32_t desc_stride;
      uint32_t bo_count;

      /* One slot per color, two more slots for the depth/stencil buffers. */
      struct pan_kmod_bo *bos[MAX_RTS + 2];
      uint32_t layer_count;
   } fb;
   struct {
      struct pan_kmod_bo *src, *dst;
   } blit;
   struct pan_ptr tls;
   struct {
      struct pan_tiler_context ctx;
      struct pan_ptr heap_desc;
      struct pan_ptr ctx_descs;
      struct mali_tiler_heap_packed heap_templ;
      struct mali_tiler_context_packed ctx_templ;
   } tiler;
   struct pan_tls_info tlsinfo;
   unsigned tls_total_size;
   unsigned wls_total_size;
   uint64_t sync_epoch;
   uint8_t overlap_bank;
   bool issued;
   bool has_timestamp;
   /* kbase submission that last ran this batch: a re-issue waits for it. */
   uint64_t kbase_seqno;
   /* PANVK_FRAME_PROF_PASSES: what this batch renders (set at close). */
   struct panvk_frame_prof_pass prof;
#if PAN_ARCH == 9
   struct util_dynarray vertex_jobs;
   struct {
      struct mali_job_header_packed *job;
      struct mali_job_header_packed *unconditional_job;
      uint64_t *list;
      unsigned index;
   } cond_render;
   /* PANVK_UBO_PUSH: the panlib_ubo_gather job of this batch (queued before
    * the first draw that pushes UBO words) and its entries
    * (struct panlib_ubo_word), uploaded when the batch is closed. */
   struct {
      struct util_dynarray words;
      void *hdr;
      unsigned job_index;
   } ubo_gather;
   /* Fragment pilots (struct panvk_pilot_job), queued behind the draws when
    * the batch is closed: only the fragment job reads what they write. */
   struct util_dynarray pilots;
   /* FAU blocks of earlier draws of this batch, for draws that read the same */
   struct panvk_fs_fau_entry {
      uint64_t hash[2];
      uint64_t fau;
      void *gather;
   } fs_fau[32];
   uint64_t tiler_vertex_bytes;
#endif
};

enum panvk_cmd_event_op_type {
   PANVK_EVENT_OP_SET,
   PANVK_EVENT_OP_RESET,
   PANVK_EVENT_OP_WAIT,
};

struct panvk_cmd_event_op {
   enum panvk_cmd_event_op_type type;
   struct panvk_event *event;
};

#if PAN_ARCH == 9
struct panvk_pilot_job {
   struct pan_ptr job;
   /* The job that gathers its UBO words, 0: none */
   unsigned dep;
};
#endif

/* Jobs of the vertex/tiler/compute chain, with those queued at the end */
static inline unsigned
panvk_batch_job_count(const struct panvk_batch *batch)
{
   unsigned count = batch->vtc_jc.job_index;
#if PAN_ARCH == 9
   count += util_dynarray_num_elements(&batch->pilots, struct panvk_pilot_job);
#endif
   return count;
}

struct panvk_cmd_buffer {
   struct vk_command_buffer vk;

   struct panvk_pool desc_pool;
   struct panvk_pool varying_pool;
   struct panvk_pool tls_pool;
   struct list_head batches;
   struct list_head push_sets;
   struct panvk_batch *cur_batch;

   struct {
      struct panvk_cmd_graphics_state gfx;
      struct panvk_cmd_compute_state compute;
      /* The device poly heap was reset by this command buffer (upstream
       * cmd_init_poly_heap for indirect varyings; PATCH v9: also
       * reset_poly_heap_once_v9 for tessellation and geometry shaders). */
      bool uses_poly_heap;
      uint64_t sync_epoch;
#if PAN_ARCH == 9
      struct {
         uint64_t addr;
         uint64_t inherited_addr;
         bool enabled;
         bool inherited;
         bool inverted;
         bool inherited_inverted;
         bool active;
      } cond_render;
#endif
      /* PATCH v9: active pipeline statistics query (addr 0: none). The
       * counters are 64-bit, one per enabled statistic in bit order. */
      struct {
         uint64_t addr;
         uint32_t mask;
         /* Fragment shader invocations are counted with the occlusion
          * counter of the draws while no occlusion query uses it. */
         bool owns_oq;
      } stats;
      struct panvk_push_constant_state push_constants;
      /* PATCH: scratch shared by the batches of this command buffer. The
       * batches of one command buffer never run at the same time on the
       * GPU (one queue, every job chain waits for the one before), so one
       * buffer big enough for the largest batch is enough. Before, every
       * batch with scratch got its own TLS buffer (1-3 MB each), and a
       * frame with a few hundred passes held gigabytes. */
      struct {
         uint64_t tls_ptr, wls_ptr;
         uint64_t tls_size, wls_size;
      } scratch;
   } state;
};

VK_DEFINE_HANDLE_CASTS(panvk_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

/* PATCH v9: address of the counter of statistic bit `bit` in the active
 * pipeline statistics query, 0 when it is not counted. */
static inline uint64_t
panvk_v9_stats_counter(const struct panvk_cmd_buffer *cmdbuf, unsigned bit)
{
   const uint32_t mask = cmdbuf->state.stats.mask;
   if (!cmdbuf->state.stats.addr || !(mask & (1u << bit)))
      return 0;
   return cmdbuf->state.stats.addr +
          8 * (uint64_t)__builtin_popcount(mask & ((1u << bit) - 1));
}

#define panvk_cmd_buffer_obj_list_init(cmdbuf, list_name)                      \
   list_inithead(&(cmdbuf)->list_name)

#define panvk_cmd_buffer_obj_list_cleanup(cmdbuf, list_name)                   \
   do {                                                                        \
      struct panvk_cmd_pool *__pool =                                          \
         container_of(cmdbuf->vk.pool, struct panvk_cmd_pool, vk);             \
      list_splicetail(&(cmdbuf)->list_name, &__pool->list_name);               \
   } while (0)

#define panvk_cmd_buffer_obj_list_reset(cmdbuf, list_name)                     \
   do {                                                                        \
      struct panvk_cmd_pool *__pool =                                          \
         container_of(cmdbuf->vk.pool, struct panvk_cmd_pool, vk);             \
      list_splicetail(&(cmdbuf)->list_name, &__pool->list_name);               \
      list_inithead(&(cmdbuf)->list_name);                                     \
   } while (0)

static inline struct panvk_descriptor_state *
panvk_cmd_get_desc_state(struct panvk_cmd_buffer *cmdbuf,
                         VkPipelineBindPoint bindpoint)
{
   switch (bindpoint) {
   case VK_PIPELINE_BIND_POINT_GRAPHICS:
      return &cmdbuf->state.gfx.desc_state;

   case VK_PIPELINE_BIND_POINT_COMPUTE:
      return &cmdbuf->state.compute.desc_state;

   default:
      assert(!"Unsupported bind point");
      return NULL;
   }
}

extern const struct vk_command_buffer_ops panvk_per_arch(cmd_buffer_ops);

#if PAN_ARCH == 9
void panvk_per_arch(cmd_cond_render_begin)(struct panvk_cmd_buffer *cmdbuf);
void panvk_per_arch(cmd_cond_render_end)(struct panvk_cmd_buffer *cmdbuf);
#endif

struct panvk_batch *
   panvk_per_arch(cmd_open_batch)(struct panvk_cmd_buffer *cmdbuf);

void panvk_per_arch(cmd_close_batch)(struct panvk_cmd_buffer *cmdbuf);

struct panvk_batch *
   panvk_per_arch(cmd_query_batch)(struct panvk_cmd_buffer *cmdbuf);

VkResult panvk_per_arch(cmd_alloc_fb_desc)(struct panvk_cmd_buffer *cmdbuf);

VkResult panvk_per_arch(cmd_alloc_tls_desc)(struct panvk_cmd_buffer *cmdbuf,
                                            bool gfx);

VkResult
   panvk_per_arch(cmd_prepare_tiler_context)(struct panvk_cmd_buffer *cmdbuf,
                                             uint32_t layer_idx);

void panvk_per_arch(cmd_bind_shaders)(struct vk_command_buffer *vk_cmd,
                                      uint32_t stage_count,
                                      const mesa_shader_stage *stages,
                                      struct vk_shader **const shaders);

/* If a job was added to reset the heap, it's job id is returned in 'job_id'
 * so that it can be used in dependencies */
VkResult panvk_per_arch(cmd_init_poly_heap)(struct panvk_cmd_buffer *cmdbuf,
                                            unsigned *job_id);

#endif
