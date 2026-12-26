/*
 * Copyright © 2024 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#include "util/u_atomic.h"
#include "util/os_time.h"

#include "libpan_dgc.h"
#include "nir_builder.h"

#include "vk_log.h"
#include "vk_meta.h"
#include "vk_pipeline.h"

#include "genxml/gen_macros.h"

#include "panvk_buffer.h"
#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_cmd_meta.h"
#include "panvk_cmd_precomp.h"
#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_macros.h"
#include "panvk_query_pool.h"

#include "libpan.h"

static nir_def *
panvk_nir_query_report_dev_addr(nir_builder *b, nir_def *pool_addr,
                                nir_def *query_stride, nir_def *query)
{
   return nir_iadd(b, pool_addr, nir_umul_2x32_64(b, query, query_stride));
}

static nir_def *
panvk_nir_available_dev_addr(nir_builder *b, nir_def *available_addr,
                             nir_def *query)
{
   nir_def *offset = nir_imul_imm(b, query, sizeof(uint32_t));
   return nir_iadd(b, available_addr, nir_u2u64(b, offset));
}

static void
panvk_emit_write_job(struct panvk_cmd_buffer *cmd, struct panvk_batch *batch,
                     enum mali_write_value_type type, uint64_t addr,
                     uint64_t value)
{
   struct pan_ptr job =
      panvk_cmd_alloc_desc(cmd, WRITE_VALUE_JOB);
   if (!job.gpu)
      return;

   void **job_ptr = util_dynarray_grow(&batch->jobs, void *, 1);
   if (!job_ptr) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   *job_ptr = job.cpu;

   pan_section_pack(job.cpu, WRITE_VALUE_JOB, PAYLOAD, payload) {
      payload.type = type;
      payload.address = addr;
      payload.immediate_value = value;
   };

   pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_WRITE_VALUE, true, false, 0, 0,
                  &job, false);
}

static struct panvk_batch *
open_batch(struct panvk_cmd_buffer *cmd, bool *had_batch)
{
   bool res = cmd->cur_batch != NULL;

   if (!res)
      panvk_per_arch(cmd_open_batch)(cmd);

   *had_batch = res;

   return cmd->cur_batch;
}

static void
close_batch(struct panvk_cmd_buffer *cmd, bool had_batch)
{
   if (!had_batch)
      panvk_per_arch(cmd_close_batch)(cmd);
}

static void
panvk_emit_clear_queries(struct panvk_cmd_buffer *cmd,
                         struct panvk_query_pool *pool, bool availaible,
                         uint32_t first_query, uint32_t query_count)
{
   const struct panlib_clear_query_result_args push = {
      .pool_addr = panvk_priv_mem_dev_addr(pool->mem),
      .available_addr = panvk_priv_mem_dev_addr(pool->available_mem),
      .query_stride = pool->query_stride,
      .first_query = first_query,
      .query_count = query_count,
      .report_count = pool->reports_per_query,
      .availaible_value = availaible,
   };

   bool had_batch;
   open_batch(cmd, &had_batch);
   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmd);
   panlib_clear_query_result_struct(&precomp_ctx, panlib_1d(query_count),
                                    PANLIB_BARRIER_NONE, push);
   close_batch(cmd, had_batch);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdResetQueryPool)(VkCommandBuffer commandBuffer,
                                  VkQueryPool queryPool, uint32_t firstQuery,
                                  uint32_t queryCount)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(panvk_query_pool, pool, queryPool);

   if (queryCount == 0)
      return;

   if (cmd->cur_batch && cmd->cur_batch->query_batch)
      panvk_per_arch(cmd_close_batch)(cmd);

   panvk_emit_clear_queries(cmd, pool, false, firstQuery, queryCount);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdWriteTimestamp2)(VkCommandBuffer commandBuffer,
                                   VkPipelineStageFlags2 stage,
                                   VkQueryPool queryPool, uint32_t query)
{
   UNUSED VK_FROM_HANDLE(panvk_cmd_buffer, cmd, commandBuffer);
   UNUSED VK_FROM_HANDLE(panvk_query_pool, pool, queryPool);

#if PAN_ARCH == 9
   if (panvk_v9_timestamps(cmd->vk.base.device)) {
      static int cached_split_batch = -1;
      int split_batch = p_atomic_read_relaxed(&cached_split_batch);
      if (split_batch < 0) {
         split_batch = pan_env_flag("PANVK_V9_TIMESTAMP_SPLIT_BATCH") != NULL;
         p_atomic_set(&cached_split_batch, split_batch);
      }

      const uint32_t count =
         MAX2(util_bitcount(cmd->state.gfx.render.view_mask), 1);
      assert(query <= pool->vk.query_count &&
             count <= pool->vk.query_count - query);

      bool end_sync =
         cmd->cur_batch != NULL &&
         (split_batch || cmd->cur_batch->fb.desc.gpu ||
          cmd->cur_batch->vtc_jc.first_tiler ||
          panvk_batch_job_count(cmd->cur_batch) >= UINT16_MAX - 2 * count - 2);

      if (end_sync)
         panvk_per_arch(cmd_close_batch)(cmd);

      bool had_batch;
      struct panvk_batch *batch = open_batch(cmd, &had_batch);
      if (!batch)
         return;
      had_batch |= end_sync;
      batch->has_timestamp = true;

      for (uint32_t q = query; q < query + count; q++) {
         panvk_emit_write_job(cmd, batch, MALI_WRITE_VALUE_TYPE_SYSTEM_TIMESTAMP,
                              panvk_query_report_dev_addr(pool, q), 0);
         panvk_emit_write_job(cmd, batch, MALI_WRITE_VALUE_TYPE_IMMEDIATE_32,
                              panvk_query_available_dev_addr(pool, q), 1);
      }

      close_batch(cmd, had_batch);
      return;
   }
#endif

   panvk_stub();
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdBeginQueryIndexedEXT)(VkCommandBuffer commandBuffer,
                                        VkQueryPool queryPool, uint32_t query,
                                        VkQueryControlFlags flags,
                                        uint32_t index)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(panvk_query_pool, pool, queryPool);

   /* TODO: transform feedback */
   assert(index == 0);

   if (pool->vk.query_type != VK_QUERY_TYPE_OCCLUSION && cmd->cur_batch &&
       cmd->cur_batch->query_batch)
      panvk_per_arch(cmd_close_batch)(cmd);

   if (cmd->cur_batch && cmd->cur_batch->query_batch &&
       panvk_batch_job_count(cmd->cur_batch) >=
          UINT16_MAX - pool->reports_per_query - 2)
      panvk_per_arch(cmd_close_batch)(cmd);

   bool had_batch;
   struct panvk_batch *batch = open_batch(cmd, &had_batch);
   uint64_t report_addr = panvk_query_report_dev_addr(pool, query);

   switch (pool->vk.query_type) {
#if PAN_ARCH == 9
   case VK_QUERY_TYPE_PIPELINE_STATISTICS: {
      /* PATCH v9: counters start at zero; draws and dispatches add to them
       * (panlib_stats_add), fragment shader invocations use the occlusion
       * counter while no occlusion query needs it. */
      for (unsigned i = 0; i < pool->reports_per_query; i++) {
         panvk_emit_write_job(
            cmd, batch, MALI_WRITE_VALUE_TYPE_IMMEDIATE_64,
            report_addr + i * sizeof(struct panvk_query_report), 0);
      }
      cmd->state.stats.addr = report_addr;
      cmd->state.stats.mask = pool->vk.pipeline_statistics;
      cmd->state.stats.owns_oq = false;
      const uint64_t fs = panvk_v9_stats_counter(cmd, 7);
      if (fs && cmd->state.gfx.occlusion_query.mode ==
                   MALI_OCCLUSION_MODE_DISABLED) {
         cmd->state.gfx.occlusion_query.ptr = fs;
         cmd->state.gfx.occlusion_query.mode = MALI_OCCLUSION_MODE_COUNTER;
         cmd->state.stats.owns_oq = true;
         gfx_state_set_dirty(cmd, OQ);
      }
      break;
   }
#endif
   case VK_QUERY_TYPE_OCCLUSION: {
#if PAN_ARCH == 9
      cmd->state.stats.owns_oq = false;
#endif
      cmd->state.gfx.occlusion_query.ptr = report_addr;
      cmd->state.gfx.occlusion_query.mode = flags & VK_QUERY_CONTROL_PRECISE_BIT
                                               ? MALI_OCCLUSION_MODE_COUNTER
                                               : MALI_OCCLUSION_MODE_PREDICATE;
      gfx_state_set_dirty(cmd, OQ);

      /* From the Vulkan spec:
       *
       *   "When an occlusion query begins, the count of passing samples
       *    always starts at zero."
       *
       */
      for (unsigned i = 0; i < pool->reports_per_query; i++) {
         panvk_emit_write_job(
            cmd, batch, MALI_WRITE_VALUE_TYPE_IMMEDIATE_64,
            report_addr + i * sizeof(struct panvk_query_report), 0);
      }
      break;
   }
   default:
      UNREACHABLE("Unsupported query type");
   }

   close_batch(cmd, had_batch);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdEndQueryIndexedEXT)(VkCommandBuffer commandBuffer,
                                      VkQueryPool queryPool, uint32_t query,
                                      uint32_t index)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(panvk_query_pool, pool, queryPool);

   /* TODO: transform feedback */
   assert(index == 0);

   bool defer = false;
#if PAN_ARCH == 9
   defer = pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION &&
           !cmd->state.stats.addr && pan_env_flag("PANVK_DEFER_OQ");
#endif
   bool end_sync = cmd->cur_batch != NULL && !defer;

   /* Close to ensure we are sync and flush caches */
   if (end_sync)
      panvk_per_arch(cmd_close_batch)(cmd);

   bool had_batch;
   struct panvk_batch *batch = open_batch(cmd, &had_batch);
   if (!batch)
      return;
   had_batch |= end_sync;

   switch (pool->vk.query_type) {
#if PAN_ARCH == 9
   case VK_QUERY_TYPE_PIPELINE_STATISTICS: {
      if (cmd->state.stats.owns_oq) {
         cmd->state.gfx.occlusion_query.ptr = 0;
         cmd->state.gfx.occlusion_query.mode = MALI_OCCLUSION_MODE_DISABLED;
         gfx_state_set_dirty(cmd, OQ);
      }
      memset(&cmd->state.stats, 0, sizeof(cmd->state.stats));
      break;
   }
#endif
   case VK_QUERY_TYPE_OCCLUSION: {
      cmd->state.gfx.occlusion_query.ptr = 0;
      cmd->state.gfx.occlusion_query.mode = MALI_OCCLUSION_MODE_DISABLED;
#if PAN_ARCH == 9
      /* A statistics query still running counts fragment shader
       * invocations again. */
      const uint64_t fs = panvk_v9_stats_counter(cmd, 7);
      if (fs) {
         cmd->state.gfx.occlusion_query.ptr = fs;
         cmd->state.gfx.occlusion_query.mode = MALI_OCCLUSION_MODE_COUNTER;
         cmd->state.stats.owns_oq = true;
      }
#endif
      gfx_state_set_dirty(cmd, OQ);
      break;
   }
   default:
      UNREACHABLE("Unsupported query type");
   }

   uint64_t available_addr = panvk_query_available_dev_addr(pool, query);
   if (defer && !pan_env_flag("PANVK_DEFER_OQ_EARLY_CONTROL")) {
      batch = panvk_per_arch(cmd_query_batch)(cmd);
      if (!batch)
         return;
   }
   panvk_emit_write_job(cmd, batch, MALI_WRITE_VALUE_TYPE_IMMEDIATE_32,
                        available_addr, 1);

   close_batch(cmd, had_batch);
}

static void
panvk_meta_copy_query_pool_results(struct panvk_cmd_buffer *cmd,
                                   struct panvk_query_pool *pool,
                                   uint32_t first_query, uint32_t query_count,
                                   uint64_t dst_addr, uint64_t dst_stride,
                                   VkQueryResultFlags flags)
{
   const struct panlib_copy_query_result_args push = {
      .pool_addr = panvk_priv_mem_dev_addr(pool->mem),
      .available_addr = panvk_priv_mem_dev_addr(pool->available_mem),
      .query_stride = pool->query_stride,
      .first_query = first_query,
      .query_count = query_count,
      .dst_addr = dst_addr,
      .dst_stride = dst_stride,
      .query_type = pool->vk.query_type,
      .flags = flags,
      .report_count = pool->reports_per_query,
   };

   bool had_batch;
   open_batch(cmd, &had_batch);
   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmd);
   panlib_copy_query_result_struct(&precomp_ctx, panlib_1d(query_count),
                                   PANLIB_BARRIER_NONE, push);
   close_batch(cmd, had_batch);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdCopyQueryPoolResults)(
   VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t firstQuery,
   uint32_t queryCount, VkBuffer dstBuffer, VkDeviceSize dstOffset,
   VkDeviceSize stride, VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(panvk_query_pool, pool, queryPool);
   VK_FROM_HANDLE(panvk_buffer, dst_buffer, dstBuffer);

   if (cmd->cur_batch && cmd->cur_batch->query_batch)
      panvk_per_arch(cmd_close_batch)(cmd);

   uint64_t dst_addr = panvk_buffer_gpu_ptr(dst_buffer, dstOffset);
   panvk_meta_copy_query_pool_results(cmd, pool, firstQuery, queryCount,
                                      dst_addr, stride, flags);
}
