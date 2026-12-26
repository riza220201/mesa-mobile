/*
 * Copyright © 2024 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_entrypoints.h"

#define XXH_INLINE_ALL
#include "util/xxhash.h"

#if PAN_ARCH == 9
#include "libpan.h"
#include "libpan_copy.h"
#include "panvk_cmd_precomp.h"
#include "panvk_descriptor_set.h"

/* PANVK_UBO_PUSH: where the GPU finds one pushed word. Dynamic buffers are
 * resolved now (their offsets are fixed when the draw is recorded); other
 * UBOs through their descriptor in the set, read by the gather kernel when
 * the batch runs. Unbound or out-of-range words give 0. */
static void
panvk_ubo_push_src(const struct panvk_descriptor_state *desc_state,
                   const struct panvk_ubo_push_word *w,
                   struct panlib_ubo_word *e)
{
   const struct panvk_descriptor_set *set =
      w->set < MAX_SETS ? desc_state->sets[w->set] : NULL;

   e->src = 0;
   e->offset = w->offset;
   e->flags = PANLIB_UBO_WORD_COUNT_ONE;

   if (!set)
      return;

   if (w->dyn) {
      if (w->idx >= MAX_DYNAMIC_BUFFERS || !set->dyn_bufs[w->idx].dev_addr ||
          (uint64_t)w->offset + 4 > set->dyn_bufs[w->idx].size)
         return;
      e->src = set->dyn_bufs[w->idx].dev_addr +
               desc_state->dyn_buf_offsets[w->set][w->idx] + w->offset;
   } else if (w->idx < set->desc_count && set->descs.dev) {
      e->src = set->descs.dev + (uint64_t)w->idx * PANVK_DESCRIPTOR_SIZE;
      e->flags |= PANLIB_UBO_WORD_FROM_DESC;
   }
}

/* The batch's gather job, queued the first time a draw of the batch pushes
 * UBO words. Its entry list is uploaded in cmd_close_batch(). Returns false
 * on allocation failure. */
static bool
panvk_ubo_gather_job(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;

   if (!batch)
      return false;
   if (batch->ubo_gather.hdr)
      return true;

   struct pan_ptr hdr = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, sizeof(struct panlib_ubo_gather), 16);
   if (!hdr.gpu)
      return false;
   memset(hdr.cpu, 0, sizeof(struct panlib_ubo_gather));

   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   panlib_ubo_gather(&ctx, panlib_1d(PANLIB_UBO_GATHER_WG_COUNT),
                     PANLIB_BARRIER_NONE, hdr.gpu);
   batch->ubo_gather.hdr = hdr.cpu;
   batch->ubo_gather.job_index = batch->vtc_jc.job_index;
   return true;
}
#endif

static VkResult
prepare_push_uniforms(struct panvk_cmd_buffer *cmdbuf,
                      const struct panvk_shader_variant *shader,
                      struct pan_ptr *push_uniforms, uint32_t repeat_count,
                      uint64_t *sysvals,
                      const struct panvk_descriptor_state *desc_state)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);

   if (!shader->fau.total_count) {
      push_uniforms->cpu = NULL;
      push_uniforms->gpu = 0;
      return VK_SUCCESS;
   }

   *push_uniforms = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, shader->fau.total_count * sizeof(uint64_t) * repeat_count,
      sizeof(uint64_t));

   if (!push_uniforms->gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   struct panvk_common_sysvals_inner common_inner;
   memcpy(&common_inner, &sysvals[SYSVALS_COMMON_START],
          sizeof(common_inner));
   common_inner.printf_buffer_address = dev->printf.bo->addr.dev;
#if PAN_ARCH < 9
   common_inner.constant_data = panvk_priv_mem_dev_addr(shader->data_mem);
#endif
   uint64_t *common = (uint64_t *)&common_inner;

   uint64_t *push_consts = cmdbuf->state.push_constants.data;
   uint64_t *faus = push_uniforms->cpu;
   const struct pan_fau_layout *fau = &shader->info.fau;
   uint32_t w;

   for (uint32_t r = 0; r < repeat_count; r++) {
      /* Each repeat owns its own contiguous block of total_count slots. */
      uint64_t *repeat_faus = faus + r * shader->fau.total_count;
      uint32_t fau_idx = 0;

      common_inner.push_uniforms =
         push_uniforms->gpu + r * shader->fau.total_count * sizeof(uint64_t);

      /* After packing, the sysvals come first, followed by the user push
       * constants. The ordering is encoded shader side, so don't re-order
       * these loops. */
      BITSET_FOREACH_SET(w, shader->fau.used_sysvals, MAX_SYSVAL_FAUS) {
         if (w >= SYSVALS_COMMON_START && w < SYSVALS_COMMON_END)
            repeat_faus[fau_idx++] = common[w - SYSVALS_COMMON_START];
         else
            repeat_faus[fau_idx++] = sysvals[w];
      }

      BITSET_FOREACH_SET(w, shader->fau.used_push_consts, MAX_PUSH_CONST_FAUS)
         repeat_faus[fau_idx++] = push_consts[w];
      assert(fau_idx <= shader->fau.total_count);

      pan_fau_foreach_imm(fau, i) {
         bool hi = (i & 1) != 0;
         unsigned idx = i / 2;
         assert(fau_idx <= idx && idx < shader->fau.total_count);

         repeat_faus[idx] =
            (repeat_faus[idx] & ((uint64_t)UINT32_MAX << (32 * !hi))) |
            ((uint64_t)fau->words[i].constant << (32 * hi));
      }

#if PAN_ARCH == 9
      if (shader->fau.ubo_push_count && desc_state) {
         struct panvk_batch *batch = cmdbuf->cur_batch;
         uint32_t *words =
            (uint32_t *)&repeat_faus[shader->fau.ubo_push_start];
         const uint64_t words_gpu =
            common_inner.push_uniforms +
            shader->fau.ubo_push_start * sizeof(uint64_t);

         assert(shader->fau.ubo_push_start +
                   DIV_ROUND_UP(shader->fau.ubo_push_count, 2) <=
                shader->fau.total_count);

         if (!panvk_ubo_gather_job(cmdbuf))
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;

         uint32_t run_first = 0;
         for (uint32_t i = 0; i < shader->fau.ubo_push_count; i++) {
            struct panlib_ubo_word e;

            panvk_ubo_push_src(desc_state, &shader->fau.ubo_push[i], &e);
            e.dst = words_gpu + i * sizeof(uint32_t);
            words[i] = 0;

            /* The next word of the same buffer joins the run. A dynamic
             * buffer's words were bounds-checked one by one above, src is 0
             * when one does not fit. */
            if (i > run_first && i - run_first < PANLIB_UBO_WORD_MAX_RUN) {
               const struct panvk_ubo_push_word *a =
                  &shader->fau.ubo_push[i - 1];
               const struct panvk_ubo_push_word *b = &shader->fau.ubo_push[i];
               struct panlib_ubo_word *run =
                  util_dynarray_top_ptr(&batch->ubo_gather.words,
                                        struct panlib_ubo_word);

               if (a->dyn == b->dyn && a->set == b->set && a->idx == b->idx &&
                   b->offset == a->offset + 4 && !run->src == !e.src) {
                  run->flags += PANLIB_UBO_WORD_COUNT_ONE;
                  continue;
               }
            }

            run_first = i;
            util_dynarray_append(&batch->ubo_gather.words, e);
         }
      }
#endif
   }

   return VK_SUCCESS;
}

#if PAN_ARCH == 9
/* Everything that ends up in the FAU of this shader. False: not comparable. */
static bool
panvk_push_inputs(struct panvk_cmd_buffer *cmdbuf,
                  const struct panvk_shader_variant *shader, uint64_t *key,
                  unsigned *count)
{
   const struct panvk_descriptor_state *desc_state =
      &cmdbuf->state.gfx.desc_state;
   const uint64_t *sysvals = (const uint64_t *)&cmdbuf->state.gfx.sysvals;
   const uint64_t *push_consts = cmdbuf->state.push_constants.data;
   unsigned n = *count;
   uint32_t w;

   key[n++] = (uintptr_t)shader;

   BITSET_FOREACH_SET(w, shader->fau.used_sysvals, MAX_SYSVAL_FAUS) {
      /* The address of the block itself */
      if (w == sysval_fau_start(common, push_uniforms))
         return false;
      if (w != sysval_fau_start(graphics, pilot_dst))
         key[n++] = sysvals[w];
   }

   BITSET_FOREACH_SET(w, shader->fau.used_push_consts, MAX_PUSH_CONST_FAUS)
      key[n++] = push_consts[w];

   for (uint32_t i = 0; i < shader->fau.ubo_push_count; i++) {
      const struct panvk_ubo_push_word *a = &shader->fau.ubo_push[i];

      if (i && a[-1].dyn == a->dyn && a[-1].set == a->set &&
          a[-1].idx == a->idx)
         continue;

      const struct panvk_descriptor_set *set =
         a->set < MAX_SETS ? desc_state->sets[a->set] : NULL;

      if (!set) {
         key[n++] = 0;
      } else if (a->dyn) {
         if (a->idx >= MAX_DYNAMIC_BUFFERS)
            return false;
         key[n++] = set->dyn_bufs[a->idx].dev_addr +
                    desc_state->dyn_buf_offsets[a->set][a->idx];
         key[n++] = set->dyn_bufs[a->idx].size;
      } else {
         key[n++] = set->descs.dev;
         key[n++] = set->desc_count;
      }
   }

   *count = n;
   return true;
}

/* Draws of a batch often differ in their vertex shader inputs only. Find the FAU
 * block of an earlier draw that has the same contents, and with it the results
 * of its pilot. Returns the entry to fill in when there is none (fau == 0).
 * PANVK_V9_NO_FAU_SHARE=1 gives every draw its own (control). */
uint64_t *
panvk_per_arch(cmd_find_fs_fau)(struct panvk_cmd_buffer *cmdbuf,
                                const struct panvk_shader_variant *fs,
                                const struct panvk_shader_variant *pilot)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   uint64_t key[2 * (2 + MAX_SYSVAL_FAUS + MAX_PUSH_CONST_FAUS +
                     2 * PANVK_MAX_UBO_PUSH_WORDS)];
   unsigned n = 0;

   if (!batch || pan_env_flag("PANVK_V9_NO_FAU_SHARE") ||
       !panvk_push_inputs(cmdbuf, fs, key, &n) ||
       (pilot && !panvk_push_inputs(cmdbuf, pilot, key, &n)))
      return NULL;

   const XXH128_hash_t h = XXH3_128bits(key, n * sizeof(key[0]));
   const unsigned slot = h.low64 % ARRAY_SIZE(batch->fs_fau);

   if (batch->fs_fau[slot].hash[0] != h.low64 ||
       batch->fs_fau[slot].hash[1] != h.high64 ||
       batch->fs_fau[slot].gather != batch->ubo_gather.hdr) {
      batch->fs_fau[slot].hash[0] = h.low64;
      batch->fs_fau[slot].hash[1] = h.high64;
      batch->fs_fau[slot].fau = 0;
   }

   return &batch->fs_fau[slot].fau;
}
#endif

VkResult
panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_shader_variant *shader,
   struct pan_ptr *push_uniforms, uint32_t repeat_count)
{
   return prepare_push_uniforms(cmdbuf, shader, push_uniforms, repeat_count,
                                (uint64_t *)&cmdbuf->state.gfx.sysvals,
                                &cmdbuf->state.gfx.desc_state);
}

VkResult
panvk_per_arch(cmd_prepare_compute_push_uniforms)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_shader_variant *shader,
   struct pan_ptr *push_uniforms)
{
   return prepare_push_uniforms(cmdbuf, shader, push_uniforms, 1,
                                (uint64_t *)&cmdbuf->state.compute.sysvals,
                                &cmdbuf->state.compute.desc_state);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdPushConstants2KHR)(
   VkCommandBuffer commandBuffer,
   const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   if (pPushConstantsInfo->stageFlags &
       (VK_SHADER_STAGE_VERTEX_BIT |
        VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
        VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT))
      gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_FRAGMENT_BIT)
      gfx_state_set_dirty(cmdbuf, FS_PUSH_UNIFORMS);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      compute_state_set_dirty(cmdbuf, PUSH_UNIFORMS);

   uint8_t *data =
      (uint8_t *)cmdbuf->state.push_constants.data + pPushConstantsInfo->offset;

   memcpy(data, pPushConstantsInfo->pValues, pPushConstantsInfo->size);
}
