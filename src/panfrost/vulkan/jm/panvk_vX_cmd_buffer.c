/*
 * Copyright © 2021 Collabora Ltd.
 *
 * Derived from tu_cmd_buffer.c which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "util/u_atomic.h"
#include "genxml/gen_macros.h"

#include "panvk_buffer.h"
#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#if PAN_ARCH == 9
#include "libpan_copy.h"
#include "draw_helper.h"
#include "panvk_cmd_precomp.h"
#endif
#include "panvk_cmd_desc_state.h"
#include "panvk_cmd_draw.h"
#include "panvk_cmd_frame_shaders.h"
#include "panvk_cmd_pool.h"
#include "panvk_cmd_push_constant.h"
#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_instance.h"
#include "panvk_meta.h"
#include "panvk_physical_device.h"
#include "panvk_priv_bo.h"

#include "pan_desc.h"
#include "pan_encoder.h"
#include "pan_props.h"
#include "pan_samples.h"

#include "drm-uapi/drm_fourcc.h"
#include "poly/geometry.h"
#include "vk_descriptor_update_template.h"
#include "vk_format.h"
#include "pan_v9_trace.h"
#include "panfrost/lib/pan_env.h"

static void
panvk_debug_dump_blob(const char *name, const void *ptr, size_t size,
                      uint64_t gpu)
{
   const uint8_t *b = ptr;

   PAN_V9_TRACE( "[PANVK_DEBUG_%s] gpu=0x%llx size=%zu\\n",
           name, (unsigned long long)gpu, size);

   for (size_t row = 0; row < size; row += 16) {
      PAN_V9_TRACE( "[PANVK_DEBUG_%s] +%03zu:", name, row);
      size_t end = row + 16 < size ? row + 16 : size;

      for (size_t i = row; i < end; i++)
         PAN_V9_TRACE( " %02x", b[i]);

      PAN_V9_TRACE( "\\n");
   }
}

static VkResult
panvk_cmd_prepare_fragment_job(struct panvk_cmd_buffer *cmdbuf, uint64_t fbd)
{
   const struct pan_fb_layout *fb = &cmdbuf->state.gfx.render.fb.layout;
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr job_ptr = panvk_cmd_alloc_desc(cmdbuf, FRAGMENT_JOB);

   if (!job_ptr.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   pan_section_pack(job_ptr.cpu, FRAGMENT_JOB, PAYLOAD, payload) {
      assert(pan_fb_bbox_is_valid(fb->tiling_area_px));
      payload.bound_min_x = fb->tiling_area_px.min_x >> MALI_TILE_SHIFT;
      payload.bound_min_y = fb->tiling_area_px.min_y >> MALI_TILE_SHIFT;
      payload.bound_max_x = fb->tiling_area_px.max_x >> MALI_TILE_SHIFT;
      payload.bound_max_y = fb->tiling_area_px.max_y >> MALI_TILE_SHIFT;

      payload.framebuffer = fbd;
   }

   pan_section_pack(job_ptr.cpu, FRAGMENT_JOB, HEADER, header) {
      header.type = MALI_JOB_TYPE_FRAGMENT;
      header.index = 1;
   }

   pan_jc_add_job(&batch->frag_jc, MALI_JOB_TYPE_FRAGMENT, false, false, 0, 0,
                  &job_ptr, false);

   panvk_debug_dump_blob("FRAGJOB", job_ptr.cpu,
                         pan_size(FRAGMENT_JOB), job_ptr.gpu);

   util_dynarray_append(&batch->jobs, job_ptr.cpu);
   return VK_SUCCESS;
}

static bool
tls_per_batch(void)
{
   static int cached_v = -1;
   int v = p_atomic_read_relaxed(&cached_v);
   if (v < 0) {
      v = pan_env_flag("PANVK_TLS_PER_BATCH") != NULL;
      p_atomic_set(&cached_v, v);
   }
   return v;
}

#if PAN_ARCH == 9
/* PANVK_UBO_PUSH: hand the entries recorded for this batch to its
 * panlib_ubo_gather job (see panvk_vX_cmd_push_constant.c). */
static void
panvk_ubo_gather_close(struct panvk_cmd_buffer *cmdbuf,
                       struct panvk_batch *batch)
{
   struct panlib_ubo_gather *hdr = batch->ubo_gather.hdr;
   const unsigned n = util_dynarray_num_elements(&batch->ubo_gather.words,
                                                 struct panlib_ubo_word);

   if (hdr && n) {
      struct pan_ptr mem = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc, n * sizeof(struct panlib_ubo_word), 16);

      if (mem.gpu) {
         memcpy(mem.cpu, batch->ubo_gather.words.data,
                n * sizeof(struct panlib_ubo_word));
         hdr->words = mem.gpu;
         hdr->count = n;
      }
   }
   util_dynarray_fini(&batch->ubo_gather.words);
   batch->ubo_gather.hdr = NULL;
   batch->ubo_gather.job_index = 0;
}

static struct mali_job_header_packed *
panvk_cond_job_cpu(struct panvk_cmd_buffer *cmdbuf, uint64_t gpu)
{
   struct list_head *lists[] = {&cmdbuf->desc_pool.bos,
                                &cmdbuf->desc_pool.big_bos};
   for (unsigned i = 0; i < ARRAY_SIZE(lists); i++) {
      list_for_each_entry(struct panvk_priv_bo, bo, lists[i], node) {
         if (gpu >= bo->addr.dev &&
             gpu - bo->addr.dev <= pan_kmod_bo_size(bo->bo) - pan_size(JOB_HEADER))
            return (void *)((uint8_t *)bo->addr.host + gpu - bo->addr.dev);
      }
   }
   UNREACHABLE("Conditional job outside descriptor pool");
}

static void
panvk_cond_render_dirty(struct panvk_cmd_buffer *cmdbuf)
{
   gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);
   gfx_state_set_dirty(cmdbuf, FS_PUSH_UNIFORMS);
   compute_state_set_dirty(cmdbuf, PUSH_UNIFORMS);
}

static void
panvk_cond_render_open(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   assert(batch && !batch->cond_render.job);

   struct pan_ptr list =
      panvk_cmd_alloc_dev_mem(cmdbuf, desc, sizeof(uint64_t), 8);
   if (!list.gpu)
      return;
   *(uint64_t *)list.cpu = 0;

   const unsigned before = batch->vtc_jc.job_index;
   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   const uint64_t addr = cmdbuf->state.cond_render.enabled
                            ? cmdbuf->state.cond_render.addr
                            : cmdbuf->state.cond_render.inherited_addr;
   const bool inverted = cmdbuf->state.cond_render.enabled
                            ? cmdbuf->state.cond_render.inverted
                            : cmdbuf->state.cond_render.inherited_inverted;
   panlib_v9_cond_render(
      &ctx, panlib_1d(1),
      PANLIB_BARRIER_JM_BARRIER | PANLIB_BARRIER_JM_SUPPRESS_PREFETCH,
      addr, inverted, list.gpu);
   if (batch->vtc_jc.job_index != before + 1) {
      vk_command_buffer_set_error(&cmdbuf->vk, VK_ERROR_UNKNOWN);
      return;
   }
   batch->cond_render.job = batch->vtc_jc.prev_job;
   batch->cond_render.index = batch->vtc_jc.job_index;
   batch->cond_render.list = list.cpu;
}

static void
panvk_cond_render_close(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   if (!batch || !batch->cond_render.job)
      return;

   panvk_ubo_gather_close(cmdbuf, batch);
   pan_unpack(batch->cond_render.job, JOB_HEADER, pred);
   const unsigned count = batch->vtc_jc.job_index - pred.index;
   struct pan_ptr list = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, (1 + 2 * count) * sizeof(uint64_t), 8);
   if (!list.gpu)
      return;
   uint64_t *entries = list.cpu;
   entries[0] = 0;
   for (uint64_t next = pred.next; next;) {
      struct mali_job_header_packed *job = panvk_cond_job_cpu(cmdbuf, next);
      pan_unpack(job, JOB_HEADER, h);
      if (job != batch->cond_render.unconditional_job) {
         assert(entries[0] < count);
         entries[1 + 2 * entries[0]] = next;
         entries[2 + 2 * entries[0]] = h.type;
         entries[0]++;

         if (!h.dependency_1)
            h.dependency_1 = pred.index;
         else if (!h.dependency_2)
            h.dependency_2 = pred.index;
         else if (h.dependency_1 < pred.index && h.dependency_2 < pred.index)
            h.barrier = true;
         pan_pack(job, JOB_HEADER, cfg) {
            cfg = h;
         }
      }
      next = h.next;
   }
   *batch->cond_render.list = list.gpu;
   memset(&batch->cond_render, 0, sizeof(batch->cond_render));
   panvk_cond_render_dirty(cmdbuf);
}

void
panvk_per_arch(cmd_cond_render_begin)(struct panvk_cmd_buffer *cmdbuf)
{
   assert(!cmdbuf->state.cond_render.active);
   if (!cmdbuf->state.cond_render.enabled && !cmdbuf->state.cond_render.inherited)
      return;

   if (cmdbuf->cur_batch &&
       panvk_batch_job_count(cmdbuf->cur_batch) + 32 >= UINT16_MAX)
      panvk_per_arch(cmd_close_batch)(cmdbuf);
   if (cmdbuf->cur_batch)
      panvk_ubo_gather_close(cmdbuf, cmdbuf->cur_batch);
   panvk_cond_render_dirty(cmdbuf);
   cmdbuf->state.cond_render.active = true;
   if (cmdbuf->cur_batch)
      panvk_cond_render_open(cmdbuf);
   else
      panvk_per_arch(cmd_open_batch)(cmdbuf);
}

void
panvk_per_arch(cmd_cond_render_end)(struct panvk_cmd_buffer *cmdbuf)
{
   if (!cmdbuf->state.cond_render.active)
      return;
   panvk_cond_render_close(cmdbuf);
   cmdbuf->state.cond_render.active = false;
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdBeginConditionalRendering2EXT)(
   VkCommandBuffer commandBuffer,
   const VkConditionalRenderingBeginInfo2EXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   cmdbuf->state.cond_render.enabled = true;
   cmdbuf->state.cond_render.addr =
      pConditionalRenderingBegin->addressRange.address;
   cmdbuf->state.cond_render.inverted =
      pConditionalRenderingBegin->flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdEndConditionalRenderingEXT)(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   cmdbuf->state.cond_render.enabled = false;
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdExecuteCommands)(VkCommandBuffer commandBuffer,
                                   uint32_t commandBufferCount,
                                   const VkCommandBuffer *pCommandBuffers)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, primary, commandBuffer);
   const struct vk_device_dispatch_table *disp =
      primary->vk.base.device->command_dispatch_table;
   const __typeof__(primary->state.cond_render) saved = primary->state.cond_render;
   assert(!saved.active);

   for (uint32_t i = 0; i < commandBufferCount; i++) {
      VK_FROM_HANDLE(panvk_cmd_buffer, secondary, pCommandBuffers[i]);

      primary->state.cond_render.enabled = false;
      primary->state.cond_render.inherited = saved.enabled || saved.inherited;
      primary->state.cond_render.inherited_addr =
         saved.enabled ? saved.addr : saved.inherited_addr;
      primary->state.cond_render.inherited_inverted =
         saved.enabled ? saved.inverted : saved.inherited_inverted;

      vk_cmd_queue_execute(&secondary->vk.cmd_queue, commandBuffer, disp);
      assert(!primary->state.cond_render.active);
      primary->state.cond_render = saved;
   }
}
#endif

static void
panvk_destroy_batch(struct panvk_cmd_buffer *cmdbuf, struct panvk_batch *batch)
{
   if (batch->query_batch)
      panvk_destroy_batch(cmdbuf, batch->query_batch);
   util_dynarray_fini(&batch->jobs);
   util_dynarray_fini(&batch->event_ops);
#if PAN_ARCH == 9
   util_dynarray_fini(&batch->ubo_gather.words);
   util_dynarray_fini(&batch->pilots);
   util_dynarray_fini(&batch->vertex_jobs);
#endif
   vk_free(&cmdbuf->vk.pool->alloc, batch);
}

static void
panvk_close_query_batch(struct panvk_cmd_buffer *cmdbuf,
                       struct panvk_batch *batch)
{
   if (batch->query_batch) {
      list_addtail(&batch->query_batch->node, &cmdbuf->batches);
      batch->query_batch = NULL;
   }
}

void
panvk_per_arch(cmd_close_batch)(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;

   if (!batch)
      return;

   assert(batch);

#if PAN_ARCH == 9
   panvk_cond_render_close(cmdbuf);
   util_dynarray_foreach(&batch->pilots, struct panvk_pilot_job, p) {
      util_dynarray_append(&batch->jobs, p->job.cpu);
      pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false, false, 0,
                     p->dep, &p->job, false);
   }
   util_dynarray_clear(&batch->pilots);
   panvk_ubo_gather_close(cmdbuf, batch);
#endif

   if (!batch->fb.desc.gpu && !batch->vtc_jc.first_job) {
      if (util_dynarray_num_elements(&batch->event_ops,
                                     struct panvk_cmd_event_op) == 0) {
         /* Content-less batch, let's drop it */
         panvk_close_query_batch(cmdbuf, batch);
         panvk_destroy_batch(cmdbuf, batch);
      } else {
         /* Batch has no jobs but is needed for synchronization, let's add a
          * NULL job so the SUBMIT ioctl doesn't choke on it.
          */
         struct pan_ptr ptr = panvk_cmd_alloc_desc(cmdbuf, JOB_HEADER);

         if (ptr.gpu) {
            util_dynarray_append(&batch->jobs, ptr.cpu);
            pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_NULL, false, false, 0,
                           0, &ptr, false);
         }

         list_addtail(&batch->node, &cmdbuf->batches);
         panvk_close_query_batch(cmdbuf, batch);
      }
      cmdbuf->cur_batch = NULL;
      return;
   }

   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(dev->vk.physical);

   list_addtail(&batch->node, &cmdbuf->batches);

   if (batch->tlsinfo.tls.size) {
      unsigned thread_tls_alloc =
         pan_query_thread_tls_alloc(&phys_dev->kmod.dev->props);
      unsigned core_id_range =
         pan_query_core_id_range(&phys_dev->kmod.dev->props);

      unsigned size = pan_get_total_stack_size(batch->tlsinfo.tls.size,
                                               thread_tls_alloc, core_id_range);
      batch->tls_total_size = size;
      /* PATCH: reuse the command buffer's scratch when it is big enough
       * (see panvk_cmd_buffer.h). A smaller per-thread size in the TLS
       * descriptor only uses the start of a larger buffer.
       * PANVK_TLS_PER_BATCH=1 keeps one buffer per batch (control). */
      if (!tls_per_batch() && cmdbuf->state.scratch.tls_size >= size) {
         batch->tlsinfo.tls.ptr = cmdbuf->state.scratch.tls_ptr;
      } else {
         batch->tlsinfo.tls.ptr =
            panvk_cmd_alloc_dev_mem(cmdbuf, tls, size, 4096).gpu;
         if (batch->tlsinfo.tls.ptr) {
            cmdbuf->state.scratch.tls_ptr = batch->tlsinfo.tls.ptr;
            cmdbuf->state.scratch.tls_size = size;
         }
      }
   }

   if (batch->tlsinfo.wls.size) {
      assert(batch->wls_total_size);
      if (!tls_per_batch() &&
          cmdbuf->state.scratch.wls_size >= batch->wls_total_size) {
         batch->tlsinfo.wls.ptr = cmdbuf->state.scratch.wls_ptr;
      } else {
         batch->tlsinfo.wls.ptr =
            panvk_cmd_alloc_dev_mem(cmdbuf, tls, batch->wls_total_size, 4096)
               .gpu;
         if (batch->tlsinfo.wls.ptr) {
            cmdbuf->state.scratch.wls_ptr = batch->tlsinfo.wls.ptr;
            cmdbuf->state.scratch.wls_size = batch->wls_total_size;
         }
      }
   }

   if (batch->tls.cpu)
      GENX(pan_emit_tls)(&batch->tlsinfo, batch->tls.cpu);

   if (batch->fb.desc.cpu &&
       (cmdbuf->cur_batch->vtc_jc.first_tiler ||
        cmdbuf->state.gfx.render.fb.needs_store)) {
      panvk_per_arch(cmd_select_tile_size)(cmdbuf);

      /* At this point, we should know sample count and the tile size should
       * have been calculated
       */
      const struct panvk_rendering_state *render = &cmdbuf->state.gfx.render;
      assert(render->fb.layout.sample_count > 0);
      assert(render->fb.layout.tile_size_px > 0);

      const uint8_t sample_count = render->fb.layout.sample_count;
      struct pan_fb_desc_info fbd_info = {
         .fb = &render->fb.layout,
         .load = render->fb.needs_load ? &render->fb.load :
                                         &render->fb.spill.load,
         .store = render->fb.needs_store ? &render->fb.store :
                                           &render->fb.spill.store,
         .sample_pos_array_pointer = dev->sample_positions->addr.dev +
            pan_sample_positions_offset(pan_sample_pattern(sample_count)),
         .provoking_vertex_first =
            cmdbuf->state.gfx.render.first_provoking_vertex != U_TRISTATE_NO,
         .tls = &batch->tlsinfo,
         .tiler_ctx = &batch->tiler.ctx,
      };

      struct pan_fb_frame_shaders fs;
      VkResult result = panvk_per_arch(cmd_get_frame_shaders)(
         cmdbuf, &render->fb.layout, fbd_info.load,
         render->fb.needs_store ? &render->fb.resolve : NULL, &fs);
      if (result != VK_SUCCESS) {
         cmdbuf->cur_batch = NULL;
         return;
      }

      if (dev->frame_prof.passes) {
         const struct pan_fb_layout *l = &render->fb.layout;
         const struct pan_fb_load *ld = fbd_info.load;
         const struct pan_fb_store *st = fbd_info.store;
         struct panvk_frame_prof_pass *pp = &batch->prof;

         pp->width = MIN2(l->width_px, UINT16_MAX);
         pp->height = MIN2(l->height_px, UINT16_MAX);
         pp->tile_px = MIN2(l->tile_size_px, UINT16_MAX);
         pp->samples = l->sample_count;
         pp->rts = l->rt_count;
         pp->zs = l->z_format != PIPE_FORMAT_NONE ||
                  l->s_format != PIPE_FORMAT_NONE;
         pp->cont = !render->fb.needs_load;
         for (unsigned i = 0; i < l->rt_count && i < PAN_MAX_RTS; i++) {
            pp->loads += ld->rts[i].in_bounds_load == PAN_FB_LOAD_IMAGE;
            if (st->rts[i].store) {
               pp->stores++;
               const struct pan_image *img =
                  st->rts[i].iview
                     ? pan_image_view_get_plane(st->rts[i].iview, 0).image
                     : NULL;
               pp->afbc += img && drm_is_afbc(img->props.modifier);
            }
         }
         pp->loads += (ld->z.in_bounds_load == PAN_FB_LOAD_IMAGE) +
                      (ld->s.in_bounds_load == PAN_FB_LOAD_IMAGE);
         pp->stores += st->zs.store + st->s.store;
      }

      uint32_t view_mask = cmdbuf->state.gfx.render.view_mask;
      assert(view_mask == 0 || util_bitcount(view_mask) <= batch->fb.layer_count);
      uint32_t enabled_layer_count = view_mask ?
         util_bitcount(view_mask) :
         batch->fb.layer_count;

      const bool has_zs_ext = pan_fb_has_zs(&render->fb.layout);
      for (uint32_t i = 0; i < enabled_layer_count; i++) {
         uint32_t layer_id = (view_mask != 0) ? u_bit_scan(&view_mask) : i;
         VkResult result;

         result = panvk_per_arch(cmd_prepare_tiler_context)(cmdbuf, layer_id);
         if (result != VK_SUCCESS)
            break;

         const struct pan_ptr fbd =
            pan_ptr_offset(batch->fb.desc, batch->fb.desc_stride * layer_id);
         uint64_t tagged_fbd_ptr = fbd.gpu;

         fbd_info.layer = layer_id;
         fbd_info.frame_shaders = fs;
         /* Bifrost has one set of pre/post frame DCDs per layer. v9 has one
          * set for all layers (alloc_pre_post_dcds() allocates 3 * 1 and the
          * frame shader reads the layer from the FBD frame argument), so on
          * v9 the per-layer offset pointed past the allocation. That went
          * unnoticed while only layer 0 received geometry: the preload runs
          * in "intersect" mode, i.e. only on tiles with primitives. With
          * layered rendering, the fragment job of layer 1 was TERMINATED
          * (CTS indirect_draw_multiview, multiview.masks with LOAD). */
         if (PAN_ARCH < 9 || pan_env_flag("PANVK_V9_DCD_PER_LAYER"))
            fbd_info.frame_shaders.dcd_pointer += layer_id * 3 * pan_size(DRAW);

         const struct pan_fb_descs fb_descs = {
            .fbd = fbd.cpu,
            .zs_crc = has_zs_ext ? fbd.cpu + pan_size(FRAMEBUFFER) : NULL,
            .rts = has_zs_ext ? fbd.cpu + pan_size(FRAMEBUFFER) +
                                   pan_size(ZS_CRC_EXTENSION)
                              : fbd.cpu + pan_size(FRAMEBUFFER),
         };
         tagged_fbd_ptr |= GENX(pan_emit_fb_desc)(&fbd_info, &fb_descs);

         panvk_debug_dump_blob("FBD", fbd.cpu,
                               batch->fb.desc_stride, fbd.gpu);
         PAN_V9_TRACE(
                 "[PANVK_DEBUG_FBD] tagged_ptr=0x%llx stride=%u\n",
                 (unsigned long long)tagged_fbd_ptr,
                 batch->fb.desc_stride);

         result = panvk_cmd_prepare_fragment_job(cmdbuf, tagged_fbd_ptr);
         if (result != VK_SUCCESS)
            break;
      }

      /* We've now done the load.  Everything from now on should spill */
      cmdbuf->state.gfx.render.fb.needs_load = false;
   }

   panvk_close_query_batch(cmdbuf, batch);
   cmdbuf->cur_batch = NULL;
}

VkResult
panvk_per_arch(cmd_alloc_fb_desc)(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;

   if (batch->fb.desc.gpu)
      return VK_SUCCESS;

   struct panvk_rendering_state *render = &cmdbuf->state.gfx.render;
   const struct pan_fb_layout *fb = &render->fb.layout;
   bool has_zs_ext = pan_fb_has_zs(fb);
   batch->fb.layer_count = render->layer_count;
   unsigned fbd_size = pan_size(FRAMEBUFFER);

   if (has_zs_ext)
      fbd_size = ALIGN_POT(fbd_size, pan_alignment(ZS_CRC_EXTENSION)) +
                 pan_size(ZS_CRC_EXTENSION);

   fbd_size = ALIGN_POT(fbd_size, pan_alignment(RENDER_TARGET)) +
              (fb->rt_count * pan_size(RENDER_TARGET));

   batch->fb.bo_count = cmdbuf->state.gfx.render.fb.bo_count;
   memcpy(batch->fb.bos, cmdbuf->state.gfx.render.fb.bos,
          batch->fb.bo_count * sizeof(batch->fb.bos[0]));

   batch->fb.desc =
      panvk_cmd_alloc_dev_mem(cmdbuf, desc, fbd_size * batch->fb.layer_count,
                              pan_alignment(FRAMEBUFFER));
   batch->fb.desc_stride = fbd_size;

   return batch->fb.desc.gpu ? VK_SUCCESS : VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

VkResult
panvk_per_arch(cmd_alloc_tls_desc)(struct panvk_cmd_buffer *cmdbuf, bool gfx)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;

   assert(batch);
   if (!batch->tls.gpu) {
      batch->tls = panvk_cmd_alloc_desc(cmdbuf, LOCAL_STORAGE);
      if (!batch->tls.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   return VK_SUCCESS;
}

VkResult
panvk_per_arch(cmd_prepare_tiler_context)(struct panvk_cmd_buffer *cmdbuf,
                                          uint32_t layer_idx)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(cmdbuf->vk.base.device->physical);
   struct panvk_batch *batch = cmdbuf->cur_batch;
   uint64_t tiler_desc;

   if (batch->tiler.ctx_descs.gpu) {
      tiler_desc =
         batch->tiler.ctx_descs.gpu + (pan_size(TILER_CONTEXT) * layer_idx);
      goto out_set_layer_ctx;
   }

   const struct pan_fb_layout *fb = &cmdbuf->state.gfx.render.fb.layout;
   uint32_t layer_count = cmdbuf->state.gfx.render.layer_count;
   batch->tiler.heap_desc = panvk_cmd_alloc_desc(cmdbuf, TILER_HEAP);
   batch->tiler.ctx_descs =
      panvk_cmd_alloc_desc_array(cmdbuf, layer_count, TILER_CONTEXT);
   if (!batch->tiler.heap_desc.gpu || !batch->tiler.ctx_descs.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   tiler_desc =
      batch->tiler.ctx_descs.gpu + (pan_size(TILER_CONTEXT) * layer_idx);

   pan_pack(&batch->tiler.heap_templ, TILER_HEAP, cfg) {
      cfg.size = pan_kmod_bo_size(dev->tiler_heap->bo);
      cfg.base = dev->tiler_heap->addr.dev;
      cfg.bottom = dev->tiler_heap->addr.dev;
      cfg.top = cfg.base + cfg.size;
#if PAN_ARCH == 9
      if (dev->tiler_heap->bo->flags & PAN_KMOD_BO_FLAG_TILER_HEAP)
         cfg.top = cfg.base + MIN2(cfg.size, PAN_KMOD_TILER_HEAP_CHUNK_SIZE);
#endif
   }

   pan_pack(&batch->tiler.ctx_templ, TILER_CONTEXT, cfg) {
      cfg.hierarchy_mask = panvk_select_tiler_hierarchy_mask(
         phys_dev, &cmdbuf->state.gfx,
         panvk_tiler_heap_plan_size(pan_kmod_bo_size(dev->tiler_heap->bo)));

      /* PANVK_TILER_HMASK=<mask>: replace the hierarchy mask (bit n = bins
       * of 16 << n pixels). G57 reports 8 levels, so we enable all of them
       * (0xff); the system driver uses 0xaa (32/128/512/2048) in Tomb
       * Raider. Off by default (A/B knob). The top bit is always kept so
       * one level still covers the whole framebuffer. */
      static int cached_hmask_override = -1;
      int hmask_override = p_atomic_read_relaxed(&cached_hmask_override);
      if (hmask_override < 0) {
         const char *v = pan_env_flag("PANVK_TILER_HMASK");
         hmask_override = v ? (int)(strtoul(v, NULL, 0) & 0xff) : 0;
         p_atomic_set(&cached_hmask_override, hmask_override);
      }
      if (hmask_override)
         cfg.hierarchy_mask = hmask_override | 0x80;
      cfg.fb_width = fb->width_px;
      cfg.fb_height = fb->height_px;
      cfg.heap = batch->tiler.heap_desc.gpu;
      cfg.sample_pattern = pan_sample_pattern(fb->sample_count);
#if PAN_ARCH >= 9
      /* Valhall selects the provoking vertex in the tiler context rather than
       * per-draw. jm_emit_tiler_desc() in src/gallium/drivers/panfrost/pan_jm.c
       * sets this under the same #if; without it the tiler uses the wrong
       * winding for the first vertex. */
      cfg.first_provoking_vertex =
         cmdbuf->state.gfx.render.first_provoking_vertex == U_TRISTATE_YES;
#endif
   }

   {
      PAN_V9_TRACE( "[PANVK_DEBUG_TILERCTX] 192 byte Tiler Context desc:");
      uint8_t *tcb = (uint8_t *)&batch->tiler.ctx_templ;
      for (int i = 0; i < 192; i++) PAN_V9_TRACE( " %02x", tcb[i]);
      PAN_V9_TRACE( "\n");
      PAN_V9_TRACE( "[PANVK_DEBUG_TILERHEAP] 32 byte Tiler Heap desc:");
      uint8_t *thb = (uint8_t *)&batch->tiler.heap_templ;
      for (int i = 0; i < 32; i++) PAN_V9_TRACE( " %02x", thb[i]);
      PAN_V9_TRACE( "\n");
   }

   memcpy(batch->tiler.heap_desc.cpu, &batch->tiler.heap_templ,
          sizeof(batch->tiler.heap_templ));

   struct mali_tiler_context_packed *ctxs = batch->tiler.ctx_descs.cpu;

   assert(layer_count > 0);
   for (uint32_t i = 0; i < layer_count; i++) {
      STATIC_ASSERT(
         !(pan_size(TILER_CONTEXT) & (pan_alignment(TILER_CONTEXT) - 1)));

      memcpy(&ctxs[i], &batch->tiler.ctx_templ, sizeof(*ctxs));
   }

out_set_layer_ctx:
   if (PAN_ARCH >= 9) {
      batch->tiler.ctx.valhall.desc = tiler_desc;
      /* JM v9 uses one tiler context per layer and drops the hardware layer
       * write (lower_layer_writes), so every primitive lands in internal
       * layer 0 of its own context. The FBD picks the primitive list with
       * internal_layer_index = layer - layer_offset (pan_emit_fbd), which
       * must therefore be 0. With layer_offset left at 0 the fragment job of
       * layer N read list N of a one-layer context: empty for N = 1, and the
       * job was TERMINATED for N >= 2. */
      assert(layer_idx <= UINT8_MAX);
      batch->tiler.ctx.valhall.layer_offset = layer_idx;
   } else {
      batch->tiler.ctx.bifrost.desc = tiler_desc;
   }

   return VK_SUCCESS;
}

#if PAN_ARCH >= 9
DEBUG_GET_ONCE_BOOL_OPTION(no_tiler_chain, "PANVK_V9_NO_TILER_CHAIN", true)
#endif

static struct panvk_batch *
panvk_alloc_batch(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_batch *batch =
      vk_zalloc(&cmdbuf->vk.pool->alloc, sizeof(*batch), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!batch) {
      vk_command_buffer_set_error(&cmdbuf->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }
   batch->jobs = UTIL_DYNARRAY_INIT;
   batch->event_ops = UTIL_DYNARRAY_INIT;
   batch->sync_epoch = cmdbuf->state.sync_epoch;
#if PAN_ARCH == 9
   batch->ubo_gather.words = UTIL_DYNARRAY_INIT;
   batch->pilots = UTIL_DYNARRAY_INIT;
   batch->vertex_jobs = UTIL_DYNARRAY_INIT;
#endif
#if PAN_ARCH >= 9
   /* See pan_jc::no_tiler_chain. */
   batch->vtc_jc.no_tiler_chain = debug_get_option_no_tiler_chain();
#endif
   return batch;
}

struct panvk_batch *
panvk_per_arch(cmd_open_batch)(struct panvk_cmd_buffer *cmdbuf)
{
   assert(!cmdbuf->cur_batch);
   cmdbuf->cur_batch = panvk_alloc_batch(cmdbuf);
#if PAN_ARCH == 9
   if (cmdbuf->cur_batch && cmdbuf->state.cond_render.active)
      panvk_cond_render_open(cmdbuf);
#endif
   return cmdbuf->cur_batch;
}

struct panvk_batch *
panvk_per_arch(cmd_query_batch)(struct panvk_cmd_buffer *cmdbuf)
{
   assert(cmdbuf->cur_batch);
   if (!cmdbuf->cur_batch->query_batch)
      cmdbuf->cur_batch->query_batch = panvk_alloc_batch(cmdbuf);
   return cmdbuf->cur_batch->query_batch;
}

VkResult
panvk_per_arch(cmd_init_poly_heap)(struct panvk_cmd_buffer *cmdbuf,
                                   unsigned *job_id)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct panvk_batch *batch = cmdbuf->cur_batch;

   /* The first time poly_heap is used in a primary command buffer, we need to
    * reset the heap bottom position. */
   if (cmdbuf->state.uses_poly_heap ||
       cmdbuf->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
      *job_id = 0;
      return VK_SUCCESS;
   }

   struct pan_ptr job =
      pan_pool_alloc_desc(&cmdbuf->desc_pool.base, WRITE_VALUE_JOB);
   if (!job.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   pan_section_pack(job.cpu, WRITE_VALUE_JOB, PAYLOAD, payload) {
      payload.type = MALI_WRITE_VALUE_TYPE_IMMEDIATE_32;
      payload.address = panvk_priv_mem_dev_addr(dev->poly_heap.state) +
         offsetof(struct poly_heap, bottom);
      payload.immediate_value = 0;
   }

   *job_id =
      pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_WRITE_VALUE, false, false,
                     0, 0, &job, false);
   util_dynarray_append(&batch->jobs, job.cpu);

   cmdbuf->state.uses_poly_heap = true;

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_per_arch(EndCommandBuffer)(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   panvk_per_arch(cmd_close_batch)(cmdbuf);

   panvk_pool_flush_maps(&cmdbuf->desc_pool);

   return vk_command_buffer_end(&cmdbuf->vk);
}

static bool
panvk_barrier_blocks_overlap(VkPipelineStageFlags2 src,
                              VkPipelineStageFlags2 dst)
{
   const VkPipelineStageFlags2 fragment =
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   return (src & ~VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT) && (dst & ~fragment);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdPipelineBarrier2)(VkCommandBuffer commandBuffer,
                                    const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   bool blocks_overlap = false;
   for (uint32_t i = 0; i < pDependencyInfo->memoryBarrierCount; i++) {
      const VkMemoryBarrier2 *barrier = &pDependencyInfo->pMemoryBarriers[i];
      blocks_overlap |= panvk_barrier_blocks_overlap(barrier->srcStageMask,
                                                      barrier->dstStageMask);
   }
   for (uint32_t i = 0; i < pDependencyInfo->bufferMemoryBarrierCount; i++) {
      const VkBufferMemoryBarrier2 *barrier =
         &pDependencyInfo->pBufferMemoryBarriers[i];
      blocks_overlap |= panvk_barrier_blocks_overlap(barrier->srcStageMask,
                                                      barrier->dstStageMask);
   }
   for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *barrier =
         &pDependencyInfo->pImageMemoryBarriers[i];
      blocks_overlap |= panvk_barrier_blocks_overlap(barrier->srcStageMask,
                                                      barrier->dstStageMask);
   }
   if (blocks_overlap)
      cmdbuf->state.sync_epoch++;

   /* Caches are flushed/invalidated at batch boundaries for now, nothing to do
    * for memory barriers assuming we implement barriers with the creation of a
    * new batch.
    * FIXME: We can probably do better with a CacheFlush job that has the
    * barrier flag set to true.
    */
   if (cmdbuf->cur_batch) {
      panvk_per_arch(cmd_close_batch)(cmdbuf);
      panvk_per_arch(cmd_open_batch)(cmdbuf);
   }
}

static void
panvk_reset_cmdbuf(struct vk_command_buffer *vk_cmdbuf,
                   VkCommandBufferResetFlags flags)
{
   struct panvk_cmd_buffer *cmdbuf =
      container_of(vk_cmdbuf, struct panvk_cmd_buffer, vk);

   vk_command_buffer_reset(&cmdbuf->vk);

   if (cmdbuf->cur_batch) {
      panvk_destroy_batch(cmdbuf, cmdbuf->cur_batch);
      cmdbuf->cur_batch = NULL;
   }

   list_for_each_entry_safe(struct panvk_batch, batch, &cmdbuf->batches, node) {
      list_del(&batch->node);
      panvk_destroy_batch(cmdbuf, batch);
   }

   panvk_pool_reset(&cmdbuf->desc_pool);
   panvk_pool_reset(&cmdbuf->tls_pool);
   panvk_pool_reset(&cmdbuf->varying_pool);
   panvk_cmd_buffer_obj_list_reset(cmdbuf, push_sets);

   memset(&cmdbuf->state, 0, sizeof(cmdbuf->state));
}

static void
panvk_destroy_cmdbuf(struct vk_command_buffer *vk_cmdbuf)
{
   struct panvk_cmd_buffer *cmdbuf =
      container_of(vk_cmdbuf, struct panvk_cmd_buffer, vk);
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);

   if (cmdbuf->cur_batch)
      panvk_destroy_batch(cmdbuf, cmdbuf->cur_batch);

   list_for_each_entry_safe(struct panvk_batch, batch, &cmdbuf->batches, node) {
      list_del(&batch->node);
      panvk_destroy_batch(cmdbuf, batch);
   }

#if PAN_ARCH < 9
   panvk_shader_link_cleanup(&cmdbuf->state.gfx.link);
#endif

   panvk_pool_cleanup(&cmdbuf->desc_pool);
   panvk_pool_cleanup(&cmdbuf->tls_pool);
   panvk_pool_cleanup(&cmdbuf->varying_pool);
   panvk_cmd_buffer_obj_list_cleanup(cmdbuf, push_sets);
   vk_command_buffer_finish(&cmdbuf->vk);
   vk_free(&dev->vk.alloc, cmdbuf);
}

static VkResult
panvk_create_cmdbuf(struct vk_command_pool *vk_pool, VkCommandBufferLevel level,
                    struct vk_command_buffer **cmdbuf_out)
{
   struct panvk_device *device =
      container_of(vk_pool->base.device, struct panvk_device, vk);
   struct panvk_cmd_pool *pool =
      container_of(vk_pool, struct panvk_cmd_pool, vk);
   struct panvk_cmd_buffer *cmdbuf;

   cmdbuf = vk_zalloc(&device->vk.alloc, sizeof(*cmdbuf), 8,
                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!cmdbuf)
      return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = vk_command_buffer_init_with_params(
      &cmdbuf->vk,
      &(struct vk_command_buffer_init_params) {
         .pool = &pool->vk,
         .ops = &panvk_per_arch(cmd_buffer_ops),
         .level = level,
         .needs_cmd_queue = level == VK_COMMAND_BUFFER_LEVEL_SECONDARY,
      });
   if (result != VK_SUCCESS) {
      vk_free(&device->vk.alloc, cmdbuf);
      return result;
   }

   panvk_cmd_buffer_obj_list_init(cmdbuf, push_sets);
   cmdbuf->vk.dynamic_graphics_state.vi = &cmdbuf->state.gfx.dynamic.vi;
   cmdbuf->vk.dynamic_graphics_state.ms.sample_locations =
      &cmdbuf->state.gfx.dynamic.sl;

   struct panvk_pool_properties desc_pool_props = {
      .create_flags =
         panvk_device_adjust_bo_flags(device, PAN_KMOD_BO_FLAG_WB_MMAP),
      .slab_size = 64 * 1024,
      .label = "Command buffer descriptor pool",
      .prealloc = true,
      .owns_bos = true,
      .needs_locking = false,
   };
   panvk_pool_init(&cmdbuf->desc_pool, device, &pool->desc_bo_pool, NULL,
                   &desc_pool_props);

   struct panvk_pool_properties tls_pool_props = {
      .create_flags =
         panvk_device_adjust_bo_flags(device, PAN_KMOD_BO_FLAG_NO_MMAP),
      .slab_size = 64 * 1024,
      .label = "TLS pool",
      .prealloc = false,
      .owns_bos = true,
      .needs_locking = false,
   };
   panvk_pool_init(&cmdbuf->tls_pool, device, &pool->tls_bo_pool, &pool->tls_big_bo_pool,
                   &tls_pool_props);

   struct panvk_pool_properties var_pool_props = {
      .create_flags =
         panvk_device_adjust_bo_flags(device, PAN_KMOD_BO_FLAG_NO_MMAP),
      .slab_size = 64 * 1024,
      .label = "Varying pool",
      .prealloc = false,
      .owns_bos = true,
      .needs_locking = false,
   };
   panvk_pool_init(&cmdbuf->varying_pool, device, &pool->varying_bo_pool, NULL,
                   &var_pool_props);

   list_inithead(&cmdbuf->batches);
   *cmdbuf_out = &cmdbuf->vk;
   return VK_SUCCESS;
}

const struct vk_command_buffer_ops panvk_per_arch(cmd_buffer_ops) = {
   .create = panvk_create_cmdbuf,
   .reset = panvk_reset_cmdbuf,
   .destroy = panvk_destroy_cmdbuf,
};

VKAPI_ATTR VkResult VKAPI_CALL
panvk_per_arch(BeginCommandBuffer)(VkCommandBuffer commandBuffer,
                                   const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   vk_command_buffer_begin(&cmdbuf->vk, pBeginInfo);

   return VK_SUCCESS;
}
