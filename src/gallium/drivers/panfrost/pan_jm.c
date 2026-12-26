/*
 * Copyright (C) 2018 Alyssa Rosenzweig
 * Copyright (C) 2020 Collabora Ltd.
 * Copyright © 2017 Intel Corporation
 * SPDX-License-Identifier: MIT
 */

#include "decode.h"

#include "drm-uapi/panfrost_drm.h"

#include "pan_cmdstream.h"
#include "pan_context.h"
#include "pan_fb_preload.h"
#include "pan_jm.h"
#include "pan_job.h"
#include "pan_trace.h"
#include "kmod/panfrost_kmod.h"

#if PAN_ARCH >= 6
#include "pan_precomp.h"
#endif

#if defined(HAVE_PAN_KMOD_KBASE)
#include "kmod/kbase_kmod.h"
#include "util/os_time.h"
#endif

#if PAN_ARCH >= 10
#error "JM helpers are only used for gen < 10"
#endif

#if PAN_ARCH == 9
/* See pan_jc::no_tiler_chain (Android: debug.mesa.pan.gl.v9.no.tiler.chain). */
DEBUG_GET_ONCE_BOOL_OPTION(pan_gl_no_tiler_chain, "PAN_GL_V9_NO_TILER_CHAIN", true)
#endif

int
GENX(jm_init_batch)(struct panfrost_batch *batch)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_JM);

#if PAN_ARCH == 9
   /* Consecutive draws of a pass need no dependency on each other: the
    * hardware keeps the primitive order (the Mali system driver leaves them
    * independent on G57, and panvk does the same). Chaining them through
    * dependency 2 only made the job manager run them one at a time. */
   batch->jm.jobs.vtc_jc.no_tiler_chain = debug_get_option_pan_gl_no_tiler_chain();
#endif

   /* Reserve the framebuffer and local storage descriptors */
   batch->framebuffer =
#if PAN_ARCH == 4
      pan_pool_alloc_desc(&batch->pool.base, FRAMEBUFFER);
#else
      pan_pool_alloc_desc_aggregate(
         &batch->pool.base, PAN_DESC(FRAMEBUFFER), PAN_DESC(ZS_CRC_EXTENSION),
         PAN_DESC_ARRAY(MAX2(batch->key.nr_cbufs, 1), RENDER_TARGET));
#endif
   if (!batch->framebuffer.gpu)
      return -1;

#if PAN_ARCH >= 6
   batch->tls = pan_pool_alloc_desc(&batch->pool.base, LOCAL_STORAGE);
#else
   /* On Midgard, the TLS is embedded in the FB descriptor */
   batch->tls = batch->framebuffer;

   if (!batch->tls.cpu)
      return -1;

#if PAN_ARCH == 5
   struct mali_framebuffer_pointer_packed ptr;

   pan_pack(&ptr, FRAMEBUFFER_POINTER, cfg) {
      cfg.pointer = batch->framebuffer.gpu;
      cfg.render_target_count = 1; /* a necessary lie */
   }

   /* XXX: THIS IS A BUG, FIXME */
   batch->tls.gpu = ptr.opaque[0];
#endif
#endif

   return 0;
}

static int
jm_submit_jc(struct panfrost_batch *batch, uint64_t first_job_desc,
             uint32_t reqs, uint32_t out_sync)
{
   struct panfrost_context *ctx = batch->ctx;
   struct pipe_context *gallium = (struct pipe_context *)ctx;
   struct panfrost_device *dev = pan_device(gallium->screen);
   struct drm_panfrost_submit submit = {
      .jm_ctx_handle = ctx->jm.handle,
   };
   uint32_t in_syncs[1];
   uint32_t *bo_handles;
   int ret;

   /* If we trace, we always need a syncobj, so make one of our own if we
    * weren't given one to use. Remember that we did so, so we can free it
    * after we're done but preventing double-frees if we were given a
    * syncobj */

   if (!out_sync && dev->debug & (PAN_DBG_TRACE | PAN_DBG_SYNC))
      out_sync = ctx->syncobj;

   submit.out_sync = out_sync;
   submit.jc = first_job_desc;
   submit.requirements = reqs;

   if (ctx->in_sync_fd >= 0) {
      ret = pan_kmod_sync_import_file(dev->kmod.dev, ctx->in_sync_obj,
                                       ctx->in_sync_fd);
      assert(!ret);

      in_syncs[submit.in_sync_count++] = ctx->in_sync_obj;
      close(ctx->in_sync_fd);
      ctx->in_sync_fd = -1;
   }

   if (submit.in_sync_count)
      submit.in_syncs = (uintptr_t)in_syncs;

   bo_handles = calloc(panfrost_pool_num_bos(&batch->pool) +
                          panfrost_pool_num_bos(&batch->invisible_pool) +
                          batch->num_bos + 2,
                       sizeof(*bo_handles));
   assert(bo_handles);

   pan_bo_access *flags = util_dynarray_begin(&batch->bos);
   unsigned end_bo = util_dynarray_num_elements(&batch->bos, pan_bo_access);

   for (int i = 0; i < end_bo; ++i) {
      if (!flags[i])
         continue;

      assert(submit.bo_handle_count < batch->num_bos);
      bo_handles[submit.bo_handle_count++] = i;
      panfrost_context_report_bo_access(ctx, pan_lookup_bo(dev, i), flags[i]);
   }

   panfrost_pool_get_bo_handles(&batch->pool,
                                bo_handles + submit.bo_handle_count);
   submit.bo_handle_count += panfrost_pool_num_bos(&batch->pool);
   panfrost_pool_get_bo_handles(&batch->invisible_pool,
                                bo_handles + submit.bo_handle_count);
   submit.bo_handle_count += panfrost_pool_num_bos(&batch->invisible_pool);

   /* Add the tiler heap to the list of accessed BOs if the batch has at
    * least one tiler job. Tiler heap is written by tiler jobs and read
    * by fragment jobs (the polygon list is coming from this heap).
    */
   if (batch->jm.jobs.vtc_jc.first_tiler)
      bo_handles[submit.bo_handle_count++] =
         panfrost_bo_handle(dev->tiler_heap);

   /* Always used on Bifrost, occassionally used on Midgard */
   bo_handles[submit.bo_handle_count++] =
      panfrost_bo_handle(dev->sample_positions);

   submit.bo_handles = (uint64_t)(uintptr_t)bo_handles;
   if (ctx->is_noop)
      ret = 0;
   else
#if defined(HAVE_PAN_KMOD_PANFROST)
      ret = panfrost_kmod_submit(dev->kmod.dev, &submit);
#else
   {
      /* panvk-g99-jm: built without the panfrost DRM KMD (-Dpanfrost-kmds),
       * so this DRM path is unreachable: kbase batches are submitted by the
       * kbase path above. */
      errno = ENOSYS;
      ret = -1;
   }
#endif
   free(bo_handles);

   if (ret)
      return errno;

   /* Trace the job if we're doing that */
   if (dev->debug & (PAN_DBG_TRACE | PAN_DBG_SYNC)) {
      /* Wait so we can get errors reported back */
      ret = pan_kmod_sync_wait(dev->kmod.dev, &out_sync, 1, INT64_MAX, 0, NULL);
      if (ret)
         return errno;

      if (dev->debug & PAN_DBG_TRACE)
         pandecode_jc(dev->decode_ctx, submit.jc, panfrost_device_gpu_id(dev));

      if (dev->debug & PAN_DBG_DUMP)
         pandecode_dump_mappings(dev->decode_ctx);

      /* Jobs won't be complete if blackhole rendering, that's ok */
      if (!ctx->is_noop && dev->debug & PAN_DBG_SYNC)
         pandecode_abort_on_fault(dev->decode_ctx, submit.jc, panfrost_device_gpu_id(dev));
   }

   return 0;
}

#if defined(HAVE_PAN_KMOD_KBASE)
static void
jm_kbase_mark_pool(struct panfrost_device *dev, struct panfrost_pool *pool,
                   uint64_t seqno)
{
   unsigned n = panfrost_pool_num_bos(pool);
   uint32_t *handles = calloc(n ? n : 1, sizeof(*handles));
   if (!handles)
      return;
   panfrost_pool_get_bo_handles(pool, handles);
   /* Job headers and GPU-only data are written by the GPU too. */
   for (unsigned i = 0; i < n; i++)
      kbase_kmod_jm_bo_use(pan_lookup_bo(dev, handles[i])->kmod_bo, seqno,
                           true);
   free(handles);
}

/* kbase: no DRM scheduler, no syncobjs, no per-job BO list. Both job chains
 * of the batch go out as one kbase_kmod_jm submission (the device's in-order
 * queue keeps other contexts' tiler jobs from landing between them), after
 * the imported fences gathered in ctx->in_sync_fd (FENCE_WAIT). Every BO the
 * batch uses is marked with the submission's seqno, which pan_kmod_bo_wait()
 * and freeing the BO wait for. The cycle-count requirement has no kbase
 * equivalent here and is dropped. */
static int
jm_submit_batch_kbase(struct panfrost_batch *batch, bool has_draws,
                      bool has_frag)
{
   struct panfrost_context *ctx = batch->ctx;
   struct panfrost_device *dev = pan_device(ctx->base.screen);
   struct kbase_kmod_jm_job jobs[2];
   unsigned n = 0;
   uint64_t seqno = 0;
   int ret = 0;

   if (has_draws)
      jobs[n++] = (struct kbase_kmod_jm_job){
         .jc = batch->jm.jobs.vtc_jc.first_job, .core_req = 0x16};
   if (has_frag)
      jobs[n++] = (struct kbase_kmod_jm_job){
         .jc = batch->jm.jobs.frag_jc.first_job, .core_req = 0x01};

   /* PAN_KBASE_CTRL_NO_SUBMIT=1: negative control, nothing reaches the GPU. */
   static int ctrl_no_submit = -1;
   if (ctrl_no_submit < 0)
      ctrl_no_submit = getenv("PAN_KBASE_CTRL_NO_SUBMIT") != NULL;
   if (ctrl_no_submit)
      n = 0;

   /* Two heaps: a batch with both chains goes out pipelined, its
    * vertex/tiler chain checked against the BOs that chain may touch. */
   pan_bo_access *acc = util_dynarray_begin(&batch->bos);
   unsigned nr_acc = util_dynarray_num_elements(&batch->bos, pan_bo_access);
   struct kbase_kmod_jm_bo_ref *refs = NULL;
   unsigned nr_refs = 0;
   bool pipelined = dev->tiler_heap2 && n == 2 && batch->heap_slot >= 0;
   if (pipelined) {
      refs = malloc(sizeof(*refs) * MAX2(batch->num_bos, 1));
      for (unsigned i = 0; refs && i < nr_acc; ++i) {
         if (!(acc[i] & PAN_BO_ACCESS_VTC))
            continue;
         refs[nr_refs++] = (struct kbase_kmod_jm_bo_ref){
            .bo = pan_lookup_bo(dev, i)->kmod_bo,
            .write = acc[i] & PAN_BO_ACCESS_WRITE,
         };
      }
      pipelined = refs != NULL;
   }

   if (!ctx->is_noop) {
      if (pipelined)
         ret = kbase_kmod_jm_submit_pipelined(dev->kmod.dev, jobs, ctx->in_sync_fd,
                                              batch->heap_slot, refs, nr_refs,
                                              &seqno);
      else
         ret = kbase_kmod_jm_submit(dev->kmod.dev, jobs, n, ctx->in_sync_fd,
                                    &seqno);
   }
   free(refs);
   if (ctx->in_sync_fd >= 0) {
      close(ctx->in_sync_fd);
      ctx->in_sync_fd = -1;
   }
   if (ret)
      return -ret;
   if (ctx->is_noop)
      return 0;

   ctx->kbase_seqno = seqno;

   pan_bo_access *flags = util_dynarray_begin(&batch->bos);
   unsigned end_bo = util_dynarray_num_elements(&batch->bos, pan_bo_access);
   for (unsigned i = 0; i < end_bo; ++i) {
      if (!flags[i])
         continue;
      struct panfrost_bo *bo = pan_lookup_bo(dev, i);
      kbase_kmod_jm_bo_use(bo->kmod_bo, seqno, flags[i] & PAN_BO_ACCESS_WRITE);
      panfrost_context_report_bo_access(ctx, bo, flags[i]);
   }
   jm_kbase_mark_pool(dev, &batch->pool, seqno);
   jm_kbase_mark_pool(dev, &batch->invisible_pool, seqno);
   if (batch->jm.jobs.vtc_jc.first_tiler)
      kbase_kmod_jm_bo_use((batch->heap_slot == 1 ? dev->tiler_heap2
                                                  : dev->tiler_heap)->kmod_bo,
                           seqno, true);
   kbase_kmod_jm_bo_use(dev->sample_positions->kmod_bo, seqno, false);

   if (dev->debug & (PAN_DBG_TRACE | PAN_DBG_SYNC)) {
      /* Wait so we can get errors reported back */
      ret = kbase_kmod_jm_wait(dev->kmod.dev, seqno, OS_TIMEOUT_INFINITE);
      if (ret)
         return -ret;

      for (unsigned i = 0; i < n; i++) {
         if (dev->debug & PAN_DBG_TRACE)
            pandecode_jc(dev->decode_ctx, jobs[i].jc,
                         panfrost_device_gpu_id(dev));
         if (dev->debug & PAN_DBG_SYNC)
            pandecode_abort_on_fault(dev->decode_ctx, jobs[i].jc,
                                     panfrost_device_gpu_id(dev));
      }
      if (dev->debug & PAN_DBG_DUMP)
         pandecode_dump_mappings(dev->decode_ctx);
   }

   return 0;
}
#endif

/* Submit both vertex/tiler and fragment jobs for a batch, possibly with an
 * outsync corresponding to the later of the two (since there will be an
 * implicit dep between them) */

int
GENX(jm_submit_batch)(struct panfrost_batch *batch)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_JM);

   struct pipe_screen *pscreen = batch->ctx->base.screen;
   struct panfrost_device *dev = pan_device(pscreen);
   bool has_draws = batch->jm.jobs.vtc_jc.first_job;
   bool has_tiler = batch->jm.jobs.vtc_jc.first_tiler;
   bool has_frag = panfrost_has_fragment_job(batch);
   uint32_t out_sync = batch->ctx->syncobj;
   int ret = 0;

#if defined(HAVE_PAN_KMOD_KBASE)
   if (panfrost_device_is_kbase(dev))
      return jm_submit_batch_kbase(batch, has_draws, has_frag);
#endif

   unsigned reqs =
      batch->need_job_req_cycle_count ? PANFROST_JD_REQ_CYCLE_COUNT : 0;

   /* Take the submit lock to make sure no tiler jobs from other context
    * are inserted between our tiler and fragment jobs, failing to do that
    * might result in tiler heap corruption.
    */
   if (has_tiler)
      pthread_mutex_lock(&dev->submit_lock);

   if (has_draws) {
      ret = jm_submit_jc(batch, batch->jm.jobs.vtc_jc.first_job, reqs,
                         has_frag ? 0 : out_sync);

      if (ret)
         goto done;
   }

   if (has_frag) {
      ret = jm_submit_jc(batch, batch->jm.jobs.frag_jc.first_job,
                         reqs | PANFROST_JD_REQ_FS, out_sync);
      if (ret)
         goto done;
   }

done:
   if (has_tiler)
      pthread_mutex_unlock(&dev->submit_lock);

   return ret;
}

void
GENX(jm_preload_fb)(struct panfrost_batch *batch, struct pan_fb_info *fb)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_JM);

   struct panfrost_device *dev = pan_device(batch->ctx->base.screen);
   struct pan_ptr preload_jobs[2];

   unsigned preload_job_count =
      GENX(pan_preload_fb)(&dev->fb_preload_cache, &batch->pool.base, fb,
                           batch->tls.gpu, preload_jobs);

   assert(PAN_ARCH < 6 || !preload_job_count);

   for (unsigned j = 0; j < preload_job_count; j++) {
      pan_jc_add_job(&batch->jm.jobs.vtc_jc, MALI_JOB_TYPE_TILER, false, false,
                     0, 0, &preload_jobs[j], true);
   }
}

void
GENX(jm_emit_fbds)(struct panfrost_batch *batch, struct pan_fb_info *fb,
                   struct pan_tls_info *tls)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_JM);

#if PAN_ARCH >= 5
   const int crc_rt = GENX(pan_select_crc_rt)(fb, fb->tile_size);
   const bool has_zs_ext = (fb->zs.view.zs || fb->zs.view.s || crc_rt >= 0);
#endif

   /* PATCH: layered rendering. The tiler bins primitives into one primitive
    * list per layer (the context's layer count, set in jm_emit_tiler_desc) and
    * the frame descriptor selects the list it writes with its "internal layer
    * index", so a layered framebuffer needs one descriptor, and one fragment
    * job, per layer. pan_emit_fbd adds the view's own first layer to the
    * index, so layer l here is attachment layer first_layer + l. The context's
    * layer offset stays 0, which pan_emit_fbd asserts, so list l is layer l
    * and one draw over gl_Layer fills all of them.
    *
    * Only Valhall's tiler has a layer count; the older ones have a single
    * primitive list and no layered attachments to render into. */
   const unsigned fb_layers =
#if PAN_ARCH == 9
      MAX2(util_framebuffer_get_num_layers(&batch->key), 1);
#else
      1;
#endif

   batch->fb_layer_count = fb_layers;
   if (fb_layers > 1 && !batch->framebuffer_layers) {
      batch->framebuffer_layers =
         calloc(fb_layers, sizeof(*batch->framebuffer_layers));
      if (!batch->framebuffer_layers) {
         mesa_loge("panfrost: cannot allocate per-layer frame descriptors");
         batch->fb_layer_count = 1;
         return;
      }

      /* The batch's own descriptor covers layer 0. */
      batch->framebuffer_layers[0] = batch->framebuffer;

#if PAN_ARCH == 9
      for (unsigned l = 1; l < fb_layers; l++) {
         batch->framebuffer_layers[l] = pan_pool_alloc_desc_aggregate(
            &batch->pool.base, PAN_DESC(FRAMEBUFFER),
            PAN_DESC(ZS_CRC_EXTENSION),
            PAN_DESC_ARRAY(MAX2(batch->key.nr_cbufs, 1), RENDER_TARGET));
         if (!batch->framebuffer_layers[l].cpu) {
            mesa_loge("panfrost: cannot allocate a per-layer frame descriptor");
            batch->fb_layer_count = l;
            return;
         }
      }
#endif
   }

   for (unsigned l = 0; l < batch->fb_layer_count; l++) {
      const struct pan_ptr fbd = batch->framebuffer_layers
                                    ? batch->framebuffer_layers[l]
                                    : batch->framebuffer;
      const struct pan_fbd_descs fb_descs = {
         .fbd = fbd.cpu,
#if PAN_ARCH >= 5
         .zs_crc = has_zs_ext ? fbd.cpu + pan_size(FRAMEBUFFER) : NULL,
         .rts = has_zs_ext ? fbd.cpu + pan_size(FRAMEBUFFER) +
                                pan_size(ZS_CRC_EXTENSION)
                           : fbd.cpu + pan_size(FRAMEBUFFER),
#endif
      };
      uint64_t *tag = batch->framebuffer_layers
                         ? &batch->framebuffer_layers[l].gpu
                         : &batch->framebuffer.gpu;
      *tag |= GENX(pan_emit_fbd)(fb, l, tls, &batch->tiler_ctx, &fb_descs);
   }
}

void
GENX(jm_emit_fragment_job)(struct panfrost_batch *batch,
                           const struct pan_fb_info *pfb)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_JM);

   /* PATCH: layered rendering. One fragment job per layer, each handed that
    * layer's frame descriptor; the jobs are chained so the fragment unit
    * writebacks each layer in turn. */
   const unsigned count = MAX2(batch->fb_layer_count, 1);

   for (unsigned l = 0; l < count; l++) {
      struct pan_ptr transfer =
         pan_pool_alloc_desc(&batch->pool.base, FRAGMENT_JOB);
      if (!transfer.cpu) {
         mesa_loge("panfrost: cannot allocate a fragment job");
         return;
      }

      const struct pan_ptr fbd = batch->framebuffer_layers
                                    ? batch->framebuffer_layers[l]
                                    : batch->framebuffer;

      GENX(pan_emit_fragment_job_payload)(pfb, fbd.gpu, transfer.cpu);

      /* The chain sets the type itself; a layered batch has one per layer. */
      pan_jc_add_job(&batch->jm.jobs.frag_jc, MALI_JOB_TYPE_FRAGMENT, false,
                     false, 0, 0, &transfer, false);
   }
}

#if PAN_ARCH == 9
static void
jm_emit_shader_env(struct panfrost_batch *batch,
                   struct MALI_SHADER_ENVIRONMENT *cfg,
                   mesa_shader_stage stage, uint64_t shader_ptr)
{
   cfg->resources = panfrost_emit_resources(batch, stage);
   cfg->thread_storage = batch->tls.gpu;
   cfg->shader = shader_ptr;

   /* Each entry of FAU is 64-bits */
   cfg->fau = batch->push_uniforms[stage];
   cfg->fau_count = DIV_ROUND_UP(batch->nr_push_uniforms[stage], 2);
}
#endif

void
GENX(jm_launch_grid)(struct panfrost_batch *batch,
                     const struct pipe_grid_info *info)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_JM);

   struct pan_ptr t = pan_pool_alloc_desc(&batch->pool.base, COMPUTE_JOB);

   /* Invoke according to the grid info */

   unsigned num_wg[3] = {info->grid[0], info->grid[1], info->grid[2]};

   if (info->indirect)
      num_wg[0] = num_wg[1] = num_wg[2] = 1;

#if PAN_ARCH <= 7
   pan_pack_work_groups_compute(pan_section_ptr(t.cpu, COMPUTE_JOB, INVOCATION),
                                num_wg[0], num_wg[1], num_wg[2], info->block[0],
                                info->block[1], info->block[2], false,
                                info->indirect != NULL);

   pan_section_pack(t.cpu, COMPUTE_JOB, PARAMETERS, cfg) {
      cfg.job_task_split = util_logbase2_ceil(info->block[0] + 1) +
                           util_logbase2_ceil(info->block[1] + 1) +
                           util_logbase2_ceil(info->block[2] + 1);
   }

   pan_section_pack(t.cpu, COMPUTE_JOB, DRAW, cfg) {
      cfg.state = batch->rsd[MESA_SHADER_COMPUTE];
      cfg.attributes = batch->attribs[MESA_SHADER_COMPUTE];
      cfg.attribute_buffers = batch->attrib_bufs[MESA_SHADER_COMPUTE];
      cfg.thread_storage = batch->tls.gpu;
      cfg.uniform_buffers = batch->uniform_buffers[MESA_SHADER_COMPUTE];
      cfg.push_uniforms = batch->push_uniforms[MESA_SHADER_COMPUTE];
      cfg.textures = batch->textures[MESA_SHADER_COMPUTE];
      cfg.samplers = batch->samplers[MESA_SHADER_COMPUTE];
   }

#if PAN_ARCH == 4
   pan_section_pack(t.cpu, COMPUTE_JOB, COMPUTE_PADDING, cfg)
      ;
#endif
#else
   struct panfrost_context *ctx = batch->ctx;
   struct panfrost_compiled_shader *cs = ctx->prog[MESA_SHADER_COMPUTE];
   const struct pan_compute_dim local_size = {info->block[0], info->block[1],
                                              info->block[2]};
   const struct pan_compute_dim wg_count = {num_wg[0], num_wg[1], num_wg[2]};
   unsigned task_axis, task_increment;

   pan_split_dispatch_v9(&local_size, info->indirect ? NULL : &wg_count,
                         &pan_device(ctx->base.screen)->kmod.dev->props,
                         &task_axis, &task_increment);

   pan_section_pack(t.cpu, COMPUTE_JOB, PAYLOAD, cfg) {
      cfg.workgroup_size_x = info->block[0];
      cfg.workgroup_size_y = info->block[1];
      cfg.workgroup_size_z = info->block[2];

      cfg.workgroup_count_x = num_wg[0];
      cfg.workgroup_count_y = num_wg[1];
      cfg.workgroup_count_z = num_wg[2];

      jm_emit_shader_env(batch, &cfg.compute, MESA_SHADER_COMPUTE,
                         batch->rsd[MESA_SHADER_COMPUTE]);

      /* Workgroups may be merged if the shader does not use barriers
       * or shared memory. This condition is checked against the
       * static shared_size at compile-time. We need to check the
       * variable shared size at launch_grid time, because the
       * compiler doesn't know about that.
       */
      cfg.allow_merging_workgroups = cs->info.cs.allow_merging_workgroups &&
                                     (info->variable_shared_mem == 0);

      cfg.task_increment = task_increment;
      cfg.task_axis = task_axis;
   }
#endif

   unsigned indirect_dep = 0;
#if PAN_GPU_SUPPORTS_DISPATCH_INDIRECT
   if (info->indirect) {
      uint64_t indirect_buffer_addr =
         pan_resource(info->indirect)->plane.base + info->indirect_offset;

      /* We redirect write to memory sink for null pointers */
      uint64_t num_wg_sysval_x = batch->num_wg_sysval[0] ? batch->num_wg_sysval[0] : 0x8ull << 60;
      uint64_t num_wg_sysval_y = batch->num_wg_sysval[1] ? batch->num_wg_sysval[1] : 0x8ull << 60;
      uint64_t num_wg_sysval_z = batch->num_wg_sysval[2] ? batch->num_wg_sysval[2] : 0x8ull << 60;
      panlib_indirect_dispatch(
         batch, panlib_1d(1), PANLIB_BARRIER_JM_SUPPRESS_PREFETCH,
         indirect_buffer_addr, info->block[0], info->block[1], info->block[2],
         t.gpu, num_wg_sysval_x, num_wg_sysval_y, num_wg_sysval_z);
      indirect_dep = batch->jm.jobs.vtc_jc.job_index;
   }
#endif

   pan_jc_add_job(&batch->jm.jobs.vtc_jc,
                  info->indirect ? MALI_JOB_TYPE_NOT_STARTED : MALI_JOB_TYPE_COMPUTE,
                  true, false, indirect_dep, 0, &t, false);
}

#if PAN_ARCH >= 6
static uint64_t
jm_emit_tiler_desc(struct panfrost_batch *batch)
{
   struct panfrost_device *dev = pan_device(batch->ctx->base.screen);
   uint64_t tiler_desc = PAN_ARCH >= 9 ? batch->tiler_ctx.valhall.desc
                                       : batch->tiler_ctx.bifrost.desc;

   if (tiler_desc)
      return tiler_desc;

   struct pan_ptr t = pan_pool_alloc_desc(&batch->pool.base, TILER_HEAP);

   /* With two heaps, consecutive batches alternate between them. */
   struct panfrost_bo *hbo = dev->tiler_heap;
   batch->heap_slot = 0;
   if (dev->tiler_heap2) {
      batch->heap_slot = p_atomic_inc_return(&dev->tiler_heap_next) & 1;
      if (batch->heap_slot)
         hbo = dev->tiler_heap2;
   }

   pan_cast_and_pack(t.cpu, TILER_HEAP, heap) {
      heap.size = panfrost_bo_size(hbo);
      heap.base = hbo->ptr.gpu;
      heap.bottom = hbo->ptr.gpu;
      heap.top = hbo->ptr.gpu + panfrost_bo_size(hbo);
   }

   uint64_t heap = t.gpu;
   ASSERTED unsigned max_levels = dev->tiler_features.max_levels;
   assert(max_levels >= 2);

   t = pan_pool_alloc_desc(&batch->pool.base, TILER_CONTEXT);
   pan_cast_and_pack(t.cpu, TILER_CONTEXT, tiler) {
      /* On JM, we don't care of passing the tile_size as it only matters for v12+ */
      tiler.hierarchy_mask = GENX(pan_select_tiler_hierarchy_mask)(
         batch->key.width, batch->key.height, dev->tiler_features.max_levels, 0,
         panfrost_bo_size(dev->tiler_heap));

      tiler.fb_width = batch->key.width;
      tiler.fb_height = batch->key.height;
      tiler.heap = heap;
      tiler.sample_pattern =
         pan_sample_pattern(util_framebuffer_get_num_samples(&batch->key));
#if PAN_ARCH >= 9
      tiler.first_provoking_vertex =
         batch->first_provoking_vertex == U_TRISTATE_YES;

#if PAN_ARCH == 9
      /* PATCH: layered rendering. The tiler bins primitives into this many
       * per-layer primitive lists (0-indexed from layer_offset, which stays 0
       * so that list l is layer l); a frame descriptor's internal layer index
       * then reads the list it writes. One is the hardware default and what
       * every batch without layered attachments needs. */
      tiler.layer_count =
         MAX2(util_framebuffer_get_num_layers(&batch->key), 1);
#endif
#endif
   }

   if (PAN_ARCH >= 9)
      batch->tiler_ctx.valhall.desc = t.gpu;
   else
      batch->tiler_ctx.bifrost.desc = t.gpu;

   return t.gpu;
}
#endif

#if PAN_ARCH <= 7
static inline void
jm_emit_draw_descs(struct panfrost_batch *batch, struct MALI_DRAW *d,
                   mesa_shader_stage st)
{
   d->offset_start = batch->ctx->offset_start;
   d->instance_size =
      batch->ctx->instance_count > 1 ? batch->ctx->padded_count : 1;

   d->uniform_buffers = batch->uniform_buffers[st];
   d->push_uniforms = batch->push_uniforms[st];
   d->textures = batch->textures[st];
   d->samplers = batch->samplers[st];
}

static void
jm_emit_vertex_draw(struct panfrost_batch *batch,
                    struct mali_draw_packed *section)
{
   pan_pack(section, DRAW, cfg) {
      cfg.state = batch->rsd[MESA_SHADER_VERTEX];
      cfg.attributes = batch->attribs[MESA_SHADER_VERTEX];
      cfg.attribute_buffers = batch->attrib_bufs[MESA_SHADER_VERTEX];
      cfg.varyings = batch->varyings.vs;
      cfg.varying_buffers = cfg.varyings ? batch->varyings.bufs : 0;
      cfg.thread_storage = batch->tls.gpu;
      jm_emit_draw_descs(batch, &cfg, MESA_SHADER_VERTEX);
   }
}

static void
jm_emit_vertex_job(struct panfrost_batch *batch,
                   const struct pipe_draw_info *info, void *invocation_template,
                   void *job)
{
   void *section = pan_section_ptr(job, COMPUTE_JOB, INVOCATION);
   memcpy(section, invocation_template, pan_size(INVOCATION));

   pan_section_pack(job, COMPUTE_JOB, PARAMETERS, cfg) {
      cfg.job_task_split = 5;
   }

   section = pan_section_ptr(job, COMPUTE_JOB, DRAW);
   jm_emit_vertex_draw(batch, section);

#if PAN_ARCH == 4
   pan_section_pack(job, COMPUTE_JOB, COMPUTE_PADDING, cfg)
      ;
#endif
}
#endif /* PAN_ARCH <= 7 */

static void
jm_emit_tiler_draw(struct mali_draw_packed *out, struct panfrost_batch *batch,
                   bool fs_required, enum mesa_prim prim,
                   struct pan_ptr *vertex_array)
{
   struct panfrost_context *ctx = batch->ctx;
   struct pipe_rasterizer_state *rast = &ctx->rasterizer->base;
   bool polygon = (prim == MESA_PRIM_TRIANGLES);

   pan_pack(out, DRAW, cfg) {
      /*
       * From the Gallium documentation,
       * pipe_rasterizer_state::cull_face "indicates which faces of
       * polygons to cull". Points and lines are not considered
       * polygons and should be drawn even if all faces are culled.
       * The hardware does not take primitive type into account when
       * culling, so we need to do that check ourselves.
       */
#if PAN_ARCH == 9
      cfg.flags_0.cull_front_face = polygon && (rast->cull_face & PIPE_FACE_FRONT);
      cfg.flags_0.cull_back_face = polygon && (rast->cull_face & PIPE_FACE_BACK);
      cfg.flags_0.front_face_ccw = rast->front_ccw;

      /* PATCH: the libpoly tessellator always emits its triangles in one
       * order and the hardware reads its index buffer as is, so the TES
       * winding (relative to GL's lower-left domain origin) is applied by
       * flipping the front face, as PanVK v9 and asahi do. Only when the TES
       * is the hardware vertex shader: behind a geometry shader the TES runs
       * as compute and poly_load_tes_index swaps the vertices instead. */
      if (panfrost_hw_vs_stage(ctx) == MESA_SHADER_TESS_EVAL)
         cfg.flags_0.front_face_ccw ^=
            !ctx->uncompiled[MESA_SHADER_TESS_EVAL]->tess.ccw;
#else
      cfg.cull_front_face = polygon && (rast->cull_face & PIPE_FACE_FRONT);
      cfg.cull_back_face = polygon && (rast->cull_face & PIPE_FACE_BACK);
      cfg.front_face_ccw = rast->front_ccw;
#endif

      if (panfrost_occlusion_query_active(ctx)) {
#if PAN_ARCH == 9
         if (ctx->occlusion_query->type == PIPE_QUERY_OCCLUSION_COUNTER)
            cfg.flags_0.occlusion_query = MALI_OCCLUSION_MODE_COUNTER;
         else
            cfg.flags_0.occlusion_query = MALI_OCCLUSION_MODE_PREDICATE;
#else
         if (ctx->occlusion_query->type == PIPE_QUERY_OCCLUSION_COUNTER)
            cfg.occlusion_query = MALI_OCCLUSION_MODE_COUNTER;
         else
            cfg.occlusion_query = MALI_OCCLUSION_MODE_PREDICATE;
#endif

         struct panfrost_resource *rsrc =
            pan_resource(ctx->occlusion_query->rsrc);
         cfg.occlusion = rsrc->plane.base;
         panfrost_batch_write_rsrc(ctx->batch[PANFROST_BATCH_RENDER], rsrc);
      }

#if PAN_ARCH >= 9
      struct panfrost_compiled_shader *fs = ctx->prog[MESA_SHADER_FRAGMENT];

      cfg.flags_0.multisample_enable = rast->multisample;
      cfg.flags_1.sample_mask = rast->multisample ? ctx->sample_mask : 0xFFFF;

      /* Use per-sample shading if required by API Also use it when a
       * blend shader is used with multisampling, as this is handled
       * by a single ST_TILE in the blend shader with the current
       * sample ID, requiring per-sample shading.
       */
      cfg.flags_0.evaluate_per_sample =
         (rast->multisample &&
          ((ctx->min_samples > 1) || ctx->valhall_has_blend_shader));

      cfg.flags_0.aligned_line_ends = !rast->line_rectangular;

      cfg.vertex_array.packet = true;
      if (vertex_array) {
         cfg.vertex_array.pointer = vertex_array->gpu;
         cfg.vertex_array.vertex_packet_stride =
            PAN_RUN_FULLSCREEN_PACKET_STRIDE;
         cfg.vertex_array.vertex_attribute_stride =
            PAN_RUN_FULLSCREEN_ATTRIB_STRIDE;
      }

      cfg.minimum_z = batch->minimum_z;
      cfg.maximum_z = batch->maximum_z;

      cfg.depth_stencil = batch->depth_stencil;

      if (prim == MESA_PRIM_LINES && rast->line_smooth)
         cfg.flags_0.multisample_enable = true;

      if (fs_required) {
         bool has_oq = panfrost_occlusion_query_active(ctx);

         struct pan_earlyzs_state earlyzs = pan_earlyzs_get(
            fs->earlyzs, ctx->depth_stencil->writes_zs || has_oq,
            ctx->blend->base.alpha_to_coverage,
            ctx->depth_stencil->zs_always_passes,
            PAN_EARLYZS_ZS_TILEBUF_NOT_READ);

         cfg.flags_0.pixel_kill_operation = earlyzs.kill;
         cfg.flags_0.zs_update_operation = earlyzs.update;

         cfg.flags_0.allow_forward_pixel_to_kill =
            pan_allow_forward_pixel_to_kill(ctx, fs);

         /* early ZS check for FPK is performed by HW on v7+ */
         cfg.flags_0.allow_forward_pixel_to_be_killed =
            !fs->info.writes_global &&
            ((PAN_ARCH > 6) || earlyzs.kill != MALI_PIXEL_KILL_FORCE_LATE);

         /* Mask of render targets that may be written. A render
          * target may be written if the fragment shader writes
          * to it AND it actually exists. If the render target
          * doesn't actually exist, the blend descriptor will be
          * OFF so it may be omitted from the mask (unless pixel
          * local storage is on).
          *
          * Only set when there is a fragment shader, since
          * otherwise no colour updates are possible.
          */
         cfg.flags_1.render_target_mask = ctx->fb_rt_mask;
         if (!ctx->pipe_framebuffer.pls_enabled)
            cfg.flags_1.render_target_mask &=
               fs->info.outputs_written >> FRAG_RESULT_DATA0;

         /* Also use per-sample shading if required by the shader
          */
         cfg.flags_0.evaluate_per_sample |=
            (fs->info.fs.sample_shading && rast->multisample);

         /* Unlike Bifrost, alpha-to-coverage must be included in
          * this identically-named flag. Confusing, isn't it?
          */
         cfg.flags_0.shader_modifies_coverage =
            fs->info.fs.writes_coverage || fs->info.fs.can_discard ||
            ctx->blend->base.alpha_to_coverage;

         /* Blend descriptors are only accessed by a BLEND
          * instruction on Valhall. It follows that if the
          * fragment shader is omitted, we may also emit the
          * blend descriptors.
          */
         cfg.blend = batch->blend;
         cfg.blend_count = MAX2(batch->key.nr_cbufs, 1);
         cfg.flags_0.alpha_to_coverage = ctx->blend->base.alpha_to_coverage;

         cfg.flags_0.overdraw_alpha0 = panfrost_overdraw_alpha(ctx, 0);
         cfg.flags_0.overdraw_alpha1 = panfrost_overdraw_alpha(ctx, 1);

         jm_emit_shader_env(batch, &cfg.shader, MESA_SHADER_FRAGMENT,
                            batch->rsd[MESA_SHADER_FRAGMENT]);
      } else {
         /* These operations need to be FORCE to benefit from the
          * depth-only pass optimizations.
          */
         cfg.flags_0.pixel_kill_operation = MALI_PIXEL_KILL_FORCE_EARLY;
         cfg.flags_0.zs_update_operation = MALI_PIXEL_KILL_FORCE_EARLY;

         /* No shader and no blend => no shader or blend
          * reasons to disable FPK. The only FPK-related state
          * not covered is alpha-to-coverage which we don't set
          * without blend.
          */
         cfg.flags_0.allow_forward_pixel_to_kill = true;

         /* No shader => no shader side effects */
         cfg.flags_0.allow_forward_pixel_to_be_killed = true;

         /* Alpha isn't written so these are vacuous */
         cfg.flags_0.overdraw_alpha0 = true;
         cfg.flags_0.overdraw_alpha1 = true;
      }
#else
      cfg.position = batch->varyings.pos;
      cfg.state = batch->rsd[MESA_SHADER_FRAGMENT];
      cfg.attributes = batch->attribs[MESA_SHADER_FRAGMENT];
      cfg.attribute_buffers = batch->attrib_bufs[MESA_SHADER_FRAGMENT];
      cfg.viewport = batch->viewport;
      cfg.varyings = batch->varyings.fs;
      cfg.varying_buffers = cfg.varyings ? batch->varyings.bufs : 0;
      cfg.thread_storage = batch->tls.gpu;

      /* For all primitives but lines DRAW.flat_shading_vertex must
       * be set to 0 and the provoking vertex is selected with the
       * PRIMITIVE.first_provoking_vertex field.
       */
      if (prim == MESA_PRIM_LINES) {
         /* The logic is inverted across arches. */
         cfg.flat_shading_vertex = rast->flatshade_first ^ (PAN_ARCH <= 5);
      }

      jm_emit_draw_descs(batch, &cfg, MESA_SHADER_FRAGMENT);
#endif
   }
}

/* Packs a primitive descriptor, mostly common between Midgard/Bifrost tiler
 * jobs and Valhall IDVS jobs
 */
static void
jm_emit_primitive(struct panfrost_batch *batch,
                  const struct pipe_draw_info *info,
                  const struct pipe_draw_start_count_bias *draw,
                  bool secondary_shader, struct mali_primitive_packed *out)
{
   struct panfrost_context *ctx = batch->ctx;
   UNUSED struct pipe_rasterizer_state *rast = &ctx->rasterizer->base;

   pan_pack(out, PRIMITIVE, cfg) {
      cfg.draw_mode = pan_draw_mode(info->mode);
      if (panfrost_writes_point_size(ctx))
         cfg.point_size_array_format = MALI_POINT_SIZE_ARRAY_FORMAT_FP16;

#if PAN_ARCH <= 8
      /* For line primitives, PRIMITIVE.first_provoking_vertex must
       * be set to true and the provoking vertex is selected with
       * DRAW.flat_shading_vertex.
       */
      if (u_reduced_prim(info->mode) == MESA_PRIM_LINES)
         cfg.first_provoking_vertex = true;
      else
         cfg.first_provoking_vertex = rast->flatshade_first;

      if (panfrost_is_implicit_prim_restart(info)) {
         cfg.primitive_restart = MALI_PRIMITIVE_RESTART_IMPLICIT;
      } else if (info->primitive_restart) {
         cfg.primitive_restart = MALI_PRIMITIVE_RESTART_EXPLICIT;
         cfg.primitive_restart_index = info->restart_index;
      }

      cfg.job_task_split = 6;
#else
      struct panfrost_compiled_shader *fs = ctx->prog[MESA_SHADER_FRAGMENT];

      cfg.allow_rotating_primitives = allow_rotating_primitives(fs, info);
      cfg.primitive_restart = info->primitive_restart;

      /* Non-fixed restart indices should have been lowered */
      assert(!cfg.primitive_restart || panfrost_is_implicit_prim_restart(info));
#endif

      cfg.low_depth_cull = rast->depth_clip_near;
      cfg.high_depth_cull = rast->depth_clip_far;

      cfg.index_count = draw->count;
      cfg.index_type = panfrost_translate_index_size(info->index_size);

#if PAN_ARCH == 9
      /* PATCH: layered rendering. With this set the tiler bins each primitive
       * into the per-layer primitive list named by the vertex's gl_Layer
       * output, and each frame descriptor then reads list l for layer l,
       * instead of every primitive landing in list 0. This is the mechanism
       * PanVK's CSF path and the Mali system driver use; the v9 JM path in
       * PanVK instead replays the draw per layer and discards primitives whose
       * layer differs, which is what our software-emulated GS relies on, so
       * that path leaves this off.
       */
      cfg.layer_index_enable =
         (ctx->prog[panfrost_hw_vs_stage(ctx)]->info.outputs_written &
          VARYING_BIT_LAYER) != 0;
#endif

      if (PAN_ARCH >= 9) {
         /* Base vertex offset on Valhall is used for both
          * indexed and non-indexed draws, in a simple way for
          * either. Handle both cases.
          */
         if (cfg.index_type)
            cfg.base_vertex_offset = draw->index_bias;
         else
            cfg.base_vertex_offset = draw->start;

         /* Indices are moved outside the primitive descriptor
          * on Valhall, so we don't need to set that here
          */
      } else if (cfg.index_type) {
         cfg.base_vertex_offset = (int64_t)draw->index_bias - ctx->offset_start;

#if PAN_ARCH <= 7
         cfg.indices = batch->indices;
#endif
      }

#if PAN_ARCH >= 6
      cfg.secondary_shader = secondary_shader;
#endif
   }
}

#if PAN_ARCH == 9
static void
jm_emit_malloc_vertex_job(struct panfrost_batch *batch,
                          const struct pipe_draw_info *info,
                          const struct pipe_draw_start_count_bias *draw,
                          bool secondary_shader, void *job)
{
   struct panfrost_context *ctx = batch->ctx;
   /* PATCH: the hardware vertex shader is a geometry shader's RAST program
    * when one is bound, run with the geometry stage's resources. */
   const mesa_shader_stage vs_stage = panfrost_hw_vs_stage(ctx);
   struct panfrost_compiled_shader *vs = ctx->prog[vs_stage];
   struct panfrost_compiled_shader *fs = ctx->prog[MESA_SHADER_FRAGMENT];

   bool fs_required = panfrost_fs_required(
      fs, ctx->blend, &ctx->pipe_framebuffer, ctx->depth_stencil);

   /* Varying shaders only feed data to the fragment shader, so if we omit
    * the fragment shader, we should omit the varying shader too.
    */
   secondary_shader &= fs_required;

   jm_emit_primitive(batch, info, draw, secondary_shader,
                     pan_section_ptr(job, MALLOC_VERTEX_JOB, PRIMITIVE));

   pan_section_pack(job, MALLOC_VERTEX_JOB, INSTANCE_COUNT, cfg) {
      cfg.count = info->instance_count;
   }

   pan_section_pack(job, MALLOC_VERTEX_JOB, ALLOCATION, cfg) {
      if (secondary_shader) {
         unsigned sz = vs->info.varyings.formats.generic_size_B;
         cfg.vertex_packet_stride = sz + 16;
         cfg.vertex_attribute_stride = sz;
      } else {
         /* Hardware requirement for "no varyings" */
         cfg.vertex_packet_stride = 16;
         cfg.vertex_attribute_stride = 0;
      }
   }

   pan_section_pack(job, MALLOC_VERTEX_JOB, TILER, cfg) {
      cfg.address = jm_emit_tiler_desc(batch);
   }

   STATIC_ASSERT(sizeof(batch->scissor) == pan_size(SCISSOR));
   memcpy(pan_section_ptr(job, MALLOC_VERTEX_JOB, SCISSOR), &batch->scissor,
          pan_size(SCISSOR));

   panfrost_emit_primitive_size(
      ctx, info->mode == MESA_PRIM_POINTS, 0,
      pan_section_ptr(job, MALLOC_VERTEX_JOB, PRIMITIVE_SIZE));

   pan_section_pack(job, MALLOC_VERTEX_JOB, INDICES, cfg) {
      cfg.address = batch->indices;
   }

   jm_emit_tiler_draw(pan_section_ptr(job, MALLOC_VERTEX_JOB, DRAW), batch,
                      fs_required, u_reduced_prim(info->mode), NULL);

   pan_section_pack(job, MALLOC_VERTEX_JOB, POSITION, cfg) {
      jm_emit_shader_env(batch, &cfg, vs_stage,
                         panfrost_get_position_shader(batch, info));
   }

   pan_section_pack(job, MALLOC_VERTEX_JOB, VARYING, cfg) {
      /* If a varying shader is used, we configure it with the same
       * state as the position shader for backwards compatible
       * behaviour with Bifrost. This could be optimized.
       */
      if (!secondary_shader)
         continue;

      jm_emit_shader_env(batch, &cfg, vs_stage,
                         panfrost_get_varying_shader(batch));
   }
}
#endif

#if PAN_ARCH <= 7
static void
jm_emit_tiler_job(struct panfrost_batch *batch,
                  const struct pipe_draw_info *info,
                  const struct pipe_draw_start_count_bias *draw,
                  void *invocation_template, bool secondary_shader, void *job)
{
   struct panfrost_context *ctx = batch->ctx;

   void *section = pan_section_ptr(job, TILER_JOB, INVOCATION);
   memcpy(section, invocation_template, pan_size(INVOCATION));

   jm_emit_primitive(batch, info, draw, secondary_shader,
                     pan_section_ptr(job, TILER_JOB, PRIMITIVE));

   void *prim_size = pan_section_ptr(job, TILER_JOB, PRIMITIVE_SIZE);
   enum mesa_prim prim = u_reduced_prim(info->mode);

#if PAN_ARCH >= 6
   pan_section_pack(job, TILER_JOB, TILER, cfg) {
      cfg.address = jm_emit_tiler_desc(batch);
   }

   pan_section_pack(job, TILER_JOB, PADDING, cfg)
      ;
#endif

   jm_emit_tiler_draw(pan_section_ptr(job, TILER_JOB, DRAW), batch, true,
                      prim, NULL);

   panfrost_emit_primitive_size(ctx, prim == MESA_PRIM_POINTS,
                                batch->varyings.psiz, prim_size);
}
#endif

void GENX(jm_launch_gfx_compute)(struct panfrost_batch *batch,
                                 mesa_shader_stage stage, unsigned x,
                                 unsigned y)
{
#if PAN_ARCH == 9
   GENX(jm_launch_gfx_compute_wg)(batch, stage, 1, x, y);
#else
   UNREACHABLE("geometry shaders are Valhall JM only");
#endif
}

/* PATCH: a graphics-stage compute variant with a workgroup of wg_x
 * invocations (a tessellation control shader runs one workgroup per patch,
 * one invocation per output vertex). */
void GENX(jm_launch_gfx_compute_wg)(struct panfrost_batch *batch,
                                    mesa_shader_stage stage, unsigned wg_x,
                                    unsigned x, unsigned y)
{
#if PAN_ARCH == 9
   PAN_TRACE_FUNC(PAN_TRACE_GL_JM);

   struct panfrost_compiled_shader *cs = batch->ctx->prog[stage];
   struct pan_ptr t = pan_pool_alloc_desc(&batch->pool.base, COMPUTE_JOB);
   if (!t.cpu) {
      mesa_loge("jm_launch_gfx_compute failed");
      return;
   }

   pan_section_pack(t.cpu, COMPUTE_JOB, PAYLOAD, cfg) {
      cfg.workgroup_size_x = wg_x;
      cfg.workgroup_size_y = 1;
      cfg.workgroup_size_z = 1;

      cfg.workgroup_count_x = x;
      cfg.workgroup_count_y = y;
      cfg.workgroup_count_z = 1;

      jm_emit_shader_env(batch, &cfg.compute, stage, batch->rsd[stage]);

      /* A workgroup of more than one invocation with a barrier cannot be
       * merged. */
      cfg.allow_merging_workgroups = wg_x == 1 &&
                                     cs->info.cs.allow_merging_workgroups;
      cfg.task_increment = 1;
      cfg.task_axis = MALI_TASK_AXIS_Z;
   }

   /* The job barrier orders it after everything before it in the chain: the
    * geometry/tessellation stage after the vertex shader and TCS whose records
    * it reads. */
   pan_jc_add_job(&batch->jm.jobs.vtc_jc, MALI_JOB_TYPE_COMPUTE, true, false,
                  0, 0, &t, false);
#else
   UNREACHABLE("geometry shaders are Valhall JM only");
#endif
}

/* PATCH: the same graphics-stage compute job (one invocation per workgroup),
 * queued NOT_STARTED with a placeholder grid: an indirect GS setup
 * (panlib_gs_setup_indirect, queued in front of it) writes the grid and
 * promotes it. Returns the job, 0 when there is nothing to run. */
uint64_t
GENX(jm_launch_gfx_compute_parked)(struct panfrost_batch *batch,
                                   mesa_shader_stage stage)
{
#if PAN_ARCH == 9
   PAN_TRACE_FUNC(PAN_TRACE_GL_JM);

   struct panfrost_compiled_shader *cs = batch->ctx->prog[stage];
   if (!cs || !batch->rsd[stage])
      return 0;

   struct pan_ptr t = pan_pool_alloc_desc(&batch->pool.base, COMPUTE_JOB);
   if (!t.cpu)
      return 0;

   pan_section_pack(t.cpu, COMPUTE_JOB, PAYLOAD, cfg) {
      cfg.workgroup_size_x = 1;
      cfg.workgroup_size_y = 1;
      cfg.workgroup_size_z = 1;
      cfg.workgroup_count_x = 1;
      cfg.workgroup_count_y = 1;
      cfg.workgroup_count_z = 1;
      jm_emit_shader_env(batch, &cfg.compute, stage, batch->rsd[stage]);
      cfg.allow_merging_workgroups = cs->info.cs.allow_merging_workgroups;
      cfg.task_increment = 1;
      cfg.task_axis = MALI_TASK_AXIS_Z;
   }

   pan_jc_add_job(&batch->jm.jobs.vtc_jc, MALI_JOB_TYPE_NOT_STARTED, true,
                  false, 0, 0, &t, false);
   batch->compute_count++;
   return t.gpu;
#else
   UNREACHABLE("geometry shaders are Valhall JM only");
#endif
}

void
GENX(jm_launch_xfb)(struct panfrost_batch *batch,
                    const struct pipe_draw_info *info, unsigned count)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_JM);

   struct pan_ptr t = pan_pool_alloc_desc(&batch->pool.base, COMPUTE_JOB);

#if PAN_ARCH == 9
   pan_section_pack(t.cpu, COMPUTE_JOB, PAYLOAD, cfg) {
      cfg.workgroup_size_x = 1;
      cfg.workgroup_size_y = 1;
      cfg.workgroup_size_z = 1;

      cfg.workgroup_count_x = count;
      cfg.workgroup_count_y = info->instance_count;
      cfg.workgroup_count_z = 1;

      jm_emit_shader_env(batch, &cfg.compute, MESA_SHADER_VERTEX,
                         batch->rsd[MESA_SHADER_VERTEX]);

      /* TODO: Indexing. Also, this is a legacy feature... */
      cfg.compute.attribute_offset = batch->ctx->offset_start;

      /* Transform feedback shaders do not use barriers or shared
       * memory, so we may merge workgroups.
       */
      cfg.allow_merging_workgroups = true;
      cfg.task_increment = 1;
      cfg.task_axis = MALI_TASK_AXIS_Z;
   }
#else
   struct mali_invocation_packed invocation;

   pan_pack_work_groups_compute(&invocation, 1, count, info->instance_count, 1,
                                1, 1, PAN_ARCH <= 5, false);

   /* No varyings on XFB compute jobs. */
   uint64_t saved_vs_varyings = batch->varyings.vs;

   batch->varyings.vs = 0;
   jm_emit_vertex_job(batch, info, &invocation, t.cpu);
   batch->varyings.vs = saved_vs_varyings;

#endif
   enum mali_job_type job_type = MALI_JOB_TYPE_COMPUTE;
#if PAN_ARCH <= 5
   job_type = MALI_JOB_TYPE_VERTEX;
#endif
   pan_jc_add_job(&batch->jm.jobs.vtc_jc, job_type, true, false, 0, 0, &t,
                  false);
}

#if PAN_ARCH < 9
/*
 * Push jobs required for the rasterization pipeline. If there are side effects
 * from the vertex shader, these are handled ahead-of-time with a compute
 * shader. This function should not be called if rasterization is skipped.
 */
static void
jm_push_vertex_tiler_jobs(struct panfrost_batch *batch,
                          const struct pan_ptr *vertex_job,
                          const struct pan_ptr *tiler_job)
{
   unsigned vertex =
      pan_jc_add_job(&batch->jm.jobs.vtc_jc, MALI_JOB_TYPE_VERTEX, false, false,
                     0, 0, vertex_job, false);

   pan_jc_add_job(&batch->jm.jobs.vtc_jc, MALI_JOB_TYPE_TILER, false, false,
                  vertex, 0, tiler_job, false);
}
#endif

void
GENX(jm_launch_draw)(struct panfrost_batch *batch,
                     const struct pipe_draw_info *info, unsigned drawid_offset,
                     const struct pipe_draw_start_count_bias *draw,
                     unsigned vertex_count)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_JM);

   struct panfrost_context *ctx = batch->ctx;
   struct panfrost_compiled_shader *vs = panfrost_hw_vs(ctx);
   bool secondary_shader = vs->info.vs.secondary_enable;
   bool idvs = vs->info.vs.idvs;

#if PAN_ARCH <= 7
   struct mali_invocation_packed invocation;
   if (info->instance_count > 1) {
      pan_pack_work_groups_compute(&invocation, 1, vertex_count,
                                   info->instance_count, 1, 1, 1, true, false);
   } else {
      pan_pack(&invocation, INVOCATION, cfg) {
         cfg.invocations = vertex_count - 1;
         cfg.size_y_shift = 0;
         cfg.size_z_shift = 0;
         cfg.workgroups_x_shift = 0;
         cfg.workgroups_y_shift = 0;
         cfg.workgroups_z_shift = 32;
         cfg.thread_group_split = MALI_SPLIT_MIN_EFFICIENT;
      }
   }

   /* Emit all sort of descriptors. */
#endif

   UNUSED struct pan_ptr tiler, vertex;

   if (idvs) {
#if PAN_ARCH == 9
      tiler = pan_pool_alloc_desc(&batch->pool.base, MALLOC_VERTEX_JOB);
#elif PAN_ARCH >= 6
      tiler = pan_pool_alloc_desc(&batch->pool.base, INDEXED_VERTEX_JOB);
#else
      UNREACHABLE("IDVS is unsupported on Midgard");
#endif
   } else {
      vertex = pan_pool_alloc_desc(&batch->pool.base, COMPUTE_JOB);
      tiler = pan_pool_alloc_desc(&batch->pool.base, TILER_JOB);
   }

   if ((!idvs && !vertex.cpu) || !tiler.cpu) {
      mesa_loge("jm_launch_draw failed");
      return;
   }

#if PAN_ARCH == 9
   assert(idvs && "Memory allocated IDVS required on Valhall");

   jm_emit_malloc_vertex_job(batch, info, draw, secondary_shader, tiler.cpu);

   /* A draw that writes memory (transform feedback, SSBO / image stores)
    * must not overlap the draws around it: it waits for every earlier job
    * (job barrier) and the rest of the batch is chained after it again. */
   struct panfrost_compiled_shader *fs = ctx->prog[MESA_SHADER_FRAGMENT];
   bool side_effects = vs->info.writes_global ||
                       (fs && fs->info.writes_global) ||
                       ctx->streamout.num_targets;
   bool barrier = false;
   if (side_effects && batch->jm.jobs.vtc_jc.no_tiler_chain) {
      batch->jm.jobs.vtc_jc.no_tiler_chain = false;
      barrier = true;
   }

   /* PATCH: behind a geometry shader the draw reads the index buffer and the
    * records its compute jobs just wrote (panfrost_launch_gs_prerast). */
   if (panfrost_hw_vs_stage(ctx) == MESA_SHADER_GEOMETRY)
      barrier = true;

   pan_jc_add_job(&batch->jm.jobs.vtc_jc, MALI_JOB_TYPE_MALLOC_VERTEX, barrier,
                  false, 0, 0, &tiler, false);
#else
   /* Fire off the draw itself */
   jm_emit_tiler_job(batch, info, draw, &invocation, secondary_shader,
                     tiler.cpu);
   if (idvs) {
#if PAN_ARCH >= 6
      jm_emit_vertex_draw(
         batch, pan_section_ptr(tiler.cpu, INDEXED_VERTEX_JOB, VERTEX_DRAW));

      pan_jc_add_job(&batch->jm.jobs.vtc_jc, MALI_JOB_TYPE_INDEXED_VERTEX,
                     false, false, 0, 0, &tiler, false);
#endif
   } else {
      jm_emit_vertex_job(batch, info, &invocation, vertex.cpu);
      jm_push_vertex_tiler_jobs(batch, &vertex, &tiler);
   }
#endif
}

void
GENX(jm_launch_draw_indirect)(struct panfrost_batch *batch,
                              const struct pipe_draw_info *info,
                              unsigned drawid_offset,
                              const struct pipe_draw_indirect_info *indirect)
{
   UNREACHABLE("draw indirect not implemented for jm");
}

/* PATCH: the rasterization draw of a tessellated draw, as an indexed indirect
 * draw: the tessellator wrote the index buffer, the domain points, and one
 * indexed indirect command into the device poly heap. The draw's MALLOC_VERTEX
 * job is built with a placeholder count and parked as NOT_STARTED, then
 * panlib_draw_indexed_indirect_helper (queued first, with a dependency on this
 * job) patches the counts from the command and promotes the job. This is the
 * one JM draw path that uses an indirect draw; the API's own indirect draws
 * stay CPU-expanded (panfrost_draw_indirect). */
void
GENX(jm_launch_tess_draw)(struct panfrost_batch *batch,
                          const struct pipe_draw_info *info,
                          unsigned drawid_offset,
                          const struct pipe_draw_start_count_bias *draw,
                          unsigned vertex_count, uint64_t out_draw,
                          uint64_t index_base, unsigned index_size)
{
#if PAN_ARCH == 9
   PAN_TRACE_FUNC(PAN_TRACE_GL_JM);

   struct panfrost_context *ctx = batch->ctx;
   struct panfrost_device *dev = pan_device(ctx->base.screen);
   struct panfrost_compiled_shader *vs = panfrost_hw_vs(ctx);
   bool secondary_shader = vs->info.vs.secondary_enable;

   /* The tessellator's index buffer lives in the device poly heap (the prefix
    * sum allocated it there); the draw's INDICES address is that heap base,
    * with firstIndex folded in by the indirect helper. The rasterization draw
    * of a geometry shader after tessellation reads the GS's draw instead
    * (index_base: the heap again, or the static topology; 0 = not indexed). */
   (void)dev;
   batch->indices = index_base;

   struct pan_ptr t;
   t = pan_pool_alloc_desc(&batch->pool.base, MALLOC_VERTEX_JOB);
   if (!t.cpu) {
      mesa_loge("jm_launch_tess_draw failed");
      return;
   }

   jm_emit_malloc_vertex_job(batch, info, draw, secondary_shader, t.cpu);

   /* The indirect helper patches the job header (to MALLOC_VERTEX or NULL)
    * and its counts from the command the tessellator wrote. It runs with no
    * resources of its own; its grid is one. panfrost_launch_precomp queues it
    * as a COMPUTE job with a job barrier (it comes after the tessellator).
    * Prefetch must be suppressed: the job manager otherwise reads the next
    * descriptor in the chain - the parked draw - while the helper runs, sees
    * NOT_STARTED and raises DATA_INVALID_FAULT (0x58) on it, so the draw never
    * runs even though the helper promotes it (PanVK uses the same flag). */
   const enum panlib_barrier helper_barrier =
      (enum panlib_barrier)(PANLIB_BARRIER_JM_BARRIER |
                            PANLIB_BARRIER_JM_SUPPRESS_PREFETCH);
   if (index_size) {
      panlib_draw_indexed_indirect_helper(batch, panlib_1d(1), helper_barrier,
                                          out_draw, t.gpu, index_base,
                                          index_size, 0, 0, 0, 0, 0, 0, 0);
   } else {
      panlib_draw_indirect_helper(batch, panlib_1d(1), helper_barrier,
                                  out_draw, t.gpu, 0, 0, 0, 0, 0, 0, 0);
   }
   batch->compute_count++;
   unsigned indirect_dep = batch->jm.jobs.vtc_jc.job_index;

   /* A parked draw is a tiler job too, but pan_jc only tracks jobs whose type
    * uses tiling, and NOT_STARTED does not: track it like pan_jc_add_job
    * tracks MALLOC_VERTEX (PanVK's track_parked), or the batch emits no
    * fragment job for it. */
   const unsigned prev_tiler_dep = batch->jm.jobs.vtc_jc.tiler_dep;
   pan_jc_add_job(&batch->jm.jobs.vtc_jc, MALI_JOB_TYPE_NOT_STARTED, true, false,
                  indirect_dep, 0, &t, false);
   if (!batch->jm.jobs.vtc_jc.first_tiler) {
      batch->jm.jobs.vtc_jc.first_tiler = (void *)t.cpu;
      batch->jm.jobs.vtc_jc.first_tiler_dep1 = prev_tiler_dep;
   }
   batch->jm.jobs.vtc_jc.tiler_dep = batch->jm.jobs.vtc_jc.job_index;
#else
   UNREACHABLE("tessellation is Valhall JM only");
#endif
}

/* PATCH: transform feedback from a TES that is the draw's hardware vertex
 * shader (PanVK's launch_tes_xfb_v9). The TES's XFB variant runs as a COMPUTE
 * job, one invocation per entry of the tessellator's index buffer, so its
 * size is only known on the GPU: the job is queued NOT_STARTED with a
 * placeholder grid, and panlib_tes_xfb_setup (queued right before it, behind
 * a barrier, with prefetch suppressed for the same reason as the parked draw)
 * clamps the tessellator's count to the room left in the bound buffers and
 * promotes the job with that grid. The caller has the XFB variant bound as
 * the TESS_EVAL stage's program, descriptors and uniforms. */
uint64_t
GENX(jm_launch_tess_xfb)(struct panfrost_batch *batch, uint64_t xfb_params)
{
#if PAN_ARCH == 9
   PAN_TRACE_FUNC(PAN_TRACE_GL_JM);

   struct pan_ptr t = pan_pool_alloc_desc(&batch->pool.base, COMPUTE_JOB);
   if (!t.cpu)
      return 0;

   pan_section_pack(t.cpu, COMPUTE_JOB, PAYLOAD, cfg) {
      cfg.workgroup_size_x = 1;
      cfg.workgroup_size_y = 1;
      cfg.workgroup_size_z = 1;

      /* Placeholder, panlib_gs_patch_job writes the real grid. */
      cfg.workgroup_count_x = 1;
      cfg.workgroup_count_y = 1;
      cfg.workgroup_count_z = 1;

      jm_emit_shader_env(batch, &cfg.compute, MESA_SHADER_TESS_EVAL,
                         batch->rsd[MESA_SHADER_TESS_EVAL]);
      cfg.compute.attribute_offset = 0;
      cfg.allow_merging_workgroups = true;
      cfg.task_increment = 1;
      cfg.task_axis = MALI_TASK_AXIS_Z;
   }

   panlib_tes_xfb_setup(batch, panlib_1d(1),
                        (enum panlib_barrier)(PANLIB_BARRIER_JM_BARRIER |
                                              PANLIB_BARRIER_JM_SUPPRESS_PREFETCH),
                        xfb_params);
   batch->compute_count++;
   const unsigned setup_dep = batch->jm.jobs.vtc_jc.job_index;

   pan_jc_add_job(&batch->jm.jobs.vtc_jc, MALI_JOB_TYPE_NOT_STARTED, true,
                  false, setup_dep, 0, &t, false);
   batch->compute_count++;
   return t.gpu;
#else
   UNREACHABLE("tessellation is Valhall JM only");
#endif
}

void
GENX(jm_launch_draw_fullscreen)(struct panfrost_batch *batch,
                                enum blitter_attrib_type type,
                                const struct blitter_attrib *attrib)
{
#if PAN_ARCH == 9
   PAN_TRACE_FUNC(PAN_TRACE_GL_JM);

   struct pan_ptr job, dcd, vertex_array;

   job = pan_pool_alloc_desc(&batch->pool.base, FULLSCREEN_JOB);
   if (!job.cpu) {
      mesa_loge("jm_launch_draw failed");
      return;
   }

   dcd = pan_pool_alloc_desc(&batch->pool.base, DRAW);
   if (!dcd.cpu) {
      mesa_loge("jm_launch_draw failed");
      return;
   }

   vertex_array = panfrost_emit_fullscreen_vertex_array(batch, type, attrib);
   jm_emit_tiler_draw(dcd.cpu, batch, true, u_reduced_prim(MESA_PRIM_QUADS),
                      &vertex_array);

   pan_section_pack(job.cpu, FULLSCREEN_JOB, PRIMITIVE, cfg) {
      cfg.scissor_array_enable = false;
   }
   pan_section_pack(job.cpu, FULLSCREEN_JOB, DCD, cfg) {
      cfg.address = dcd.gpu;
   }
   pan_section_pack(job.cpu, FULLSCREEN_JOB, TILER, cfg) {
      cfg.address = jm_emit_tiler_desc(batch);
   }
   memcpy(pan_section_ptr(job.cpu, FULLSCREEN_JOB, SCISSOR), &batch->scissor,
          pan_size(SCISSOR));

   pan_jc_add_job(&batch->jm.jobs.vtc_jc, MALI_JOB_TYPE_FULLSCREEN, false,
                  false, 0, 0, &job, false);
#else
   UNREACHABLE("draw fullscreen not available for arch < 9");
#endif
}

void
GENX(jm_emit_write_timestamp)(struct panfrost_batch *batch,
                              struct panfrost_resource *dst, unsigned offset)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_JM);

   struct pan_ptr job = pan_pool_alloc_desc(&batch->pool.base, WRITE_VALUE_JOB);

   pan_section_pack(job.cpu, WRITE_VALUE_JOB, PAYLOAD, cfg) {
      cfg.address = dst->plane.base + offset;
      cfg.type = MALI_WRITE_VALUE_TYPE_SYSTEM_TIMESTAMP;
   }

   pan_jc_add_job(&batch->jm.jobs.vtc_jc, MALI_JOB_TYPE_WRITE_VALUE, false,
                  false, 0, 0, &job, false);
   panfrost_batch_write_rsrc(batch, dst);
}

int
GENX(jm_init_context)(struct panfrost_context *ctx)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_JM);

   /* The default context is medium prio, so we use that one. kbase has no
    * JM contexts: every GL context shares the device's queue. */
   if (panfrost_device_is_kbase(pan_device(ctx->base.screen)) ||
       !(ctx->flags &
         (PIPE_CONTEXT_HIGH_PRIORITY | PIPE_CONTEXT_LOW_PRIORITY))) {
      ctx->jm.handle = 0;
      return 0;
   }

   struct panfrost_device *dev = pan_device(ctx->base.screen);
   enum drm_panfrost_jm_ctx_priority prio;

   if (ctx->flags & PIPE_CONTEXT_HIGH_PRIORITY)
      prio = PANFROST_JM_CTX_PRIORITY_HIGH;
   else if (ctx->flags & PIPE_CONTEXT_LOW_PRIORITY)
      prio = PANFROST_JM_CTX_PRIORITY_LOW;
   else
      prio = PANFROST_JM_CTX_PRIORITY_MEDIUM;

   struct drm_panfrost_jm_ctx_create args = {
      .priority = prio,
   };

   int ret = pan_kmod_ioctl(panfrost_device_fd(dev),
                            DRM_IOCTL_PANFROST_JM_CTX_CREATE,
                            &args);
   if (ret)
      return -1;

   ctx->jm.handle = args.handle;
   return 0;
}

void
GENX(jm_cleanup_context)(struct panfrost_context *ctx)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_JM);

   struct panfrost_device *dev = pan_device(ctx->base.screen);

#if defined(HAVE_PAN_KMOD_KBASE)
   /* Same reason as below: nothing keeps the memory of in-flight jobs alive
    * on kbase either. */
   if (panfrost_device_is_kbase(dev)) {
      kbase_kmod_jm_wait(dev->kmod.dev, ctx->kbase_seqno, OS_TIMEOUT_INFINITE);
      return;
   }
#endif

   if (!ctx->jm.handle) {
      /* Without an explicit JM context, nothing kills the jobs this context
       * still has in flight, and they point at memory that is in no job's BO
       * list -- the screen-wide shader and descriptor pools -- so nothing in
       * the kernel keeps it alive either. An application that tears down
       * without a glFinish() would have it released under the GPU, and every
       * job still queued would fault and hit the scheduler timeout. The
       * context syncobj is the out-fence of the last job submitted.
       */
      drmSyncobjWait(panfrost_device_fd(dev), &ctx->syncobj, 1, INT64_MAX, 0,
                     NULL);
      return;
   }

   struct drm_panfrost_jm_ctx_destroy args = {
      .handle = ctx->jm.handle,
   };

   ASSERTED int ret = pan_kmod_ioctl(panfrost_device_fd(dev),
                                     DRM_IOCTL_PANFROST_JM_CTX_DESTROY,
                                     &args);

   assert(!ret);
}
