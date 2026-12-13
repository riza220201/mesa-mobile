/*
 * Copyright (c) 2022 Amazon.com, Inc. or its affiliates.
 * Copyright (C) 2008 VMware, Inc.
 * Copyright (C) 2014 Broadcom
 * Copyright (C) 2018 Alyssa Rosenzweig
 * Copyright (C) 2019 Collabora, Ltd.
 * Copyright (C) 2012 Rob Clark <robclark@freedesktop.org>
 * SPDX-License-Identifier: MIT
 */

#include "pan_fence.h"
#include "pan_context.h"
#include "pan_screen.h"

#include "util/libsync.h"
#include "util/os_file.h"
#include "util/os_time.h"
#include "util/u_inlines.h"
#include "kmod/pan_kmod.h"

#if defined(HAVE_PAN_KMOD_KBASE)
#include "kmod/kbase_kmod.h"
#endif

void
panfrost_fence_reference(struct pipe_screen *pscreen,
                         struct pipe_fence_handle **ptr,
                         struct pipe_fence_handle *fence)
{
   struct panfrost_device *dev = pan_device(pscreen);
   struct pipe_fence_handle *old = *ptr;

   if (pipe_reference(&old->reference, &fence->reference)) {
      if (panfrost_device_is_kbase(dev)) {
         if (old->kbase_fd >= 0)
            close(old->kbase_fd);
      } else {
         pan_kmod_sync_destroy(dev->kmod.dev, old->syncobj);
      }
      free(old);
   }

   *ptr = fence;
}

bool
panfrost_fence_finish(struct pipe_screen *pscreen, struct pipe_context *ctx,
                      struct pipe_fence_handle *fence, uint64_t timeout)
{
   struct panfrost_device *dev = pan_device(pscreen);
   int ret;

   if (fence->signaled)
      return true;

   uint64_t abs_timeout = os_time_get_absolute_timeout(timeout);

#if defined(HAVE_PAN_KMOD_KBASE)
   if (panfrost_device_is_kbase(dev)) {
      if (fence->kbase_fd >= 0) {
         int timeout_ms = timeout == OS_TIMEOUT_INFINITE
                             ? -1
                             : (int)MIN2(DIV_ROUND_UP(timeout, 1000000), INT32_MAX);
         ret = sync_wait(fence->kbase_fd, timeout_ms);
      } else {
         ret = kbase_kmod_jm_wait(dev->kmod.dev, fence->kbase_seqno,
                                  abs_timeout);
      }
      fence->signaled = ret == 0;
      return fence->signaled;
   }
#endif

   if (abs_timeout == OS_TIMEOUT_INFINITE)
      abs_timeout = INT64_MAX;

   ret = pan_kmod_sync_wait(dev->kmod.dev, &fence->syncobj, 1, abs_timeout,
                            DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);

   fence->signaled = (ret >= 0);
   return fence->signaled;
}

int
panfrost_fence_get_fd(struct pipe_screen *screen, struct pipe_fence_handle *f)
{
   struct panfrost_device *dev = pan_device(screen);
   int fd = -1;

#if defined(HAVE_PAN_KMOD_KBASE)
   if (panfrost_device_is_kbase(dev)) {
      if (f->kbase_fd >= 0)
         return os_dupfd_cloexec(f->kbase_fd);
      /* A real sync_file, signalled already if the work is done: EGL native
       * fences and Android's queueBuffer want an fd. */
      kbase_kmod_jm_export_sync_file(dev->kmod.dev, f->kbase_seqno, true, &fd);
      return fd;
   }
#endif

   pan_kmod_sync_export_file(dev->kmod.dev, f->syncobj, &fd);
   return fd;
}

struct pipe_fence_handle *
panfrost_fence_from_fd(struct panfrost_context *ctx, int fd,
                       enum pipe_fd_type type)
{
   struct panfrost_device *dev = pan_device(ctx->base.screen);
   int ret;

   struct pipe_fence_handle *f = calloc(1, sizeof(*f));
   if (!f)
      return NULL;
   f->kbase_fd = -1;

   if (panfrost_device_is_kbase(dev)) {
      /* Only sync_files exist on kbase; keep our own reference. */
      if (type != PIPE_FD_TYPE_NATIVE_SYNC ||
          (f->kbase_fd = os_dupfd_cloexec(fd)) < 0) {
         free(f);
         return NULL;
      }
      pipe_reference_init(&f->reference, 1);
      return f;
   }

   if (type == PIPE_FD_TYPE_NATIVE_SYNC) {
      ret = pan_kmod_sync_create(dev->kmod.dev, 0, &f->syncobj);
      if (ret) {
         mesa_loge("create syncobj failed\n");
         goto err_free_fence;
      }

      ret = pan_kmod_sync_import_file(dev->kmod.dev, f->syncobj, fd);
      if (ret) {
         mesa_loge("import syncfile failed\n");
         goto err_destroy_syncobj;
      }
   } else {
      assert(type == PIPE_FD_TYPE_SYNCOBJ);
      ret = pan_kmod_sync_fd_to_handle(dev->kmod.dev, fd, &f->syncobj);
      if (ret) {
         mesa_loge("import syncobj FD failed\n");
         goto err_free_fence;
      }
   }

   pipe_reference_init(&f->reference, 1);

   return f;

err_destroy_syncobj:
   pan_kmod_sync_destroy(dev->kmod.dev, f->syncobj);
err_free_fence:
   free(f);
   return NULL;
}

struct pipe_fence_handle *
panfrost_fence_create(struct panfrost_context *ctx)
{
   struct panfrost_device *dev = pan_device(ctx->base.screen);
   int fd = -1, ret;

   if (panfrost_device_is_kbase(dev)) {
      /* The context's newest submission (0: nothing submitted yet). */
      struct pipe_fence_handle *f = calloc(1, sizeof(*f));
      if (!f)
         return NULL;
      f->kbase_fd = -1;
      f->kbase_seqno = ctx->kbase_seqno;
      f->signaled = !ctx->kbase_seqno;
      pipe_reference_init(&f->reference, 1);
      return f;
   }

   /* Snapshot the last rendering out fence. We'd rather have another
    * syncobj instead of a sync file, but this is all we get.
    * (HandleToFD/FDToHandle just gives you another syncobj ID for the
    * same syncobj).
    */
   ret = pan_kmod_sync_export_file(dev->kmod.dev, ctx->syncobj, &fd);
   if (ret || fd == -1) {
      mesa_loge("export failed\n");
      return NULL;
   }

   struct pipe_fence_handle *f =
      panfrost_fence_from_fd(ctx, fd, PIPE_FD_TYPE_NATIVE_SYNC);

   close(fd);

   return f;
}
