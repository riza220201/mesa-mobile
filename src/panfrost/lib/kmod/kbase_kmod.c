/*
 * Copyright © 2026 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 *
 * kmod backend for the ARM Mali kbase kernel driver (/dev/mali*).
 * Targets the Bifrost/Valhall kbase driver r32p0–r44p0, both the JM
 * (arch <= 9, uAPI 11.x) and CSF (arch >= 10, uAPI 1.x) flavours.
 *
 * Key architectural differences from the panthor / panfrost DRM backends
 * (see the panfork driver, src/panfrost/base/, for a working reference):
 *
 *  - kbase is not a DRM driver; the fd is not a DRM fd.  The handshake is:
 *    VERSION_CHECK (CSF nr 52 / JM nr 0) -> SET_FLAGS -> mmap() of the
 *    tracking page.  Every other ioctl returns -EPERM before that.
 *  - There are no GEM handles; we mint our own u32 handles for the
 *    pan_kmod handle_to_bo sparse array.
 *  - For 64-bit clients the kernel forces SAME_VA on all non-executable
 *    allocations: KBASE_IOCTL_MEM_ALLOC returns a cookie, and mmap()-ing
 *    the fd at that cookie establishes the mapping, with CPU VA == GPU VA.
 *    We therefore mmap() every BO right at allocation time and keep that
 *    mapping until the BO is freed (bo_mmap/bo_munmap ops return/release
 *    the cached mapping).  munmap() of a SAME_VA region frees the GPU
 *    mapping too (free-on-close), so bo_free relies on it.
 *  - GPU-executable BOs come from the EXEC_VA zone (initialised with
 *    KBASE_IOCTL_MEM_EXEC_INIT at device-open time) and return a real
 *    GPU VA, which doubles as the mmap offset for CPU access.
 *  - The GPU address space is implicit (one per context), so vm_create /
 *    vm_bind are thin wrappers that record the VAs assigned by the kernel.
 *  - drmPrimeFDToHandle() does not work on a kbase fd; pan_kmod_bo_import()
 *    will fail gracefully (returns NULL). dma-buf import / WSI is left for
 *    future work (KBASE_IOCTL_MEM_IMPORT).
 *  - Command submission (CSF queue groups / JM job atoms) is not wired up
 *    yet; this backend currently only supports device enumeration and
 *    memory management.
 */

#include "c11/threads.h"
#include <assert.h>
#include <errno.h>
#include <inttypes.h>
#include <fcntl.h>
#include <inttypes.h>
#include <linux/dma-heap.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <poll.h>
#include <sys/mman.h>
#include <unistd.h>

#include "util/cnd_monotonic.h"
#include "util/macros.h"
#include "util/simple_mtx.h"
#include "util/list.h"
#include "util/os_file.h"
#include "util/os_time.h"
#include "util/timespec.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "util/log.h"

#include "drm-uapi/mali_kbase_ioctl.h"
/* Only used as the interchange format for CSF interface information; no
 * panthor functionality is required. */
#include "drm-uapi/panthor_drm.h"

#include "kbase_kmod.h"
#include "util/u_sync_provider.h"
#include "pan_kmod_backend.h"
#include "pan_props.h"
#include "pan_v9_trace.h"

/* Forward declaration — the full definition is at the end of this file. */
const struct pan_kmod_ops kbase_kmod_ops;

/* -------------------------------------------------------------------------
 * Internal device / BO / VM objects
 * ---------------------------------------------------------------------- */

struct kbase_kmod_dev {
   struct pan_kmod_dev base;

   /* True for the CSF flavour of kbase (arch >= 10), false for JM. */
   bool is_csf;

   /* CSF interface information (CSF only), queried from
    * KBASE_IOCTL_CS_GET_GLB_IFACE and stored in the panthor uAPI layout
    * so CSF-generic code can consume either backend. */
   struct drm_panthor_csif_info csif_info;

   /* Tracking page mapped at BASE_MEM_MAP_TRACKING_HANDLE.  Required by
    * the kernel before any memory operation; unmapped at destroy time. */
   void *tracking_page;

   /* CSF USER register page (LATEST_FLUSH etc.), CSF only. */
   void *user_reg_page;

   /* P0 (FourFectVK T06/T08): > 0 while a JM failure is unsettled. Freed BOs
    * are then kept mapped on the GPU (quarantined, "held") instead of being
    * returned to kbase, until the queue proves the GPU is done with them
    * (kbase_kmod_quarantine_release) or the device is destroyed. */
   int quar_hold; /* p_atomic */

   /* Monotonically-increasing handle counter.
    * kbase has no GEM handles; we mint our own u32 handles for use with the
    * pan_kmod handle_to_bo sparse array. */
   uint32_t next_handle; /* accessed with p_atomic_inc */

   /* Android dma-heap used for BOs which need to be shared with WSI. */
   int dma_heap_fd;
   int dma_heap_cached_fd;

   /* Set when the CSF notification stream reports a queue-group error.
    * Vulkan queue status queries use this latch instead of invalidating and
    * reading every GPU subqueue context on every submission. */
   uint32_t csf_error;

   /* A persistent kernel CPU queue turns GPU timeline writes into pollable
    * sync_file fences.  At most one CQS wait is pending on this queue. */
   struct {
      simple_mtx_t lock;
      base_kcpu_queue_id id;
      bool valid;
      bool pending;
      uint64_t addr;
      uint64_t target_minus_one;
      int fence_fd;
   } kcpu;

   /* JM job submission with completion tracking (JM only; created with the
    * device, used by drivers through kbase_kmod_jm_*). */
   struct kbase_kmod_jm *jm;

   /* PAN_KBASE_CTRL_NO_BO_WAIT=1: negative control, bo_wait returns at once
    * (the behaviour before kbase_kmod_jm). */
   bool ctrl_no_bo_wait;
};

struct kbase_kmod_vm {
   struct pan_kmod_vm base;

   /* Nothing kbase-specific: the kernel manages one implicit address space
    * per context and assigns all VAs itself. */
};

struct kbase_kmod_bo {
   struct pan_kmod_bo base;

   uint64_t initial_commit;

   /* Counted in kbase_mem_stats (native allocations only). */
   bool stats_counted;
   /* Grow-on-fault region: committed size is queried by PANVK_MEM_PROF. */
   bool growable;
   /* LAZY_COMMIT buffer that got fully backed for CPU access. */
   bool fully_committed;
   struct list_head grow_link;
   /* PATCH: fault diagnostics, see kbase_diag_tracking(). */
   bool diag_tracked;
   struct list_head diag_link;

   /* GPU virtual address.  For SAME_VA allocations this equals the CPU
    * mapping address; for EXEC_VA-zone allocations it is the address
    * returned by KBASE_IOCTL_MEM_ALLOC. */
   uint64_t gpu_va;

   /* CPU mapping established at allocation time, valid for the whole BO
    * lifetime.  bo_mmap returns it; bo_munmap is a no-op. */
   void *cpu_ptr;

   /* Mapping on the kbase fd which establishes the GPU VA.  This differs
    * from cpu_ptr for imported dma-bufs: Pixel kbase UMM mappings reserve the
    * GPU VA but reject CPU faults, so CPU access uses the dma-buf fd mapping.
    */
   void *gpu_mapping;

   /* Retained dma-buf for imported/shareable BOs, or -1 for native kbase
    * allocations.
    */
   int dmabuf_fd;

   /* Whether cpu_ptr was mapped by this BO and must be munmap()ed. */
   bool owns_cpu_mapping;

   /* Whether this is a SAME_VA region (freed by munmap()) or a zone
    * region (freed by KBASE_IOCTL_MEM_FREE). */
   bool same_va;

   /* Newest kbase_kmod_jm submission that reads / writes the BO (0: none).
    * kbase jobs hold no reference to the memory they use, so bo_wait and
    * bo_free wait for these. Only drivers using kbase_kmod_jm set them. */
   uint64_t jm_read_seqno, jm_write_seqno;
};

bool
kbase_kmod_supports_dmabuf(const struct pan_kmod_dev *dev)
{
   const struct kbase_kmod_dev *kbase_dev =
      container_of(dev, const struct kbase_kmod_dev, base);

   return kbase_dev->dma_heap_fd >= 0 || kbase_dev->dma_heap_cached_fd >= 0;
}

/* -------------------------------------------------------------------------
 * GPU properties blob parsing helpers
 * ---------------------------------------------------------------------- */

/*
 * Each entry in the GPU props blob is encoded as:
 *   4 bytes header: (key << 2) | size_code
 *     size_code 0 → u8 (1 byte)
 *     size_code 1 → u16 (2 bytes)
 *     size_code 2 → u32 (4 bytes)
 *     size_code 3 → u64 (8 bytes)
 *   N bytes value
 */
static uint64_t
kbase_gpuprop_get(const uint8_t *buf, size_t buf_size,
                  uint32_t target_key, uint64_t default_val)
{
   size_t offset = 0;

   while (offset + 4 <= buf_size) {
      uint32_t hdr;
      memcpy(&hdr, buf + offset, 4);
      offset += 4;

      uint32_t key = hdr >> 2;
      uint32_t size_code = hdr & 0x3;
      uint32_t val_size = 1u << size_code;

      if (offset + val_size > buf_size)
         break;

      if (key == target_key) {
         uint64_t val = 0;
         memcpy(&val, buf + offset, val_size);
         return val;
      }

      offset += val_size;
   }

   return default_val;
}

/* Fetch the GPU props blob from the kernel.  Returns a heap-allocated buffer
 * (must be freed by the caller) and its byte length, or NULL on error. */
static uint8_t *
kbase_get_gpuprops(int fd, size_t *out_size)
{
   /* First call: size=0 probes the required buffer length. */
   struct kbase_ioctl_get_gpuprops req = { 0 };
   int ret = ioctl(fd, KBASE_IOCTL_GET_GPUPROPS, &req);
   if (ret < 0) {
      mesa_loge("kbase: KBASE_IOCTL_GET_GPUPROPS (probe) failed: %s",
                strerror(errno));
      return NULL;
   }

   size_t size = (size_t)ret;
   if (size == 0) {
      mesa_loge("kbase: KBASE_IOCTL_GET_GPUPROPS returned zero size");
      return NULL;
   }

   uint8_t *buf = malloc(size);
   if (!buf)
      return NULL;

   req.buffer = (uintptr_t)buf;
   req.size = (uint32_t)size;

   ret = ioctl(fd, KBASE_IOCTL_GET_GPUPROPS, &req);
   if (ret < 0) {
      mesa_loge("kbase: KBASE_IOCTL_GET_GPUPROPS (fill) failed: %s",
                strerror(errno));
      free(buf);
      return NULL;
   }

   *out_size = size;
   return buf;
}

static void
kbase_dev_query_props(struct kbase_kmod_dev *kbase_dev,
                      const uint8_t *buf, size_t buf_size)
{
   struct pan_kmod_dev_props *props = &kbase_dev->base.props;

   /* GPU ID
    *   product_id  = bits[31:16] of the GPU_ID register
    *   major_rev   = bits[15:12]
    *   minor_rev   = bits[11:4]
    *   version_status = bits[3:0]
    *
    * KBASE_GPUPROP_RAW_GPU_ID holds the complete 32-bit GPU_ID register.
    * If that property is absent (older drivers), fall back to reconstructing
    * from the individual fields. */
   uint32_t raw_gpu_id = (uint32_t)kbase_gpuprop_get(
      buf, buf_size, KBASE_GPUPROP_RAW_GPU_ID, 0);

   if (raw_gpu_id) {
      /* gpu_id as used by pan_arch(): product_id (top 16 bits) << 16 |
       * revision (bottom 16 bits). */
      props->gpu_id = ((uint64_t)(raw_gpu_id & 0xffff0000u)) |
                      (uint64_t)(raw_gpu_id & 0xffffu);
   } else {
      /* Fallback: reassemble from individual props (older kbase). */
      uint32_t product_id     = (uint32_t)kbase_gpuprop_get(
         buf, buf_size, KBASE_GPUPROP_PRODUCT_ID, 0);
      uint32_t major_revision = (uint32_t)kbase_gpuprop_get(
         buf, buf_size, KBASE_GPUPROP_MAJOR_REVISION, 0);
      uint32_t minor_revision = (uint32_t)kbase_gpuprop_get(
         buf, buf_size, KBASE_GPUPROP_MINOR_REVISION, 0);
      uint32_t version_status = (uint32_t)kbase_gpuprop_get(
         buf, buf_size, KBASE_GPUPROP_VERSION_STATUS, 0);

      props->gpu_id = ((uint64_t)product_id << 16) |
                      ((uint64_t)(major_revision & 0xf) << 12) |
                      ((uint64_t)(minor_revision & 0xff) << 4) |
                      (uint64_t)(version_status & 0xf);
   }

   /* GPU variant (lower 8 bits of CORE_FEATURES register) */
   props->gpu_variant = (uint32_t)kbase_gpuprop_get(
      buf, buf_size, KBASE_GPUPROP_RAW_CORE_FEATURES, 0) & 0xff;

   /* Hardware feature registers */
   props->shader_present = kbase_gpuprop_get(
      buf, buf_size, KBASE_GPUPROP_RAW_SHADER_PRESENT, 0);
   props->tiler_features = (uint32_t)kbase_gpuprop_get(
      buf, buf_size, KBASE_GPUPROP_RAW_TILER_FEATURES, 0);
   props->mem_features = (uint32_t)kbase_gpuprop_get(
      buf, buf_size, KBASE_GPUPROP_RAW_MEM_FEATURES, 0);
   props->mmu_features = (uint32_t)kbase_gpuprop_get(
      buf, buf_size, KBASE_GPUPROP_RAW_MMU_FEATURES, 0);

   /* TEXTURE_FEATURES_0..2 are consecutive keys, but TEXTURE_FEATURES_3
    * was added later and got a non-contiguous key. */
   STATIC_ASSERT(ARRAY_SIZE(props->texture_features) == 4);
   for (unsigned i = 0; i < 3; i++) {
      props->texture_features[i] = (uint32_t)kbase_gpuprop_get(
         buf, buf_size,
         KBASE_GPUPROP_RAW_TEXTURE_FEATURES_0 + i, 0);
   }
   props->texture_features[3] = (uint32_t)kbase_gpuprop_get(
      buf, buf_size, KBASE_GPUPROP_RAW_TEXTURE_FEATURES_3, 0);

   /* AFBC_FEATURES has no equivalent in the kbase GPU props blob; panfork
    * reports 0 for it as well. */
   props->afbc_features = 0;

   /* Thread / core properties */
   props->max_threads_per_core = (uint32_t)kbase_gpuprop_get(
      buf, buf_size, KBASE_GPUPROP_RAW_THREAD_MAX_THREADS, 0);
   props->max_threads_per_wg = (uint32_t)kbase_gpuprop_get(
      buf, buf_size, KBASE_GPUPROP_RAW_THREAD_MAX_WORKGROUP_SIZE, 0);

   uint32_t thread_features = (uint32_t)kbase_gpuprop_get(
      buf, buf_size, KBASE_GPUPROP_RAW_THREAD_FEATURES, 0);
   props->max_tasks_per_core = MAX2(thread_features >> 24, 1);
   props->num_registers_per_core = thread_features & 0xffff;

   props->max_tls_instance_per_core = (uint32_t)kbase_gpuprop_get(
      buf, buf_size, KBASE_GPUPROP_TLS_ALLOC, 0);
   if (!props->max_tls_instance_per_core)
      props->max_tls_instance_per_core = props->max_threads_per_core;

   /* If num_registers_per_core is zero, use fallback defaults per arch. */
   if (!props->num_registers_per_core) {
      unsigned arch = pan_arch(props->gpu_id);
      switch (arch) {
      case 4:
      case 5:
         props->num_registers_per_core = props->max_threads_per_core * 4;
         break;
      case 6:
         props->num_registers_per_core = props->max_threads_per_core * 64;
         break;
      default:
         props->num_registers_per_core = props->max_threads_per_core * 32;
         break;
      }
   }

   /* Coherency: kbase raw coherency mode.
    * 0 = none, 1 = ACE-Lite, 2 = ACE.
    *
    * In pan_kmod, is_io_coherent means explicit CPU cache maintenance can be
    * skipped for WB_MMAP BOs. That is not true for this kbase backend: kbase
    * cached CPU mappings still need KBASE_IOCTL_MEM_SYNC before GPU access and
    * after GPU writes.
    */
   uint32_t coherency_mode = (uint32_t)kbase_gpuprop_get(
      buf, buf_size, KBASE_GPUPROP_RAW_COHERENCY_MODE, 0);
   props->is_io_coherent = false;

   props->gpu_can_query_timestamp = (props->gpu_id != 0);
   props->timestamp_device_coherent = (coherency_mode != 0);
   props->timestamp_frequency = 0;
   if (!kbase_dev->is_csf && pan_arch(props->gpu_id) == 9) {
      props->gpu_can_query_timestamp = false;
#if defined(__aarch64__) || defined(__arm__)
      uint64_t frequency;
#if defined(__aarch64__)
      __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(frequency));
#else
      /* 32-bit processes (zygote64_32 apps): CNTFRQ is the same register,
       * read through CP15.  Without this, 32-bit PanVK never enabled the v9
       * timestamps and reported Vulkan 1.3 while 64-bit reported 1.4.
       */
      uint32_t frequency32;
      __asm__ volatile("mrc p15, 0, %0, c14, c0, 0" : "=r"(frequency32));
      frequency = frequency32;
#endif
      union kbase_ioctl_get_cpu_gpu_timeinfo req = {
         .in.request_flags = BASE_TIMEINFO_TIMESTAMP_FLAG,
      };
      if (frequency &&
          ioctl(kbase_dev->base.fd, KBASE_IOCTL_GET_CPU_GPU_TIMEINFO, &req) == 0 &&
          req.out.timestamp) {
         props->gpu_can_query_timestamp = true;
         props->timestamp_frequency = frequency;
         props->timestamp_cycles_to_ns_factor = 1000000000.0 / frequency;
      }
#endif
   }

   /* Priorities: kbase currently only advertises medium. */
   props->allowed_group_priorities_mask =
      PAN_KMOD_GROUP_ALLOW_PRIORITY_MEDIUM |
      PAN_KMOD_GROUP_ALLOW_PRIORITY_LOW;

   /* kbase's SAME_VA/EXEC_VA allocations are exposed at the base 4 KiB
    * granularity.  Newer pan_kmod derives the VM bitmap from device props. */
   props->pgsize_bitmap = PAN_PGSIZE_4K;

   /* Supported BO flags. WB_MMAP is backed by BASE_MEM_CACHED_CPU and explicit
    * KBASE_IOCTL_MEM_SYNC operations in kbase_kmod_flush_bo_map_syncs().
    */
   props->supported_bo_flags = PAN_KMOD_BO_FLAG_EXECUTABLE |
                                PAN_KMOD_BO_FLAG_ALLOC_ON_FAULT |
                                PAN_KMOD_BO_FLAG_NO_MMAP |
                                PAN_KMOD_BO_FLAG_WB_MMAP |
                                PAN_KMOD_BO_FLAG_GPU_UNCACHED |
                                PAN_KMOD_BO_FLAG_CSF_EVENT |
                                PAN_KMOD_BO_FLAG_LAZY_COMMIT;

   if (!kbase_dev->is_csf && pan_arch(props->gpu_id) == 9)
      props->supported_bo_flags |= PAN_KMOD_BO_FLAG_TILER_HEAP;
}

/* -------------------------------------------------------------------------
 * Device creation / destruction
 * ---------------------------------------------------------------------- */

/* Query the CSF global interface and derive the information CSF-generic
 * code needs, in the panthor uAPI layout.  Returns 0 on success. */
static int
kbase_query_csif_info(int fd, struct drm_panthor_csif_info *csif)
{
   /* First call with zero sizes to learn the group/stream counts. */
   union kbase_ioctl_cs_get_glb_iface req = { 0 };
   if (ioctl(fd, KBASE_IOCTL_CS_GET_GLB_IFACE, &req) < 0) {
      mesa_loge("kbase: KBASE_IOCTL_CS_GET_GLB_IFACE (probe) failed: %s",
                strerror(errno));
      return -1;
   }

   uint32_t group_num = req.out.group_num;
   uint32_t total_stream_num = req.out.total_stream_num;

   if (!group_num || !total_stream_num) {
      mesa_loge("kbase: GLB interface reports no queue groups/streams");
      return -1;
   }

   struct basep_cs_group_control *groups =
      calloc(group_num, sizeof(*groups));
   struct basep_cs_stream_control *streams =
      calloc(total_stream_num, sizeof(*streams));
   if (!groups || !streams) {
      free(groups);
      free(streams);
      return -1;
   }

   req.in.max_group_num = group_num;
   req.in.max_total_stream_num = total_stream_num;
   req.in.groups_ptr = (uintptr_t)groups;
   req.in.streams_ptr = (uintptr_t)streams;

   int ret = ioctl(fd, KBASE_IOCTL_CS_GET_GLB_IFACE, &req);
   if (ret < 0) {
      mesa_loge("kbase: KBASE_IOCTL_CS_GET_GLB_IFACE (fill) failed: %s",
                strerror(errno));
      free(groups);
      free(streams);
      return -1;
   }

   /* Stream features nominally encode the work register count in [7:0]
    * and the scoreboard slot count in [15:8], but the encoding is not
    * reliable across kbase/firmware versions (a Pixel 7 kbase 1.38
    * reports a work register value that underflows the register file the
    * CS compiler was designed for).  Mirror the panthor kernel driver
    * instead, which hardcodes 96 CS registers with 4 unpreserved ones on
    * all shipping CSF parts, and only trust the scoreboard count when it
    * is in the plausible [PANVK-supported] 1..16 range. */
   uint32_t stream_features = streams[0].features;
   uint32_t scoreboard_slot_count = (stream_features >> 8) & 0xff;

   mesa_logd("kbase: GLB iface: version 0x%x, features 0x%x, %u groups, "
             "%u streams (stream 0: features 0x%x, group 0: %u streams, "
             "suspend size %u)",
             req.out.glb_version, req.out.features, group_num,
             total_stream_num, stream_features, groups[0].stream_num,
             groups[0].suspend_size);

   *csif = (struct drm_panthor_csif_info){
      .csg_slot_count = group_num,
      .cs_slot_count = groups[0].stream_num,
      .cs_reg_count = 96,
      .scoreboard_slot_count =
         (scoreboard_slot_count - 1) < 16 ? scoreboard_slot_count : 8,
      /* Number of CS registers the FW may clobber; matches panthor's
       * CSF_UNPRESERVED_REG_COUNT. */
      .unpreserved_cs_reg_count = 4,
   };

   free(groups);
   free(streams);
   return 0;
}

const struct drm_panthor_csif_info *
kbase_kmod_get_csif_props(const struct pan_kmod_dev *dev)
{
   assert(dev->ops == &kbase_kmod_ops);

   struct kbase_kmod_dev *kbase_dev =
      container_of(dev, struct kbase_kmod_dev, base);

   assert(kbase_dev->is_csf);
   return &kbase_dev->csif_info;
}

uint32_t
kbase_kmod_get_flush_id(const struct pan_kmod_dev *dev)
{
   struct kbase_kmod_dev *kbase_dev =
      container_of(dev, struct kbase_kmod_dev, base);

   if (!kbase_dev->user_reg_page)
      return 0;

   return *(volatile uint32_t *)((uint8_t *)kbase_dev->user_reg_page +
                                 CS_USER_REG_LATEST_FLUSH);
}

/* -------------------------------------------------------------------------
 * CSF queue group / queue / tiler heap primitives
 * ---------------------------------------------------------------------- */

int
kbase_kmod_csf_group_create(struct pan_kmod_dev *dev, uint32_t cs_queue_count,
                            uint32_t *group_handle)
{
   STATIC_ASSERT(sizeof(union kbase_ioctl_cs_queue_group_create_1_18) == 40);
   STATIC_ASSERT(sizeof(union kbase_ioctl_cs_queue_group_create) == 112);

   /* Endpoint masks/maxes match what panfork uses on all CSF parts:
    * a single tiler unit, all fragment/compute endpoints.  Tiler heap growth
    * is serviced by the kernel OOM path, so no application CSI exception
    * handler is requested (BASE_CSF_TILER_OOM_EXCEPTION_FLAG was tried and
    * confirmed ineffective on this kernel: the group is terminated on an
    * unhandled OOM regardless).  On uAPI 1.25+ use the current ioctl layout
    * to ask the kernel to report recoverable CS faults through read(). */
   if (pan_kmod_driver_version_at_least(&dev->driver, 1, 25)) {
      union kbase_ioctl_cs_queue_group_create req = {
         .in = {
            .tiler_mask = 1,
            .fragment_mask = ~0ull,
            .compute_mask = ~0ull,
            .cs_min = cs_queue_count,
            .priority = 0, /* BASE_QUEUE_GROUP_PRIORITY_HIGH: resist CSG rotation so the
                              * Pixel kbase off-slot heap-reclaim shrinker cannot
                              * empty our tiler heaps under memory pressure. */
            .tiler_max = 1,
            .fragment_max = 64,
            .compute_max = 64,
            .cs_fault_report_enable = 1,
         },
      };

      if (ioctl(dev->fd, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE, &req) == 0) {
         *group_handle = req.out.group_handle;
         mesa_logd("kbase: created CSF group %u with CS fault reporting",
                   *group_handle);
         return 0;
      }

      mesa_logw("kbase: current CS_QUEUE_GROUP_CREATE failed: %s; "
                "falling back to the 1.6 ABI",
                strerror(errno));
   }

   /* The legacy request remains the compatibility fallback and leaves tiler
    * OOM handling in the kernel, matching panfork's working CSF path. */
   union kbase_ioctl_cs_queue_group_create_1_6 req = {
      .in = {
         .tiler_mask = 1,
         .fragment_mask = ~0ull,
         .compute_mask = ~0ull,
         .cs_min = cs_queue_count,
         .priority = 0, /* BASE_QUEUE_GROUP_PRIORITY_HIGH: resist CSG rotation so the
                              * Pixel kbase off-slot heap-reclaim shrinker cannot
                              * empty our tiler heaps under memory pressure. */
         .tiler_max = 1,
         .fragment_max = 64,
         .compute_max = 64,
      },
   };

   if (ioctl(dev->fd, KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_6, &req)) {
      mesa_loge("kbase: KBASE_IOCTL_CS_QUEUE_GROUP_CREATE failed: %s",
                strerror(errno));
      return -1;
   }

   *group_handle = req.out.group_handle;
   return 0;
}

static void
kbase_log_csf_queue_error(const char *kind, uint8_t group_handle,
                          uint8_t csi_index, uint32_t status,
                          uint64_t sideband, uint8_t has_extra,
                          uint32_t trace_id0, uint32_t trace_id1,
                          uint32_t trace_task)
{
   mesa_loge("kbase: CSF group %u CSI %u %s: status 0x%08x "
             "(exception 0x%02x), sideband 0x%016" PRIx64,
             group_handle, csi_index, kind, status, status & 0xff, sideband);

   if (has_extra) {
      mesa_loge("kbase: CSF group %u CSI %u fault trace: id0 0x%08x, "
                "id1 0x%08x, task 0x%08x",
                group_handle, csi_index, trace_id0, trace_id1, trace_task);
   }
}

static void
kbase_log_csf_notification(struct pan_kmod_dev *dev,
                           const struct base_csf_notification *event)
{
   STATIC_ASSERT(sizeof(struct base_csf_notification) == 64);

   if (event->type == BASE_CSF_NOTIFICATION_EVENT) {
      mesa_logd("kbase: received CSF event notification");
      return;
   }

   if (event->type == BASE_CSF_NOTIFICATION_CPU_QUEUE_DUMP) {
      mesa_logw("kbase: received CSF CPU queue dump notification");
      return;
   }

   if (event->type != BASE_CSF_NOTIFICATION_GPU_QUEUE_GROUP_ERROR) {
      mesa_logw("kbase: received unknown CSF notification type %u",
                event->type);
      return;
   }

   struct kbase_kmod_dev *kbase_dev =
      container_of(dev, struct kbase_kmod_dev, base);
   p_atomic_set(&kbase_dev->csf_error, true);

   const uint8_t group_handle = event->payload.csg_error.handle;
   const struct base_gpu_queue_group_error *error =
      &event->payload.csg_error.error;

   switch (error->error_type) {
   case BASE_GPU_QUEUE_GROUP_ERROR_FATAL: {
      const struct base_gpu_queue_group_error_fatal_payload *payload =
         &error->payload.fatal_group;
      mesa_loge("kbase: CSF group %u fatal error: status 0x%08x "
                "(exception 0x%02x), sideband 0x%016" PRIx64,
                group_handle, payload->status, payload->status & 0xff,
                (uint64_t)payload->sideband);
      break;
   }

   case BASE_GPU_QUEUE_GROUP_QUEUE_ERROR_FATAL: {
      const struct base_gpu_queue_error_fatal_payload *payload =
         &error->payload.fatal_queue;
      kbase_log_csf_queue_error(
         "fatal error", group_handle, payload->csi_index, payload->status,
         payload->sideband, payload->has_extra, payload->trace_id0,
         payload->trace_id1, payload->trace_task);
      break;
   }

   case BASE_GPU_QUEUE_GROUP_ERROR_TIMEOUT:
      mesa_loge("kbase: CSF group %u progress timeout notification",
                group_handle);
      break;

   case BASE_GPU_QUEUE_GROUP_ERROR_TILER_HEAP_OOM:
      mesa_loge("kbase: CSF group %u tiler heap OOM notification",
                group_handle);
      break;

   case BASE_GPU_QUEUE_GROUP_QUEUE_ERROR_FAULT: {
      const struct base_gpu_queue_error_fault_payload *payload =
         &error->payload.fault_queue;
      kbase_log_csf_queue_error(
         "recoverable fault", group_handle, payload->csi_index,
         payload->status, payload->sideband, payload->has_extra,
         payload->trace_id0, payload->trace_id1, payload->trace_task);
      break;
   }

   default:
      mesa_loge("kbase: CSF group %u unknown error type %u", group_handle,
                error->error_type);
      break;
   }
}

void
kbase_kmod_csf_group_destroy(struct pan_kmod_dev *dev, uint32_t group_handle)
{
   struct kbase_ioctl_cs_queue_group_term req = {
      .group_handle = group_handle,
   };

   if (ioctl(dev->fd, KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE, &req))
      mesa_loge("kbase: KBASE_IOCTL_CS_QUEUE_GROUP_TERMINATE failed: %s",
                strerror(errno));
}

void *
kbase_kmod_csf_queue_bind(struct pan_kmod_dev *dev, uint32_t group_handle,
                          uint32_t csi_index, uint64_t ringbuf_va,
                          uint32_t ringbuf_size)
{
   struct kbase_ioctl_cs_queue_register reg = {
      .buffer_gpu_addr = ringbuf_va,
      .buffer_size = ringbuf_size,
      .priority = 0, /* BASE_QUEUE_GROUP_PRIORITY_HIGH: resist CSG rotation so the
                              * Pixel kbase off-slot heap-reclaim shrinker cannot
                              * empty our tiler heaps under memory pressure. */
   };

   if (ioctl(dev->fd, KBASE_IOCTL_CS_QUEUE_REGISTER, &reg)) {
      mesa_loge("kbase: KBASE_IOCTL_CS_QUEUE_REGISTER failed: %s",
                strerror(errno));
      return NULL;
   }

   union kbase_ioctl_cs_queue_bind bind = {
      .in = {
         .buffer_gpu_addr = ringbuf_va,
         .group_handle = group_handle,
         .csi_index = csi_index,
      },
   };

   if (ioctl(dev->fd, KBASE_IOCTL_CS_QUEUE_BIND, &bind)) {
      mesa_loge("kbase: KBASE_IOCTL_CS_QUEUE_BIND failed: %s",
                strerror(errno));
      goto err_term_queue;
   }

   void *user_io = mmap(NULL, BASEP_QUEUE_NR_MMAP_USER_PAGES * 4096,
                        PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd,
                        bind.out.mmap_handle);
   if (user_io == MAP_FAILED) {
      mesa_loge("kbase: mmap of CS USER_IO pages failed: %s",
                strerror(errno));
      goto err_term_queue;
   }

   return user_io;

err_term_queue:
   {
      struct kbase_ioctl_cs_queue_terminate term = {
         .buffer_gpu_addr = ringbuf_va,
      };
      ioctl(dev->fd, KBASE_IOCTL_CS_QUEUE_TERMINATE, &term);
   }
   return NULL;
}

void
kbase_kmod_csf_queue_term(struct pan_kmod_dev *dev, uint64_t ringbuf_va,
                          void *user_io)
{
   if (user_io)
      munmap(user_io, BASEP_QUEUE_NR_MMAP_USER_PAGES * 4096);

   struct kbase_ioctl_cs_queue_terminate term = {
      .buffer_gpu_addr = ringbuf_va,
   };

   if (ioctl(dev->fd, KBASE_IOCTL_CS_QUEUE_TERMINATE, &term))
      mesa_loge("kbase: KBASE_IOCTL_CS_QUEUE_TERMINATE failed: %s",
                strerror(errno));
}

int
kbase_kmod_csf_queue_kick(struct pan_kmod_dev *dev, uint64_t ringbuf_va)
{
   struct kbase_ioctl_cs_queue_kick kick = {
      .buffer_gpu_addr = ringbuf_va,
   };

   if (ioctl(dev->fd, KBASE_IOCTL_CS_QUEUE_KICK, &kick)) {
      mesa_loge("kbase: KBASE_IOCTL_CS_QUEUE_KICK failed: %s",
                strerror(errno));
      return -1;
   }

   return 0;
}

int
kbase_kmod_csf_wait_event(struct pan_kmod_dev *dev, int64_t timeout_ns)
{
   /* Block until the kernel has a CSF notification pending, then consume one
    * notification with read().  This is what drives kernel-side
    * servicing of the submitted work (tiler-heap OOM growth, sync-update
    * wakeups, group scheduling) — a pure userspace spin on the seqno cell
    * never gives the driver's event path a chance to run.  Mirrors
    * panfork's poll()+read() CSF wait model. */
   struct pollfd pfd = {
      .fd = dev->fd,
      .events = POLLIN,
   };
   struct timespec ts = {
      .tv_sec = timeout_ns / 1000000000,
      .tv_nsec = timeout_ns % 1000000000,
   };

   int ret = ppoll(&pfd, 1, &ts, NULL);
   if (ret < 0)
      return (errno == EINTR) ? 0 : -1;

   if (ret == 0 || !(pfd.revents & POLLIN))
      return 0;

   /* The kbase fd is blocking.  Read exactly one notification after poll;
    * trying to drain it until EAGAIN would block forever after the final
    * pending record.  Another queued record will make the next poll return
    * immediately. */
   struct base_csf_notification event;
   ssize_t rd;

   do {
      rd = read(dev->fd, &event, sizeof(event));
   } while (rd < 0 && errno == EINTR);

   if (rd < 0)
      return -1;

   if (rd != sizeof(event)) {
      errno = EIO;
      return -1;
   }

   kbase_log_csf_notification(dev, &event);

   return 0;
}

static int
kbase_kcpu_poll_fence(int fd, int64_t timeout_ns)
{
   struct pollfd pfd = {
      .fd = fd,
      .events = POLLIN,
   };
   struct timespec ts = {
      .tv_sec = timeout_ns / 1000000000,
      .tv_nsec = timeout_ns % 1000000000,
   };

   int ret;
   do {
      ret = ppoll(&pfd, 1, &ts, NULL);
   } while (ret < 0 && errno == EINTR);

   if (ret <= 0)
      return ret;

   /* sync_file reports a signalled fence through POLLIN.  POLLERR/HUP also
    * retires the KCPU command; the caller reads the adjacent CQS error word
    * before accepting queue completion. */
   return pfd.revents & (POLLIN | POLLERR | POLLHUP) ? 1 : -1;
}

int
kbase_kmod_csf_wait_cqs64(struct pan_kmod_dev *dev, uint64_t addr,
                           uint64_t target_minus_one, int64_t timeout_ns)
{
   struct kbase_kmod_dev *kbase_dev =
      container_of(dev, struct kbase_kmod_dev, base);
   int ret = -1;

   STATIC_ASSERT(sizeof(struct base_fence) == 8);
   STATIC_ASSERT(sizeof(struct base_cqs_wait_operation_info) == 24);
   STATIC_ASSERT(sizeof(struct base_kcpu_command) == 24);

   if (!kbase_dev->is_csf || (addr & 15))
      return -1;

   simple_mtx_lock(&kbase_dev->kcpu.lock);
   if (!kbase_dev->kcpu.valid)
      goto out;

   /* Reap an earlier wait first.  Normally it belongs to this same caller:
    * keeping it queued across a 20 ms userspace watchdog slice avoids
    * repeatedly creating fences for a long GPU job. */
   if (kbase_dev->kcpu.pending) {
      ret = kbase_kcpu_poll_fence(kbase_dev->kcpu.fence_fd, 0);
      if (ret == 1) {
         bool matches = kbase_dev->kcpu.addr == addr &&
                        kbase_dev->kcpu.target_minus_one == target_minus_one;
         close(kbase_dev->kcpu.fence_fd);
         kbase_dev->kcpu.fence_fd = -1;
         kbase_dev->kcpu.pending = false;
         if (matches)
            goto out;
      } else if (ret < 0) {
         mesa_logw("kbase: KCPU sync fence poll failed: %s", strerror(errno));
         goto disable;
      } else if (kbase_dev->kcpu.addr != addr ||
                 kbase_dev->kcpu.target_minus_one != target_minus_one) {
         /* One device context may back multiple Vulkan queues.  Do not put a
          * different wait behind the outstanding one: its caller can use the
          * existing CSF-notification fallback without head-of-line blocking. */
         ret = -1;
         goto out;
      } else {
         ret = kbase_kcpu_poll_fence(kbase_dev->kcpu.fence_fd, timeout_ns);
         if (ret == 1) {
            close(kbase_dev->kcpu.fence_fd);
            kbase_dev->kcpu.fence_fd = -1;
            kbase_dev->kcpu.pending = false;
         }
         goto out;
      }
   }

   struct base_cqs_wait_operation_info wait = {
      .addr = addr,
      .val = target_minus_one,
      .operation = BASEP_CQS_WAIT_OPERATION_GT,
      .data_type = BASEP_CQS_DATA_TYPE_U64,
   };
   struct base_fence fence = {
      .basep = {
         .fd = -1,
         .stream_fd = -1,
      },
   };
   struct base_kcpu_command commands[2] = {
      {
         .type = BASE_KCPU_COMMAND_TYPE_CQS_WAIT_OPERATION,
         .info.cqs_wait_operation = {
            .objs = (uintptr_t)&wait,
            .nr_objs = 1,
         },
      },
      {
         .type = BASE_KCPU_COMMAND_TYPE_FENCE_SIGNAL,
         .info.fence = {
            .fence = (uintptr_t)&fence,
         },
      },
   };
   struct kbase_ioctl_kcpu_queue_enqueue enqueue_wait = {
      .addr = (uintptr_t)&commands[0],
      .nr_commands = 1,
      .id = kbase_dev->kcpu.id,
   };
   struct kbase_ioctl_kcpu_queue_enqueue enqueue_fence = {
      .addr = (uintptr_t)&commands[1],
      .nr_commands = 1,
      .id = kbase_dev->kcpu.id,
   };

   /* The public ioctl envelope has a command count, but shipping kbase
    * implementations require exactly one command per enqueue.  Put the
    * fence behind the CQS wait with a second ioctl. */
   if (ioctl(dev->fd, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &enqueue_wait) ||
       ioctl(dev->fd, KBASE_IOCTL_KCPU_QUEUE_ENQUEUE, &enqueue_fence) ||
       fence.basep.fd < 0) {
      mesa_logd("kbase: KCPU CQS wait unavailable: %s",
                fence.basep.fd < 0 && errno == 0 ? "no sync fence" :
                                                  strerror(errno));
      goto disable;
   }

   kbase_dev->kcpu.pending = true;
   kbase_dev->kcpu.addr = addr;
   kbase_dev->kcpu.target_minus_one = target_minus_one;
   kbase_dev->kcpu.fence_fd = fence.basep.fd;

   ret = kbase_kcpu_poll_fence(fence.basep.fd, timeout_ns);
   if (ret == 1) {
      close(kbase_dev->kcpu.fence_fd);
      kbase_dev->kcpu.fence_fd = -1;
      kbase_dev->kcpu.pending = false;
   } else if (ret < 0) {
      goto disable;
   }
   goto out;

disable:
   if (kbase_dev->kcpu.fence_fd >= 0) {
      close(kbase_dev->kcpu.fence_fd);
      kbase_dev->kcpu.fence_fd = -1;
   }
   kbase_dev->kcpu.pending = false;
   if (kbase_dev->kcpu.valid) {
      struct kbase_ioctl_kcpu_queue_delete delete = {
         .id = kbase_dev->kcpu.id,
      };
      ioctl(dev->fd, KBASE_IOCTL_KCPU_QUEUE_DELETE, &delete);
      kbase_dev->kcpu.valid = false;
   }
   ret = -1;

out:
   simple_mtx_unlock(&kbase_dev->kcpu.lock);
   return ret;
}

bool
kbase_kmod_csf_has_error(const struct pan_kmod_dev *dev)
{
   const struct kbase_kmod_dev *kbase_dev =
      container_of(dev, const struct kbase_kmod_dev, base);
   return p_atomic_read(&kbase_dev->csf_error);
}

int
kbase_kmod_csf_tiler_heap_create(struct pan_kmod_dev *dev,
                                 uint32_t chunk_size, uint32_t initial_chunks,
                                 uint32_t max_chunks,
                                 uint32_t target_in_flight,
                                 uint32_t mem_group_id,
                                 uint64_t *heap_ctx_va,
                                 uint64_t *first_chunk_va)
{
   /* The uAPI group_id is the physical memory group used for allocations,
    * not the CS queue group handle. */
   union kbase_ioctl_cs_tiler_heap_init req = {
      .in = {
         .chunk_size = chunk_size,
         .initial_chunks = initial_chunks,
         .max_chunks = max_chunks,
         .target_in_flight = MIN2(target_in_flight, UINT16_MAX),
         .group_id = mem_group_id,
      },
   };

   if (ioctl(dev->fd, KBASE_IOCTL_CS_TILER_HEAP_INIT, &req)) {
      mesa_loge("kbase: KBASE_IOCTL_CS_TILER_HEAP_INIT failed: %s",
                strerror(errno));
      return -1;
   }

   *heap_ctx_va = req.out.gpu_heap_va;
   *first_chunk_va = req.out.first_chunk_va;
   return 0;
}

void
kbase_kmod_csf_tiler_heap_destroy(struct pan_kmod_dev *dev,
                                  uint64_t heap_ctx_va)
{
   struct kbase_ioctl_cs_tiler_heap_term req = {
      .gpu_heap_va = heap_ctx_va,
   };

   if (ioctl(dev->fd, KBASE_IOCTL_CS_TILER_HEAP_TERM, &req))
      mesa_loge("kbase: KBASE_IOCTL_CS_TILER_HEAP_TERM failed: %s",
                strerror(errno));
}

uint64_t
kbase_kmod_alias_create(struct pan_kmod_dev *dev, uint64_t bo_va,
                        uint64_t size, uint32_t nents)
{
   const uint64_t page_size = 4096;
   uint64_t total = size * nents;
   struct base_mem_aliasing_info ai[4];

   assert(nents >= 1 && nents <= ARRAY_SIZE(ai));
   assert(!(size % page_size) && !(bo_va % page_size));

   for (uint32_t i = 0; i < nents; i++) {
      ai[i] = (struct base_mem_aliasing_info){
         .handle = bo_va,
         .offset = 0,
         .length = size / page_size,
      };
   }

   /* kbase's get_unmapped_area rejects MAP_FIXED and address hints
    * outright ("err on fixed address"), so the kernel always picks the
    * address.  Callers only need the mapping to not cross a 4G boundary
    * (so ring wraparound can be done with 32-bit maths), which a
    * kernel-picked address almost always satisfies — in the unlikely case
    * it doesn't, destroy the mapping and try again with a fresh alias
    * region. */
   for (unsigned attempt = 0; attempt < 16; attempt++) {
      /* Note: CPU_WR is not allowed on alias regions, and the source BO
       * must be GPU-cached and share the same coherency domain. */
      union kbase_ioctl_mem_alias req = {
         .in = {
            .flags = BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
                     BASE_MEM_PROT_CPU_RD,
            .stride = size / page_size,
            .nents = nents,
            .aliasing_info = (uintptr_t)ai,
         },
      };

      if (ioctl(dev->fd, KBASE_IOCTL_MEM_ALIAS, &req)) {
         mesa_loge("kbase: KBASE_IOCTL_MEM_ALIAS failed: %s",
                   strerror(errno));
         return 0;
      }

      /* For 64-bit clients the alias is a SAME_VA region: out.gpu_va is a
       * cookie and mmap()ing it establishes the mapping, with the
       * resulting address being both the CPU and GPU VA. */
      void *ptr =
         mmap(NULL, total, PROT_READ, MAP_SHARED, dev->fd, req.out.gpu_va);
      if (ptr == MAP_FAILED) {
         mesa_loge("kbase: mmap of alias region failed: %s",
                   strerror(errno));
         struct kbase_ioctl_mem_free free_req = { .gpu_addr = req.out.gpu_va };
         ioctl(dev->fd, KBASE_IOCTL_MEM_FREE, &free_req);
         return 0;
      }

      uint64_t va = (uintptr_t)ptr;

      if ((va >> 32) == ((va + total - 1) >> 32))
         return va;

      /* Crosses a 4G boundary: munmap destroys the SAME_VA alias region
       * (free-on-close), try again. */
      munmap(ptr, total);
   }

   mesa_loge("kbase: could not get an alias mapping that doesn't cross a "
             "4G boundary");
   return 0;
}

void
kbase_kmod_alias_destroy(struct pan_kmod_dev *dev, uint64_t va, uint64_t size,
                         uint32_t nents)
{
   /* SAME_VA region: munmap() tears down the GPU mapping too. */
   munmap((void *)(uintptr_t)va, size * nents);
}

/* -------------------------------------------------------------------------
 * JM job submission with completion tracking and sync_file fences
 *
 * The same design as PanVK's JM queue (Phase 8.15), for any driver on a JM
 * kbase device. Every kbase_kmod_jm_submit() is one JOB_SUBMIT, a
 * "submission" with a seqno: its job atoms depend (DATA) on each other in
 * order, its first atom depends (ORDER) on the previous submission's last
 * atom, so everything on the device runs in submission order. A wait on an
 * imported sync_file is a FENCE_WAIT soft atom; an exported fence is a
 * FENCE_TRIGGER soft atom after the submission's last atom. Whichever thread
 * needs progress polls and reads the kbase events, one reader at a time.
 *
 * kbase behaviour relied on (a16w_jm r54p1 source; fenceprobe on the RS4):
 * an atom number can be reused once its event has been read, or at once if
 * the event was suppressed on success; a dependency on a completed atom is
 * met if it ended DONE; ORDER never passes a failure on; the FENCE_TRIGGER fd
 * is written back during the JOB_SUBMIT ioctl.
 * ---------------------------------------------------------------------- */

#define KBASE_JM_ATOM_STRIDE 64 /* base_jd_atom_v2 + MTK BM_2 frame_nr */
#define KBASE_JM_MAX_SUB_ATOMS (KBASE_KMOD_JM_MAX_JOBS + 2) /* + WAIT + DEP */
#define KBASE_JM_MAX_SUBS 255 /* each submission holds >= 1 atom number */

#define KBASE_JM_DEP_DATA (1u << 0)
#define KBASE_JM_DEP_ORDER (1u << 1)
#define KBASE_JM_REQ_DEP 0u
#define KBASE_JM_REQ_SOFT_JOB (1u << 9)
#define KBASE_JM_REQ_FENCE_TRIGGER (KBASE_JM_REQ_SOFT_JOB | 0x2)
#define KBASE_JM_REQ_FENCE_WAIT (KBASE_JM_REQ_SOFT_JOB | 0x3)
#define KBASE_JM_REQ_EVENT_ONLY_ON_FAILURE (1u << 12)
#define KBASE_JM_EVENT_DONE 0x1

struct kbase_jm_base_fence { /* struct base_fence */
   int fd;
   int stream_fd;
};

struct kbase_jm_event { /* struct base_jd_event_v2 */
   uint32_t event_code;
   uint8_t atom_number;
   uint8_t padding[3];
   uint64_t udata[2];
};

struct kbase_jm_sub {
   uint64_t seqno;
   uint8_t last;
   uint8_t first_chain; /* pipelined: its vertex/tiler atom; else 0 */
   int8_t heap_slot;    /* pipelined: its tiler heap; -1: ordered after all */
   bool done;
   int fence_fd;
   uint16_t nr_atoms;
   uint8_t atoms[KBASE_JM_MAX_SUB_ATOMS];
};

enum kbase_jm_atom_use {
   KBASE_JM_ATOM_FREE = 0,
   KBASE_JM_ATOM_SUB, /* in a submission, freed when it completes */
   KBASE_JM_ATOM_AUX, /* an export's FENCE_TRIGGER, freed by its event */
};

struct kbase_kmod_jm {
   int fd;
   /* Everything below; held across JOB_SUBMIT so seqno order is kernel
    * order. The reader polls and reads without it. */
   mtx_t mtx;
   struct u_cnd_monotonic cnd;
   uint64_t last_seqno, completed_seqno;
   struct kbase_jm_sub subs[KBASE_JM_MAX_SUBS]; /* ring, oldest first */
   unsigned head, count;
   uint8_t atom_use[256];
   unsigned nr_free, cursor;
   bool lost, reading;
   /* BOs freed while a submission still used them: released once
    * completed_seqno reaches their seqno (kbase_jm_reap_deferred). */
   struct list_head deferred;
};

struct kbase_quar_bo;
static void kbase_quar_release(struct kbase_quar_bo *q);

struct kbase_jm_deferred {
   struct list_head link;
   uint64_t seqno;
   struct kbase_quar_bo *q;
};

static struct kbase_kmod_jm *
kbase_jm_get(struct pan_kmod_dev *dev)
{
   return container_of(dev, struct kbase_kmod_dev, base)->jm;
}

static void
kbase_jm_atom(uint8_t *a, uint8_t num, uint64_t jc, uint32_t core_req,
              uint8_t dep0, uint8_t type0, uint8_t dep1, uint8_t type1)
{
   memset(a, 0, KBASE_JM_ATOM_STRIDE);
   memcpy(a + 0, &jc, 8);
   a[36] = dep0; /* pre_dep[0] */
   a[37] = dep0 ? type0 : 0;
   a[38] = dep1; /* pre_dep[1] */
   a[39] = dep1 ? type1 : 0;
   a[40] = num;  /* atom_number */
   memcpy(a + 44, &core_req, 4);
}

static void
kbase_jm_free_atoms(struct kbase_kmod_jm *k, unsigned n, const uint8_t *nums)
{
   for (unsigned i = 0; i < n; i++) {
      assert(k->atom_use[nums[i]] != KBASE_JM_ATOM_FREE);
      k->atom_use[nums[i]] = KBASE_JM_ATOM_FREE;
   }
   k->nr_free += n;
}

static struct kbase_jm_sub *
kbase_jm_find_sub(struct kbase_kmod_jm *k, uint8_t atom)
{
   for (unsigned i = 0; i < k->count; i++) {
      struct kbase_jm_sub *sub = &k->subs[(k->head + i) % KBASE_JM_MAX_SUBS];
      for (unsigned j = 0; j < sub->nr_atoms; j++) {
         if (sub->atoms[j] == atom)
            return sub;
      }
   }
   return NULL;
}

/* Caller holds k->mtx. */
static void
kbase_jm_handle_event(struct kbase_kmod_jm *k, const struct kbase_jm_event *ev)
{
   const uint8_t atom = ev->atom_number;

   if (k->atom_use[atom] == KBASE_JM_ATOM_AUX) {
      if (ev->event_code != KBASE_JM_EVENT_DONE)
         mesa_loge("kbase: out-fence atom %u: event 0x%x", atom,
                   ev->event_code);
      kbase_jm_free_atoms(k, 1, &atom);
      return;
   }

   struct kbase_jm_sub *sub = kbase_jm_find_sub(k, atom);
   if (!sub) {
      mesa_loge("kbase: event 0x%x for unknown atom %u", ev->event_code, atom);
      return;
   }

   if (ev->event_code != KBASE_JM_EVENT_DONE)
      mesa_loge("kbase: atom %u of submission %" PRIu64 " failed: event 0x%x",
                atom, sub->seqno, ev->event_code);
   if (atom == sub->last)
      sub->done = true;

   /* Submissions complete in order: retire the finished ones. */
   while (k->count && k->subs[k->head].done) {
      struct kbase_jm_sub *s = &k->subs[k->head];
      kbase_jm_free_atoms(k, s->nr_atoms, s->atoms);
      if (s->fence_fd >= 0)
         close(s->fence_fd);
      k->completed_seqno = s->seqno;
      k->head = (k->head + 1) % KBASE_JM_MAX_SUBS;
      k->count--;
   }
}

/* Wait (until abs_timeout_ns) for kbase events, read and process them. One
 * thread reads at a time, the others wait for its broadcast. Caller holds
 * k->mtx, which is dropped while polling. Returns false on timeout. */
static bool
kbase_jm_progress_locked(struct kbase_kmod_jm *k, uint64_t abs_timeout_ns)
{
   if (k->reading) {
      if (!abs_timeout_ns)
         return false;
      struct timespec ts;
      timespec_from_nsec(&ts, abs_timeout_ns);
      return u_cnd_monotonic_timedwait(&k->cnd, &k->mtx, &ts) != thrd_timedout;
   }

   k->reading = true;
   mtx_unlock(&k->mtx);

   struct pollfd pfd = {.fd = k->fd, .events = POLLIN};
   int ret;
   do {
      struct timespec rel, *timeout = NULL;
      if (abs_timeout_ns != OS_TIMEOUT_INFINITE) {
         uint64_t now = os_time_get_nano();
         timespec_from_nsec(&rel,
                            abs_timeout_ns > now ? abs_timeout_ns - now : 0);
         timeout = &rel;
      }
      ret = ppoll(&pfd, 1, timeout, NULL);
   } while (ret < 0 && errno == EINTR);

   /* poll() said there are events and nobody else reads: read() returns
    * every pending event that fits without blocking. */
   struct kbase_jm_event ev[32];
   ssize_t len = 0;
   bool failed = ret < 0;
   if (ret > 0 && (pfd.revents & POLLIN)) {
      len = read(k->fd, ev, sizeof(ev));
      failed = len <= 0;
   } else if (ret > 0) {
      failed = true; /* POLLERR / POLLHUP / POLLNVAL */
   }
   if (failed)
      mesa_loge("kbase: event poll/read failed: %s", strerror(errno));

   mtx_lock(&k->mtx);
   for (unsigned i = 0; len > 0 && i < len / sizeof(ev[0]); i++)
      kbase_jm_handle_event(k, &ev[i]);
   if (failed)
      k->lost = true;
   k->reading = false;
   u_cnd_monotonic_broadcast(&k->cnd);
   return ret != 0;
}

/* Caller holds k->mtx; may wait (dropping it) for numbers to be freed. */
static int
kbase_jm_alloc_atoms(struct kbase_kmod_jm *k, unsigned n, uint8_t *nums,
                     enum kbase_jm_atom_use use)
{
   assert(n > 0 && n < 256);
   while (k->nr_free < n) {
      if (k->lost)
         return -EIO;
      kbase_jm_progress_locked(k, OS_TIMEOUT_INFINITE);
   }

   for (unsigned i = 0; i < n; i++) {
      while (k->atom_use[k->cursor] != KBASE_JM_ATOM_FREE)
         k->cursor = k->cursor % 255 + 1;
      nums[i] = k->cursor;
      k->atom_use[k->cursor] = use;
      k->cursor = k->cursor % 255 + 1;
   }
   k->nr_free -= n;
   return 0;
}

static int
kbase_jm_wait_locked(struct kbase_kmod_jm *k, uint64_t seqno,
                     uint64_t abs_timeout_ns)
{
   while (k->completed_seqno < seqno) {
      if (k->lost)
         return -EIO;
      if (!kbase_jm_progress_locked(k, abs_timeout_ns) &&
          k->completed_seqno < seqno)
         return -ETIMEDOUT;
   }
   return 0;
}

static struct kbase_kmod_jm *
kbase_jm_create(int fd)
{
   struct kbase_kmod_jm *k = calloc(1, sizeof(*k));
   if (!k)
      return NULL;
   if (mtx_init(&k->mtx, mtx_plain) != thrd_success)
      goto err_free;
   if (u_cnd_monotonic_init(&k->cnd) != thrd_success)
      goto err_mtx;
   k->fd = fd;
   list_inithead(&k->deferred);
   k->atom_use[0] = KBASE_JM_ATOM_SUB; /* 0 means "no dependency" */
   k->nr_free = 255;
   k->cursor = 1;
   return k;

err_mtx:
   mtx_destroy(&k->mtx);
err_free:
   free(k);
   return NULL;
}

static void
kbase_jm_destroy(struct kbase_kmod_jm *k)
{
   if (!k)
      return;

   /* Never free what the GPU may still use; kbase stops hung jobs itself,
    * so the wait is bounded. */
   mtx_lock(&k->mtx);
   if (kbase_jm_wait_locked(k, k->last_seqno,
                            os_time_get_absolute_timeout(10000000000ll)))
      mesa_loge("kbase: JM work still pending at device destroy");
   for (unsigned i = 0; i < k->count; i++) {
      struct kbase_jm_sub *sub = &k->subs[(k->head + i) % KBASE_JM_MAX_SUBS];
      if (sub->fence_fd >= 0)
         close(sub->fence_fd);
   }
   /* Everything completed (or the wait above gave up): release them all. */
   list_for_each_entry_safe(struct kbase_jm_deferred, d, &k->deferred, link) {
      list_del(&d->link);
      kbase_quar_release(d->q);
      free(d);
   }
   mtx_unlock(&k->mtx);
   u_cnd_monotonic_destroy(&k->cnd);
   mtx_destroy(&k->mtx);
   free(k);
}

/* Release the deferred BOs whose submission completed. Reads pending kbase
 * events without blocking first, so completion is seen even when no thread
 * waits. The releases (munmap, MEM_FREE, close) happen outside k->mtx. */
static void
kbase_jm_reap_deferred(struct kbase_kmod_jm *k)
{
   struct list_head done;
   list_inithead(&done);

   mtx_lock(&k->mtx);
   if (list_is_empty(&k->deferred)) {
      mtx_unlock(&k->mtx);
      return;
   }
   if (!k->reading && !k->lost)
      kbase_jm_progress_locked(k, 0);
   list_for_each_entry_safe(struct kbase_jm_deferred, d, &k->deferred, link) {
      if (d->seqno <= k->completed_seqno || k->lost) {
         list_del(&d->link);
         list_addtail(&d->link, &done);
      }
   }
   mtx_unlock(&k->mtx);

   list_for_each_entry_safe(struct kbase_jm_deferred, d, &done, link) {
      kbase_quar_release(d->q);
      free(d);
   }
}

int
kbase_kmod_jm_submit(struct pan_kmod_dev *dev,
                     const struct kbase_kmod_jm_job *jobs, unsigned n,
                     int wait_fd, uint64_t *seqno)
{
   struct kbase_kmod_jm *k = kbase_jm_get(dev);
   if (!k)
      return -ENODEV;
   assert(n <= KBASE_KMOD_JM_MAX_JOBS);

   mtx_lock(&k->mtx);
   if (!n && wait_fd < 0) {
      *seqno = k->last_seqno;
      mtx_unlock(&k->mtx);
      return 0;
   }

   const unsigned nr_atoms = n + (wait_fd >= 0) + (n == 0);
   uint8_t nums[KBASE_JM_MAX_SUB_ATOMS];
   int ret = kbase_jm_alloc_atoms(k, nr_atoms, nums, KBASE_JM_ATOM_SUB);
   if (ret) {
      mtx_unlock(&k->mtx);
      return ret;
   }

   /* The previous submission's last atom, while it is in flight. */
   const uint8_t prev =
      k->count ? k->subs[(k->head + k->count - 1) % KBASE_JM_MAX_SUBS].last
               : 0;
   uint8_t atoms[KBASE_JM_MAX_SUB_ATOMS][KBASE_JM_ATOM_STRIDE];
   struct kbase_jm_base_fence wait_fence = {.fd = wait_fd, .stream_fd = -1};
   uint8_t wait_atom = 0;
   unsigned a = 0;

   if (wait_fd >= 0) {
      wait_atom = nums[a];
      kbase_jm_atom(atoms[a], nums[a], (uintptr_t)&wait_fence,
                    KBASE_JM_REQ_FENCE_WAIT |
                       KBASE_JM_REQ_EVENT_ONLY_ON_FAILURE,
                    0, 0, 0, 0);
      a++;
   }

   /* ORDER on the previous submission and on the wait: a failure there does
    * not cancel this work. */
   for (unsigned i = 0; i < n; i++, a++) {
      uint32_t core_req = jobs[i].core_req;
      if (i + 1 < n)
         core_req |= KBASE_JM_REQ_EVENT_ONLY_ON_FAILURE;
      if (i == 0)
         kbase_jm_atom(atoms[a], nums[a], jobs[i].jc, core_req, prev,
                       KBASE_JM_DEP_ORDER, wait_atom, KBASE_JM_DEP_ORDER);
      else
         kbase_jm_atom(atoms[a], nums[a], jobs[i].jc, core_req, nums[a - 1],
                       KBASE_JM_DEP_DATA, 0, 0);
   }

   if (!n) {
      /* Only a wait: a dependency-only atom completes the submission. */
      kbase_jm_atom(atoms[a], nums[a], 0, KBASE_JM_REQ_DEP, prev,
                    KBASE_JM_DEP_ORDER, wait_atom, KBASE_JM_DEP_ORDER);
      a++;
   }
   assert(a == nr_atoms);

   struct kbase_ioctl_job_submit submit = {
      .addr = (uint64_t)(uintptr_t)atoms,
      .nr_atoms = nr_atoms,
      .stride = KBASE_JM_ATOM_STRIDE,
   };
   if (ioctl(k->fd, KBASE_IOCTL_JOB_SUBMIT, &submit)) {
      /* Some atoms may be in the kernel: keep their numbers, give up. */
      ret = -errno;
      mesa_loge("kbase: JOB_SUBMIT of %u atoms failed: %s", nr_atoms,
                strerror(errno));
      k->lost = true;
      u_cnd_monotonic_broadcast(&k->cnd);
      mtx_unlock(&k->mtx);
      return ret;
   }

   assert(k->count < KBASE_JM_MAX_SUBS);
   struct kbase_jm_sub *sub =
      &k->subs[(k->head + k->count) % KBASE_JM_MAX_SUBS];
   k->count++;
   *sub = (struct kbase_jm_sub){
      .seqno = ++k->last_seqno,
      .last = nums[nr_atoms - 1],
      .heap_slot = -1,
      .fence_fd = -1,
      .nr_atoms = nr_atoms,
   };
   memcpy(sub->atoms, nums, nr_atoms);
   *seqno = sub->seqno;
   mtx_unlock(&k->mtx);
   kbase_jm_reap_deferred(k);
   return 0;
}

int
kbase_kmod_jm_submit_pipelined(struct pan_kmod_dev *dev,
                               const struct kbase_kmod_jm_job jobs[2],
                               int wait_fd, int heap_slot,
                               const struct kbase_kmod_jm_bo_ref *refs,
                               unsigned nr_refs, uint64_t *seqno)
{
   struct kbase_kmod_jm *k = kbase_jm_get(dev);
   if (!k)
      return -ENODEV;

   mtx_lock(&k->mtx);
   /* [FENCE_WAIT, DEP(heap, wait)] vertex/tiler, fragment */
   const unsigned nr_atoms = 2 + (wait_fd >= 0 ? 2 : 0);
   uint8_t nums[4];
   int ret = kbase_jm_alloc_atoms(k, nr_atoms, nums, KBASE_JM_ATOM_SUB);
   if (ret) {
      mtx_unlock(&k->mtx);
      return ret;
   }

   /* Only in-flight submissions are named: their atom numbers stay reserved
    * until they retire, and a dependency on a completed atom is met. */
   uint8_t prev_last = 0, prev_first = 0, heap_dep = 0;
   uint64_t floor = k->completed_seqno;
   if (k->count) {
      const struct kbase_jm_sub *p =
         &k->subs[(k->head + k->count - 1) % KBASE_JM_MAX_SUBS];
      prev_last = p->last;
      prev_first = p->first_chain ? p->first_chain : p->last;
   }
   for (unsigned i = k->count; i-- > 0;) {
      const struct kbase_jm_sub *p = &k->subs[(k->head + i) % KBASE_JM_MAX_SUBS];
      if (p->heap_slot == heap_slot || p->heap_slot < 0) {
         heap_dep = p->last;
         floor = p->seqno;   /* it and everything before it */
         break;
      }
   }

   /* The submissions after `floor` may still run while our vertex/tiler chain
    * does: none of them may have written what it touches, nor used what it
    * writes. Otherwise it waits for all of them. */
   bool overlap = true;
   for (unsigned i = 0; overlap && i < nr_refs; i++) {
      const struct kbase_kmod_bo *kb =
         container_of(refs[i].bo, struct kbase_kmod_bo, base);
      if (p_atomic_read(&kb->jm_write_seqno) > floor ||
          (refs[i].write && p_atomic_read(&kb->jm_read_seqno) > floor))
         overlap = false;
   }
   if (!overlap)
      prev_first = prev_last;

   uint8_t atoms[4][KBASE_JM_ATOM_STRIDE];
   struct kbase_jm_base_fence wait_fence = {.fd = wait_fd, .stream_fd = -1};
   unsigned a = 0;
   uint8_t vtc_dep1 = heap_dep;
   if (wait_fd >= 0) {
      kbase_jm_atom(atoms[a], nums[a], (uintptr_t)&wait_fence,
                    KBASE_JM_REQ_FENCE_WAIT | KBASE_JM_REQ_EVENT_ONLY_ON_FAILURE,
                    0, 0, 0, 0);
      a++;
      kbase_jm_atom(atoms[a], nums[a], 0,
                    KBASE_JM_REQ_DEP | KBASE_JM_REQ_EVENT_ONLY_ON_FAILURE,
                    heap_dep, KBASE_JM_DEP_ORDER, nums[a - 1], KBASE_JM_DEP_ORDER);
      vtc_dep1 = nums[a];
      a++;
   }
   const uint8_t vtc = nums[a];
   kbase_jm_atom(atoms[a], nums[a], jobs[0].jc,
                 jobs[0].core_req | KBASE_JM_REQ_EVENT_ONLY_ON_FAILURE,
                 prev_first, KBASE_JM_DEP_ORDER, vtc_dep1, KBASE_JM_DEP_ORDER);
   a++;
   kbase_jm_atom(atoms[a], nums[a], jobs[1].jc, jobs[1].core_req, vtc,
                 KBASE_JM_DEP_DATA, prev_last, KBASE_JM_DEP_ORDER);
   a++;
   assert(a == nr_atoms);

   struct kbase_ioctl_job_submit submit = {
      .addr = (uint64_t)(uintptr_t)atoms,
      .nr_atoms = nr_atoms,
      .stride = KBASE_JM_ATOM_STRIDE,
   };
   if (ioctl(k->fd, KBASE_IOCTL_JOB_SUBMIT, &submit)) {
      ret = -errno;
      mesa_loge("kbase: JOB_SUBMIT of %u atoms failed: %s", nr_atoms,
                strerror(errno));
      k->lost = true;
      u_cnd_monotonic_broadcast(&k->cnd);
      mtx_unlock(&k->mtx);
      return ret;
   }

   assert(k->count < KBASE_JM_MAX_SUBS);
   struct kbase_jm_sub *sub =
      &k->subs[(k->head + k->count) % KBASE_JM_MAX_SUBS];
   k->count++;
   *sub = (struct kbase_jm_sub){
      .seqno = ++k->last_seqno,
      .last = nums[nr_atoms - 1],
      .first_chain = vtc,
      .heap_slot = heap_slot,
      .fence_fd = -1,
      .nr_atoms = nr_atoms,
   };
   memcpy(sub->atoms, nums, nr_atoms);
   *seqno = sub->seqno;
   mtx_unlock(&k->mtx);
   kbase_jm_reap_deferred(k);
   return 0;
}

int
kbase_kmod_jm_wait(struct pan_kmod_dev *dev, uint64_t seqno,
                   uint64_t abs_timeout_ns)
{
   struct kbase_kmod_jm *k = kbase_jm_get(dev);
   if (!k || !seqno)
      return 0;

   mtx_lock(&k->mtx);
   int ret = kbase_jm_wait_locked(k, seqno, abs_timeout_ns);
   mtx_unlock(&k->mtx);
   return ret;
}

uint64_t
kbase_kmod_jm_last_seqno(struct pan_kmod_dev *dev)
{
   struct kbase_kmod_jm *k = kbase_jm_get(dev);
   if (!k)
      return 0;

   mtx_lock(&k->mtx);
   uint64_t seqno = k->last_seqno;
   mtx_unlock(&k->mtx);
   return seqno;
}

/* A FENCE_TRIGGER atom: after `dep` (0: none, signals at once). Caller holds
 * k->mtx. Returns the fd, or -errno. */
static int
kbase_jm_trigger_locked(struct kbase_kmod_jm *k, uint8_t dep)
{
   uint8_t num;
   int ret = kbase_jm_alloc_atoms(k, 1, &num, KBASE_JM_ATOM_AUX);
   if (ret)
      return ret;

   struct kbase_jm_base_fence fence = {.fd = -1, .stream_fd = -1};
   uint8_t atom[KBASE_JM_ATOM_STRIDE];
   kbase_jm_atom(atom, num, (uintptr_t)&fence, KBASE_JM_REQ_FENCE_TRIGGER, dep,
                 KBASE_JM_DEP_DATA, 0, 0);
   struct kbase_ioctl_job_submit submit = {
      .addr = (uint64_t)(uintptr_t)atom,
      .nr_atoms = 1,
      .stride = KBASE_JM_ATOM_STRIDE,
   };
   if (ioctl(k->fd, KBASE_IOCTL_JOB_SUBMIT, &submit)) {
      ret = -errno;
      mesa_loge("kbase: FENCE_TRIGGER submit failed: %s", strerror(errno));
      k->lost = true;
      u_cnd_monotonic_broadcast(&k->cnd);
      return ret;
   }
   /* fd < 0: the atom completes with an error, its event frees the number */
   return fence.fd >= 0 ? fence.fd : -EIO;
}

int
kbase_kmod_jm_export_sync_file(struct pan_kmod_dev *dev, uint64_t seqno,
                               bool always_fd, int *sync_file)
{
   struct kbase_kmod_jm *k = kbase_jm_get(dev);
   int ret = 0;

   *sync_file = -1;
   if (!k)
      return -ENODEV;

   mtx_lock(&k->mtx);
   while (k->completed_seqno < seqno) {
      struct kbase_jm_sub *sub =
         &k->subs[(k->head + (seqno - k->subs[k->head].seqno)) %
                  KBASE_JM_MAX_SUBS];
      assert(k->count && sub->seqno == seqno);

      if (sub->fence_fd < 0) {
         int fd = kbase_jm_trigger_locked(k, sub->last);
         if (fd < 0) {
            ret = fd;
            break;
         }
         /* The allocation may have waited: the submission may have
          * completed, or another export may have made its fence. */
         if (k->completed_seqno >= seqno || sub->fence_fd >= 0) {
            close(fd);
            continue;
         }
         sub->fence_fd = fd;
      }

      *sync_file = os_dupfd_cloexec(sub->fence_fd);
      if (*sync_file < 0)
         ret = -errno;
      break;
   }

   /* Already complete: a signalled sync_file if the caller needs an fd. */
   if (!ret && *sync_file < 0 && always_fd) {
      int fd = kbase_jm_trigger_locked(k, 0);
      if (fd < 0)
         ret = fd;
      else
         *sync_file = fd;
   }
   mtx_unlock(&k->mtx);
   return ret;
}

void
kbase_kmod_jm_bo_use(struct pan_kmod_bo *bo, uint64_t seqno, bool write)
{
   struct kbase_kmod_bo *kbase_bo =
      container_of(bo, struct kbase_kmod_bo, base);

   /* Seqnos only grow; submissions on a device are serialised. */
   if (write)
      p_atomic_set(&kbase_bo->jm_write_seqno, seqno);
   p_atomic_set(&kbase_bo->jm_read_seqno, seqno);
}

/* Upstream's pan_kmod_dev_init() requires a sync provider (DRM syncobjs on
 * panfrost/panthor, util_sync_provider_drm). kbase has no syncobjs: the kbase
 * paths of panvk and gallium synchronise with sync_file fences and never go
 * through pan_kmod_sync_*(). This provider makes any such call fail with
 * ENOSYS instead of dereferencing NULL. */
#define KBASE_SYNC_ENOSYS(...) { errno = ENOSYS; return -1; }
static int kbase_sync_create(UNUSED struct util_sync_provider *p, UNUSED uint32_t flags, UNUSED uint32_t *handle) KBASE_SYNC_ENOSYS()
static int kbase_sync_destroy(UNUSED struct util_sync_provider *p, UNUSED uint32_t handle) KBASE_SYNC_ENOSYS()
static int kbase_sync_handle_to_fd(UNUSED struct util_sync_provider *p, UNUSED uint32_t handle, UNUSED int *out_obj_fd) KBASE_SYNC_ENOSYS()
static int kbase_sync_fd_to_handle(UNUSED struct util_sync_provider *p, UNUSED int obj_fd, UNUSED uint32_t *handle) KBASE_SYNC_ENOSYS()
static int kbase_sync_import_sync_file(UNUSED struct util_sync_provider *p, UNUSED uint32_t handle, UNUSED int sync_file_fd) KBASE_SYNC_ENOSYS()
static int kbase_sync_export_sync_file(UNUSED struct util_sync_provider *p, UNUSED uint32_t handle, UNUSED int *out_sync_file_fd) KBASE_SYNC_ENOSYS()
static int kbase_sync_wait(UNUSED struct util_sync_provider *p, UNUSED uint32_t *handles, UNUSED unsigned num_handles, UNUSED int64_t timeout_nsec, UNUSED unsigned flags, UNUSED uint32_t *first_signaled) KBASE_SYNC_ENOSYS()
static int kbase_sync_reset(UNUSED struct util_sync_provider *p, UNUSED const uint32_t *handles, UNUSED uint32_t handle_count) KBASE_SYNC_ENOSYS()
static int kbase_sync_signal(UNUSED struct util_sync_provider *p, UNUSED const uint32_t *handles, UNUSED uint32_t handle_count) KBASE_SYNC_ENOSYS()
static int kbase_sync_timeline_signal(UNUSED struct util_sync_provider *p, UNUSED const uint32_t *handles, UNUSED uint64_t *points, UNUSED uint32_t handle_count) KBASE_SYNC_ENOSYS()
static int kbase_sync_timeline_wait(UNUSED struct util_sync_provider *p, UNUSED uint32_t *handles, UNUSED uint64_t *points, UNUSED unsigned num_handles, UNUSED int64_t timeout_nsec, UNUSED unsigned flags, UNUSED uint32_t *first_signaled) KBASE_SYNC_ENOSYS()
static int kbase_sync_query(UNUSED struct util_sync_provider *p, UNUSED uint32_t *handles, UNUSED uint64_t *points, UNUSED uint32_t handle_count, UNUSED uint32_t flags) KBASE_SYNC_ENOSYS()
static int kbase_sync_transfer(UNUSED struct util_sync_provider *p, UNUSED uint32_t dst_handle, UNUSED uint64_t dst_point, UNUSED uint32_t src_handle, UNUSED uint64_t src_point, UNUSED uint32_t flags) KBASE_SYNC_ENOSYS()
#undef KBASE_SYNC_ENOSYS
static void kbase_sync_finalize(UNUSED struct util_sync_provider *p) {}
static struct util_sync_provider *kbase_sync_clone(struct util_sync_provider *p) { return p; }

/* Static: clone() returns it and finalize() is a no-op. */
static struct util_sync_provider kbase_sync_provider = {
   .create = kbase_sync_create,
   .destroy = kbase_sync_destroy,
   .handle_to_fd = kbase_sync_handle_to_fd,
   .fd_to_handle = kbase_sync_fd_to_handle,
   .import_sync_file = kbase_sync_import_sync_file,
   .export_sync_file = kbase_sync_export_sync_file,
   .wait = kbase_sync_wait,
   .reset = kbase_sync_reset,
   .signal = kbase_sync_signal,
   .timeline_signal = kbase_sync_timeline_signal,
   .timeline_wait = kbase_sync_timeline_wait,
   .query = kbase_sync_query,
   .transfer = kbase_sync_transfer,
   .finalize = kbase_sync_finalize,
   .clone = kbase_sync_clone,
};

static struct pan_kmod_dev *
kbase_kmod_dev_create(int fd, uint32_t flags,
                      const struct pan_kmod_allocator *allocator)
{
   /* Version handshake.  This must be the very first ioctl on the fd; all
    * other ioctls return -EPERM until it succeeds.  The CSF flavour
    * (arch >= 10: G610/G710/...) uses ioctl nr 52, the JM flavour
    * (arch <= 9) uses nr 0 — and each flavour rejects the other's number
    * with -EPERM, which is what makes this probe reliable.  We pass 0.0 and
    * let the kernel report the version it implements (CSF: 1.x, JM: 11.x,
    * legacy Midgard: 3.x). */
   struct kbase_ioctl_version_check ver = { 0 };
   bool is_csf = false;

   if (ioctl(fd, KBASE_IOCTL_VERSION_CHECK_CSF, &ver) == 0) {
      is_csf = true;
   } else if (ioctl(fd, KBASE_IOCTL_VERSION_CHECK_JM, &ver) == 0) {
      is_csf = false;

      if (ver.major < 11) {
         mesa_loge("kbase: legacy JM driver version %d.%d not supported "
                   "(need >= 11.0)", ver.major, ver.minor);
         return NULL;
      }
   } else {
      /* Not a usable kbase fd (or a device node we can't handshake with).
       * This is an expected outcome when probing device nodes, so keep it
       * quiet. */
      mesa_logd("kbase: version handshake rejected: %s", strerror(errno));
      return NULL;
   }

   mesa_logd("kbase: %s driver, uAPI version %d.%d",
             is_csf ? "CSF" : "JM", ver.major, ver.minor);

   /* Set context creation flags.  Zero for maximum compatibility; this also
    * creates the kernel-side context. */
   struct kbase_ioctl_set_flags set_flags = { .create_flags = 0 };
   if (ioctl(fd, KBASE_IOCTL_SET_FLAGS, &set_flags)) {
      mesa_loge("kbase: KBASE_IOCTL_SET_FLAGS failed: %s", strerror(errno));
      return NULL;
   }

   /* Map the tracking page.  The kernel requires this before any memory
    * operation. */
   void *tracking_page = mmap(NULL, 4096, PROT_NONE, MAP_SHARED, fd,
                              BASE_MEM_MAP_TRACKING_HANDLE);
   if (tracking_page == MAP_FAILED) {
      mesa_loge("kbase: mmap(BASE_MEM_MAP_TRACKING_HANDLE) failed: %s",
                strerror(errno));
      return NULL;
   }

   /* Fetch GPU properties. */
   size_t props_size = 0;
   uint8_t *props_buf = kbase_get_gpuprops(fd, &props_size);
   if (!props_buf) {
      mesa_loge("kbase: failed to read GPU properties");
      goto err_unmap_tracking;
   }

   /* Initialise the JIT allocator.  This must happen before any allocation
    * is made: besides setting up JIT, on 64-bit clients this is what carves
    * the CUSTOM_VA zone out of the top of the SAME_VA zone
    * (kbase_region_tracker_init_jit_64) — and kernel-internal allocations
    * such as tiler heap contexts/chunks come from that zone, so without it
    * KBASE_IOCTL_CS_TILER_HEAP_INIT fails with ENOMEM.  Parameters match
    * panfork's.  Failure is non-fatal for enumeration but breaks tiler
    * heaps, so warn. */
   /* PATCH: EXEC_INIT dipindah SEBELUM JIT_INIT -- di device ini EXEC_INIT
    * gagal EPERM kalau ada operasi memori (termasuk JIT_INIT) yang jalan
    * duluan. */
   /* The EXEC_VA zone holds all shader code. 1024 pages (4 MiB) ran out with
    * DXVK 2.x and graphics pipeline libraries (Tomb Raider menu: hundreds of
    * failed MEM_ALLOC calls, pipelines missing). It only reserves GPU virtual
    * addresses, taken from the top of the SAME_VA zone; the kernel allows up
    * to 4 GiB (KBASE_REG_ZONE_EXEC_VA_MAX_PAGES). Ask for 256 MiB, and fall
    * back to the old size if the kernel refuses.
    * PANVK_KBASE_EXEC_VA_MB=<n> overrides the size (A/B control). */
   uint64_t exec_mb = 256;
   const char *exec_env = getenv("PANVK_KBASE_EXEC_VA_MB");
   if (exec_env && atoi(exec_env) > 0)
      exec_mb = MIN2((uint64_t)atoi(exec_env), 4096);
   struct kbase_ioctl_mem_exec_init exec_init = {
      .va_pages = (exec_mb << 20) / 4096,
   };
   bool exec_retry = false;
   if (ioctl(fd, KBASE_IOCTL_MEM_EXEC_INIT, &exec_init)) {
      mesa_logw("kbase: KBASE_IOCTL_MEM_EXEC_INIT (%" PRIu64 " MiB) failed: "
                "%s, retrying with 4 MiB", exec_mb, strerror(errno));
      exec_init.va_pages = 1024;
      exec_retry = true;
   }
   if (exec_retry && ioctl(fd, KBASE_IOCTL_MEM_EXEC_INIT, &exec_init)) {
      mesa_logw("kbase: KBASE_IOCTL_MEM_EXEC_INIT failed: %s "
                "(executable BO allocation will not work)", strerror(errno));
   }

   struct kbase_ioctl_mem_jit_init jit_init = {
      .va_pages = 1ull << 20,
      .max_allocations = 255,
      .phys_pages = 1ull << 20,
   };
   if (ioctl(fd, KBASE_IOCTL_MEM_JIT_INIT, &jit_init)) {
      mesa_logw("kbase: KBASE_IOCTL_MEM_JIT_INIT failed: %s "
                "(tiler heap creation will not work)", strerror(errno));
   }

   struct kbase_kmod_dev *kbase_dev =
      pan_kmod_alloc(allocator, sizeof(*kbase_dev));
   if (!kbase_dev) {
      mesa_loge("kbase: failed to allocate kbase_kmod_dev");
      free(props_buf);
      goto err_unmap_tracking;
   }

   /* Report the kernel uAPI version from the handshake (the caller can't
    * use drmGetVersion() on a kbase fd, so drv_info is either NULL or a
    * zeroed fallback). */
   struct pan_kmod_driver kbase_drv = {
      .version = { .major = ver.major, .minor = ver.minor },
   };

   /* kbase traditionally routes cached BO synchronization through
    * KBASE_IOCTL_MEM_SYNC.  When the architecture exposes userspace cache
    * maintenance, the generic kmod layer issues the same range operations
    * directly and batches one barrier per submit.  This removes dozens of
    * ioctls per second on G710.  PANVK_KBASE_USER_CACHE_SYNC=0 keeps the
    * kernel path as a compatibility override; architectures without cache
    * ops fall back automatically. */
   const char *user_cache_sync = getenv("PANVK_KBASE_USER_CACHE_SYNC");
   if (user_cache_sync && !strcmp(user_cache_sync, "0"))
      flags |= PAN_KMOD_DEV_FLAG_MMAP_SYNC_THROUGH_KERNEL;

   ASSERTED int init_ret =
      pan_kmod_dev_init(&kbase_dev->base, fd, flags, &kbase_drv, allocator,
                        &kbase_kmod_ops, &kbase_sync_provider);
   assert(init_ret == 0); /* fails only without a sync provider */

   kbase_dev->is_csf = is_csf;
   kbase_dev->tracking_page = tracking_page;
   kbase_dev->next_handle = 1;
   kbase_dev->dma_heap_fd = -1;
   kbase_dev->dma_heap_cached_fd = -1;
   kbase_dev->kcpu.fence_fd = -1;
   simple_mtx_init(&kbase_dev->kcpu.lock, mtx_plain);

   if (is_csf && kbase_query_csif_info(fd, &kbase_dev->csif_info)) {
      mesa_loge("kbase: failed to query the CSF global interface");
      free(props_buf);
      munmap(tracking_page, 4096);
      kbase_dev->base.flags &= ~PAN_KMOD_DEV_FLAG_OWNS_FD;
      pan_kmod_dev_cleanup(&kbase_dev->base);
      simple_mtx_destroy(&kbase_dev->kcpu.lock);
      pan_kmod_free(allocator, kbase_dev);
      return NULL;
   }

   if (is_csf) {
      /* Map the CSF USER register page for LATEST_FLUSH reads.  Failure is
       * non-fatal: kbase_kmod_get_flush_id() then returns 0, which just
       * makes FLUSH_CACHE2 waits more conservative. */
      kbase_dev->user_reg_page =
         mmap(NULL, 4096, PROT_READ, MAP_SHARED, fd,
              BASEP_MEM_CSF_USER_REG_PAGE_HANDLE);
      if (kbase_dev->user_reg_page == MAP_FAILED) {
         mesa_logw("kbase: mmap of the CSF USER register page failed: %s",
                   strerror(errno));
         kbase_dev->user_reg_page = NULL;
      }
   }

   kbase_dev_query_props(kbase_dev, props_buf, props_size);
   free(props_buf);

   if (!is_csf) {
      kbase_dev->jm = kbase_jm_create(fd);
      if (!kbase_dev->jm)
         mesa_logw("kbase: no JM submission state (kbase_kmod_jm_* disabled)");
   }
   kbase_dev->ctrl_no_bo_wait = getenv("PAN_KBASE_CTRL_NO_BO_WAIT") != NULL;

   const char *dma_heap = getenv("PANVK_KBASE_DMA_HEAP");
   const char *cached_heap = dma_heap;
   const bool jm_v9 = !is_csf && pan_arch(kbase_dev->base.props.gpu_id) == 9;
   if (!dma_heap || !dma_heap[0]) {
      dma_heap = jm_v9 ? "/dev/dma_heap/system-uncached"
                       : "/dev/dma_heap/system";
      cached_heap = "/dev/dma_heap/system";
   }

   const int heap_open_flags = (jm_v9 ? O_RDONLY : O_RDWR) | O_CLOEXEC;
   kbase_dev->dma_heap_fd = open(dma_heap, heap_open_flags);
   if (kbase_dev->dma_heap_fd < 0)
      mesa_logd("kbase: dma-heap unavailable at %s: %s", dma_heap,
                strerror(errno));
   kbase_dev->dma_heap_cached_fd = open(cached_heap, heap_open_flags);

   if (!kbase_dev->base.props.gpu_id) {
      mesa_loge("kbase: failed to determine GPU ID from properties");
      if (kbase_dev->dma_heap_fd >= 0)
         close(kbase_dev->dma_heap_fd);
      if (kbase_dev->dma_heap_cached_fd >= 0)
         close(kbase_dev->dma_heap_cached_fd);
      munmap(tracking_page, 4096);
      /* On failure the caller keeps ownership of the fd (it closes it on
       * NULL return), so don't let pan_kmod_dev_cleanup() close it too. */
      kbase_dev->base.flags &= ~PAN_KMOD_DEV_FLAG_OWNS_FD;
      pan_kmod_dev_cleanup(&kbase_dev->base);
      simple_mtx_destroy(&kbase_dev->kcpu.lock);
      pan_kmod_free(allocator, kbase_dev);
      return NULL;
   }

   const char *kcpu_sync = getenv("PANVK_KBASE_KCPU_SYNC");
   /* Keep this path opt-in for now.  A KCPU CQS wait needs two enqueue
    * ioctls (shipping kernels accept one command per enqueue), which is a
    * net loss for the sub-millisecond waits common in lightweight scenes.
    * It remains useful for profiling long waits and as the building block
    * for future async WSI fence export. */
   if (is_csf && kcpu_sync && !strcmp(kcpu_sync, "1")) {
      struct kbase_ioctl_kcpu_queue_new create = { 0 };
      if (!ioctl(fd, KBASE_IOCTL_KCPU_QUEUE_CREATE, &create)) {
         kbase_dev->kcpu.id = create.id;
         kbase_dev->kcpu.valid = true;
         mesa_logd("kbase: created KCPU queue %u", create.id);
      } else {
         mesa_logd("kbase: KCPU queue unavailable: %s", strerror(errno));
      }
   }

   return &kbase_dev->base;

err_unmap_tracking:
   munmap(tracking_page, 4096);
   return NULL;
}

static void kbase_quar_reap(int fd, bool all);

static void
kbase_kmod_dev_destroy(struct pan_kmod_dev *dev)
{
   struct kbase_kmod_dev *kbase_dev =
      container_of(dev, struct kbase_kmod_dev, base);

   kbase_jm_destroy(kbase_dev->jm);
   kbase_dev->jm = NULL;

   kbase_quar_reap(dev->fd, true);

   simple_mtx_lock(&kbase_dev->kcpu.lock);
   if (kbase_dev->kcpu.fence_fd >= 0)
      close(kbase_dev->kcpu.fence_fd);
   if (kbase_dev->kcpu.valid) {
      struct kbase_ioctl_kcpu_queue_delete delete = {
         .id = kbase_dev->kcpu.id,
      };
      ioctl(dev->fd, KBASE_IOCTL_KCPU_QUEUE_DELETE, &delete);
   }
   simple_mtx_unlock(&kbase_dev->kcpu.lock);
   simple_mtx_destroy(&kbase_dev->kcpu.lock);

   if (kbase_dev->user_reg_page)
      munmap(kbase_dev->user_reg_page, 4096);

   if (kbase_dev->tracking_page)
      munmap(kbase_dev->tracking_page, 4096);

   if (kbase_dev->dma_heap_fd >= 0)
      close(kbase_dev->dma_heap_fd);
   if (kbase_dev->dma_heap_cached_fd >= 0)
      close(kbase_dev->dma_heap_cached_fd);

   pan_kmod_dev_cleanup(dev);
   pan_kmod_free(dev->allocator, kbase_dev);
}

/* -------------------------------------------------------------------------
 * VA range query
 *
 * kbase supports up to 48-bit VAs on Valhall; on JM GPUs the VA space is
 * 32-bit (mmu_features.va_bits = 32). Reserve the bottom 32 MB as panfrost
 * does.
 * ---------------------------------------------------------------------- */

#define KBASE_KMOD_VA_RESERVE 0x2000000ull

static struct pan_kmod_va_range
kbase_kmod_dev_query_user_va_range(const struct pan_kmod_dev *dev)
{
   uint8_t va_bits = MMU_FEATURES_VA_BITS(dev->props.mmu_features);
   if (va_bits < 32)
      va_bits = 32;

   uint64_t end = va_bits == 32 ? (1ull << 32) : (1ull << (va_bits - 1));

   return (struct pan_kmod_va_range){
      .start = KBASE_KMOD_VA_RESERVE,
      .size  = end - KBASE_KMOD_VA_RESERVE,
   };
}

/* -------------------------------------------------------------------------
 * Buffer object allocation / free
 * ---------------------------------------------------------------------- */

static uint64_t
to_kbase_mem_flags(uint32_t kmod_flags)
{
   uint64_t flags = BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
                    BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR;

   /* Keep GPU cores coherent with each other (panfork does the same). */
   flags |= BASE_MEM_COHERENT_LOCAL;

   if (kmod_flags & PAN_KMOD_BO_FLAG_EXECUTABLE) {
      /* The kernel rejects GPU_EX|GPU_WR (W^X), and executable regions
       * must come from the EXEC_VA zone rather than SAME_VA. */
      flags |= BASE_MEM_PROT_GPU_EX;
      flags &= ~BASE_MEM_PROT_GPU_WR;
   } else {
      /* The kernel forces SAME_VA on non-executable allocations from
       * 64-bit clients anyway; request it explicitly so the behavior is
       * uniform. */
      flags |= BASE_MEM_SAME_VA;
   }

   if (kmod_flags & PAN_KMOD_BO_FLAG_GPU_UNCACHED)
      flags |= BASE_MEM_UNCACHED_GPU;

   if (kmod_flags & PAN_KMOD_BO_FLAG_WB_MMAP)
      flags |= BASE_MEM_CACHED_CPU;

   if (kmod_flags & PAN_KMOD_BO_FLAG_IO_COHERENT)
      flags |= BASE_MEM_COHERENT_SYSTEM;

   if (kmod_flags & (PAN_KMOD_BO_FLAG_ALLOC_ON_FAULT |
                     PAN_KMOD_BO_FLAG_LAZY_COMMIT))
      flags |= BASE_MEM_GROW_ON_GPF;

   if (kmod_flags & PAN_KMOD_BO_FLAG_CSF_EVENT) {
      flags |= BASE_MEM_CSF_EVENT;
      flags &= ~BASE_MEM_COHERENT_LOCAL;
   }

   return flags;
}

static uint32_t
kbase_dmabuf_mapping_flags(struct pan_kmod_dev *dev, int fd,
                          uint64_t import_flags)
{
   char path[64], line[256], exporter[64];
   snprintf(path, sizeof(path), "/proc/self/fdinfo/%d", fd);
   FILE *info = fopen(path, "re");
   if (!info)
      return PAN_KMOD_BO_FLAG_NO_MMAP;

   uint32_t flags = PAN_KMOD_BO_FLAG_NO_MMAP;
   bool known = false;
   exporter[0] = '\0';
   while (fgets(line, sizeof(line), info)) {
      if (sscanf(line, "exp_name: %63s", exporter) != 1)
         continue;

      /* MediaTek's gralloc allocates from its own dma-buf heaps: mtk_mm
       * (cached) and mtk_mm-uncached. They map like the generic system heaps.
       * Protected/secure heaps (mtk_prot_*, mtk_svp_*, mtk_wfd_*, ...) are
       * deliberately not listed: they must never get a CPU mapping. */
      if (!strcmp(exporter, "system-uncached") ||
          !strcmp(exporter, "mtk_mm-uncached")) {
         flags = 0;
         known = true;
      } else if (!strcmp(exporter, "system") || !strcmp(exporter, "mtk_mm")) {
         known = true;
         if (pan_kmod_can_sync_bo_map_from_userland(dev)) {
            flags = PAN_KMOD_BO_FLAG_WB_MMAP;
            if (import_flags & BASE_MEM_COHERENT_SYSTEM)
               flags |= PAN_KMOD_BO_FLAG_IO_COHERENT;
         }
      }
      break;
   }
   fclose(info);

   /* Without a CPU mapping every CPU-side transfer into this buffer (e.g.
    * glTexSubImage2D into a gralloc-backed EGLImage, as HWUI's hardware
    * bitmap uploader does) fails, and gallium drops the data without a GL
    * error. Say so once per exporter instead of failing silently. */
   if (flags & PAN_KMOD_BO_FLAG_NO_MMAP) {
      static char warned[8][64];
      static simple_mtx_t warned_lock = SIMPLE_MTX_INITIALIZER;
      simple_mtx_lock(&warned_lock);
      bool seen = false;
      unsigned i;
      for (i = 0; i < ARRAY_SIZE(warned) && warned[i][0]; i++)
         seen |= !strcmp(warned[i], exporter);
      if (!seen && i < ARRAY_SIZE(warned)) {
         snprintf(warned[i], sizeof(warned[i]), "%s", exporter);
         mesa_logw("kbase: dma-buf exporter '%s' is %s: no CPU mapping for "
                   "imported buffers, CPU uploads into them are unsupported",
                   exporter[0] ? exporter : "(unknown)",
                   known ? "cached without userland cache maintenance"
                         : "not on the CPU-mappable list");
      }
      simple_mtx_unlock(&warned_lock);
   }
   return flags;
}

static struct pan_kmod_bo *
kbase_kmod_import_dmabuf(struct pan_kmod_dev *dev,
                         struct pan_kmod_vm *exclusive_vm, int fd,
                         uint64_t size, uint32_t kmod_flags,
                         bool external_import)
{
   struct kbase_kmod_dev *kbase_dev =
      container_of(dev, struct kbase_kmod_dev, base);
   const uint64_t page_size = 4096;
   struct kbase_kmod_bo *kbase_bo =
      pan_kmod_dev_alloc(dev, sizeof(*kbase_bo));
   if (!kbase_bo)
      return NULL;

   kbase_bo->dmabuf_fd = fcntl(fd, F_DUPFD_CLOEXEC, 3);
   if (kbase_bo->dmabuf_fd < 0) {
      mesa_loge("kbase: failed to duplicate dma-buf: %s", strerror(errno));
      goto err_free_bo;
   }

   uint64_t import_flags =
      BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
      BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
      BASE_MEM_IMPORT_SHARED | BASE_MEM_COHERENT_SYSTEM;

   if (kmod_flags & PAN_KMOD_BO_FLAG_GPU_UNCACHED)
      import_flags |= BASE_MEM_UNCACHED_GPU;
   if (kmod_flags & PAN_KMOD_BO_FLAG_WB_MMAP)
      import_flags |= BASE_MEM_CACHED_CPU;

   int import_fd = kbase_bo->dmabuf_fd;
   union kbase_ioctl_mem_import req = {
      .in = {
         .flags = import_flags,
         .phandle = (uintptr_t)&import_fd,
         .type = BASE_MEM_IMPORT_TYPE_UMM,
      },
   };

   if (ioctl(dev->fd, KBASE_IOCTL_MEM_IMPORT, &req)) {
      mesa_loge("kbase: KBASE_IOCTL_MEM_IMPORT failed: %s", strerror(errno));
      goto err_close_dmabuf;
   }

   const uint64_t bo_size = req.out.va_pages * page_size;
   if (!kbase_dev->is_csf && pan_arch(dev->props.gpu_id) == 9) {
      kmod_flags &= ~(PAN_KMOD_BO_FLAG_WB_MMAP | PAN_KMOD_BO_FLAG_IO_COHERENT);
      kmod_flags |= kbase_dmabuf_mapping_flags(dev, kbase_bo->dmabuf_fd,
                                             req.out.flags);
   }
   kbase_bo->same_va =
      (req.out.flags & (BASE_MEM_SAME_VA | BASE_MEM_NEED_MMAP)) != 0;

   kbase_bo->gpu_mapping =
      mmap(NULL, bo_size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd,
           req.out.gpu_va);
   if (kbase_bo->gpu_mapping == MAP_FAILED) {
      mesa_loge("kbase: mmap of imported dma-buf failed: %s",
                strerror(errno));
      kbase_bo->gpu_mapping = NULL;
      struct kbase_ioctl_mem_free free_req = { .gpu_addr = req.out.gpu_va };
      ioctl(dev->fd, KBASE_IOCTL_MEM_FREE, &free_req);
      goto err_close_dmabuf;
   }

   if (!(kmod_flags & PAN_KMOD_BO_FLAG_NO_MMAP)) {
      kbase_bo->cpu_ptr =
         mmap(NULL, bo_size, PROT_READ | PROT_WRITE, MAP_SHARED,
              kbase_bo->dmabuf_fd, 0);
      if (kbase_bo->cpu_ptr == MAP_FAILED) {
         mesa_loge("kbase: CPU mmap of imported dma-buf failed: %s",
                   strerror(errno));
         kbase_bo->cpu_ptr = NULL;
         goto err_unmap_gpu;
      }
      kbase_bo->owns_cpu_mapping = true;
   }

   kbase_bo->gpu_va = (uintptr_t)kbase_bo->gpu_mapping;
   uint32_t handle = p_atomic_inc_return(&kbase_dev->next_handle);
   uint32_t flags = kmod_flags;
   if (external_import)
      flags |= PAN_KMOD_BO_FLAG_IMPORTED;

   pan_kmod_bo_init(&kbase_bo->base, dev, exclusive_vm, bo_size, flags,
                    handle);
   return &kbase_bo->base;

err_unmap_gpu:
   munmap(kbase_bo->gpu_mapping, bo_size);
   if (!kbase_bo->same_va) {
      struct kbase_ioctl_mem_free free_req = { .gpu_addr = req.out.gpu_va };
      ioctl(dev->fd, KBASE_IOCTL_MEM_FREE, &free_req);
   }
err_close_dmabuf:
   close(kbase_bo->dmabuf_fd);
err_free_bo:
   pan_kmod_dev_free(dev, kbase_bo);
   return NULL;
}

static struct {
   uint64_t live_bos, live_bytes, commit_bytes, growable_bos, allocs, frees;
} kbase_mem_stats;

static simple_mtx_t kbase_grow_lock = SIMPLE_MTX_INITIALIZER;
static struct list_head kbase_grow_list = {&kbase_grow_list, &kbase_grow_list};

/* PATCH: fault diagnostics. With PANVK_FAULT_REPORT=1 or
 * PANVK_DBG_FREE_DELAY_MS=<ms>, live BOs are listed so a GPU address can be
 * named (kbase_kmod_describe_va). PANVK_DBG_FREE_DELAY_MS keeps a freed BO
 * mapped on the GPU for that long (quarantine): a GPU read of freed memory
 * then sees the old data instead of faulting, so a fault that goes away
 * with the delay is a use-after-free. Both are off by default. */
struct kbase_quar_bo {
   struct list_head link;
   uint64_t gpu_va, size, freed_ns;
   void *cpu_ptr, *gpu_mapping;
   bool same_va, owns_cpu_mapping;
   bool held; /* P0 hold: only kbase_kmod_quarantine_release or destroy free it */
   int dmabuf_fd, fd;
   uint32_t flags;
};

static simple_mtx_t kbase_diag_lock = SIMPLE_MTX_INITIALIZER;
static struct list_head kbase_diag_list = {&kbase_diag_list, &kbase_diag_list};
static struct list_head kbase_quar_list = {&kbase_quar_list, &kbase_quar_list};
static int kbase_diag_mode = -1;
static uint64_t kbase_free_delay_ns;

static once_flag kbase_diag_once = ONCE_FLAG_INIT;

static void
kbase_diag_init(void)
{
   const char *d = getenv("PANVK_DBG_FREE_DELAY_MS");
   const char *r = getenv("PANVK_FAULT_REPORT");
   if (!r || !*r || !strcmp(r, "0"))
      r = getenv("PANVK_FAULT_AUDIT_ALL");
   kbase_free_delay_ns = d ? strtoull(d, NULL, 10) * 1000000ull : 0;
   p_atomic_set(&kbase_diag_mode,
                (kbase_free_delay_ns || (r && *r && strcmp(r, "0"))) ? 1 : 0);
}

static bool
kbase_diag_tracking(void)
{
   int mode = p_atomic_read(&kbase_diag_mode);
   if (mode < 0) {
      call_once(&kbase_diag_once, kbase_diag_init);
      mode = p_atomic_read(&kbase_diag_mode);
   }
   return mode == 1;
}

static void
kbase_diag_track(struct pan_kmod_bo *bo)
{
   if (!bo || !kbase_diag_tracking())
      return;

   struct kbase_kmod_bo *kbo = container_of(bo, struct kbase_kmod_bo, base);
   simple_mtx_lock(&kbase_diag_lock);
   list_addtail(&kbo->diag_link, &kbase_diag_list);
   kbo->diag_tracked = true;
   simple_mtx_unlock(&kbase_diag_lock);
}

static void
kbase_quar_release(struct kbase_quar_bo *q)
{
   if (q->owns_cpu_mapping && q->cpu_ptr && q->cpu_ptr != q->gpu_mapping)
      munmap(q->cpu_ptr, q->size);
   if (q->gpu_mapping)
      munmap(q->gpu_mapping, q->size);
   if (!q->same_va) {
      struct kbase_ioctl_mem_free req = { .gpu_addr = q->gpu_va };
      ioctl(q->fd, KBASE_IOCTL_MEM_FREE, &req);
   }
   if (q->dmabuf_fd >= 0)
      close(q->dmabuf_fd);
   free(q);
}

/* Frees quarantined BOs older than the delay, or all of fd's (fd >= 0,
 * all = true) before that kbase fd is closed. */
static void
kbase_quar_reap(int fd, bool all)
{
   uint64_t now = os_time_get_nano();
   struct list_head done;
   list_inithead(&done);

   simple_mtx_lock(&kbase_diag_lock);
   list_for_each_entry_safe(struct kbase_quar_bo, q, &kbase_quar_list, link) {
      if (all ? q->fd == fd
              : !q->held && now - q->freed_ns >= kbase_free_delay_ns) {
         list_del(&q->link);
         list_addtail(&q->link, &done);
      }
   }
   simple_mtx_unlock(&kbase_diag_lock);

   list_for_each_entry_safe(struct kbase_quar_bo, q, &done, link)
      kbase_quar_release(q);
}

void
kbase_kmod_quarantine_hold(struct pan_kmod_dev *dev)
{
   struct kbase_kmod_dev *kdev = container_of(dev, struct kbase_kmod_dev, base);
   p_atomic_inc(&kdev->quar_hold);
}

unsigned
kbase_kmod_quarantine_release(struct pan_kmod_dev *dev,
                              uint64_t *bytes_out)
{
   struct kbase_kmod_dev *kdev = container_of(dev, struct kbase_kmod_dev, base);
   struct list_head done;
   unsigned n = 0;
   uint64_t bytes = 0;
   list_inithead(&done);

   /* Stop holding first: a BO freed from here on goes straight back. */
   p_atomic_dec(&kdev->quar_hold);
   simple_mtx_lock(&kbase_diag_lock);
   list_for_each_entry_safe(struct kbase_quar_bo, q, &kbase_quar_list, link) {
      if (q->held && q->fd == dev->fd) {
         list_del(&q->link);
         list_addtail(&q->link, &done);
         n++;
         bytes += q->size;
      }
   }
   simple_mtx_unlock(&kbase_diag_lock);

   list_for_each_entry_safe(struct kbase_quar_bo, q, &done, link)
      kbase_quar_release(q);
   if (bytes_out)
      *bytes_out = bytes;
   return n;
}

static uint64_t kbase_bo_query_commit(int fd, uint64_t gpu_va);

/* PATCH 0077: 0 = [va, va+len) is inside one live BO (1 also says whether
 * it is growable), -1 = in a freed (quarantined) BO, -2 = in no BO. When
 * out is set and the BO is CPU-mapped and not growable, copies the bytes.
 * Fault diagnostics only. */
int
kbase_kmod_va_check(uint64_t va, uint64_t len, void *out, bool *growable,
                    uint64_t *bo_va, uint64_t *bo_size)
{
   int ret = -2;

   if (!kbase_diag_tracking())
      return -3;

   simple_mtx_lock(&kbase_diag_lock);
   list_for_each_entry(struct kbase_kmod_bo, kbo, &kbase_diag_list,
                       diag_link) {
      if (va >= kbo->gpu_va && va < kbo->gpu_va + kbo->base.size) {
         if (bo_va)
            *bo_va = kbo->gpu_va;
         if (bo_size)
            *bo_size = kbo->base.size;
         if (growable)
            *growable = kbo->growable;
         if (len > kbo->gpu_va + kbo->base.size - va) {
            ret = -4; /* starts inside, ends past the BO */
         } else {
            ret = 0;
            if (out) {
               if (!kbo->growable && kbo->cpu_ptr)
                  memcpy(out, (const uint8_t *)kbo->cpu_ptr +
                                 (va - kbo->gpu_va), len);
               else
                  ret = 1;
            }
         }
         simple_mtx_unlock(&kbase_diag_lock);
         return ret;
      }
   }
   list_for_each_entry(struct kbase_quar_bo, q, &kbase_quar_list, link) {
      if (va >= q->gpu_va && va < q->gpu_va + q->size) {
         ret = -1;
         break;
      }
   }
   simple_mtx_unlock(&kbase_diag_lock);
   return ret;
}

void
kbase_kmod_describe_va(uint64_t va, char *buf, size_t size)
{
   if (!va) {
      snprintf(buf, size, "null");
      return;
   }
   if (!kbase_diag_tracking()) {
      snprintf(buf, size, "BO tracking off");
      return;
   }

   uint64_t now = os_time_get_nano();
   simple_mtx_lock(&kbase_diag_lock);
   list_for_each_entry(struct kbase_kmod_bo, kbo, &kbase_diag_list,
                       diag_link) {
      if (va >= kbo->gpu_va && va < kbo->gpu_va + kbo->base.size) {
         char extra[64] = "";
         /* PATCH 0077: for a grow-on-fault region, how much of it the
          * kernel has backed: an address above that needs a page fault
          * that can fail under memory pressure. */
         if (kbo->growable)
            snprintf(extra, sizeof(extra), " growable, backed 0x%" PRIx64,
                     kbase_bo_query_commit(kbo->base.dev->fd, kbo->gpu_va));
         snprintf(buf, size, "live BO 0x%" PRIx64 " +0x%" PRIx64
                  " offset 0x%" PRIx64 " flags 0x%x%s", kbo->gpu_va,
                  kbo->base.size, va - kbo->gpu_va, kbo->base.flags, extra);
         simple_mtx_unlock(&kbase_diag_lock);
         return;
      }
   }
   list_for_each_entry(struct kbase_quar_bo, q, &kbase_quar_list, link) {
      if (va >= q->gpu_va && va < q->gpu_va + q->size) {
         snprintf(buf, size, "FREED BO 0x%" PRIx64 " +0x%" PRIx64
                  " flags 0x%x, freed %" PRIu64 " ms ago", q->gpu_va, q->size,
                  q->flags, (now - q->freed_ns) / 1000000);
         simple_mtx_unlock(&kbase_diag_lock);
         return;
      }
   }
   /* Nearest live BO below: tells an overrun apart from a wild pointer. */
   uint64_t best_end = 0, best_va = 0;
   list_for_each_entry(struct kbase_kmod_bo, kbo, &kbase_diag_list,
                       diag_link) {
      uint64_t end = kbo->gpu_va + kbo->base.size;
      if (end <= va && end > best_end) {
         best_end = end;
         best_va = kbo->gpu_va;
      }
   }
   simple_mtx_unlock(&kbase_diag_lock);
   if (best_end)
      snprintf(buf, size, "not in any tracked BO (nearest below: BO 0x%"
               PRIx64 ", ends 0x%" PRIx64 " bytes before)", best_va,
               va - best_end);
   else
      snprintf(buf, size, "not in any tracked BO (none below)");
}

static uint64_t kbase_bo_query_commit(int fd, uint64_t gpu_va);

void
kbase_kmod_mem_stats(struct kbase_kmod_mem_stats *out)
{
   out->live_bos = p_atomic_read(&kbase_mem_stats.live_bos);
   out->live_bytes = p_atomic_read(&kbase_mem_stats.live_bytes);
   out->commit_bytes = p_atomic_read(&kbase_mem_stats.commit_bytes);
   out->growable_bos = p_atomic_read(&kbase_mem_stats.growable_bos);
   out->allocs = p_atomic_read(&kbase_mem_stats.allocs);
   out->frees = p_atomic_read(&kbase_mem_stats.frees);

   out->growable_commit_bytes = 0;
   out->lazy_bos = 0;
   out->lazy_va_bytes = 0;
   out->lazy_commit_bytes = 0;
   simple_mtx_lock(&kbase_grow_lock);
   list_for_each_entry(struct kbase_kmod_bo, kbo, &kbase_grow_list,
                       grow_link) {
      uint64_t c = kbase_bo_query_commit(kbo->base.dev->fd, kbo->gpu_va);
      out->growable_commit_bytes += c;
      if (kbo->base.flags & PAN_KMOD_BO_FLAG_LAZY_COMMIT) {
         out->lazy_bos++;
         out->lazy_va_bytes += kbo->base.size;
         out->lazy_commit_bytes += c;
      }
   }
   simple_mtx_unlock(&kbase_grow_lock);
}

static uint64_t
kbase_bo_query_commit(int fd, uint64_t gpu_va)
{
   union kbase_ioctl_mem_query q = {
      .in = {
         .gpu_addr = gpu_va,
         .query = KBASE_MEM_QUERY_COMMIT_SIZE,
      },
   };

   if (ioctl(fd, KBASE_IOCTL_MEM_QUERY, &q))
      return 0;

   return q.out.value * 4096;
}

uint64_t
kbase_kmod_bo_commit_bytes(struct pan_kmod_bo *bo)
{
   struct kbase_kmod_bo *kbase_bo =
      container_of(bo, struct kbase_kmod_bo, base);

   return kbase_bo_query_commit(bo->dev->fd, kbase_bo->gpu_va);
}

static void
kbase_mem_stats_add(uint64_t size, uint64_t commit, bool growable, int sign)
{
   if (sign > 0) {
      p_atomic_inc(&kbase_mem_stats.live_bos);
      p_atomic_add(&kbase_mem_stats.live_bytes, size);
      p_atomic_add(&kbase_mem_stats.commit_bytes, commit);
      if (growable)
         p_atomic_inc(&kbase_mem_stats.growable_bos);
      p_atomic_inc(&kbase_mem_stats.allocs);
   } else {
      p_atomic_dec(&kbase_mem_stats.live_bos);
      p_atomic_add(&kbase_mem_stats.live_bytes, -size);
      p_atomic_add(&kbase_mem_stats.commit_bytes, -commit);
      if (growable)
         p_atomic_dec(&kbase_mem_stats.growable_bos);
      p_atomic_inc(&kbase_mem_stats.frees);
   }
}

static struct pan_kmod_bo *
kbase_kmod_bo_alloc_dmabuf(struct pan_kmod_dev *dev, uint64_t size,
                           uint32_t kmod_flags)
{
   struct kbase_kmod_dev *kbase_dev =
      container_of(dev, struct kbase_kmod_dev, base);
   const uint64_t page_size = 4096;
   int heap_fd = kmod_flags & PAN_KMOD_BO_FLAG_WB_MMAP
                    ? kbase_dev->dma_heap_cached_fd
                    : kbase_dev->dma_heap_fd;
   if (heap_fd < 0) {
      errno = ENOTSUP;
      return NULL;
   }
   struct dma_heap_allocation_data alloc = {
      .len = ALIGN_POT(size, page_size),
      .fd_flags = O_RDWR | O_CLOEXEC,
   };

   if (ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &alloc)) {
      mesa_loge("kbase: DMA_HEAP_IOCTL_ALLOC failed: %s", strerror(errno));
      return NULL;
   }

   struct pan_kmod_bo *bo = kbase_kmod_import_dmabuf(
      dev, NULL, alloc.fd, alloc.len, kmod_flags, false);
   close(alloc.fd);
   return bo;
}

static struct pan_kmod_bo *
kbase_kmod_bo_alloc(struct pan_kmod_dev *dev,
                    struct pan_kmod_vm *exclusive_vm, uint64_t size,
                    uint32_t kmod_flags)
{
   struct kbase_kmod_dev *kbase_dev =
      container_of(dev, struct kbase_kmod_dev, base);

   if (!exclusive_vm &&
       (kbase_dev->dma_heap_fd >= 0 ||
        (!kbase_dev->is_csf && pan_arch(dev->props.gpu_id) == 9)) &&
       !(kmod_flags & (PAN_KMOD_BO_FLAG_EXECUTABLE |
                       PAN_KMOD_BO_FLAG_ALLOC_ON_FAULT |
                       PAN_KMOD_BO_FLAG_CSF_EVENT)))
   {
      struct pan_kmod_bo *dbo = kbase_kmod_bo_alloc_dmabuf(dev, size, kmod_flags);
      kbase_diag_track(dbo);
      return dbo;
   }

   const uint64_t page_size = 4096;
   uint64_t va_pages = (size + page_size - 1) / page_size;

   struct kbase_kmod_bo *kbase_bo =
      pan_kmod_dev_alloc(dev, sizeof(*kbase_bo));
   if (!kbase_bo) {
      mesa_loge("kbase: failed to allocate kbase_kmod_bo");
      return NULL;
   }
   kbase_bo->dmabuf_fd = -1;
   kbase_bo->owns_cpu_mapping = true;

   uint64_t commit_pages = va_pages;
   uint64_t extension = 0;
   uint64_t alloc_flags = to_kbase_mem_flags(kmod_flags);
   uint64_t alloc_gpu_va;

   if (kmod_flags & (PAN_KMOD_BO_FLAG_ALLOC_ON_FAULT |
                     PAN_KMOD_BO_FLAG_LAZY_COMMIT)) {
      /* Growable region: nothing committed up-front, grown in 2 MB
       * increments on GPU page fault (matches panfork's heap setup). */
      commit_pages = 0;
      extension = MIN2((2 * 1024 * 1024) / page_size, va_pages);
   }

   const uint64_t tiler_align_top = UINT64_C(1) << 20;
   if (kmod_flags & PAN_KMOD_BO_FLAG_TILER_HEAP) {
      if (kbase_dev->is_csf || pan_arch(dev->props.gpu_id) != 9 ||
          !(kmod_flags & PAN_KMOD_BO_FLAG_ALLOC_ON_FAULT) ||
          size < PAN_KMOD_TILER_HEAP_CHUNK_SIZE) {
         errno = EINVAL;
         goto err_free_bo;
      }
      extension = PAN_KMOD_TILER_HEAP_CHUNK_SIZE / page_size;
      commit_pages = extension;
      alloc_flags |= tiler_align_top;
   }

   if (kbase_dev->is_csf &&
       pan_kmod_driver_version_at_least(&dev->driver, 1, 9)) {
      /* Match current Arm userspace on modern CSF kernels.  Besides keeping
       * the allocation ABI aligned with kbase, this leaves room for fixed-VA
       * and future allocation parameters without another backend split. */
      union kbase_ioctl_mem_alloc_ex req = {
         .in = {
            .va_pages = va_pages,
            .commit_pages = commit_pages,
            .extension = extension,
            .flags = alloc_flags,
         },
      };

      if (ioctl(dev->fd, KBASE_IOCTL_MEM_ALLOC_EX, &req)) {
         mesa_loge("kbase: KBASE_IOCTL_MEM_ALLOC_EX failed: %s",
                   strerror(errno));
         goto err_free_bo;
      }

      alloc_flags = req.out.flags;
      alloc_gpu_va = req.out.gpu_va;
   } else {
      union kbase_ioctl_mem_alloc req = {
         .in = {
            .va_pages = va_pages,
            .commit_pages = commit_pages,
            .extension = extension,
            .flags = alloc_flags,
         },
      };

      if (pan_v9_trace_enabled())
         mesa_logi("kbase: MEM_ALLOC req: va_pages=%llu commit_pages=%llu extension=%llu flags=0x%llx kmod_flags=0x%x", (unsigned long long)va_pages, (unsigned long long)commit_pages, (unsigned long long)extension, (unsigned long long)alloc_flags, kmod_flags);
      int ret = ioctl(dev->fd, KBASE_IOCTL_MEM_ALLOC, &req);
      if (ret && errno == EINVAL &&
          (kmod_flags & PAN_KMOD_BO_FLAG_TILER_HEAP)) {
         kmod_flags &= ~PAN_KMOD_BO_FLAG_TILER_HEAP;
         alloc_flags &= ~tiler_align_top;
         commit_pages = 0;
         req = (union kbase_ioctl_mem_alloc){
            .in = {
               .va_pages = va_pages,
               .commit_pages = commit_pages,
               .extension = extension,
               .flags = alloc_flags,
            },
         };
         ret = ioctl(dev->fd, KBASE_IOCTL_MEM_ALLOC, &req);
      }
      if (ret) {
         mesa_loge("kbase: KBASE_IOCTL_MEM_ALLOC failed: %s (%llu pages, "
                   "flags 0x%llx%s)", strerror(errno),
                   (unsigned long long)va_pages,
                   (unsigned long long)alloc_flags,
                   (alloc_flags & BASE_MEM_PROT_GPU_EX) ? ", executable" : "");
         goto err_free_bo;
      }

      alloc_flags = req.out.flags;
      alloc_gpu_va = req.out.gpu_va;
      if (!(alloc_flags & tiler_align_top))
         kmod_flags &= ~PAN_KMOD_BO_FLAG_TILER_HEAP;
   }

   kbase_bo->same_va = (alloc_flags & BASE_MEM_SAME_VA) != 0;

   /* Establish the CPU mapping right away:
    *  - for SAME_VA regions out.gpu_va is a cookie, and this mmap() is what
    *    actually creates the region mapping — the returned CPU address IS
    *    the GPU VA;
    *  - for EXEC_VA-zone regions out.gpu_va is already a real GPU VA that
    *    doubles as the mmap offset.
    * The mapping is kept for the whole BO lifetime (see bo_mmap/bo_munmap).
    */
   void *cpu_ptr = mmap(NULL, va_pages * page_size, PROT_READ | PROT_WRITE,
                        MAP_SHARED, dev->fd, alloc_gpu_va);
   if (cpu_ptr == MAP_FAILED) {
      mesa_loge("kbase: mmap of BO (cookie/VA 0x%" PRIx64 ", size %" PRIu64
                ") failed: %s", alloc_gpu_va,
                va_pages * page_size, strerror(errno));

      /* MEM_FREE works on both real VAs and pending cookies. */
      struct kbase_ioctl_mem_free free_req = { .gpu_addr = alloc_gpu_va };
      ioctl(dev->fd, KBASE_IOCTL_MEM_FREE, &free_req);
      goto err_free_bo;
   }

   kbase_bo->cpu_ptr = cpu_ptr;
   kbase_bo->gpu_mapping = cpu_ptr;
   kbase_bo->gpu_va = kbase_bo->same_va ? (uintptr_t)cpu_ptr : alloc_gpu_va;

   /* Allocate a unique u32 handle for the pan_kmod handle_to_bo table. */
   uint32_t handle = p_atomic_inc_return(&kbase_dev->next_handle);

   pan_kmod_bo_init(&kbase_bo->base, dev, exclusive_vm,
                    va_pages * page_size, kmod_flags, handle);
   kbase_bo->stats_counted = true;
   kbase_bo->initial_commit = commit_pages * page_size;
   kbase_bo->growable = extension != 0;
   kbase_mem_stats_add(va_pages * page_size, kbase_bo->initial_commit,
                       kbase_bo->growable, 1);
   if (kbase_bo->growable) {
      simple_mtx_lock(&kbase_grow_lock);
      list_addtail(&kbase_bo->grow_link, &kbase_grow_list);
      simple_mtx_unlock(&kbase_grow_lock);
   }
   kbase_diag_track(&kbase_bo->base);
   return &kbase_bo->base;

err_free_bo:
   pan_kmod_dev_free(dev, kbase_bo);
   return NULL;
}

static void
kbase_kmod_bo_free(struct pan_kmod_bo *bo)
{
   struct kbase_kmod_bo *kbase_bo =
      container_of(bo, struct kbase_kmod_bo, base);

   /* kbase jobs hold no reference to their memory (the panfrost DRM driver
    * keeps a job's BOs alive until it completes): don't free under the GPU.
    * A BO a submission still uses is released later, when that submission
    * completed (kbase_jm_reap_deferred) -- waiting here made every
    * eglSwapBuffers wait for the whole frame: Android's EGL drops its import
    * of the window buffer the frame just rendered right after queueBuffer.
    * The P0 hold and the diagnostic free delay keep the old wait. */
   struct kbase_kmod_dev *kdev =
      container_of(bo->dev, struct kbase_kmod_dev, base);
   struct kbase_kmod_jm *k = kdev->jm;
   uint64_t busy = p_atomic_read(&kbase_bo->jm_read_seqno);
   const bool defer = busy && k && p_atomic_read(&kdev->quar_hold) == 0 &&
                      !(kbase_diag_tracking() && kbase_free_delay_ns) &&
                      busy > p_atomic_read(&k->completed_seqno);
   if (!defer && busy &&
       kbase_kmod_jm_wait(bo->dev, busy, OS_TIMEOUT_INFINITE))
      mesa_loge("kbase: freeing a BO whose submission %" PRIu64
                " did not complete", busy);

   pan_kmod_bo_cleanup(bo);

   if (kbase_bo->growable) {
      simple_mtx_lock(&kbase_grow_lock);
      list_del(&kbase_bo->grow_link);
      simple_mtx_unlock(&kbase_grow_lock);
   }

   if (kbase_bo->stats_counted)
      kbase_mem_stats_add(bo->size, kbase_bo->initial_commit,
                          kbase_bo->growable, -1);

   if (kbase_bo->diag_tracked) {
      simple_mtx_lock(&kbase_diag_lock);
      list_del(&kbase_bo->diag_link);
      simple_mtx_unlock(&kbase_diag_lock);
   }

   if (defer) {
      struct kbase_quar_bo *q = calloc(1, sizeof(*q));
      struct kbase_jm_deferred *d = calloc(1, sizeof(*d));
      if (q && d) {
         q->gpu_va = kbase_bo->gpu_va;
         q->size = bo->size;
         q->freed_ns = os_time_get_nano();
         q->cpu_ptr = kbase_bo->cpu_ptr;
         q->gpu_mapping = kbase_bo->gpu_mapping;
         q->same_va = kbase_bo->same_va;
         q->owns_cpu_mapping = kbase_bo->owns_cpu_mapping;
         q->dmabuf_fd = kbase_bo->dmabuf_fd;
         q->fd = bo->dev->fd;
         q->flags = bo->flags;
         d->seqno = busy;
         d->q = q;
         mtx_lock(&k->mtx);
         list_addtail(&d->link, &k->deferred);
         mtx_unlock(&k->mtx);
         pan_kmod_dev_free(bo->dev, kbase_bo);
         kbase_jm_reap_deferred(k);
         return;
      }
      free(q);
      free(d);
      /* No memory: fall back to waiting. */
      if (kbase_kmod_jm_wait(bo->dev, busy, OS_TIMEOUT_INFINITE))
         mesa_loge("kbase: freeing a BO whose submission %" PRIu64
                   " did not complete", busy);
   }

   const bool held = p_atomic_read(&kdev->quar_hold) > 0;
   if (held || (kbase_diag_tracking() && kbase_free_delay_ns)) {
      struct kbase_quar_bo *q = calloc(1, sizeof(*q));
      if (q) {
         q->gpu_va = kbase_bo->gpu_va;
         q->size = bo->size;
         q->freed_ns = os_time_get_nano();
         q->cpu_ptr = kbase_bo->cpu_ptr;
         q->gpu_mapping = kbase_bo->gpu_mapping;
         q->same_va = kbase_bo->same_va;
         q->owns_cpu_mapping = kbase_bo->owns_cpu_mapping;
         q->dmabuf_fd = kbase_bo->dmabuf_fd;
         q->fd = bo->dev->fd;
         q->flags = bo->flags;
         q->held = held;
         simple_mtx_lock(&kbase_diag_lock);
         list_addtail(&q->link, &kbase_quar_list);
         simple_mtx_unlock(&kbase_diag_lock);
         pan_kmod_dev_free(bo->dev, kbase_bo);
         kbase_quar_reap(-1, false);
         return;
      }
   }

   /* For SAME_VA regions, munmap() alone tears the whole region down
    * (free-on-close); a MEM_FREE afterwards would hit a stale VA.  For
    * zone regions (EXEC_VA), munmap() only drops the CPU mapping and the
    * region must be freed explicitly. */
   if (kbase_bo->owns_cpu_mapping && kbase_bo->cpu_ptr &&
       kbase_bo->cpu_ptr != kbase_bo->gpu_mapping)
      munmap(kbase_bo->cpu_ptr, bo->size);

   if (kbase_bo->gpu_mapping)
      munmap(kbase_bo->gpu_mapping, bo->size);

   if (!kbase_bo->same_va) {
      struct kbase_ioctl_mem_free req = { .gpu_addr = kbase_bo->gpu_va };
      if (ioctl(bo->dev->fd, KBASE_IOCTL_MEM_FREE, &req))
         mesa_loge("kbase: KBASE_IOCTL_MEM_FREE failed: %s", strerror(errno));
   }

   if (kbase_bo->dmabuf_fd >= 0)
      close(kbase_bo->dmabuf_fd);

   pan_kmod_dev_free(bo->dev, kbase_bo);
}
static struct pan_kmod_bo *
kbase_kmod_bo_import_fd(struct pan_kmod_dev *dev, int fd, uint64_t size)
{
   struct pan_kmod_bo *bo = kbase_kmod_import_dmabuf(dev, NULL, fd, size, 0,
                                                     true);
   kbase_diag_track(bo);
   return bo;
}

static int
kbase_kmod_bo_export_fd(struct pan_kmod_bo *bo)
{
   struct kbase_kmod_bo *kbase_bo =
      container_of(bo, struct kbase_kmod_bo, base);

   if (kbase_bo->dmabuf_fd < 0) {
      errno = ENOSYS;
      return -1;
   }

   return fcntl(kbase_bo->dmabuf_fd, F_DUPFD_CLOEXEC, 3);
}
/* Return the CPU mapping established at allocation time.  A SAME_VA region
 * has exactly one CPU mapping (its address is the GPU VA), so we cannot
 * honor requests for a caller-chosen address. */
static void *
kbase_kmod_bo_mmap(struct pan_kmod_bo *bo, UNUSED int prot, UNUSED int flags,
                   void *host_addr)
{
   struct kbase_kmod_bo *kbase_bo =
      container_of(bo, struct kbase_kmod_bo, base);

   if (host_addr != NULL && host_addr != kbase_bo->cpu_ptr) {
      mesa_loge("kbase: mapping a BO at a caller-chosen address is not "
                "supported (SAME_VA)");
      errno = ENOTSUP;
      return MAP_FAILED;
   }

   if (!kbase_bo->cpu_ptr) {
      errno = EINVAL;
      return MAP_FAILED;
   }

   /* A CPU access to a page of a grow-on-fault region that has no backing
    * is fatal (SIGBUS): back all of a LAZY_COMMIT buffer before the CPU
    * gets the pointer. */
   if ((bo->flags & PAN_KMOD_BO_FLAG_LAZY_COMMIT) &&
       !p_atomic_read(&kbase_bo->fully_committed)) {
      struct kbase_ioctl_mem_commit commit = {
         .gpu_addr = kbase_bo->gpu_va,
         .pages = bo->size / 4096,
      };
      if (ioctl(bo->dev->fd, KBASE_IOCTL_MEM_COMMIT, &commit)) {
         mesa_loge("kbase: KBASE_IOCTL_MEM_COMMIT of %" PRIu64 " pages "
                   "failed: %s", (uint64_t)commit.pages, strerror(errno));
         errno = ENOMEM;
         return MAP_FAILED;
      }
      p_atomic_set(&kbase_bo->fully_committed, true);
   }

   return kbase_bo->cpu_ptr;
}

/* The mapping belongs to the BO and lives until bo_free: unmapping a
 * SAME_VA region would free its GPU mapping too. */
static int
kbase_kmod_bo_munmap(UNUSED struct pan_kmod_bo *bo, UNUSED void *host_addr,
                     UNUSED size_t size)
{
   return 0;
}

/* kbase has no per-BO fences. Drivers that submit through kbase_kmod_jm
 * record which submission last used a BO (kbase_kmod_jm_bo_use), and this
 * waits for it: for a CPU read only the last writer, otherwise any use. A BO
 * no such submission used (seqno 0) is idle as far as we know -- PanVK, which
 * still has its own queue, never sets them, so it keeps the old behaviour.
 * Other processes' use of shared buffers is synchronised with sync_files. */
static bool
kbase_kmod_bo_wait(struct pan_kmod_bo *bo, int64_t timeout_ns,
                   bool for_read_only_access)
{
   struct kbase_kmod_bo *kbase_bo =
      container_of(bo, struct kbase_kmod_bo, base);
   uint64_t seqno = for_read_only_access
                       ? p_atomic_read(&kbase_bo->jm_write_seqno)
                       : p_atomic_read(&kbase_bo->jm_read_seqno);
   if (!seqno ||
       container_of(bo->dev, struct kbase_kmod_dev, base)->ctrl_no_bo_wait)
      return true;

   uint64_t abs = timeout_ns == 0 ? 0
                  : timeout_ns < 0 || timeout_ns == INT64_MAX
                     ? OS_TIMEOUT_INFINITE
                     : os_time_get_absolute_timeout(timeout_ns);
   return kbase_kmod_jm_wait(bo->dev, seqno, abs) == 0;
}

static int
kbase_kmod_flush_bo_map_syncs(struct pan_kmod_dev *dev)
{
   util_dynarray_foreach(&dev->pending_bo_syncs.array,
                         struct pan_kmod_deferred_bo_sync, sync) {
      struct kbase_kmod_bo *kbase_bo =
         container_of(sync->bo, struct kbase_kmod_bo, base);

      struct kbase_ioctl_mem_sync req = {
         .handle = kbase_bo->gpu_va,
         .user_addr = (uintptr_t)kbase_bo->cpu_ptr + sync->start,
         .size = sync->size,
         .type = sync->type == PAN_KMOD_BO_SYNC_CPU_CACHE_FLUSH
                    ? BASE_SYNCSET_OP_MSYNC
                    : BASE_SYNCSET_OP_CSYNC,
      };

      if (pan_kmod_ioctl(dev->fd, KBASE_IOCTL_MEM_SYNC, &req)) {
         mesa_loge("kbase: KBASE_IOCTL_MEM_SYNC failed: %s", strerror(errno));
         return -1;
      }
   }

   return 0;
}

/* Eviction hints — kbase does not expose a madvise ioctl in the userspace
 * API so these are no-ops. */
static void
kbase_kmod_bo_make_evictable(UNUSED struct pan_kmod_bo *bo)
{
}

static bool
kbase_kmod_bo_make_unevictable(UNUSED struct pan_kmod_bo *bo)
{
   return true;
}

/* -------------------------------------------------------------------------
 * VM (GPU address space) management
 *
 * kbase provides exactly one GPU address space per context and assigns all
 * VAs itself (SAME_VA: the CPU mapping address; EXEC_VA: kernel-chosen).
 * There is no kernel object to create/destroy, so the VM is pure
 * bookkeeping:
 *
 * vm_bind MAP: reports the GPU VA already assigned at allocation time.
 * vm_bind UNMAP: no-op; the unmap happens when the BO is freed.
 * ---------------------------------------------------------------------- */

static struct pan_kmod_vm *
kbase_kmod_vm_create(struct pan_kmod_dev *dev, uint32_t flags,
                     uint64_t va_start, uint64_t va_range)
{
   struct kbase_kmod_vm *kbase_vm =
      pan_kmod_dev_alloc(dev, sizeof(*kbase_vm));
   if (!kbase_vm) {
      mesa_loge("kbase: failed to allocate kbase_kmod_vm");
      return NULL;
   }

   pan_kmod_vm_init(&kbase_vm->base, dev, 0 /* no kernel handle */, flags);
   return &kbase_vm->base;
}

static void
kbase_kmod_vm_destroy(struct pan_kmod_vm *vm)
{
   struct kbase_kmod_vm *kbase_vm =
      container_of(vm, struct kbase_kmod_vm, base);

   pan_kmod_dev_free(vm->dev, kbase_vm);
}

static int
kbase_kmod_vm_bind(struct pan_kmod_vm *vm, enum pan_kmod_vm_op_mode mode,
                   struct pan_kmod_vm_op *ops, uint32_t op_count)
{
   if (mode == PAN_KMOD_VM_OP_MODE_ASYNC) {
      mesa_loge("kbase: PAN_KMOD_VM_OP_MODE_ASYNC not supported");
      return -1;
   }

   for (uint32_t i = 0; i < op_count; i++) {
      struct pan_kmod_vm_op *op = &ops[i];

      if (op->type == PAN_KMOD_VM_OP_TYPE_MAP) {
         struct kbase_kmod_bo *kbase_bo =
            container_of(op->map.bo, struct kbase_kmod_bo, base);
         uint64_t va = kbase_bo->gpu_va + op->map.bo_offset;

         if (op->va.start == PAN_KMOD_VM_MAP_AUTO_VA) {
            /* kbase assigned the VA at alloc time; report it back. */
            op->va.start = va;
         } else if (op->va.start != va) {
            /* Mapping at a caller-chosen address is impossible in kbase
             * (no vm_bind equivalent).  Fail loudly rather than letting
             * the caller use a VA the GPU doesn't know about. */
            mesa_loge("kbase: cannot map BO at explicit VA 0x%" PRIx64
                      " (kbase-assigned VA is 0x%" PRIx64 ")",
                      op->va.start, va);
            return -1;
         }
      } else if (op->type == PAN_KMOD_VM_OP_TYPE_UNMAP) {
         /* Unmap happens automatically when the BO is freed. */
      } else if (op->type == PAN_KMOD_VM_OP_TYPE_SYNC_ONLY) {
         /* No-op. */
      }
   }

   return 0;
}

static enum pan_kmod_vm_state
kbase_kmod_vm_query_state(struct pan_kmod_vm *vm)
{
   /* kbase does not expose a VM-fault query; assume usable. */
   return PAN_KMOD_VM_USABLE;
}

/* -------------------------------------------------------------------------
 * Timestamp
 * ---------------------------------------------------------------------- */

static uint64_t
kbase_kmod_query_timestamp(const struct pan_kmod_dev *dev)
{
   union kbase_ioctl_get_cpu_gpu_timeinfo req = {
      .in.request_flags = BASE_TIMEINFO_TIMESTAMP_FLAG,
   };

   if (ioctl(dev->fd, KBASE_IOCTL_GET_CPU_GPU_TIMEINFO, &req) == 0)
      return req.out.timestamp;

   return 0;
}

/* -------------------------------------------------------------------------
 * BO labelling (not available in the kbase uAPI, silently ignored)
 * ---------------------------------------------------------------------- */

static void
kbase_kmod_bo_set_label(UNUSED struct pan_kmod_dev *dev,
                        UNUSED struct pan_kmod_bo *bo,
                        UNUSED const char *label)
{
}

/* -------------------------------------------------------------------------
 * ops vtable
 * ---------------------------------------------------------------------- */

const struct pan_kmod_ops kbase_kmod_ops = {
   .dev_create             = kbase_kmod_dev_create,
   .dev_destroy            = kbase_kmod_dev_destroy,
   .dev_query_user_va_range = kbase_kmod_dev_query_user_va_range,
   .bo_alloc               = kbase_kmod_bo_alloc,
   .bo_free                = kbase_kmod_bo_free,
   .bo_import_fd           = kbase_kmod_bo_import_fd,
   .bo_export_fd           = kbase_kmod_bo_export_fd,
   .bo_mmap                = kbase_kmod_bo_mmap,
   .bo_munmap              = kbase_kmod_bo_munmap,
   .flush_bo_map_syncs     = kbase_kmod_flush_bo_map_syncs,
   .bo_wait                = kbase_kmod_bo_wait,
   .bo_make_evictable      = kbase_kmod_bo_make_evictable,
   .bo_make_unevictable    = kbase_kmod_bo_make_unevictable,
   .vm_create              = kbase_kmod_vm_create,
   .vm_destroy             = kbase_kmod_vm_destroy,
   .vm_bind                = kbase_kmod_vm_bind,
   .vm_query_state         = kbase_kmod_vm_query_state,
   .query_timestamp        = kbase_kmod_query_timestamp,
   .bo_set_label           = kbase_kmod_bo_set_label,
};
