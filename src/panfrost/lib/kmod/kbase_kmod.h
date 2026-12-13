/*
 * Copyright © 2026 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
extern "C" {
#endif

struct drm_panthor_csif_info;

struct pan_kmod_dev;
struct pan_kmod_bo;

/* ---- JM job submission (JM kbase only) ----------------------------------
 * One in-order queue per kbase context: every submission runs after the
 * previous one. Completion is tracked by seqno; fences are kbase sync_files.
 */
#define KBASE_KMOD_JM_MAX_JOBS 120

struct kbase_kmod_jm_job {
   uint64_t jc;       /* first job descriptor of a job chain */
   uint32_t core_req; /* BASE_JD_REQ_*: 0x16 vertex/tiler/compute, 0x01 fragment */
};

/* Submit `count` job chains, each after the previous one, after all earlier
 * submissions on the device, and after the sync_file wait_fd if >= 0 (the
 * fd is not consumed). count may be 0 with a wait_fd; with neither, *seqno
 * is the newest submission. Returns 0, or -errno (-ENODEV: not JM kbase). */
int kbase_kmod_jm_submit(struct pan_kmod_dev *dev,
                         const struct kbase_kmod_jm_job *jobs, unsigned count,
                         int wait_fd, uint64_t *seqno);

struct kbase_kmod_jm_bo_ref {
   struct pan_kmod_bo *bo;
   bool write;
};

/* jobs[0] (vertex/tiler/compute) and jobs[1] (fragment) of one batch whose
 * tiler context uses tiler heap `heap_slot` (0 or 1). The fragment chain runs
 * after every earlier submission, as with kbase_kmod_jm_submit(). The
 * vertex/tiler chain runs after the earlier submissions' vertex/tiler chains
 * and after the last submission that used the same heap (or any other kind
 * of submission), so it may overlap the fragment chain of the submissions in
 * between -- unless one of `refs` (the BOs that chain may touch) was written
 * by them, or is written here and was used by them: then it waits for all of
 * them. wait_fd (not consumed) gates both chains. */
int kbase_kmod_jm_submit_pipelined(struct pan_kmod_dev *dev,
                                   const struct kbase_kmod_jm_job jobs[2],
                                   int wait_fd, int heap_slot,
                                   const struct kbase_kmod_jm_bo_ref *refs,
                                   unsigned nr_refs, uint64_t *seqno);

/* Wait until submission `seqno` completed. abs_timeout_ns is CLOCK_MONOTONIC
 * (os_time_get_nano), OS_TIMEOUT_INFINITE waits forever, 0 only polls.
 * Returns 0, -ETIMEDOUT, or -EIO once the context is lost. */
int kbase_kmod_jm_wait(struct pan_kmod_dev *dev, uint64_t seqno,
                       uint64_t abs_timeout_ns);

/* Newest submitted seqno, 0 if none. */
uint64_t kbase_kmod_jm_last_seqno(struct pan_kmod_dev *dev);

/* *sync_file = a sync_file that signals when `seqno` completes (one
 * FENCE_TRIGGER per submission; later exports get a dup). If it already
 * completed: -1, or a signalled sync_file when always_fd. Returns 0/-errno. */
int kbase_kmod_jm_export_sync_file(struct pan_kmod_dev *dev, uint64_t seqno,
                                   bool always_fd, int *sync_file);

/* Record that submission `seqno` reads (or writes) `bo`: pan_kmod_bo_wait()
 * and freeing the BO then wait for it. */
void kbase_kmod_jm_bo_use(struct pan_kmod_bo *bo, uint64_t seqno, bool write);

/* CSF interface information for a kbase CSF device, presented in the
 * panthor uAPI layout so CSF-generic code can consume either backend.
 * Filled from KBASE_IOCTL_CS_GET_GLB_IFACE at device-create time.
 * Only valid for CSF (arch >= 10) kbase devices.
 */
const struct drm_panthor_csif_info *
kbase_kmod_get_csif_props(const struct pan_kmod_dev *dev);

/* Current LATEST_FLUSH value from the CSF USER register page (the kbase
 * equivalent of panthor_kmod_get_flush_id()). */
uint32_t kbase_kmod_get_flush_id(const struct pan_kmod_dev *dev);

/* True when this kbase context can allocate dma-bufs for sharing with WSI. */
bool kbase_kmod_supports_dmabuf(const struct pan_kmod_dev *dev);

/* CSF queue group / queue / tiler heap primitives (CSF only).
 *
 * A queue is a ring buffer in a GPU BO: bind it to a group at a CS index,
 * mmap the returned USER_IO pages (doorbell / input / output), write CS
 * instructions into the ring, publish the new insert offset in the input
 * page and kick.  Progress is visible through CS_EXTRACT / CS_ACTIVE in
 * the output page.
 */
int kbase_kmod_csf_group_create(struct pan_kmod_dev *dev,
                                uint32_t cs_queue_count,
                                uint32_t *group_handle);
void kbase_kmod_csf_group_destroy(struct pan_kmod_dev *dev,
                                  uint32_t group_handle);

/* Registers and binds the ring buffer at ringbuf_va; returns the mmap()ed
 * USER_IO pages (BASEP_QUEUE_NR_MMAP_USER_PAGES) or NULL on failure. */
void *kbase_kmod_csf_queue_bind(struct pan_kmod_dev *dev,
                                uint32_t group_handle, uint32_t csi_index,
                                uint64_t ringbuf_va, uint32_t ringbuf_size);
void kbase_kmod_csf_queue_term(struct pan_kmod_dev *dev, uint64_t ringbuf_va,
                               void *user_io);
int kbase_kmod_csf_queue_kick(struct pan_kmod_dev *dev, uint64_t ringbuf_va);

/* Block (up to timeout_ns) until the kernel has a CSF notification, then
 * consume one notification with read().  Lets the kernel event/OOM/
 * scheduler path make progress while userspace waits for completion.
 * Returns 0 on success (event consumed or timeout), -1 on error. */
int kbase_kmod_csf_wait_event(struct pan_kmod_dev *dev, int64_t timeout_ns);

/* Wait for a 64-bit CSF event object to become greater than target_minus_one
 * using a kernel CPU queue and a sync_file fence.  The event address must
 * refer to a 16-byte-aligned BASE_MEM_CSF_EVENT allocation.  Returns 1 when
 * satisfied, 0 on timeout, and -1 when the path is unavailable so callers can
 * retain their notification/read fallback. */
int kbase_kmod_csf_wait_cqs64(struct pan_kmod_dev *dev, uint64_t addr,
                              uint64_t target_minus_one,
                              int64_t timeout_ns);

/* Report whether this kbase context has seen a queue-group error.  The error
 * state is latched while completion waits consume the notification stream. */
bool kbase_kmod_csf_has_error(const struct pan_kmod_dev *dev);

/* Process-wide counters of the BOs this backend allocated (PANVK_MEM_PROF). */
struct kbase_kmod_mem_stats {
   uint64_t live_bos;
   uint64_t live_bytes;    /* GPU VA size of live BOs */
   uint64_t commit_bytes;  /* pages committed at allocation */
   uint64_t growable_bos;  /* grow-on-fault regions (committed on demand) */
   uint64_t allocs, frees; /* totals since start */
   uint64_t growable_commit_bytes; /* committed now, all growable BOs */
   uint64_t lazy_bos, lazy_va_bytes, lazy_commit_bytes; /* LAZY_COMMIT */
};

void kbase_kmod_mem_stats(struct kbase_kmod_mem_stats *out);

struct pan_kmod_bo;
/* Committed (physically backed) bytes of a BO, 0 if unknown. */
uint64_t kbase_kmod_bo_commit_bytes(struct pan_kmod_bo *bo);

/* PATCH: names what a GPU address belongs to (live BO, quarantined freed
 * BO, nothing) when PANVK_FAULT_REPORT or PANVK_DBG_FREE_DELAY_MS is set. */
void kbase_kmod_describe_va(uint64_t va, char *buf, size_t size);

/* P0 (FourFectVK T06/T08). A JM queue that has seen a failure holds the
 * quarantine: every BO freed meanwhile stays mapped on the GPU instead of
 * going back to kbase. Once the queue has proven the GPU is done with the
 * failed work (every in-flight atom reported and a barrier job completed
 * after any reset), it releases: the held BOs are freed and later frees go
 * straight back. Device destroy frees whatever is still held. */
void kbase_kmod_quarantine_hold(struct pan_kmod_dev *dev);
unsigned kbase_kmod_quarantine_release(struct pan_kmod_dev *dev,
                                       uint64_t *bytes_out);
int kbase_kmod_va_check(uint64_t va, uint64_t len, void *out, bool *growable,
                        uint64_t *bo_va, uint64_t *bo_size);

int kbase_kmod_csf_tiler_heap_create(struct pan_kmod_dev *dev,
                                     uint32_t chunk_size,
                                     uint32_t initial_chunks,
                                     uint32_t max_chunks,
                                     uint32_t target_in_flight,
                                     uint32_t mem_group_id,
                                     uint64_t *heap_ctx_va,
                                     uint64_t *first_chunk_va);
void kbase_kmod_csf_tiler_heap_destroy(struct pan_kmod_dev *dev,
                                       uint64_t heap_ctx_va);

/* Map a (GPU-cached, SAME_VA) BO `nents` times back-to-back at a single
 * VA using KBASE_IOCTL_MEM_ALIAS — the kbase substitute for mapping one
 * BO at several chosen addresses (used for wraparound ring buffers).
 * The kernel picks the address (kbase rejects address hints); the
 * mapping is guaranteed not to cross a 4G boundary.  Returns the base VA
 * of the repeated mapping (CPU == GPU), or 0 on failure.  Release with
 * kbase_kmod_alias_destroy(). */
uint64_t kbase_kmod_alias_create(struct pan_kmod_dev *dev, uint64_t bo_va,
                                 uint64_t size, uint32_t nents);
void kbase_kmod_alias_destroy(struct pan_kmod_dev *dev, uint64_t va,
                              uint64_t size, uint32_t nents);

#if defined(__cplusplus)
} // extern "C"
#endif
