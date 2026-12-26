/*
 * Copyright 2025 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#include <stdatomic.h>
#include <stdint.h>
#include "compiler/libcl/libcl.h"
#include "genxml/gen_macros.h"

#pragma once

#if (PAN_ARCH == 6 || PAN_ARCH == 7)
/* Keep in sync with panvk_varying_buf_id */
enum panlib_varying_buf_id {
   PANLIB_VARY_BUF_GENERAL,
   PANLIB_VARY_BUF_POSITION,
   PANLIB_VARY_BUF_PSIZ,

   /* Keep last */
   PANLIB_VARY_BUF_MAX,
};

struct libpan_draw_helper_index_min_max_result {
    uint32_t min;
    uint32_t max;
};

struct libpan_draw_helper_attrib_buf_info {
    uint32_t divisor;
    uint32_t stride;
    bool per_instance;
};

struct libpan_draw_helper_attrib_info {
    uint32_t base_offset;

    /* When the attribute is per instance, the stride otherwise 0 */
    uint32_t stride;
};
#endif

#if defined(__OPENCL_VERSION__) && PAN_ARCH == 9
/* Instance-rate vertex attributes start fetching at firstInstance. The CPU
 * folds base_instance * stride into each such descriptor's Offset when it knows
 * firstInstance (emit_vs_attrib, same scheme as the CSF path); for an indirect
 * draw it only had the placeholder 0, so the helper adds the real value here.
 * Offset is the plain int32 at word 2 of the Attribute descriptor (v9.xml,
 * "Offset" start 2:0 size 32). The words are written directly rather than via
 * pan_pack because word 4 of the same descriptor carries two overlapping field
 * definitions. Descriptors are PANVK_DESCRIPTOR_SIZE = 32 bytes apart, and the
 * driver set holding them is allocated per draw, so the add cannot accumulate
 * across draws. */
static inline void
panlib_v9_patch_instance_attribs(global uint8_t *vs_attribs, uint32_t mask,
                                 global uint32_t *strides, uint32_t first_instance)
{
   if (!vs_attribs || !mask || !first_instance)
      return;
   for (uint32_t i = 0; i < 16; i++) {
      if (!(mask & (1u << i)))
         continue;
      global int32_t *offset = (global int32_t *)(vs_attribs + i * 32 + 8);
      *offset += (int32_t)(first_instance * strides[i]);
   }
}
#endif
