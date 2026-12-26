/*
 * Copyright 2026 NoyszFourFect
 * SPDX-License-Identifier: MIT
 */

#include "compiler/libcl/libcl.h"
#include "genxml/gen_macros.h"
#include "poly/geometry.h"
#include "draw_helper.h"
#include "geometry_helper.h"
#include "xfb_helper.h"

#if PAN_ARCH == 9

/*
 * Transform feedback offset bookkeeping for the v9 Job Manager path.
 *
 * The XFB variant of the vertex shader reads the current byte offset of each
 * XFB buffer from a small array in GPU memory. CSF loads, adds and stores
 * those offsets with command stream instructions. The Job Manager has no such
 * instructions, so these single-invocation kernels are queued in the
 * vertex/tiler/compute chain instead. Bit i of the mask selects buffer i.
 */

KERNEL(1)
panlib_xfb_begin(global uint32_t *offsets, uint32_t mask,
                 global uint32_t *src0, global uint32_t *src1,
                 global uint32_t *src2, global uint32_t *src3)
{
   offsets[0] = (mask & 1) ? *src0 : 0;
   offsets[1] = (mask & 2) ? *src1 : 0;
   offsets[2] = (mask & 4) ? *src2 : 0;
   offsets[3] = (mask & 8) ? *src3 : 0;
}

KERNEL(1)
panlib_xfb_end(global uint32_t *offsets, uint32_t mask,
               global uint32_t *dst0, global uint32_t *dst1,
               global uint32_t *dst2, global uint32_t *dst3)
{
   if (mask & 1)
      *dst0 = offsets[0];
   if (mask & 2)
      *dst1 = offsets[1];
   if (mask & 4)
      *dst2 = offsets[2];
   if (mask & 8)
      *dst3 = offsets[3];
}

/* Input vertex of output vertex j, Vulkan spec order for independent
 * primitives (transformFeedbackPreservesProvokingVertex is false). */
static uint32_t
panlib_xfb_map_vertex(uint32_t topology, uint32_t j)
{
   switch (topology) {
   case PANLIB_XFB_LINE_STRIP:
      return j / 2 + j % 2;
   case PANLIB_XFB_TRIANGLE_STRIP: {
      /* Triangle i is i, i + (1 + i % 2), i + (2 - i % 2). */
      uint32_t i = j / 3, k = j % 3;
      return k == 0 ? i : (k == 1 ? i + 1 + (i & 1) : i + 2 - (i & 1));
   }
   case PANLIB_XFB_LINE_LIST_ADJ:
      /* Line i is 4i + 1, 4i + 2. */
      return (j / 2) * 4 + 1 + j % 2;
   case PANLIB_XFB_LINE_STRIP_ADJ:
      /* Line i is i + 1, i + 2. */
      return j / 2 + 1 + j % 2;
   case PANLIB_XFB_TRIANGLE_LIST_ADJ:
      /* Triangle i is 6i, 6i + 2, 6i + 4. */
      return (j / 3) * 6 + (j % 3) * 2;
   case PANLIB_XFB_TRIANGLE_STRIP_ADJ: {
      /* Triangle i is 2i, 2i + 2, 2i + 4 when i is even and
       * 2i + 2, 2i, 2i + 4 when i is odd. */
      uint32_t i = j / 3, k = j % 3;
      if (k == 2 || !(i & 1))
         return 2 * i + 2 * k;
      return 2 * i + (k == 0 ? 2 : 0);
   }
   default: {
      /* Triangle fan: triangle i is i + 1, i + 2, 0. */
      uint32_t i = j / 3, k = j % 3;
      return k == 2 ? 0 : i + 1 + k;
   }
   }
}

KERNEL(64)
panlib_xfb_expand(constant struct panlib_xfb_expand_params *p)
{
   uint32_t id = cl_global_id.x;
   if (id >= p->out_vertices * p->instances)
      return;

   uint32_t inst = id / p->out_vertices;
   uint32_t v = panlib_xfb_map_vertex(p->topology, id % p->out_vertices);
   global uint32_t *offsets = (global uint32_t *)p->offsets;

   for (uint32_t b = 0; b < 4; b++) {
      uint32_t stride = p->stride[b];
      if (!stride)
         continue;

      /* Whole primitives only, nothing past the bound range. */
      uint64_t prim_end =
         (uint64_t)(id / p->verts_per_prim + 1) * p->verts_per_prim * stride;
      if (offsets[b] + prim_end > p->size[b])
         continue;

      global uint32_t *src =
         (global uint32_t *)(p->src[b] +
                             (uint64_t)(inst * p->in_vertices + v) * stride);
      global uint32_t *dst =
         (global uint32_t *)(p->dst[b] + offsets[b] + (uint64_t)id * stride);

      for (uint32_t w = 0; w < stride / 4; w++)
         dst[w] = src[w];
   }
}

/* Primitive restart: every run of indices between two restarts is a strip, fan
 * or list of its own. Write the indices of all their primitives as one list, in
 * the order panlib_xfb_expand() captures them. The contents of the index buffer
 * are only known now, so the capture job gets its size from
 * panlib_xfb_draw_setup(). Serial, like panlib_unroll_restart(). */
static uint32_t
panlib_xfb_load_index(global struct panlib_xfb_draw_params *a, uint32_t i)
{
   /* Not indexed (indirect draws) */
   if (!a->index_size_B)
      return i;

   if (i >= a->index_range_el)
      return 0;

   switch (a->index_size_B) {
   case 1:
      return ((constant uint8_t *)a->index_buffer)[i];
   case 2:
      return ((constant uint16_t *)a->index_buffer)[i];
   default:
      return ((constant uint32_t *)a->index_buffer)[i];
   }
}

/* Vertices captured for n vertices of the topology */
static uint32_t
panlib_xfb_captured_vertices(int32_t topology, uint32_t vpp, uint32_t n)
{
   switch (topology) {
   case PANLIB_XFB_LINE_STRIP:
      return n >= 2 ? 2 * (n - 1) : 0;
   case PANLIB_XFB_TRIANGLE_STRIP:
   case PANLIB_XFB_TRIANGLE_FAN:
      return n >= 3 ? 3 * (n - 2) : 0;
   case PANLIB_XFB_LINE_LIST_ADJ:
      return n / 4 * 2;
   case PANLIB_XFB_LINE_STRIP_ADJ:
      return n >= 4 ? 2 * (n - 3) : 0;
   case PANLIB_XFB_TRIANGLE_LIST_ADJ:
      return n / 6 * 3;
   case PANLIB_XFB_TRIANGLE_STRIP_ADJ:
      return n >= 6 ? 3 * ((n - 4) / 2) : 0;
   default:
      return n / vpp * vpp;
   }
}

static void
panlib_xfb_unroll(global struct panlib_xfb_draw_params *a)
{
   global uint32_t *out = (global uint32_t *)a->out_indices;
   const uint32_t restart =
      a->index_size_B == 1   ? 0xff
      : a->index_size_B == 2 ? 0xffff
                             : 0xffffffff;
   uint32_t written = 0;

   for (uint32_t start = 0; start < a->index_count;) {
      uint32_t end = start;
      if (a->restart) {
         while (end < a->index_count &&
                panlib_xfb_load_index(a, end) != restart)
            end++;
      } else {
         end = a->index_count;
      }

      const uint32_t n = panlib_xfb_captured_vertices(
         a->topology, a->xfb.verts_per_prim, end - start);
      for (uint32_t j = 0; j < n; j++) {
         const uint32_t v =
            a->topology < 0 ? j : panlib_xfb_map_vertex(a->topology, j);
         out[written++] = panlib_xfb_load_index(a, start + v);
      }

      start = end + 1;
   }

   a->out_count = written;
}

KERNEL(1)
panlib_xfb_unroll_restart(global struct panlib_xfb_draw_params *a)
{
   panlib_xfb_unroll(a);
}

/* An indirect draw goes the same way: its counts are only known now, so the
 * index list comes from the heap, also for a draw without an index buffer. */
KERNEL(1)
panlib_xfb_unroll_indirect(constant struct panlib_xfb_indirect_params *p)
{
   global struct panlib_xfb_draw_params *a =
      (global struct panlib_xfb_draw_params *)p->draw_params;
   constant uint32_t *cmd = (constant uint32_t *)p->draw;
   const bool indexed = a->index_size_B != 0;

   a->out_count = 0;
   a->instances = 0;

   if (p->draw_count && p->draw_index >= *(constant uint32_t *)p->draw_count)
      return;

   const uint32_t first = cmd[2];
   const uint32_t base_vertex = indexed ? cmd[3] : first;
   const uint32_t base_instance = indexed ? cmd[4] : cmd[3];

   a->index_count = cmd[0];
   a->instances = cmd[1];
   if (!a->index_count || !a->instances)
      return;

   if (indexed) {
      a->index_buffer += (uint64_t)first * a->index_size_B;
      a->index_range_el =
         first < a->index_range_el ? a->index_range_el - first : 0;
   }

   /* Restarts only remove vertices */
   const uint32_t max_vertices = panlib_xfb_captured_vertices(
      a->topology, a->xfb.verts_per_prim, a->index_count);
   if (!max_vertices)
      return;

   a->out_indices = (uint64_t)poly_heap_alloc(
      (global struct poly_heap *)p->heap, max_vertices * 4, 16);
   panlib_xfb_unroll(a);

   if (p->index_buffer_sysval)
      *(global uint64_t *)p->index_buffer_sysval = a->out_indices;
   if (p->first_vertex_sysval)
      *(global uint32_t *)p->first_vertex_sysval = base_vertex;
   if (p->base_instance_sysval)
      *(global uint32_t *)p->base_instance_sysval = base_instance;
   panlib_v9_patch_instance_attribs((global uint8_t *)p->attribs,
                                    p->attrib_mask,
                                    (global uint32_t *)p->attrib_strides,
                                    base_instance);

   global struct mali_compute_payload_packed *payload =
      (global struct mali_compute_payload_packed *)(a->xfb.job +
                                                    pan_section_offset(
                                                       COMPUTE_JOB, PAYLOAD));
   pan_unpack(payload, COMPUTE_PAYLOAD, unpacked);
   pan_pack(payload, COMPUTE_PAYLOAD, cfg) {
      memcpy(&cfg, &unpacked, sizeof(cfg));
      cfg.compute.attribute_offset = base_vertex;
   }
}

#endif
