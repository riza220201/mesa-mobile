/*
 * Copyright © 2021 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_SHADER_H
#define PANVK_SHADER_H

#ifndef PAN_ARCH
#error "PAN_ARCH must be defined"
#endif

#include "compiler/pan_compiler.h"
#include "poly/nir/poly_nir.h"

#include "pan_desc.h"
#include "pan_earlyzs.h"

#include "panvk_cmd_push_constant.h"
#include "panvk_descriptor_set.h"
#include "panvk_macros.h"
#include "panvk_mempool.h"

#include "poly/nir/poly_nir.h"

#include "vk_pipeline_layout.h"

#include "vk_shader.h"

extern const struct vk_device_shader_ops panvk_per_arch(device_shader_ops);

#define MAX_RTS 8
#define MAX_VS_ATTRIBS 16

#if PAN_ARCH < 9

/* We could theoretically use the MAX_PER_SET values here (except for UBOs
 * where we're really limited to 256 on the shader side), but on Bifrost we
 * have to copy some tables around, which comes at an extra memory/processing
 * cost, so let's pick something smaller. */
#define MAX_PER_STAGE_SAMPLED_IMAGES 256
#define MAX_PER_STAGE_SAMPLERS 128
#define MAX_PER_STAGE_UNIFORM_BUFFERS MAX_PER_SET_UNIFORM_BUFFERS
#define MAX_PER_STAGE_STORAGE_BUFFERS 64
#define MAX_PER_STAGE_STORAGE_IMAGES 32
#define MAX_PER_STAGE_INPUT_ATTACHMENTS MAX_PER_SET_INPUT_ATTACHMENTS

#else

#define MAX_PER_STAGE_SAMPLED_IMAGES MAX_PER_SET_SAMPLED_IMAGES
#define MAX_PER_STAGE_SAMPLERS MAX_PER_SET_SAMPLERS
#define MAX_PER_STAGE_UNIFORM_BUFFERS MAX_PER_SET_UNIFORM_BUFFERS
#define MAX_PER_STAGE_STORAGE_BUFFERS MAX_PER_SET_STORAGE_BUFFERS
#define MAX_PER_STAGE_STORAGE_IMAGES MAX_PER_SET_STORAGE_IMAGES
#define MAX_PER_STAGE_INPUT_ATTACHMENTS MAX_PER_SET_INPUT_ATTACHMENTS

#endif

#define MAX_PER_STAGE_RESOURCES (                                              \
   MAX_PER_STAGE_SAMPLED_IMAGES + MAX_PER_STAGE_SAMPLERS +                     \
   MAX_PER_STAGE_UNIFORM_BUFFERS + MAX_PER_STAGE_STORAGE_BUFFERS +             \
   MAX_PER_STAGE_STORAGE_IMAGES + MAX_PER_STAGE_INPUT_ATTACHMENTS)

struct nir_shader;
struct pan_blend_state;
struct panvk_device;

enum panvk_varying_buf_id {
   PANVK_VARY_BUF_GENERAL,
   PANVK_VARY_BUF_POSITION,
   PANVK_VARY_BUF_PSIZ,

   /* Keep last */
   PANVK_VARY_BUF_MAX,
};

#if PAN_ARCH < 9
enum panvk_desc_table_id {
   PANVK_DESC_TABLE_USER = 0,
   PANVK_DESC_TABLE_CS_DYN_SSBOS = MAX_SETS,
   PANVK_DESC_TABLE_COMPUTE_COUNT = PANVK_DESC_TABLE_CS_DYN_SSBOS + 1,
   PANVK_DESC_TABLE_VS_DYN_SSBOS = MAX_SETS,
   PANVK_DESC_TABLE_FS_DYN_SSBOS = MAX_SETS + 1,
   PANVK_DESC_TABLE_GFX_COUNT = PANVK_DESC_TABLE_FS_DYN_SSBOS + 1,
};
#endif

#define PANVK_COLOR_ATTACHMENT(x) (x)
#define PANVK_ZS_ATTACHMENT       255

struct panvk_input_attachment_info {
   uint32_t target;
   uint32_t conversion;
};

/* One attachment per color, one for depth, one for stencil, and the last one
 * for the attachment without an InputAttachmentIndex attribute. */
#define INPUT_ATTACHMENT_MAP_SIZE 11

#define FAU_WORD_SIZE sizeof(uint64_t)

#define aligned_u64 __attribute__((aligned(sizeof(uint64_t)))) uint64_t

/* System values which are common to both graphics and compute.  These are
 * always at the same offset in both graphics and compute allowing us to
 * compile the shader without knowing which queue it will be dispatched on.
 */
struct panvk_common_sysvals_inner {
   /* Address of sysval/push constant buffer used for indirect loads */
   aligned_u64 push_uniforms;

   /* Address of the printf buffer */
   aligned_u64 printf_buffer_address;

   /* Address of the shader constant data buffer */
   aligned_u64 constant_data;

   /* libpoly state used by software geometry/tessellation stages.  Keeping
    * these in the common block gives compute-lowered VS/TCS and the hardware
    * VS-lowered TES identical offsets. */
   aligned_u64 vertex_param_buffer_poly;
   aligned_u64 tess_param_buffer_poly;
   /* PATCH v9: struct poly_geometry_params of the current GS draw. */
   aligned_u64 geometry_param_buffer_poly;
   /* PATCH v9: 1 when the provoking vertex is the last one (GS). */
   aligned_u64 provoking_last_poly;
   /* PATCH v9: vertex stream that is rasterized (geometryStreams). */
   aligned_u64 rasterization_stream_poly;
} __attribute__((aligned(FAU_WORD_SIZE)));

struct panvk_common_sysvals {
   uint32_t _pad[4];
   struct panvk_common_sysvals_inner common;
} __attribute__((aligned(FAU_WORD_SIZE)));

static_assert((offsetof(struct panvk_common_sysvals, common) %
               FAU_WORD_SIZE) == 0,
              "struct panvk_graphics_sysvals_inner must be 8-byte aligned");
static_assert((sizeof(struct panvk_common_sysvals_inner) %
               FAU_WORD_SIZE) == 0,
              "struct panvk_graphics_sysvals_inner must be 8-byte aligned");

#define SYSVALS_COMMON_START \
   (offsetof(struct panvk_common_sysvals, common) / FAU_WORD_SIZE)

#define SYSVALS_COMMON_COUNT \
   (sizeof(struct panvk_common_sysvals_inner) / FAU_WORD_SIZE)

#define SYSVALS_COMMON_END (SYSVALS_COMMON_START + SYSVALS_COMMON_COUNT)

struct panvk_graphics_sysvals {
   /* Blend constants MUST come first because their position cannot depend on
    * the FAU packing of the fragment shader.
    */
   struct {
      float constants[4];
   } blend;

   /* This must be at the same offset for both compute and graphics */
   struct panvk_common_sysvals_inner common;

   struct {
      struct {
         float x, y, z;
      } scale, offset;
   } viewport;

   struct {
      /* Address of input assembly buffer if geom/tess is used, else 0 */
      uint64_t vertex_params;

      /* Address of geometry param buffer if GS is used, else 0 */
      uint64_t geometry_params;

      /* Pipeline statistics queries. This is a base address with flags. */
      uint64_t pipeline_stats;
      VkQueryPipelineStatisticFlags pipeline_stats_flags;

      uint32_t rasterization_stream;

      /* True if there is an API geometry shader. If false, there may still
       * be a geometry shader in use (notably for transform feedback) but it
       * should not contribute to pipeline statistics.
       */
      uint32_t is_api_gs;

      /* Provoking vertex 0, 1, or 2. Usually 0 or 2 for FIRST/LAST. 1 can
       * only be set for tri fans.
       */
      uint32_t provoking_vertex;
   } poly;

   struct {
#if PAN_ARCH < 9
      int32_t raw_vertex_offset;
#endif
      int32_t first_vertex;
      int32_t base_instance;
      uint32_t noperspective_varyings;
   } vs;

   struct {
      aligned_u64 base[MAX_XFB_BUFFERS];
      aligned_u64 offset_ptr[MAX_XFB_BUFFERS];
      uint32_t num_vertices;
      /* The XFB variant fetches the indices of the draw itself, 0: none */
      uint32_t index_size;
      aligned_u64 index_buffer;
      uint32_t index_range_el;
      /* Vertices from this one on do not fit in the buffers */
      uint32_t limit;
   } xfb;

   struct {
      aligned_u64 blend_descs[MAX_RTS];
   } fs;

   struct panvk_input_attachment_info iam[INPUT_ATTACHMENT_MAP_SIZE];

#if PAN_ARCH < 9
   /* gl_Layer on Bifrost is a bit of hack. We have to issue one draw per
    * layer, and filter primitives at the VS level.
    */
   int32_t layer_id;

   struct {
      aligned_u64 sets[PANVK_DESC_TABLE_GFX_COUNT];
   } desc;
#elif PAN_ARCH == 9
   /* v9 Job Manager filters gl_Layer the same way as Bifrost (see
    * lower_layer_writes in panvk_vX_shader.c); the field sits at the end so
    * no other offset moves. */
   int32_t layer_id;
   /* gl_DrawID for v9 multi-draw: multi-draws are unrolled into one job per
    * draw, and each draw gets its own push-uniform block, so the index is a
    * plain per-draw sysval. Also keeps the struct 8-byte sized. */
   int32_t draw_id;
   /* PATCH v9: vertex count of a direct non-indexed draw, UINT32_MAX
    * otherwise. IDVS shades a few vertices past the end of the draw; their
    * memory writes are dropped (panvk_v9_gate_side_effects). */
   uint32_t sfx_vertex_count;
   /* PATCH v9: viewport of this copy of the draw (multiViewport). */
   uint32_t viewport_id;
   /* PATCH v9: clip distance count | cull distance count << 8 of the last
    * pre-rasterization stage, read by the fragment shader. */
   uint32_t clip_cull;
   uint32_t early_alpha_to_coverage;
   float depth_bounds[2];
   uint32_t depth_bounds_samples;
   float depth_bounds_scale;
   /* PATCH v9: where the fragment pilot of this draw puts its results */
   aligned_u64 pilot_dst;
#endif
} __attribute__((aligned(FAU_WORD_SIZE)));

static_assert(offsetof(struct panvk_graphics_sysvals, blend) == 0,
              "panvk_graphics_sysvals::blend must be at the start");
static_assert(offsetof(struct panvk_graphics_sysvals, common) ==
                 offsetof(struct panvk_common_sysvals, common),
              "Common sysvals must be at the same offset everywhere");
static_assert((sizeof(struct panvk_graphics_sysvals) % FAU_WORD_SIZE) == 0,
              "struct panvk_graphics_sysvals must be 8-byte aligned");
#if PAN_ARCH < 9
static_assert((offsetof(struct panvk_graphics_sysvals, desc) % FAU_WORD_SIZE) ==
                 0,
              "panvk_graphics_sysvals::desc must be 8-byte aligned");
#endif

struct panvk_compute_sysvals {
   struct {
      uint32_t x, y, z;
   } base;

   uint32_t _pad;

   /* This must be at the same offset for both compute and graphics */
   struct panvk_common_sysvals_inner common;

   struct {
      uint32_t x, y, z;
   } num_work_groups;
   struct {
      uint32_t x, y, z;
   } local_group_size;

#if PAN_ARCH < 9
   struct {
      aligned_u64 sets[PANVK_DESC_TABLE_COMPUTE_COUNT];
   } desc;
#endif
} __attribute__((aligned(FAU_WORD_SIZE)));

static_assert(offsetof(struct panvk_compute_sysvals, common) ==
                 offsetof(struct panvk_common_sysvals, common),
              "Common sysvals must be at the same offset everywhere");
static_assert((sizeof(struct panvk_compute_sysvals) % FAU_WORD_SIZE) == 0,
              "struct panvk_compute_sysvals must be 8-byte aligned");
#if PAN_ARCH < 9
static_assert((offsetof(struct panvk_compute_sysvals, desc) % FAU_WORD_SIZE) ==
                 0,
              "panvk_compute_sysvals::desc must be 8-byte aligned");
#endif

/* This is not the final offset in the push constant buffer (AKA FAU), but
 * just a magic offset we use before packing push constants so we can easily
 * identify the type of push constant (driver sysvals vs user push constants).
 */
#define SYSVALS_PUSH_CONST_BASE MAX_PUSH_CONSTANTS_SIZE

#define common_sysval_size(__name)                                             \
   sizeof(((struct panvk_common_sysvals *)NULL)->common.__name)

#define graphics_sysval_size(__name)                                           \
   sizeof(((struct panvk_graphics_sysvals *)NULL)->__name)

#define compute_sysval_size(__name)                                            \
   sizeof(((struct panvk_compute_sysvals *)NULL)->__name)

#define sysval_size(__ptype, __name) __ptype##_sysval_size(__name)

#define common_sysval_offset(__name)                                           \
   offsetof(struct panvk_common_sysvals, common.__name)

#define graphics_sysval_offset(__name)                                         \
   offsetof(struct panvk_graphics_sysvals, __name)

#define compute_sysval_offset(__name)                                          \
   offsetof(struct panvk_compute_sysvals, __name)

#define sysval_offset(__ptype, __name) __ptype##_sysval_offset(__name)

#define sysval_entry_size(__ptype, __name)                                     \
   sizeof(((struct panvk_##__ptype##_sysvals *)NULL)->__name[0])

#define sysval_entry_offset(__ptype, __name, __idx)                            \
   (sysval_offset(__ptype, __name) +                                           \
    (sysval_entry_size(__ptype, __name) * __idx))

#define sysval_fau_start(__ptype, __name)                                      \
   (sysval_offset(__ptype, __name) / FAU_WORD_SIZE)

#define sysval_fau_end(__ptype, __name)                                        \
   ((sysval_offset(__ptype, __name) + sysval_size(__ptype, __name) - 1) /      \
    FAU_WORD_SIZE)

#define sysval_fau_entry_start(__ptype, __name, __idx)                         \
   (sysval_entry_offset(__ptype, __name, __idx) / FAU_WORD_SIZE)

#define sysval_fau_entry_end(__ptype, __name, __idx)                           \
   ((sysval_entry_offset(__ptype, __name, __idx + 1) - 1) / FAU_WORD_SIZE)

#define shader_remapped_fau_offset(__shader, __kind, __offset)                 \
   ((FAU_WORD_SIZE * BITSET_PREFIX_SUM((__shader)->fau.used_##__kind,          \
                                       (__offset) / FAU_WORD_SIZE)) +          \
    ((__offset) % FAU_WORD_SIZE))

#define shader_remapped_sysval_offset(__shader, __offset)                      \
   shader_remapped_fau_offset(__shader, sysvals, __offset)

#define shader_remapped_push_const_offset(__shader, __offset)                  \
   (((__shader)->fau.sysval_count * FAU_WORD_SIZE) +                     \
    shader_remapped_fau_offset(__shader, push_consts, __offset))

#define shader_use_sysval(__shader, __ptype, __name)                           \
   BITSET_SET_RANGE((__shader)->fau.used_sysvals,                              \
                    sysval_fau_start(__ptype, __name),                         \
                    sysval_fau_end(__ptype, __name))

#define shader_uses_sysval(__shader, __ptype, __name)                          \
   BITSET_TEST_RANGE((__shader)->fau.used_sysvals,                             \
                     sysval_fau_start(__ptype, __name),                        \
                     sysval_fau_end(__ptype, __name))

#define shader_uses_sysval_entry(__shader, __ptype, __name, __idx)             \
   BITSET_TEST_RANGE((__shader)->fau.used_sysvals,                             \
                     sysval_fau_entry_start(__ptype, __name, __idx),           \
                     sysval_fau_entry_end(__ptype, __name, __idx))

#define shader_use_sysval_range(__shader, __base, __range)                     \
   BITSET_SET_RANGE((__shader)->fau.used_sysvals, (__base) / FAU_WORD_SIZE,    \
                    ((__base) + (__range) - 1) / FAU_WORD_SIZE)

#define shader_use_push_const_range(__shader, __base, __range)                 \
   BITSET_SET_RANGE((__shader)->fau.used_push_consts,                          \
                    (__base) / FAU_WORD_SIZE,                                  \
                    ((__base) + (__range) - 1) / FAU_WORD_SIZE)

#define load_sysval(__b, __ptype, __bitsz, __name)                             \
   nir_load_push_constant(                                                     \
      __b, sysval_size(__ptype, __name) / ((__bitsz) / 8), __bitsz,            \
      nir_imm_int(__b, sysval_offset(__ptype, __name)),                        \
      .base = SYSVALS_PUSH_CONST_BASE)

#define load_sysval_entry(__b, __ptype, __bitsz, __name, __dyn_idx)            \
   nir_load_push_constant(                                                     \
      __b, sysval_entry_size(__ptype, __name) / ((__bitsz) / 8), __bitsz,      \
      nir_imul_imm(__b, __dyn_idx, sysval_entry_size(__ptype, __name)),        \
      .base = SYSVALS_PUSH_CONST_BASE + sysval_offset(__ptype, __name),        \
      .range = sysval_size(__ptype, __name))

#if PAN_ARCH < 9
enum panvk_bifrost_desc_table_type {
   PANVK_BIFROST_DESC_TABLE_INVALID = -1,

   /* UBO is encoded on 8 bytes */
   PANVK_BIFROST_DESC_TABLE_UBO = 0,

   /* Images are using a <3DAttributeBuffer,Attribute> pair, each
    * of them being stored in a separate table. */
   PANVK_BIFROST_DESC_TABLE_IMG,

   /* Texture and sampler are encoded on 32 bytes */
   PANVK_BIFROST_DESC_TABLE_TEXTURE,
   PANVK_BIFROST_DESC_TABLE_SAMPLER,

   PANVK_BIFROST_DESC_TABLE_COUNT,
};
#endif

#define COPY_DESC_HANDLE(table, idx)           ((table << 28) | (idx))
#define COPY_DESC_HANDLE_EXTRACT_INDEX(handle) ((handle) & BITFIELD_MASK(28))
#define COPY_DESC_HANDLE_EXTRACT_TABLE(handle) ((handle) >> 28)

#define MAX_COMPUTE_SYSVAL_FAUS                                                \
   (sizeof(struct panvk_compute_sysvals) / FAU_WORD_SIZE)
#define MAX_GFX_SYSVAL_FAUS                                                    \
   (sizeof(struct panvk_graphics_sysvals) / FAU_WORD_SIZE)
#define MAX_SYSVAL_FAUS     MAX2(MAX_COMPUTE_SYSVAL_FAUS, MAX_GFX_SYSVAL_FAUS)
#define MAX_PUSH_CONST_FAUS (MAX_PUSH_CONSTANTS_SIZE / FAU_WORD_SIZE)

/* PANVK_UBO_PUSH (v9): one 32-bit UBO word that the shader reads from the FAU
 * instead of the UBO. */
struct panvk_ubo_push_word {
   /* 1: dynamic buffer `idx` of set `set`; 0: descriptor `idx` of set
    * `set` (a BUFFER descriptor). */
   uint8_t dyn;
   uint8_t set;
   uint16_t idx;
   /* Byte offset in the buffer. */
   uint32_t offset;
};

/* The FAU has room for 128 words, sysvals and push constants included. A
 * fragment shader of Bleach reads 51 different words in the median, a vertex
 * shader 74. */
#define PANVK_MAX_UBO_PUSH_WORDS 112

struct panvk_shader_fau_info {
   BITSET_DECLARE(used_sysvals, MAX_SYSVAL_FAUS);
   BITSET_DECLARE(used_push_consts, MAX_PUSH_CONST_FAUS);
   uint32_t sysval_count;
   uint32_t total_count;
   /* PANVK_UBO_PUSH: the pushed UBO words start at FAU index
    * ubo_push_start (64-bit units), two words per FAU. */
   uint32_t ubo_push_start;
   uint32_t ubo_push_count;
   /* PATCH v9: results of the fragment pilot, FAU index and 32-bit words. */
   uint32_t pilot_start;
   uint32_t pilot_count;
   struct panvk_ubo_push_word ubo_push[PANVK_MAX_UBO_PUSH_WORDS];
};

struct panvk_shader_desc_info {
   uint32_t used_set_mask;

#if PAN_ARCH < 9
   struct {
      uint32_t map[MAX_DYNAMIC_UNIFORM_BUFFERS];
      uint32_t count;
   } dyn_ubos;
   struct {
      uint32_t map[MAX_DYNAMIC_STORAGE_BUFFERS];
      uint32_t count;
   } dyn_ssbos;
   struct {
      struct panvk_priv_mem map;
      uint32_t count[PANVK_BIFROST_DESC_TABLE_COUNT];
   } others;
#else
   struct {
      uint32_t map[MAX_DYNAMIC_BUFFERS];
      uint32_t count;
   } dyn_bufs;
   /* Index of the first dynamic buffer in the driver set (table 0). */
   uint32_t dyn_bufs_start;
   uint32_t fs_varying_attr_desc_count;
#endif
};

struct panvk_shader_variant {
   struct pan_shader_info info;
   uint16_t xfb_stride[MAX_XFB_BUFFERS];

   union {
      struct {
         struct pan_compute_dim local_size;
      } cs;

      struct {
         struct pan_earlyzs_lut earlyzs_lut;
         /* PATCH v9: early-ZS table when the clip/cull distance discard
          * runs (clip_cull set), earlyzs_lut otherwise. */
         struct pan_earlyzs_lut earlyzs_lut_clip;
         bool clip_cull;
         bool early_zs_probe;
         bool depth_bounds;
         uint32_t input_attachment_read;
         uint32_t tile_image_color_read;
         bool tile_image_z_read;
         bool tile_image_s_read;
      } fs;
   };

   struct panvk_shader_fau_info fau;

   const void *bin_ptr;
   uint32_t bin_size;
   bool own_bin;

#if PAN_ARCH < 9
   const void *data_ptr;
   uint32_t data_size;
   struct panvk_priv_mem data_mem;
#endif

   struct panvk_priv_mem code_mem;

#if PAN_ARCH < 9
   struct panvk_priv_mem rsd;
#else
   union {
      struct panvk_priv_mem spd;
      struct {
#if PAN_ARCH < 12
         struct panvk_priv_mem pos_points;
         struct panvk_priv_mem pos_triangles;
         struct panvk_priv_mem var;
#else
         struct panvk_priv_mem all_points;
         struct panvk_priv_mem all_triangles;
#endif
      } spds;
   };
#endif

   const char *nir_str;
   const char *asm_str;
};

struct panvk_tess_info {
   enum tess_primitive_mode mode : 8;
   enum gl_tess_spacing spacing : 8;
   bool points;
   bool ccw;
};
static_assert(sizeof(struct panvk_tess_info) == 4, "packed");

static inline struct panvk_tess_info
panvk_tess_info_merge(struct panvk_tess_info a, struct panvk_tess_info b)
{
   static_assert(TESS_PRIMITIVE_UNSPECIFIED == 0, "zero state");
   static_assert(TESS_SPACING_UNSPECIFIED == 0, "zero state");

   uint32_t x, y;
   memcpy(&x, &a, sizeof(x));
   memcpy(&y, &b, sizeof(y));
   x |= y;

   struct panvk_tess_info out;
   memcpy(&out, &x, sizeof(out));
   return out;
}

enum panvk_vs_variant {
   /* Hardware vertex shader, when next stage is fragment */
   PANVK_VS_VARIANT_HW,

   /* Hardware compute shader, when next is geometry/tessellation */
   PANVK_VS_VARIANT_SW,

   /* PATCH v9: vertex shader dispatched as compute for transform feedback.
    * Last: upstream's compile loop runs HW..SW and asserts SW == 1. */
   PANVK_VS_VARIANT_XFB,

   PANVK_VS_VARIANTS,
};

/* PATCH v9: tessellation evaluation shader variants. HW is the hardware
 * vertex shader of the tessellated draw, SW runs the TES as compute before a
 * geometry shader (like the VS SW variant), XFB writes transform feedback. */
enum panvk_tes_variant {
   PANVK_TES_VARIANT_HW,
   PANVK_TES_VARIANT_SW,
   PANVK_TES_VARIANT_XFB,

   PANVK_TES_VARIANTS,
};

/* A geometry shader is split by libpoly (poly_nir_lower_gs). */
enum panvk_gs_variant {
   /* IDVS shader used for rasterization */
   PANVK_GS_VARIANT_RAST,

   /* Main compute shader */
   PANVK_GS_VARIANT_MAIN,

   /* Count compute shader */
   PANVK_GS_VARIANT_COUNT,

   /* Pre-GS compute shader */
   PANVK_GS_VARIANT_PRE,

   /* PATCH v9: the RAST program as a COMPUTE job that only writes the
    * transform feedback buffers, once per emitted vertex. */
   PANVK_GS_VARIANT_XFB,

   PANVK_GS_VARIANTS,
};

struct panvk_shader {
   struct vk_shader vk;

#if PAN_ARCH == 9
   struct panvk_shader *bounded;
#endif

   struct panvk_shader_desc_info desc_info;
   struct poly_gs_info gs_info;

   struct {
      /* Vertex outputs consumed by the compute-lowered TCS path. */
      uint64_t vs_outputs;

      uint64_t tcs_per_vertex_outputs;
      uint32_t tcs_output_stride;
      uint8_t tcs_output_patch_size;
      uint8_t tcs_nr_patch_outputs;
      uint16_t xfb_stride[MAX_XFB_BUFFERS];

      struct panvk_tess_info info;
   } tess;

   /* PATCH v9: the shader writes gl_Layer (or gl_ViewportIndex is not
    * involved). Without it, a layered draw only renders layer 0. */
   bool writes_layer;

   /* PATCH v9: the last pre-rasterization stage writes gl_ViewportIndex.
    * The draw is then replicated per viewport (multiViewport). */
   bool writes_viewport;

   /* PATCH v9: gl_ClipDistance / gl_CullDistance array sizes. */
   uint8_t clip_size, cull_size;

#if PAN_ARCH >= 9
   struct {
      struct poly_gs_info info;
      /* Descriptor info of each compute variant (MAIN, COUNT, PRE, XFB),
       * indexed by enum panvk_gs_variant; the RAST variant uses desc_info
       * like any hardware vertex shader. Each variant gets its own, the
       * dynamic-buffer copy table and used sets differ between them. */
      struct panvk_shader_desc_info cs_desc_info[PANVK_GS_VARIANTS];
      /* PATCH v9: GS invocations per input primitive (statistics). */
      uint32_t invocations;
   } gs;
#endif

   struct panvk_shader_variant variants[];
};

#if PAN_ARCH == 9
enum panvk_fs_variant {
   /* Runs per pixel. */
   PANVK_FS_VARIANT_HW,

   /* Compute shader with one thread that runs once per draw, before the
    * fragment job: computes what only depends on uniforms and writes it into
    * the FAU of the hardware variant. Empty if there is nothing to gain. */
   PANVK_FS_VARIANT_PILOT,

   PANVK_FS_VARIANTS,
};
#endif

static inline unsigned
panvk_shader_num_variants(mesa_shader_stage stage)
{
   if (stage == MESA_SHADER_VERTEX)
      return PANVK_VS_VARIANTS;
   if (stage == MESA_SHADER_GEOMETRY)
      return PANVK_GS_VARIANTS;
#if PAN_ARCH == 9
   if (stage == MESA_SHADER_TESS_EVAL)
      return PANVK_TES_VARIANTS;
   if (stage == MESA_SHADER_FRAGMENT)
      return PANVK_FS_VARIANTS;
#endif

   if (stage == MESA_SHADER_GEOMETRY)
      return PANVK_GS_VARIANTS;

   return 1;
}

static const char *panvk_vs_shader_variant_name[] = {
   [PANVK_VS_VARIANT_HW] = "Hardware",
   [PANVK_VS_VARIANT_XFB] = "Transform feedback",
   [PANVK_VS_VARIANT_SW] = "Software",
};

static const char *panvk_gs_variant_name[] = {
   [PANVK_GS_VARIANT_RAST] = "Rasterization",
   [PANVK_GS_VARIANT_MAIN] = "Main",
   [PANVK_GS_VARIANT_COUNT] = "Count",
   [PANVK_GS_VARIANT_PRE] = "Pre-GS",
   [PANVK_GS_VARIANT_XFB] = "Transform feedback",
};

static const char *panvk_tes_variant_name[] = {
   [PANVK_TES_VARIANT_HW] = "Hardware",
   [PANVK_TES_VARIANT_SW] = "Software",
   [PANVK_TES_VARIANT_XFB] = "Transform feedback",
};

static const char *
panvk_shader_variant_name(const struct panvk_shader *shader,
                          struct panvk_shader_variant *variant)
{
   unsigned i = variant - shader->variants;
   assert(i < panvk_shader_num_variants(shader->vk.stage));

   if (shader->vk.stage == MESA_SHADER_VERTEX) {
      assert(i < ARRAY_SIZE(panvk_vs_shader_variant_name));
      return panvk_vs_shader_variant_name[i];
   }

   if (shader->vk.stage == MESA_SHADER_GEOMETRY) {
      assert(i < ARRAY_SIZE(panvk_gs_variant_name));
      return panvk_gs_variant_name[i];
   }

   if (shader->vk.stage == MESA_SHADER_TESS_EVAL &&
       panvk_shader_num_variants(shader->vk.stage) > 1) {
      assert(i < ARRAY_SIZE(panvk_tes_variant_name));
      return panvk_tes_variant_name[i];
   }

#if PAN_ARCH == 9
   if (shader->vk.stage == MESA_SHADER_FRAGMENT)
      return i == PANVK_FS_VARIANT_PILOT ? "Pilot" : "Hardware";
#endif

   assert(panvk_shader_num_variants(shader->vk.stage) == 1);

   return NULL;
}

static const struct panvk_shader_variant *
panvk_shader_only_variant(const struct panvk_shader *shader)
{
   if (!shader)
      return NULL;

   /* The pilot of a fragment shader is an addition to variant 0. */
   assert(shader->vk.stage == MESA_SHADER_FRAGMENT ||
          panvk_shader_num_variants(shader->vk.stage) == 1);
   return &shader->variants[0];
}

#if PAN_ARCH == 9
/* NULL if the shader has none */
static inline const struct panvk_shader_variant *
panvk_shader_fs_pilot(const struct panvk_shader *shader)
{
   if (!shader || shader->vk.stage != MESA_SHADER_FRAGMENT ||
       !shader->variants[PANVK_FS_VARIANT_PILOT].bin_size)
      return NULL;

   return &shader->variants[PANVK_FS_VARIANT_PILOT];
}
#endif

/* PATCH v9: the hardware vertex stage variant of whatever shader is bound
 * as gfx.vs.shader -- an API VS (HW variant), a TES (HW variant) or a GS (RAST
 * variant), all variant 0 -- or NULL. Upstream replaced this helper with
 * panvk_hw_vs_variant(), which only accepts vertex shaders (5435fb48). */
static const struct panvk_shader_variant *
panvk_shader_hw_variant(const struct panvk_shader *shader)
{
   if (!shader)
      return NULL;

   STATIC_ASSERT(PANVK_VS_VARIANT_HW == 0 && PANVK_TES_VARIANT_HW == 0 &&
                 PANVK_GS_VARIANT_RAST == 0);
   return &shader->variants[0];
}

static const struct panvk_shader_variant *
panvk_hw_vs_variant(const struct panvk_shader *shader)
{
   assert(shader);
   assert(shader->vk.stage == MESA_SHADER_VERTEX);
   return &shader->variants[PANVK_VS_VARIANT_HW];
}

static const struct panvk_shader_variant *
panvk_sw_vs_variant(const struct panvk_shader *shader)
{
   assert(shader);
   assert(shader->vk.stage == MESA_SHADER_VERTEX);
   return &shader->variants[PANVK_VS_VARIANT_SW];
}

static const struct panvk_shader_variant *
panvk_main_gs_variant(const struct panvk_shader *shader)
{
   assert(shader);
   assert(shader->vk.stage == MESA_SHADER_GEOMETRY);
   return &shader->variants[PANVK_GS_VARIANT_MAIN];
}

const static struct panvk_shader_variant *
panvk_count_gs_variant(const struct panvk_shader *shader)
{
   assert(shader);
   assert(shader->vk.stage == MESA_SHADER_GEOMETRY);
   return &shader->variants[PANVK_GS_VARIANT_COUNT];
}

const static struct panvk_shader_variant *
panvk_rast_gs_variant(const struct panvk_shader *shader)
{
   assert(shader);
   assert(shader->vk.stage == MESA_SHADER_GEOMETRY);
   return &shader->variants[PANVK_GS_VARIANT_RAST];
}

static const struct panvk_shader_variant *
panvk_pre_gs_variant(const struct panvk_shader *shader)
{
   assert(shader);
   assert(shader->vk.stage == MESA_SHADER_GEOMETRY);
   return &shader->variants[PANVK_GS_VARIANT_PRE];
}

static const struct panvk_shader_variant *
panvk_shader_xfb_variant(const struct panvk_shader *shader)
{
   if (!shader)
      return NULL;

   return &shader->variants[PANVK_VS_VARIANT_XFB];
}

static const struct panvk_shader_variant *
panvk_shader_gs_variant(const struct panvk_shader *shader,
                        enum panvk_gs_variant v)
{
   if (!shader)
      return NULL;

   assert(shader->vk.stage == MESA_SHADER_GEOMETRY);
   return &shader->variants[v];
}

static const struct panvk_shader_variant *
panvk_shader_sw_variant(const struct panvk_shader *shader)
{
   if (!shader)
      return NULL;

   if (shader->vk.stage == MESA_SHADER_TESS_EVAL) {
      assert(panvk_shader_num_variants(shader->vk.stage) > 1);
      return &shader->variants[PANVK_TES_VARIANT_SW];
   }

   assert(shader->vk.stage == MESA_SHADER_VERTEX);
   return &shader->variants[PANVK_VS_VARIANT_SW];
}

static inline uint64_t
panvk_shader_variant_get_dev_addr(const struct panvk_shader_variant *shader)
{
   return shader != NULL ? panvk_priv_mem_dev_addr(shader->code_mem) : 0;
}

#define panvk_shader_foreach_variant(__shader, __var)                          \
   for (struct panvk_shader_variant *__var = (__shader) ?                      \
                                             (__shader)->variants : NULL;      \
        (__shader) && __var < (__shader)->variants +                           \
                   panvk_shader_num_variants((__shader)->vk.stage);            \
        ++__var)

#define panvk_shader_foreach_variant_const(__shader, __var)                    \
   for (const struct panvk_shader_variant *__var = (__shader) ?                \
                                                   (__shader)->variants : NULL;\
        (__shader) && __var < (__shader)->variants +                           \
                   panvk_shader_num_variants((__shader)->vk.stage);            \
        ++__var)

#if PAN_ARCH < 9
struct panvk_shader_link {
   struct {
      struct panvk_priv_mem attribs;
   } vs, fs;
   unsigned buf_strides[PANVK_VARY_BUF_MAX];
};

VkResult panvk_per_arch(link_shaders)(struct panvk_pool *desc_pool,
                                      const struct panvk_shader_variant *vs,
                                      const struct panvk_shader_variant *fs,
                                      struct panvk_shader_link *link);

static inline void
panvk_shader_link_cleanup(struct panvk_shader_link *link)
{
   panvk_pool_free_mem(&link->vs.attribs);
   panvk_pool_free_mem(&link->fs.attribs);
}
#endif

bool panvk_per_arch(nir_lower_input_attachment_loads)(
   nir_shader *nir,
   const struct vk_graphics_pipeline_state *state,
   uint32_t *input_attachment_read_out);

void panvk_per_arch(nir_lower_descriptors)(
   nir_shader *nir, struct panvk_device *dev,
   const struct vk_pipeline_robustness_state *rs, uint32_t set_layout_count,
   struct vk_descriptor_set_layout *const *set_layouts,
   const struct vk_graphics_pipeline_state *state,
   struct panvk_shader_desc_info *desc_info);

/* This a stripped-down version of panvk_shader for internal shaders that
 * are managed by vk_meta (blend and preload shaders). Those don't need the
 * complexity inherent to user provided shaders as they're not exposed. */
struct panvk_internal_shader {
   struct vk_shader vk;
   struct pan_shader_info info;
   struct panvk_priv_mem code_mem;

#if PAN_ARCH < 9
   struct panvk_priv_mem rsd;
#else
   struct panvk_priv_mem spd;
#endif
};

VK_DEFINE_NONDISP_HANDLE_CASTS(panvk_internal_shader, vk.base, VkShaderEXT,
                               VK_OBJECT_TYPE_SHADER_EXT)

void panvk_per_arch(compiler_lock)(void);
void panvk_per_arch(compiler_unlock)(void);

VkResult panvk_per_arch(create_internal_shader)(
   struct panvk_device *dev, nir_shader *nir,
   struct pan_compile_inputs *compiler_inputs,
   struct panvk_internal_shader **shader_out);

VkResult panvk_per_arch(create_shader_from_binary)(
   struct panvk_device *dev, const struct pan_shader_info *info,
   struct pan_compute_dim local_size, const void *bin_ptr, size_t bin_size,
   struct panvk_shader **shader_out);

VkResult panvk_per_arch(create_shader)(
   struct panvk_device *dev, nir_shader *nir, struct panvk_shader **shader_out);

#endif
