# Mesa mobile

A **system-wide replacement for the Mali blob**: Mesa's Panfrost (GLES) and PanVK
(Vulkan) running on MediaTek's **kbase** kernel driver, installed into the ROM so
the compositor, the system UI and every app use Mesa instead of
`libGLES_mali.so`. The blob is left installed for **OpenCL only**.

Developed and shipped on the **itel RS4 (S666LN, MT6789, Mali-G57 MC2)** running
Android 16 (PixelOS 17 / AICP on a 6.12 kbase kernel). Everything here is the
fork itself — upstream Mesa 27.0.0-devel plus the patches described below.

## Status

- GLES 3.2 and Vulkan 1.4 (PanVK over kbase) on a Mali-G57 MC2, both 64- and
  32-bit ABIs.
- AOSP GLES mustpass: **99,108 pass, 0 fail**, 10 warn (617 skipped) with
  ES 3.2 reported; **92,149 pass, 0 fail**, 7,577 skipped with the emulated
  stages off (`PAN_GL_EMULATED_STAGES=0`).
- Unity games run (Mobile Legends, PUBG Mobile), the launcher and the system UI
  render on it every day.
- **It is not faster than the blob everywhere.** On a 181-shader Unity corpus it
  averages **1.13×** the blob's frame time, and the number is clock-independent
  (the same arms measure 1.13× at both 962 MHz and 1.40 GHz, because both
  drivers scale with the clock). The varying-heavy classes match or beat the
  blob (49: 2.755 vs 2.756 ms, 147: 1.353 vs 1.339, 82: 1.373 vs 1.347; 113
  0.90×, 150 0.80×, 152 0.85×), as do the texture-heavy ones (69 0.90×, 165
  1.18×, 166 1.21×, from 1.6-1.65×), and the uniform-heavy mediump chains that
  used to cost 1.6× are down to 1.3× (the preprocessor now reads any uniform
  buffer, not just UBO 0). What is left is a transcendental-heavy class (~1.2×,
  where the cost is in its varying loads and lighting chain rather than in the
  transcendental instructions, which are already single SFU ops), very
  texture-heavy shaders (one replay with 19 texture messages is
  1.67×), and the select chains inside those mediump shaders, so some in-game
  scenes are correspondingly slower. Treat it as a working driver with a
  narrowed performance gap.
- PanVK's MSRTSS on AHB images is fixed: the whole 4,288-case VK-CTS
  `multisampled_render_to_single_sampled` group is **2,200 pass, 0 crash,
  2,088 not-supported**, and every `ahb_color` case passes (the r54p1 blob
  crashes none but passes only 64 of those 128, because it refuses the 16x
  variants this driver now handles). ASTC 392/444, the depth/stencil MSAA copy
  group 352/1,028 and the multisample storage group 2,706/7,858 all pass with 0
  failures.
- **OpenGL ES 3.2 is the default.** The driver reports `OpenGL ES 3.2` and
  `GLSL ES 3.20` with `GL_OES_geometry_shader`, `GL_OES_tessellation_shader`
  and `GL_OES_texture_cube_map_array`, and the full AOSP GLES mustpass with it
  on is **99,108 pass, 0 fail**, 10 warn (617 skipped). Setting
  `PAN_GL_EMULATED_STAGES=0` (`debug.mesa.pan.gl.emulated.stages=0` on Android)
  keeps the driver at ES 3.1 and the baseline mustpass (92,149 pass, 0 fail,
  7,577 skipped). ES-3.2-only titles start: *Monster Hunter Outlanders* opens,
  renders its notices and downloads assets on the honest 3.2 (it shows its
  "only supports ES 3.2+" refusal when the stages are off); Mobile Legends,
  PUBG Mobile, Minecraft, Uma Musume and Bully run with the stages on, no GPU
  fault or hang in any of them.
- **Both stages are a compute emulation.** This GPU has no geometry or
  tessellation job, so both are expressed the way PanVK does it, through the
  shared libpoly lowering: a geometry shader becomes a compute job between the
  vertex and tiler jobs, and a tessellation control shader a compute job with
  one workgroup per patch, after which the tessellator runs as GPU kernels and
  the evaluation shader is shaded as the draw's hardware vertex shader over the
  index buffer the tessellator wrote. The 1,044-case dEQP GLES 3.1 tessellation
  suite is **1,040 pass / 4 skip / 0 fail** (the r54p1 blob passes
  832 / 0 / 212 on the same cases) and the whole dEQP `geometry_shading` group
  is **206 pass / 0 fail / 1 skip**. A 243-scenario transform-feedback and
  primitive-query probe diffed against the r54p1 blob matches it in every
  scenario for vertex, tessellation, geometry and tessellation-plus-geometry
  draws: captures and queries obey rasterizer discard and empty scissors,
  several captures in one feedback block, instanced draws, overflow truncation
  to whole primitives, pause/resume, primitive restart, indexed strips, fans
  and loops; adjacency draws without a geometry shader are drawn as a list
  instead of faulting the tiler. With a geometry shader the primitive counters
  are counted on the GPU by the emulation's pre-pass and a primitive restart
  before one is unrolled into a decomposed index list (one primitive stream, so
  `gl_PrimitiveIDIn` keeps counting). Layered rendering works through the
  tiler's per-layer primitive lists: one draw, one frame descriptor and one
  fragment job per layer, with a fragment shader's `gl_Layer` read back from
  the frame descriptor.
- Known holes: geometry-shader SSBO/image access (capped to 0), one D3D
  translation-layer title, and real MSRTT anti-aliasing resolve.

## What is patched

On top of Mesa 27.0.0-devel (the tree in this repository):

- **Valhall (v9) fragment compiler**: uniform-only preprocessing hoisted out of
  the shader and evaluated once per uniform change on the CPU, reading whichever
  uniform buffer the shader actually uses (the Unity-style blocks are UBO 1+, so
  a pass that only read the default uniform storage left those chains in the
  shader), 64-bit texture descriptors read from slot-aligned FAU positions,
  `TEX_DUAL` for same-coordinate pairs, `ATEST.discard` folding, COLLECT staging
  coalescing, f16 pack fusion, FAU push-range slot alignment, one varying
  message per packed slot run (a `LD_VAR_BUF` reads a whole 16-byte/32-bit or
  8-byte/16-bit window once and each slot is swizzled out of it), the
  blob's fused varying-texture fetch (`VAR_TEX_BUF_SINGLE`: a
  `texture(tex, varying)` coordinate load folds into the fetch itself, the
  blob's own instruction shape, which then reuses the interpolation
  position another varying load stored — the blob's `.sample.store` +
  `.retrieve` pair — halving the varying+texture class), and the same
  position chaining across plain varying loads: the first varying store of a
  block computes the interpolation position once (`.sample.store`) and every
  later load in that block retrieves it (`.center.retrieve`), so N messages
  cost one position computation instead of N. That closed the worst class
  (49: 3.63 → 2.76 ms, the blob's own number) and moved 147/113/150 with it.
  The pass has to run after the instruction scheduler: a retrieve and a store
  share no dataflow edge, so the scheduler will otherwise swap them and the
  retrieve interpolates from a position nobody stored.
- **PanVK MSRTSS on imported images**: `VK_EXT_multisampled_render_to_single_sampled`
  renders into a real N-sample shadow image per sample count, and that memory is
  normally appended to the image's own allocation. An imported AHardwareBuffer
  (or other external dma-buf) allocation has a fixed size and cannot grow it,
  and the deferred import path returned before the shadow images were created at
  all, so a render pass on such an image dereferenced a null image view. The
  shadow images are now created at deferred-init time and, for imported images,
  backed by their own `VkDeviceMemory` (allocated when the image is bound, bound
  per shadow image, freed with the image); their create info drops the import's
  external-memory chain and uses optimal tiling, and the sample-count query runs
  at optimal tiling because a DRM-format-modifier query reports only 1x and
  would silently drop every shadow image.
- **Texture destination width**: a `mediump` sampler's value may be computed at
  16 bits, and the colour conversion pass now only ever *narrows* a texture —
  folding a widening conversion into a load is a win (the convert disappears),
  but folding one into a texture sample is a loss, because the message's
  destination is what costs time. A 32-bit destination fetch costs roughly
  1.1 ms per draw more than a 16-bit one here, independent of `TEX_DUAL`
  pairing and of ALU work, so the Unity shaders were sampling at 32 bits where
  the blob samples at 16. The fetch becomes `TEX_SINGLE ... .16` with the
  widening convert re-inserted above it: 69 2.89 → 1.64 ms, 165 2.78 → 2.00,
  166 2.77 → 2.05, and the whole corpus improves 1.1 % with 12 shaders better
  and 2 worse (two ALU-bound shadow samplers pay the converts they used to have
  folded away).
- **kbase/JM**: pass pipelining and draw chaining, busy-BO release without
  waiting for the frame, sample-0 writeback for MSRTT formats v9 cannot average,
  and the CPU counter-frequency read in 32-bit builds so PanVK exposes Vulkan
  1.4 and its timestamp queries to 32-bit processes too.
- **GL geometry and tessellation, emulated as compute**: the Valhall job set has
  no geometry or tessellation stage, so both are expressed the way PanVK does
  it, through the shared libpoly lowering. A geometry shader's shader object
  becomes the tessellation-free RAST program (a vertex shader, so the fragment
  shader links against its varying layout) plus a compute program run once per
  input primitive and instance; the API vertex shader in front of it is a
  software vertex shader that writes its outputs to memory by explicit index,
  because in a compute job the attribute fetch does not index instance-rate data
  by the instance it is given, so behind a geometry shader every descriptor is
  vertex-rate and the divisor is applied in the shader. A tessellation control
  shader becomes a compute program with one workgroup per patch and one
  invocation per output vertex (with a real workgroup barrier when the patch is
  wider than the 16-lane subgroup), the tessellator runs as GPU kernels that
  count, prefix-sum and then write the domain points and a 32-bit index buffer
  into a device-wide bump heap, and the evaluation shader is lowered to a
  hardware vertex shader drawn once per index. The last step is the one JM path
  that uses an indirect draw: the vertex job is queued parked and a helper
  kernel patches its counts from the command the tessellator wrote. A tessellated
  draw's scratchpad, index-buffer padding, IDVS padding invocations, winding and
  point size all needed their own handling, and transform feedback from the
  evaluation shader (a parked compute job plus its setup kernel, with the GPU's
  counters copied back only where the CPU consumes them) and transformation from
  the evaluation shader to a geometry shader (software evaluation shader, the
  indirect geometry setup, a parked indirect raster draw) are wired through the
  same machinery. Both draw paths produce correct pictures (see the status
  above).
- **Layered rendering**: the tiler bins primitives into one primitive list per
  layer and a frame descriptor selects the list it writes with its internal
  layer index, so a layered framebuffer is one draw with one frame descriptor
  and one fragment job per layer. The fragment job slot became a job chain to
  submit them, the tiler context carries the layer count, the primitive
  descriptor sets the hardware layer-index enable bit when the last
  pre-rasterization stage writes `gl_Layer`, and a fragment shader's `gl_Layer`
  reads the frame descriptor's frame argument, which is the layer its fragment
  job writes. Valhall only; the older generations have no layer count in the
  tiler context.
- **Transform feedback from a geometry shader**: the capture is a compute copy
  of the RAST program (the hardware RAST must not capture: IDVS runs it twice
  per vertex and a culled or discarded draw still ran it), one invocation per
  entry of the rasterization draw's index buffer with the draw's vertex and
  instance ids replaced, and the geometry stage's resources, prefix sum,
  pre-GS program and capture run in PanVK's `launch_gs_v9` order. Captured
  per-stream counts and overflow words come back through a CPU-visible ring and
  advance the stream-output offsets.
- **Transform feedback and primitive queries in every draw mode**: the vertex
  shader's capture bounds every store and takes an explicit vertex list for
  strips, fans, loops and indexed draws; instances are counted; an overrunning
  capture is truncated to whole primitives with the counters reporting the
  truncated count; captures and queries still run under rasterizer discard or
  an empty scissor (only the draw is skipped); a line loop cut by a restart
  closes its segment as the blob does.
- **Transform-feedback overflow**: the capture compute job writes
  `(instance * num_vertices + vertex) * stride`, so a stream smaller than the
  draw was written past its end and the last primitive landed half in the
  buffer. The capture is clamped to the room left in each bound stream,
  divided by that stream's vertex stride and rounded down to the output
  primitive's vertex count, covering every instance of the draw; the CPU's
  capture offsets clamp the same way so the next capture starts where the
  buffer actually ended, and the primitive counters report the truncated
  count. Also set a geometry shader's active stream mask to stream 0 when the
  linker left it empty: the mask is only filled for explicit
  `EmitStreamVertex` calls, but the geometry shader's per-stream side effects
  are keyed on it, so a plain `EmitVertex()` shader silently had none.
- **Geometry-shader primitive counters and primitive restart**: the emulation's
  count and pre-pass programs run between the software vertex shader and the
  geometry pass with the geometry stage's resources, compiled as compute
  programs, and their primitive counters are read back through a CPU-visible
  ring, so `GL_PRIMITIVES_GENERATED` with a geometry shader reports the
  emitted primitives. An indexed primitive with a restart before a geometry
  shader is rewritten on the CPU into a decomposed index list without
  restarts, keeping one primitive stream across the segments so
  `gl_PrimitiveIDIn` keeps counting (a line loop's segments are line strips).
- **GLSL linker**: a tessellation control shader with `layout(vertices = 1)`
  keeps `gl_InvocationID` in `GL_PROGRAM_INPUT` (the per-vertex index folds to
  0, so the variable was removed as dead before the resource list was built).
- **Fixes**: narrow ASTC decode on v9, PUBG's MSRTT anti-aliasing hang (with a
  driconf entry), plus the usual `PAN_MESA_DEBUG` / `debug.mesa.*` knobs.
  `PAN_GL_EMULATED_STAGES=0` (Android: `debug.mesa.pan.gl.emulated.stages=0`)
  turns the emulated stages off and reports ES 3.1.

## Build

Besides a Linux host this needs an **AOSP tree** (platform headers: IMapper 4.0,
the HIDL/AIDL graphics headers, libc++) and an **NDK**. The device's vendor
libraries are pulled from the phone: `libcutils`, `liblog`, `libhardware`,
`libnativewindow`, `libsync`, `libgralloctypes`,
`android.hardware.graphics.mapper@4.0.so`, `libc++.so`, ... plus a static
libdrm.

1. Build the host codegen tools **from this tree** (they must match it):

   ```
   meson setup host . -Dbuildtype=release -Dplatforms= -Dgallium-drivers= \
     -Dvulkan-drivers= -Dtools=panfrost -Dprecomp-compiler=enabled \
     -Dllvm=enabled -Dmesa-clc=enabled -Dglx=disabled -Degl=disabled \
     -Dopengl=false -Dstatic-libclc=all
   ninja -C host src/compiler/clc/mesa_clc src/compiler/spirv/vtn_bindgen2 \
     src/panfrost/clc/panfrost_compile
   ```

2. Configure the Android target with a cross file (Android target triple, NDK
   sysroot, a pkg-config path holding the device libraries, and a
   `android.hardware.graphics.mapper` 4.0 `.pc`; without the latter Mesa falls
   back to a generic gralloc layout and MediaTek AFBC surfaces misrender):

   ```
   meson setup build . --cross-file cross-android.ini -Dbuildtype=release \
     -Dplatforms=android -Dandroid-stub=false -Dplatform-sdk-version=34 \
     -Dpanfrost-kmds=kbase,panthor -Dpanfrost-rust=false -Dllvm=disabled \
     -Dmesa-clc=system -Dprecomp-compiler=system \
     -Dvulkan-drivers=panfrost -Dgallium-drivers=panfrost \
     -Degl=enabled -Dgles1=enabled -Dgles2=enabled \
     -Degl-lib-suffix=_mesa -Dgles-lib-suffix=_mesa \
     -Dglx=disabled -Dgbm=disabled -Dopengl=false -Dglvnd=disabled \
     -Dzstd=disabled -Dvideo-codecs=
   ```

3. `ninja -C build`, then `llvm-strip --strip-debug` these five outputs:
   `vulkan.panvk.so`, `libEGL_mesa.so`, `libGLESv1_CM_mesa.so`,
   `libGLESv2_mesa.so`, `libgallium_dri.so`. Build once per ABI
   (`aarch64-linux-android`, `armv7a-linux-androideabi`).

## Install into a device tree

- `/vendor/lib64/egl/` (+ `/vendor/lib/egl/`): `libEGL_mesa.so`,
  `libGLESv1_CM_mesa.so`, `libGLESv2_mesa.so`, `libgallium_dri.so`.
- `/vendor/lib64/hw/` (+ `/vendor/lib/hw/`): `vulkan.panvk.so`.
- Properties: `ro.hardware.egl=mesa`, `ro.hardware.vulkan=panvk`.
- Keep the blob (`egl/mt6789/libGLES_mali.so`, `hw/vulkan.mali.so`) if the ROM
  needs OpenCL; it is not used for GL or Vulkan any more.
- sepolicy: give the Mesa libraries the same labels the blob had, and the same
  access to the kbase nodes (`/dev/mali0`, its `ctx` directories, the GPU DVFS
  nodes).
- **gralloc names are device-specific.** The built libraries carry `DT_NEEDED`
  on the ROM's mapper, `android.hardware.graphics.mapper@4.0.so` and
  `libgralloctypes.so`. If your tree renames them (the RS4's does: both are
  `-hot60` suffixed), rewrite those two `DT_NEEDED` entries with
  `patchelf --replace-needed` on `libEGL_mesa.so` and `vulkan.panvk.so`, both
  ABIs.

## Adapt it to another Mali-G57 device

- **Kernel**: any kbase (Mali Midgard) kernel works — that is the point of this
  port. No kernel changes are needed for GL; PanVK needs the kbase job API and
  the usual `mali0` device. GED helps for DVFS but is not required.
- **gralloc**: mapper 4.0 with the vendor's layout tables (`u_gralloc`); that is
  what the platform headers and the `.pc` above provide.
- **Panel/SoC specifics** (GPU OPP table, thermal, display) stay in the device
  tree; nothing here is RS4-specific except the numbers under *Status*.
- Tested with Android 16 / API 34; older Android versions need the matching
  platform headers but no source change.

## Licence

MIT, as Mesa. Upstream copyright notices are in every file; the fork's patches
are marked in place.
