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
- AOSP GLES mustpass: **99,109 pass, 0 fail**, 9 warn (617 skipped) with
  ES 3.2 reported; **92,149 pass, 0 fail**, 7,577 skipped with the emulated
  stages off (`PAN_GL_EMULATED_STAGES=0`).
- Unity games run (Mobile Legends, PUBG Mobile, Monster Hunter Outlanders,
  Bleach: Soul Resonance), the launcher and the system UI render on it every
  day, and the phone's system driver is this fork (PixelOS 17 Build 19).
- **It is not faster than the blob everywhere.** On a 181-shader Unity corpus it
  averages **1.12×** the blob's frame time for programs linked for the first
  time (1.1245×) and **1.120×** for programs loaded from the shader cache or
  `glProgramBinary` — the number that matters on Android, where every app has a
  shader cache. The number is clock-independent (the same arms measure the same
  ratio at both 962 MHz and 1.40 GHz, because both drivers scale with the
  clock). The varying-heavy classes match or beat the blob (49: 2.755 vs 2.756
  ms, 147: 1.353 vs 1.339, 82: 1.373 vs 1.347; 113 0.90×, 150 0.80×, 152
  0.85×), as do the texture-heavy ones (69 0.90×, 165 1.18×, 166 1.21×, from
  1.6-1.65×), and the uniform-heavy mediump chains that used to cost 1.6× are
  down to 1.3× (the preprocessor now reads any uniform buffer, not just UBO 0).
  What is left has been measured down to the register pressure of the
  mediump/highp mix. Disassembling the worst Unity shader on both drivers shows
  the texture path — including the shadow compares and the explicit-LOD cube
  fetch — is instruction-for-instruction the same shape and 16-bit staging
  width as the blob's; the difference is everything around it: 1,581
  instructions against the blob's 1,213 (+30 %), with 577 → 531 32-bit FMAs,
  225 → 190 packed f16 FMAs, 28 → 5 f16 widenings, 23 → 2 register re-packs and
  63/36 → 4/4 TLS loads/stores. A register-demand trace of the same shader puts
  its peak demand at 102 registers against the 64-register spill trigger, with
  roughly 155 values live across the peak — the spill is a consequence of the
  pressure, not a packing bug. The conversions the source requires are not the
  lever either: the backend already folds a widening into any FMA/FADD source
  that can read a 16-bit half (239 such reads in this shader against the
  blob's 237), and the 28 conversions that survive feed texture-coordinate
  staging, SFU instructions and clamps, none of which can take a half. An
  experiment that coalesced the register re-packs — writing each half directly
  into the pair's register — removed the spill and ~95 instructions without
  changing the shader's wall-clock time, so the cost is the FMA-pipe work of
  the ~240-instruction lighting plateau, not the instruction count around it.
  The open question is why the plateau keeps roughly four times as many values
  live as the blob's equivalent. The seven heaviest shaders (19-26 texture
  fetches each, so the most live values per fetch) hold 45 % of the corpus's
  remaining gap. Treat it as a working driver with a named, measured gap.
- **PanVK's MSRTSS on AHB images is fixed**: the whole 4,288-case VK-CTS
  `multisampled_render_to_single_sampled` group is **2,200 pass, 0 crash,
  2,088 not-supported**, and every `ahb_color` case passes (the r54p1 blob
  crashes none but passes only 64 of those 128, because it refuses the 16x
  variants this driver now handles). ASTC 392/444, the depth/stencil MSAA copy
  group 352/1,028 and the multisample storage group 2,706/7,858 all pass with 0
  failures.
- **OpenGL ES 3.2 is the default.** The driver reports `OpenGL ES 3.2` and
  `GLSL ES 3.20` with `GL_OES_geometry_shader`, `GL_OES_tessellation_shader`
  and `GL_OES_texture_cube_map_array`, and the full AOSP GLES mustpass with it
  on is **99,109 pass, 0 fail**, 9 warn (617 skipped). Setting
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
- **Shader memory is down 13×.** The compiler's intermediate form (NIR) of every
  shader used to stay resident for the program's whole life: 1.7 MB per VS/FS
  pair of a lighting-sized program, 13× what the blob keeps, and a game that
  prepares all its shaders up front (Where Winds Meet) held ~2 GB of it and died
  at the kernel's 65,530-map limit. The NIR is now serialized after the default
  variant is compiled (as radeonsi does), a shader object's NIR is serialized
  between links, and the allocator's slabs start small and grow: **133 KB per
  program with the objects deleted, 182 KB with them kept (blob: 118 / 122)**,
  the same compile+link time, and Where Winds Meet plays at the stock map limit
  (19,400 maps after 5.5 minutes, was 221,000 with the limit raised).
- **`GL_EXT_YUV_target` on v9.** The camera's video stabiliser renders straight
  into NV12/NV21 buffers, and the YUV render-target descriptor existed only for
  v10+. A linear NV12/NV21 EGLImage is now a colour buffer through
  `GL_TEXTURE_EXTERNAL_OES` (`layout(yuv)` outputs,
  `__samplerExternal2DY2YEXT`): the tile buffer holds (Y, U, V) as RGBA8, the
  driver treats such a target as RGBA8 everywhere, and only the write-back
  descriptor is a YUV one with the chroma order of the image. Clear, shader
  writes, a YUV-to-YUV copy and a partial redraw give the same bytes as r54p1
  (including at 1920×1080), and the camera service records stabilised 1080p at
  29.9 fps with the library bound. AFBC or tiled YUV is refused, not
  misrendered.
- **The 131 old VK-CTS failures are fixed.** They were not pre-existing after
  all: mirrored texel offsets wider than the mip level (129 cases, the blob
  shares the fault and our shaders now correct it), atomic results lost between
  a vertex shader and a varying (2), and two older finds (atomics in geometry
  shaders, transform feedback of indexed draws, restarts and overruns). On the
  fixed code the 13,519 cases are **7,497 pass, 0 fail, 6,022 skip** and the
  23,395 geometry / tessellation / feedback cases **8,564 pass, 0 fail, 14,831
  skip**, with a clean kernel log.
- **Two texture bugs that every ROM since Build 15 carried are fixed.**
  `texture(s, uv).a` / `.g` / `.b` returned red when the coordinate is the
  shader's first varying, and texture fetches landed at a garbage position when
  the shader's only other varying is flat (half a pixel off with
  `interpolateAt*`). Both were our own regressions from 12-14, both are fixed
  in this tree, and neither is in any ROM yet (the probes `texmask` and
  `fetchpos` fail on the installed Build 19 and pass here; the GLES mustpass
  never saw either).
- **16-bit shaders and pilot shaders, and where they leave performance.**
  RelaxedPrecision math, temporaries, texture results, linked varyings, selects
  and BLEND colours compile to 16-bit Valhall code (with a race fixed: a
  varying load now waits for a fused texture fetch in front of it), and what
  only depends on uniforms is computed once per draw by a one-thread compute
  job instead of per pixel. On Bleach: Soul Resonance's 265 fragment shaders
  this is 86,504 → 66,566 instructions, and against the blob's own estimates
  FMA 1.45× → 1.13×, CVT 2.35× → 1.76×, SFU 1.98× → 1.27×; the picture stays
  at the blob's (mean pixel error 0.00969). On the phone, the school-roof spot
  in Bleach runs **42.6 fps** (fork at the last public snapshot: 40.4, the blob
  r54p1 45.0), ZZZ sits at its 30 fps cap, and the whole system runs on this
  tree through the `rs4-mesa` module. ZZZ's extra compute work is the game's
  own (96 dispatches per frame against the blob's 64: it picks more effects
  from what the driver advertises). A Full-LTO, both-ABI handoff candidate is
  gated (491,583 CTS results without a regression) and awaiting a long play
  session before it goes into a ROM.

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
- **Fixes**: narrow ASTC decode on v9, PUBG's MSRTT anti-aliasing hang, plus
  the usual `PAN_MESA_DEBUG` / `debug.mesa.*` knobs. `PAN_GL_EMULATED_STAGES=0`
  (Android: `debug.mesa.pan.gl.emulated.stages=0`) turns the emulated stages
  off and reports ES 3.1.
- **The register-pressure scheduler**: the fork's latency-hiding rule hoisted
  messages while pressure stayed under the original order's maximum, which
  handed back everything the pressure-greedy choice gained whenever the
  original order was over budget (Unity's largest fragment shader was scheduled
  at ~100 registers, spilling 36 values with 63 fills). The scheduler now finds
  out what the block needs first, hoists only up to the next threshold the
  hardware cares about (32 registers = thread count, 64 = spilling), and for
  blocks that would still spill tries other tie-breaks and orders restricted to
  a window of the original one, keeping the lowest. Pressure is counted the way
  `bi_calc_register_demand` does: one width per value for both birth and death,
  live-out included, destinations rounded to powers of two. Shader 26
  93.5 → 67.5 ms (blob 55.5), spills 56 → 21 and fills 83 → 31 over the
  corpus, no shader worse than +1.6 %.
- **`st/mesa: link the driver shaders of cached programs too`**:
  `pipe_context::link_shader` had one caller, the full GLSL link. A program
  loaded from the shader cache or by `glProgramBinary` never reached it, so
  panfrost never learned the vertex shader's varying layout and compiled the
  fragment shader at draw time with descriptor-based `LD_VAR` instead of
  `LD_VAR_BUF`, without any of the position reuse and fused fetches built on
  top of it. Android gives every app a blob cache, so this hit every program an
  app had linked before. The link call moved into a helper that every path
  producing a linked program now calls; the cached corpus went 1.176× → 1.120×
  the blob, eight shaders 1.5-1.8× → ~1.0×.
- **`util/u_vbuf: zero the vertices next to an uploaded user array`**: Mali's
  IDVS shades vertices in aligned groups of 4, also the ones no index names.
  For client-side arrays those fetched stale bytes of the stream uploader, and
  a shader with a loop bound in an attribute could then loop for billions of
  iterations (the "flaky" dEQP `shaders.loops.*_dynamic_iterations.*_vertex`
  GPU hangs: soft reset, fault 0x4002). The upload is padded with zeroed
  group-slots on both sides of the user's data; r54p1 does not read past the
  array either.
- **`pan/format: R11G11B10F cannot be MSAA-averaged by the writeback before
  v11`**: `util_format_is_float16()` is false for R11G11B10F, so the check let
  the hardware average it, and on a Mali-G57 every pixel whose samples differ
  came out as garbage (values up to 53248.0 or NaN): coloured outlines on every
  edge in Unity's HDR + MSAA path, blocks of it once bloom spread them. PanVK
  now resolves such targets with its shader; the GL driver writes back sample 0
  as it already does for RGBA16F (stable, not anti-aliased). Found by running
  Bleach: Soul Resonance's 265 fragment shaders on both drivers.
- **`pan/bi: spill and fill values wider than 4 registers`**: `TEX_DUAL`
  returns up to 8 registers, but a TLS load or store takes at most 4, and the
  spill code asked for a 256-bit access that is unreachable in the builder and
  therefore anything in a release build. The rest of the value was never
  stored, and every fill read registers nobody had written: every character in
  Bleach: Soul Resonance (Vulkan) was a black silhouette, and black blocks once
  bloom spread the NaN. Spills and fills now split at vec4 boundaries, in the
  allocator's spilling and in the SSA one, and the fill skips the half nobody
  reads. This also fixed Monster Hunter Outlanders' crash: of its 7,536
  programs the ROM's driver crashed on 350, this fork on 0.
- **`panfrost: keep the transform feedback targets across driver blits`**: the
  blitter save told u_blitter that no stream-output target was bound, and
  u_blitter then restored exactly that. A blit the driver makes on its own (a
  copy for a mapping, a layout conversion) while transform feedback was active
  silently ended the capture: later draws wrote nothing and the queries stayed
  at 0.
- **`panvk/kbase: export a signalled sync_file for finished work`**:
  `vkGetFenceFdKHR` and `vkGetSemaphoreFdKHR` returned -1 when the GPU had
  nothing left to do. The spec allows it, but the blob always returns a file,
  and Unity's video player depends on that: on -1 it waits without a timeout
  for the fence that the export has just reset, so the render thread hangs
  (Bleach: Soul Resonance's title screen). One signalled sync_file is created
  per device and copies of it are returned for finished work.
- **`panvk/kbase: wait for the export barrier jobs at device destroy`**:
  exporting a fence or semaphore as a sync_file queues a WRITE_VALUE job behind
  the submission and a FENCE_TRIGGER behind that. The job is part of no
  submission, so neither `vkQueueWaitIdle` nor the destroy waited for it, and
  the destroy freed the buffer object that holds it: a page fault when it ran
  late. The destroy now waits until every FENCE_TRIGGER has reported (8 faults
  in 322 runs before, 0 in 1,463 after; the blob 0 in 119).
- **`driconf: stop hiding EXT_multisampled_render_to_texture from PUBG
  Mobile`**: the entry was a workaround for three bugs that are fixed now, and
  with in-game Anti-Aliasing on and the extension hidden, foliage was drawn as
  whole opaque cards. AA 4x: ~60 fps, a full match without a page fault or GPU
  reset.
- **`panfrost/kbase: reuse BO handles`**: kbase has no GEM handles, so the
  backend counted its own and never gave one back. Gallium keeps a per-batch
  array indexed by handle and walks it twice per batch, so every batch got
  slower the more buffers the process had ever created. Handles are now reused
  lowest-first through `util_idalloc` like GEM handles are. Monster Hunter
  Outlanders' village: 14.7 fps with 38 ms of driver CPU per frame, now 29.8
  fps with 8.5 ms (the blob: 29.8 fps, 8 ms); 17 minutes of play including a
  hunt showed no return of the growth.
- **`panvk/v9: cut compute jobs into tasks that fill warps and cores`**
  (`pan_split_dispatch_v9()`): a Vulkan dispatch ran one workgroup per warp and
  the GL driver one core. Compute probes run 1.2–70× faster with the same
  results and ZZZ drops 31.4 → 30.7 M GPU cycles per frame.
- **`panvk/v9: link the varyings of vertex and fragment shaders`**: PanVK now
  links the two stages, so a fragment shader's varyings are laid out to match
  the vertex shader's: Bleach 38.1 → 40.1 fps at the same picture.
- **`panvk/v9: implement vkCmdEndRendering2KHR`** (advertised, not implemented
  on v9: its 15 cases crashed) and **`panvk/v9: give vertex shaders their view
  index`** (`gl_ViewIndex` in a vertex shader was garbage; the multiview group
  goes 234 bad cases → 65, none worse).
- **`panvk/v9: keep up to 112 uniform words in registers`** (was 32): Bleach
  33.4 → 38.2 fps with the same pixels, and **`panvk/v9: do not cut render
  passes that fit in the tiler heap`**: Bleach 24.3 → 33.3 fps. Together with
  the varying link and the 16-bit/pilot work above these take Bleach from
  24.3 to 42.6 fps on the same spot of the same build of the game.
- **`pan/bi: 16-bit and pilot-shader compiler work`** (all on v9, each behind
  a `PANVK_V9_NO_*` / `PAN_NO_*` switch): texture coordinates stay at 32 bits,
  mediump comparisons run in 16 bits, RelaxedPrecision math, temporaries,
  texture results and linked varyings compile to 16 bits, a mediump math that
  fills one lane stays in 32 bits, selects avoid the slow SFU `MUX`, BLEND
  takes mediump colours in 16 bits, `nir_opt_preamble` lets a driver keep
  instructions out of the preamble, and the pilot pass hoists what only
  depends on uniforms into a one-thread compute job per draw. Also fixed on
  the way: a varying load that did not wait for a fused texture fetch in front
  of it (random wrong half quads with 16-bit math), a stack overflow in the
  compiler (both results of a `TEX_DUAL` split across a spill boundary), a
  16/32-bit mix-up behind a geometry shader, stale NIR metadata after the
  uniform preprocessing, and a tessellation evaluation shader that needed more
  than one variant.
- **Vulkan/GL fixes of the same weeks**: texel offsets with
  `GL_MIRRORED_REPEAT` (Vulkan and GL), transform feedback of indexed draws,
  primitive restarts, overruns and indirect draws, the atomics of vertex and
  geometry shaders, `vkCmdEndRendering2KHR`, `gl_ViewIndex` in vertex shaders,
  and a geometry shader's outputs numbered without holes.
- **`pan/compiler: make loop exits that cannot change unconditional`**: a loop
  whose only exit tests a value that is invariant in the loop leaves in its
  first iteration or never, and without side effects in the loop the endless
  case has no result a shader could rely on, so the exit is taken. IDVS shades
  vertices in aligned groups of 4 and the ones past the last vertex read zero
  for their attributes (on the blob too), so a zero bound made such a loop
  endless: 5 s watchdog, GPU reset, device lost. Fixes dEQP-VK
  `do_while_dynamic_iterations.dowhile_trap_vertex`; no other case of the
  13,519 VK cases or the GLES mustpass differs, and Monster Hunter's 7,536
  programs give the same shader statistics.
- **`panfrost: GL_EXT_YUV_target on v9+`**: the YUV render-target descriptor
  was emitted for v10+ only; v9 has the same hardware path. A linear NV12/NV21
  EGLImage imported through the lowered two-plane formats is a render target:
  `is_format_supported()` says yes to the lowered formats as render targets,
  and to NV12/NV21 only for rendering and sampling together, so that imports
  keep picking the lowering. Non-linear (AFBC, tiled) YUV is refused with a log
  line instead of misrendering.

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
