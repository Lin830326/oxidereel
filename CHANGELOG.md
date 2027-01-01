# Changelog

All notable changes to **OxideReel** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2027-01-02

### Added
- **3D Scene & glTF 2.0 PBR Upgrade (`#10`)**:
  - Load and sample glTF/GLB `pbrMetallicRoughness.baseColorTexture` (GLB `bufferView`, base64 `data:` URI, and external relative PNG/JPEG) as `Rgba8UnormSrgb` GPU textures in `scene3d.wgsl`.
  - Support `AlphaMode` (`Opaque`, `Mask`, `Blend`), `alphaCutoff`, and `doubleSided` with opaque-then-blend draw ordering and `@builtin(front_facing)` normal flipping.
  - Probe and enable **4x MSAA** on `Rgba16Float` + `Depth32Float` with a dedicated depth-resolve compute shader (configurable via `OXIDEREEL_3D_MSAA=1`).
  - Apply **ACES Filmic HDR tonemapping** inside `scene3d.wgsl` before sRGB output and align SDF raymarch `max_t = 250.0` with camera `z_far`.
  - GPU `model_matrix` instancing with persistent vertex/index buffer and render-target caches.
- **Hardware Video Encoders & Color Accuracy**:
  - Add opt-in `--encoder` flag (`libx264` deterministic default, `auto`, `h264_nvenc`, `hevc_nvenc`, `h264_videotoolbox`, `hevc_videotoolbox`, `h264_vaapi`, `h264_qsv`, `h264_amf`) in CLI and Python `oxidereel.render(..., encoder=...)`.
  - Tag output streams with explicit BT.709 color metadata, guard odd canvas dimensions cleanly, and align audio trimming with `--start-frame`.
- **GPU Stage B Compositor & Streaming Video Decoder**:
  - Move Stage B hierarchical layer compositing onto GPU (`stage_b.wgsl`) with O(1) sliding-window box blur and empty-overlay fast-skip.
  - Stream video layers through a sequential FFmpeg decoder with bounded LRU caches, slashing full-timeline memory footprint below `250 MB`.

### Changed
- **Modular Acyclic Engine Architecture (`#21`)**: Split monolithic `src/engine.rs` into a strict acyclic DAG under `src/engine/{mod,stage_b,scene3d,overlay,encode}.rs` with zero circular imports.
- **glTF 2.0 Conformance (`#10`)**: Expand flat per-face normals per glTF 2.0 section 3.7.2.1 when `NORMAL` is omitted, preserve per-field glTF material overrides, and explicitly reject unsupported `extensionsRequired` (e.g., Draco/KTX2/meshopt) and `sparse` accessors.
- **Audio & Animation Precision (`#11`)**: Upgrade lookahead limiter to 4x oversampled True Peak detection with cosine attack ramp, upgrade `BeatGrid` to `f64` exact beat snapping, and replace `SpringSpec` RK4 integration with exact O(1) closed-form analytical damped harmonic physics.

### Fixed
- **Audio, Timeline & Encoding (`#11`)**: Clamp long-track `fade_in`/`fade_out` to effective visible timeline bounds, validate `duck_db`/finite loudness params/unknown or cyclic `duck_under` chains via topological sort, guard FFmpeg subprocesses with RAII `ChildGuard`, propagate `apply_overrides` to scene-level `crt_strength`/`params`, and fix `evaluate_keyframes` and `BeatExprSpec` (`subdivision < 1.0`).
- **Subtitles, Vector & CodeCard (`#12`)**: Switch subtitle cues to half-open `[start, end)` with multi-cue vertical stacking, fix ASS karaoke leading text and CJK/syllable spacing, preserve literal `<`/`>` expressions and `NOTEBOOK` WebVTT cue IDs, deduplicate SVG `Z` closing vertices, reject non-finite SVG numbers, subdivide collinear 180-degree cubic cusps, harden CodeCard lexing (ranges, method calls, hex literals, raw/triple-quoted strings, nested block comments), fix multi-badge collision layout and CJK/Emoji glyph widths, and cache `code_path` with `file_stamp`.
- **Templates (`#13`)**: Enforce caller `duration`/`id` precedence, assign unique IDs to unnamed multi-scene children, merge all non-default caller layer attributes, avoid false cycle errors on caller extra layers, support `null` prop fallback to `"default"`, and support `\{{` / `{{{...}}}` literal brace escaping.
- **Shard Merge, Hot-Reload Cache & CodeCard Deduplication (`#20`)**: Preserve single unmodified audio tracks during `merge_shards`, invalidate cached images/fonts/subtitles/glTF meshes on `(byte_len, mtime_nanos)` disk changes with bounded LRU caps, deduplicate `PreRenderedCodeCard` rendering while preserving rounded borders, and remove dead helpers.
- **Packaging & Security**: Build Linux release binaries on `ubuntu-22.04` for broader glibc compatibility, enforce `SHA256SUMS.txt` verification and Zip/Tar Slip path-traversal guards in npm/PyPI launchers, and harden MCP/preview server origin checks and JSON-RPC 2.0 compliance.

## [0.2.1] - 2026-12-31

### Added
- Published zero-dependency `oxidereel` launchers on **npm** and **PyPI** backed by automated cross-platform GitHub Release binaries (`Windows x64`, `macOS arm64/x64`, `Linux x64`).
- Added Deep 4-Way Ecosystem Benchmark report (OxideReel vs. Remotion v4, MoviePy v2, PyAV+Pillow, and Blender 5.3 OptiX) with VMAF/SSIM/PSNR, RAM/VRAM telemetry, and fault-injection results.
- Added `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, and issue/PR templates.

## [0.2.0] - 2026-12-30

### Added
- Complete P0–P2 pure-Rust + `wgpu` 24 video & motion-graphics engine: 4-stage GPU compositor, media/video/image-sequence I/O, hierarchical layer tree with masks and blend modes, syntax-highlighted `CodeCard`, SVG vector rasterizer, `.srt`/`.vtt`/`.ass` karaoke subtitles, multi-track audio mixing with BS.1770-4 loudness metering, native `Scene3D` (glTF/GLB + PBR + sparse SDF), parameterized templates, sharded rendering, HTTP/WebSocket live preview, and 8-tool stdio MCP server.
