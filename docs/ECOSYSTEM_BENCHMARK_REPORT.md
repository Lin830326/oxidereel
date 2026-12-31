# OxideReel Cross-Ecosystem Capability Inventory, v0.2.0 Architecture & Benchmark Verification Report

> **Repository Path**: `c:\Users\USER\Documents\GitHub\oxidereel`  
> **Target Engine Version**: `oxidereel v0.2.0` (Rust edition 2021, `wgpu = "24"`, 7 pure-Rust Cargo dependencies)  
> **Reporting Standard**: Strict Evidence Mode (`benchmark`) — Every external ecosystem capability cites verifiable official documentation URLs, package versions, or API symbols. Every metric strictly separates external specifications/historical baselines from live locally measured results in `target/benchmark_report.json` and `docs/LOCAL_BENCHMARK_RUN.md`.

---

## Chapter 1. Cross-Ecosystem Capability Inventory & Verification Matrix

To ground `oxidereel`'s design and long-term parity targets, this chapter inventories six representative video/motion-graphics ecosystems — **Remotion (JS/TS)**, **MoviePy (Python)**, **Manim Community (Python)**, **PyAV (Python)**, **ffmpeg-python (Python)**, and **Bloodshot (Blood)** — across six technical dimensions using official documentation and package registries.

### 1.1 Six-Ecosystem Specification & Reference Summary

| Ecosystem | Verified Version / Package ID | Core Paradigm | License & Runtime Dependencies | Official Reference URLs |
| :--- | :--- | :--- | :--- | :--- |
| **Remotion** | `remotion` / `@remotion/renderer` `4.0.x` (`4.0.550–4.0.552`; docs also note `v5.0` direction) | Declarative React component tree + frame-indexed functions | Node.js + Headless Chromium + FFmpeg (commercial scale subject to Remotion license) | `https://www.remotion.dev/docs/`<br>`https://www.remotion.dev/docs/ai`<br>`https://www.npmjs.com/package/@remotion/renderer` |
| **MoviePy** | PyPI `moviepy` `2.2.1` (contrasted with v1.x) | Imperative/functional Python `Clip` immutable transform pipeline | Python + NumPy + Pillow + FFmpeg (v2 removes mandatory ImageMagick reliance) | `https://zulko.github.io/moviepy/`<br>`https://pypi.org/project/moviepy/`<br>`https://github.com/Zulko/moviepy` |
| **Manim Community** | PyPI `manim` `0.19.2` series (`0.22.x` also released; distinct from `manimgl`) | Mathematical object (`Mobject`) state machine + timeline animation queue (`Scene.play()`) | Python + Cairo / OpenGL + FFmpeg + optional LaTeX (TeX Live / MiKTeX) & Pango | `https://docs.manim.community/`<br>`https://pypi.org/project/manim/` |
| **PyAV** | PyPI `av` (`17.0.1` summary; local Python env verified `av 18.1.0`) | Low-level Pythonic memory & packet bindings to FFmpeg C libraries | Python + bundled or system `libavformat` / `libavcodec` / `libswscale` / `libswresample` | `https://pyav.org/docs/`<br>`https://pypi.org/project/av/`<br>`https://github.com/PyAV-Org/PyAV` |
| **ffmpeg-python** | PyPI `ffmpeg-python` `0.2.0` | Fluent directed acyclic graph (DAG) filter builder | Python + external `ffmpeg` CLI executable | `https://github.com/kkroening/ffmpeg-python`<br>`https://pypi.org/project/ffmpeg-python/` |
| **Bloodshot** | `anomalyco/bloodshot` (pinned to Blood `0.0.23`, `v0.1.0` toolchain) | Code-first native filmmaking & deterministic per-frame render pipeline | Single ~5 MB native binary (MetalRT / WGSL-Vulkan / CPU; Windows experimental) | `https://github.com/anomalyco/bloodshot` |

---

### 1.2 Six-Dimension Cross-Ecosystem Comparison

#### Dimension A: Core Abstractions, Timeline & Compositing Model

| Ecosystem | Core Abstractions & Verified APIs | Timeline, Sequencing & Transition Model |
| :--- | :--- | :--- |
| **Remotion** | `<Composition>`, `registerRoot()`, `useCurrentFrame()`, `useVideoConfig()`, `interpolate()`, `spring()` | Layering via `<AbsoluteFill>`, frame offsets/durations via `<Sequence>`, sequential chaining via `<Series>`; `@remotion/transitions` adds `<TransitionSeries>`, `slide`, `fade`, `wipe`, `linearTiming`, `springTiming` for overlapping transitions. |
| **MoviePy (v2)** | **v2 removes `moviepy.editor`** in favor of root imports: `VideoFileClip`, `VideoClip` (`make_frame(t)`), `ImageClip`, `ImageSequenceClip`, `ColorClip`, `TextClip`, `CompositeVideoClip`, `AudioFileClip`, `CompositeAudioClip` | v2 shifts to an **out-of-place** immutable API (`.with_*()` and `.subclipped()` replacing `.set_*()`), concatenating with `concatenate_videoclips` and layering via `CompositeVideoClip` (v2 default `bg_color` changed to `(0, 0, 0)`). |
| **Manim Community** | `Scene` (`construct()`, `play()`, `wait()`, `add_sound()`), `ThreeDScene`, `Mobject`, `VMobject`, `Animation` (`Create`, `Transform`, `TransformMatchingTex`, `Write`, `.animate`), `ValueTracker`, `always_redraw` | Time-advancing declarative animation queue (`play()` advances scene clock and interpolates attributes), with reactive redrawing via `ValueTracker` + `always_redraw`. |
| **PyAV** | `av.open()`, `CodecContext`, `VideoFrame` (`to_image()`, `to_ndarray()`), `AudioResampler` (`resample()`) | **No timeline or compositor abstraction**: directly manipulates containers, streams, packets, and uncompressed frames with exact PTS/DTS access. |
| **ffmpeg-python** | `ffmpeg.input()`, `ffmpeg.output()`, `ffmpeg.concat()`, `.trim()`, `.overlay()`, `.hflip()`, `.drawbox()` | **Filter-graph DAG abstraction**: compiles chained method calls into FFmpeg `-filter_complex` graphs, relying on FFmpeg filter timelines and PTS expressions. |
| **Bloodshot** | Code-first scene graph, timeline cuts, sparse SDF sculpting, rigid-body physics (unexposed internals beyond published docs are omitted) | Deterministic independent per-frame timeline supporting timeline cuts and BeatGrid synchronization. |

#### Dimension B: Text, Media, Audio, 3D & Effects

| Ecosystem | Text & Typography | Image/Video Input & Effects | Audio & 3D / Advanced Graphics |
| :--- | :--- | :--- | :--- |
| **Remotion** | Full browser CSS / HTML / Web Fonts / SVG layout; `@remotion/captions` (`toCaptions()`) for subtitles and word-level timing | `<OffthreadVideo>` frame extraction, CSS filters/transforms, Canvas/SVG, `@remotion/lottie` (`<Lottie>`), `@remotion/skia`; `@remotion/media-parser` & `@remotion/webcodecs` (docs note Mediabunny migration) | `<Audio>` multi-track mixing & volume envelopes; `@remotion/three` (`<ThreeCanvas>`) for Three.js WebGL 3D scenes. |
| **MoviePy (v2)** | v2 `TextClip` natively uses **Pillow** (requires explicit `.ttf`/`.otf` path), supporting space-free CJK wrapping and `bg_radius` without ImageMagick | `VideoFileClip` / `ImageClip` decoding, mask compositing; v2 replaces `.fx()` with OOP effect classes passed to `.with_effects([...])` (e.g., `vfx.CrossFadeIn`, `vfx.SlideIn`) | `AudioFileClip`, `CompositeAudioClip`, and `afx` module for audio mixing; no native 3D ray tracing or SDF engine. |
| **Manim Community** | `MathTex` (LaTeX formulas with `{{...}}` submobject splitting), `Text` (Pango multilingual typography) | Vector Bezier (`VMobject`) morphing, camera zoom, and coordinate axes | `add_sound()` audio insertion; `ThreeDScene` (`ThreeDCamera`, `set_camera_orientation()`, `move_camera()`, `begin_ambient_camera_rotation()`, `add_fixed_in_frame_mobjects()`). |
| **PyAV** | No text rasterization | Direct pixel format conversion (`libswscale` to RGB/RGBA/YUV420P and `ndarray`) | Audio sample-rate/channel/format conversion via `AudioResampler`; no graphics or compositor pipeline. |
| **ffmpeg-python** | Via FFmpeg `drawtext` and related filters | Full FFmpeg filter chain (crop, scale, overlay, color filters) | FFmpeg `amix` / `amerge` / `volume` filters; no 3D scene abstraction. |
| **Bloodshot** | 2D motion-graphics overlays | Sparse SDF sculpting, 2D motion graphics, and rigid-body physics | **ITU-R BS.1770-4** loudness mastering & **BeatGrid** synchronization; **MetalRT** 3D path tracing on macOS arm64. |

#### Dimension C: Render Pipeline & AI Agent Automation Interfaces

| Ecosystem | Render Pipeline & Hardware Acceleration | AI Agent & Automation Interfaces |
| :--- | :--- | :--- |
| **Remotion** | Headless Chromium + React + Node.js + FFmpeg (`renderMedia()` / `renderStill()`). GPU/WebGL/WebGPU requires `--gl=angle` / `angle-egl` (auto in v5.0; Lambda/Cloud Run default to `swangle` software rendering); `@remotion/lambda` enables cloud sharded rendering. | **Legacy `@remotion/mcp` docs server is retired.** Current official AI workflows: (1) **Agent Skills** (`npx remotion skills add` / `npx skills add remotion-dev/skills`); (2) **Remotion Studio WebMCP** (in-browser geometry inspection, playback & timeline control); (3) `https://remotion.dev/mcp` (OAuth HTTP MCP for commercial license account management only); (4) `https://www.remotion.dev/docs/ai` (`.md` docs endpoint). |
| **MoviePy (v2)** | **CPU-only**: NumPy (`H×W×3` uint8 arrays) per-frame evaluation + Pillow rasterization + FFmpeg subprocess pipe. No native GPU shader compositor. | Imperative/functional Python scripts only; no built-in MCP server or declarative JSON schema. |
| **Manim Community** | **Dual renderers**: default `CairoRenderer` (CPU Cairo to PNG then FFmpeg); optional `OpenGLRenderer` (`--renderer=opengl`, `--enable_gui`) for GPU acceleration and live interactive preview. | CLI batch rendering `manim [OPTIONS] FILE [SCENE_NAMES]` (`-ql/-qm/-qh/-qp` quality presets, `-s` last frame, `-a` all scenes); no built-in MCP. |
| **PyAV** | **In-process C-level codec bindings**: directly links FFmpeg C libraries, avoiding subprocess startup and pipe serialization overhead, with exact frame/packet and hardware codec context control. | Low-level Python library used inside AI video analysis pipelines or custom encoders; no built-in MCP. |
| **ffmpeg-python** | Compiles Python DAG to `-filter_complex` and spawns `ffmpeg` via `subprocess.Popen` (`.run()` / `.run_async(pipe_stdin=True, pipe_stdout=True)`). | Python script wrapper; no declarative state machine or MCP. |
| **Bloodshot** | Compiles to a single ~5 MB native binary using **deterministic per-frame rendering**; supports MetalRT / CPU / WGSL-Vulkan; optimized for macOS arm64 & Linux x86_64, Windows experimental. | CLI `--set` live parameter overrides and `--still` / `--pick` inspection workflows designed for AI Coding Agents (`SKILL.md` & external MCP). |

---

## Chapter 2. OxideReel v0.2.0 Architecture, Resolved v0.1 Limitations & Roadmap Completion

Following completion of the **P0, P1, and P2** engineering milestones, `oxidereel` evolved from its v0.1 single-shader + static-text prototype into a full pure-Rust, zero-C-dependency GPU motion-graphics, 3D/SDF, audio mastering, and live-preview engine while preserving full backwards compatibility with `examples/demo_film.json`.

### 2.1 `oxidereel v0.2.0` Module Inventory

| File | Role | Implemented v0.2.0 Capabilities |
| :--- | :--- | :--- |
| `Cargo.toml` | Package manifest | `version = "0.2.0"`, `edition = "2021"`, `license = "MIT"`, strict 7-crate dependency budget (`wgpu "24"`, `pollster "0.4"`, `bytemuck "1.21"`, `serde "1"`, `serde_json "1"`, `png "0.17"`, `ab_glyph "0.2"`), zero C/FFmpeg dev libraries, zero A-Lang dependencies, `[profile.release]` (`opt-level = 3`, `lto = "thin"`). |
| `src/lib.rs` | Public library exports | Exposes `animation`, `audio`, `code_card`, `engine`, `gltf_scene`, `mcp`, `media`, `preview`, `subtitle`, `template`, `timeline`, `vector`. |
| `src/timeline.rs` | Declarative timeline & validation | `FilmSpec`, `SceneSpec`, `TextOverlay` (`end: Option<f32>` + `effective_end`), `LayerSpec` tree (`id`, `parent`, `z_index`, `visible`, `mask_only`, `mask_layer`, `MaskMode`, `BlendMode`, `ChromaKeySpec`, `FilterSpec`, `LayerKind`), `TransitionSpec`, `BeatGridSpec`, `base_dir` relative asset resolution, and cycle/reference graph validation. |
| `src/animation.rs` | Keyframes, easing & physics | `AnimatableF32` (`Scalar`, `Keyframes`, `Spring`, `BeatReactive`); `linear`, `easeIn`, `easeOut`, `easeInOut`, `easeInOutCubic`, `cubicBezier` (Newton-Raphson + bisection), and deterministic RK4 damped spring ODE solver. |
| `src/media.rs` | Image, video & PNG sequences | Pure-Rust `png` fast-path + `ffmpeg`/`ffprobe` decoding for JPEG/WebP/MP4/MOV/WebM and Blender/image sequences (`image`, `video`, `image_sequence`) with decoded frame caching, `Contain`/`Cover`/`Stretch` fitting, normalized `crop`, and Ken Burns (`zoom_start/end`, `pan_start/end`). |
| `src/code_card.rs` | Monospace syntax-highlighted cards | Pure-Rust lexer (`rust`, `ts`/`tsx`/`js`/`jsx`, `python`, `wgsl`, `json`, `bash`, `generic`), themes (`tokyo_night`, `dracula`, `github_dark`, `light`), cross-platform monospace fonts + CJK fallback, `focus_lines` highlight bands + `dim_opacity`, line numbers, `scroll_y`, and annotation `badges`. |
| `src/vector.rs` | 2D vector path rasterizer | Pure-Rust SVG path `d` parser (`M/L/H/V/Q/T/C/S/A/Z`), adaptive curve/arc flattening, and 4×4 supersampled anti-aliased scanline rasterization (`NonZero` & `EvenOdd` fills + thick strokes). |
| `src/subtitle.rs` | Subtitles & karaoke timing | Pure-Rust `.srt`, `.vtt`, and `.ass`/`.ssa` parser (including `{\k}`/`{\kf}` tags) with proportional/explicit word-level karaoke highlighting. |
| `src/template.rs` | Parameterized templates | `FilmSpec::templates` recursive cycle-guarded expansion (`{{prop}}` string interpolation and `{"$prop": "..."}` typed `inputProps` substitution). |
| `src/audio.rs` | Multi-track mixing & BS.1770-4 | `ffmpeg` 48 kHz stereo `f32` PCM decode, clip trimming, `fade_in`/`fade_out`, RMS sidechain `duck_under`, RAII `TempFileGuard` WAV writer, two-stage K-weighted gated **ITU-R BS.1770-4** LUFS/LRA + 4× polyphase True Peak metering & normalization (`±0.5 LU` vs `ffmpeg ebur128`). |
| `src/gltf_scene.rs` & `src/scene3d.wgsl` | 3D, glTF 2.0, PBR & sparse SDF | Pure-Rust `.glb`/`.gltf` parser (BIN chunk, base64 data URI, external `.bin`, `u8`/`u16`/`u32`/non-indexed), procedural primitives (`Box`, `Sphere`, `Plane`, `Cylinder`, `Torus`), Cook-Torrance PBR shading, depth-occluded sparse SDF raymarching (`Union`/`SmoothUnion`/`Subtract`/`Intersect`), and animated/orbit cameras. |
| `src/engine.rs` & `src/compositor.wgsl` | 4-Stage GPU compositor & streaming | 128-byte `Uniforms` (`params`, `progress`, `global_time`, `total_duration`, `BeatGrid`), `wgpu::Limits` pre-check (4K/8K) + `--fallback-adapter`, `OverlaySig` complete cache key, Porter-Duff `over` multi-line CJK/Latin `rasterize_text`, `HashMap<PathBuf, Vec<u8>>` font cache, 4-stage compositing (Stage A background/transitions → Stage B hierarchical Layer Tree + 3D → Stage C `TextOverlay`/subtitles bloom/halo → Stage D ACES/CRT/sRGB/grain), `contact-sheet`, `render_mp4_range` sharding, and `ffmpeg` stderr tail capture. |
| `src/mcp.rs` | Stdio JSON-RPC 2.0 MCP server | Persistent `GpuEngine` cache keyed by `(width, height, force_fallback)`, `overrides` & `fallback_adapter` support, tool-name-first dispatch, `-32601` for unknown methods with `id`, `"isError": true` on failures, and all 8 tools (`oxidereel_validate`, `oxidereel_frame`, `oxidereel_render`, `oxidereel_pick`, `oxidereel_contact_sheet`, `oxidereel_shard`, `oxidereel_merge`, `oxidereel_loudness`). |
| `src/preview.rs` | Local HTTP + WebSocket preview | Pure-Rust `TcpListener` + SHA-1/Base64 RFC 6455 WebSocket server (`GET /`, `/api/spec`, `/api/frame/<idx>`, `/ws`) supporting `--port 0`, case-insensitive headers, masked/unmasked frames, Ping/Pong/Close, and live `--set` parameter rendering. |
| `src/main.rs` | Hardened CLI entrypoint | Graceful `[ERROR]` exit code `1` on malformed/dangling arguments; subcommands `frame`, `pick`, `contact-sheet`, `render`, `shard`, `merge`, `preview`, `loudness`, `mcp`. |

---

### 2.2 Resolution of All 10 Source-Verified v0.1 Limitations

Every defect identified during the v0.1 source audit has been fixed and verified in `v0.2.0`:

| # | v0.1 Limitation | v0.2.0 Resolution Status |
| :---: | :--- | :--- |
| 1 | `FilmSpec::params` ignored by GPU `Uniforms` & WGSL | **Resolved**: Expanded `Uniforms` to exact 128-byte `#[repr(C)]` layout wiring `speed`, `intensity`, `scale`, `frequency`, `exposure`, `grain`, `vignette`, `hue_shift`, `p0..p7`, sorted custom keys, `progress`, `global_time`, `total_duration`, and `BeatGrid` fields into `compositor.wgsl`. |
| 2 | `update_overlay_if_needed` hashed only `(text, alpha)` | **Resolved**: Replaced `u64` hash with `OverlaySig` (`Uninitialized` / `Empty` / `Hash(u64)`) hashing every active overlay's text, quantized alpha, `x`, `y`, `size`, `color`, `tracking`, `align`, `max_width`, `line_height`, `font_path`, `start`, `end`, `fade`, scene duration, and count. |
| 3 | Single-line `rasterize_text` & max-alpha overwrite | **Resolved**: Added `\n` splitting, greedy CJK/Latin `max_width` wrapping, `left`/`center`/`right` alignment, configurable `line_height`, and zero-division-guarded Porter-Duff `over` blending. |
| 4 | Hardcoded 5 English fonts without CJK fallback | **Resolved**: Added `font_path` on `FilmSpec` and `TextOverlay` (explicit invalid paths return `Err`), `HashMap<PathBuf, Vec<u8>>` font cache, and cross-platform Windows/macOS/Linux CJK `.ttc`/`.ttf` fallback chain via `FontRef::try_from_slice_and_index`. |
| 5 | Unchecked `wgpu::Limits::default()` & no fallback adapter | **Resolved**: Pre-checks `width * height * 4` against `adapter.limits()` before `request_device`, raises storage buffer limits to support 4K/8K when hardware permits, returns clean `Err` on oversized canvases, and supports `--fallback-adapter` / `OXIDEREEL_FORCE_FALLBACK_ADAPTER`. |
| 6 | `TextOverlay::end` defaulted to `999.0` | **Resolved**: Changed `TextOverlay::end` to `Option<f32>` (`#[serde(default)]`) with `effective_end(scene_duration)` defaulting to full scene duration. |
| 7 | `spec.audio` resolved from CWD & `ffmpeg` `stderr` discarded | **Resolved**: Added `FilmSpec::base_dir` to resolve `spec.audio` and all asset paths relative to `film.json`, and piped `ffmpeg` `stderr` on a reader thread to report the trailing diagnostic lines on failure. |
| 8 | CLI `.expect()` panic on bad `frame_idx` & silent `--set` drops | **Resolved**: Replaced `.expect()` and silent skips with typed `Result<..., String>` parsers that emit `[ERROR] ...` and exit with code `1`. |
| 9 | MCP missing GPU cache, `overrides`, `-32601`, `isError: true` | **Resolved**: Added `EngineCache` by `(width, height, force_fallback)`, `overrides` & `fallback_adapter` properties, tool-name-first validation, JSON-RPC `-32601` for unknown methods with `id`, and `"isError": true` on tool errors. |
| 10 | Single-shader + text-array pipeline architectural gap | **Resolved**: Built the 4-stage compositor, media I/O, Layer Tree, `CodeCard`, animations, transitions, 2D vectors, subtitles, multi-track audio + BS.1770-4, 3D glTF/SDF, `inputProps` templates, sharded render/merge, HTTP/WS preview, and `--pick`/contact-sheet workflows. |

---

### 2.3 P0 → P1 → P2 Roadmap Execution Status

- **P0 (Core Robustness & Contract Fixes)**: **100% Complete** — All 10 items above fixed and regression-tested.
- **P1 (Media I/O, Layer Tree & Motion Graphics)**: **100% Complete** — `media.rs` (Image / Video / Blender PNG sequences + Ken Burns), `code_card.rs` (syntax-highlighted monospace cards with `focus_lines` & `badges`), `LayerSpec` affine tree + masks + blend modes, `animation.rs` (keyframes + cubic-bezier + RK4 springs), overlapping scene transitions, `vector.rs`, `subtitle.rs` (SRT/VTT/ASS + karaoke), and `audio.rs` (multi-track mixing + sidechain ducking).
- **P2 (Ecosystem Parity)**: **100% Complete** — `gltf_scene.rs` + `scene3d.wgsl` (glTF 2.0 + PBR + depth-occluded sparse SDF + programmable camera), BS.1770-4 LUFS/LRA/True Peak metering (`±0.5 LU` verified against `ffmpeg ebur128`), `BeatGrid`, `template.rs` (`inputProps`), `shard` + `merge`, `preview.rs` (pure-Rust HTTP + RFC 6455 WS), and `pick` + `contact-sheet`.

---

## Chapter 3. Test Matrix & Benchmark Verification Design

`oxidereel v0.2.0` verifies correctness and performance across **83 automated unit/integration tests** plus the reproducible end-to-end benchmark harness `scripts/run_benchmark.ps1`.

### 3.1 Verification Matrix (83 Tests + Benchmark Suite)

| Test Target / Script | Count | Scope & Objective Assertions |
| :--- | :---: | :--- |
| **`src/*` library unit tests** | **43** | Timeline defaults & cycle detection, `AnimatableF32` easing/bezier/RK4 springs, SVG `d` vector parsing & AA fill/stroke rasterization, SRT/VTT/ASS karaoke timing, `CodeCard` tokenization & badge rendering, `media` Ken Burns & crop math, `gltf_scene` `.glb`/base64/PBR parsing, BS.1770-4 K-weighting & LUFS accuracy, `template` recursive `inputProps` expansion, `preview` RFC 6455 WebSocket handshake/frame masking. |
| **`src/main.rs` CLI unit tests** | **1** | Rejects malformed `--set`, non-integer `frame_idx`, and dangling `-o`/`--set` flags cleanly without panicking. |
| **`tests/timeline_tests.rs`** | **11** | `demo_film.json` load invariants (`1920x1080@30fps`, `5` scenes, `12.3s`, `369` frames), `TextOverlay::end: Option<f32>` (`effective_end`), `--set` overrides, `resolve_frame`, cycle/unknown-parent rejection, transitions, `inputProps` templates, and error boundaries. |
| **`tests/engine_render_tests.rs`** | **11** | RGBA buffer invariants, byte-for-byte render determinism, 6-shader & `crt_strength` L1 pixel differentiation, `params` (`speed`, custom keys) uniform pixel differentiation, multi-line & CJK text wrapping + alignment, Porter-Duff blending & `OverlaySig` cache invalidation, 4K/8K `wgpu::Limits` pre-check, PNG/H.264 MP4 container verification (`ffprobe`), hierarchical Layer Tree masks/blend modes, `CodeCard`, `Vector`, `Image`/`ImageSequence` Ken Burns, overlapping transitions, and `Scene3D` glTF/SDF rendering. |
| **`tests/cli_mcp_tests.rs`** | **6** | CLI `frame` (`--set`), `render` MP4, nonzero exit codes on bad args, `pick` & `contact-sheet`, `shard` + `merge` parity against single-pass `render`, `loudness` JSON output, and full MCP stdio lifecycle (8 tools, cached `GpuEngine`, `overrides`, `-32601` on unknown methods with `id`, `"isError": true`, malformed JSON recovery). |
| **`tests/p1_p2_tests.rs`** | **11** | Multi-track audio mixing & sidechain ducking, ITU-R BS.1770-4 loudness normalization cross-checked within `±0.5 LU` of `ffmpeg -af ebur128`, `BeatGrid` uniform & `BeatReactive` animation, `.glb` + sparse SDF occlusion, `shard` / `merge` frame-count & pixel equivalence, and live HTTP + RFC 6455 WebSocket `preview` server (`--port 0` ephemerally bound) end-to-end handshake, `/api/spec`, `/api/frame/0`, and WebSocket JSON frame rendering. |
| **`scripts/run_benchmark.ps1`** | **End-to-End** | Rebuilds `--release`, runs `cargo test` (parallel + `--test-threads=1`), runs N=3 1080p frame cold/repeat SHA-256 checks, 1080p (369f) & 720p (90f) MP4 streaming + `ffprobe`, 5-call MCP stdio round-trip, and v0.2.0 `contact-sheet`, `shard`+`merge`, and `loudness` benchmarks, writing `target/benchmark_report.json`. |

### 3.2 Execution & Isolation Principles

1. **No silent GPU test skipping**: `tests/engine_render_tests.rs` and `tests/p1_p2_tests.rs` fail hard if no GPU adapter is present unless `OXIDEREEL_ALLOW_NO_GPU=1` is explicitly set and the error is `"No suitable GPU adapter found"`. On CI without hardware GPUs (`ubuntu-latest` Mesa Lavapipe and `windows-latest` WARP), `OXIDEREEL_FORCE_FALLBACK_ADAPTER=1` exercises real `wgpu` rendering without skipping tests.
2. **Thread-safe resource serialization**: Heavy GPU/FFmpeg tests use `OnceLock<Mutex<()>>` and unique `std::env::temp_dir()` paths (`PID + test name + AtomicU64`) cleaned via RAII `Drop` guards.
3. **Zero CJK in public source**: Tests exercising CJK text wrapping use Unicode escapes (e.g., `"\u{4E2D}\u{6587}"`) so all repository files stay 100% ASCII/English.

---

## Chapter 4. Data Boundaries & Local Reproducibility Guide

To prevent confusion between external vendor claims, pre-refactor v0.1 observations, and verified v0.2.0 measurements, all figures in this repository follow three strict boundaries:

### 4.1 Data Provenance Boundaries

1. **Category A — External Official Specifications (Not Locally Executed Benchmarks)**:
   - Chapter 1 capabilities and versions for Remotion, MoviePy, Manim Community, PyAV, ffmpeg-python, and Bloodshot are sourced exclusively from their official documentation and package registries (URLs listed in §1.1).
2. **Category B — Historical Pre-Refactor v0.1.0 Observations (Superseded)**:
   - Prior v0.1.0 baseline observations (e.g., `32.02 ms` / `111.6 fps` historical README note, and `0 passed` before tests existed, followed by the 14-test v0.1.0 milestone run at `21.27 ms` / `146.1 fps`) are superseded by the v0.2.0 post-P0/P1/P2 benchmark run.
3. **Category C — Official v0.2.0 Reproducible Local Measurements (Authoritative)**:
   - All current v0.2.0 test counts (`83 passed, 0 failed`), build timings, N=3 cold vs repeat frame latencies, SHA-256 hashes, 1080p/720p `ffprobe`-verified MP4 streaming throughput, MCP stdio round-trip metrics, and `contact-sheet` / `shard`+`merge` / `loudness` benchmarks are recorded automatically by `scripts/run_benchmark.ps1` into:
     - Machine-readable JSON report: `target/benchmark_report.json`
     - Human-readable benchmark log: [docs/LOCAL_BENCHMARK_RUN.md](LOCAL_BENCHMARK_RUN.md)

### 4.2 Reproducing Locally (Windows PowerShell)

Run the following commands from `c:\Users\USER\Documents\GitHub\oxidereel`:

```powershell
# 1. Check and build debug + release binaries
cargo check
cargo build --release

# 2. Run the full 83-test suite (both parallel and single-threaded)
cargo test
cargo test -- --test-threads=1

# 3. Execute the reproducible benchmark harness and emit target/benchmark_report.json
powershell -ExecutionPolicy Bypass -File scripts/run_benchmark.ps1
```

`scripts/run_benchmark.ps1` automatically removes `target/bench_tmp/` in its `finally` block so the working tree remains clean.
