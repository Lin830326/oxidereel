<p align="center"><img src="docs/assets/oxidereel-logo.svg" width="380" alt="OxideReel"></p>

<p align="center"><strong>Code-first headless Rust + <code>wgpu</code> GPU video &amp; motion-graphics engine for AI agents.<br>Render deterministic 1080p/4K frames in milliseconds and stream straight to FFmpeg with zero Chromium, zero Node.js, and zero Python bottlenecks.</strong></p>

<p align="center">
  <a href="https://github.com/Lin830326/oxidereel/actions/workflows/ci.yml"><img src="https://github.com/Lin830326/oxidereel/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://crates.io/crates/oxidereel"><img src="https://img.shields.io/crates/v/oxidereel?color=0b7285" alt="Crates.io"></a>
  <a href="https://www.npmjs.com/package/oxidereel"><img src="https://img.shields.io/npm/v/oxidereel?color=cb3837" alt="npm"></a>
  <a href="https://pypi.org/project/oxidereel/"><img src="https://img.shields.io/pypi/v/oxidereel?color=3775a9" alt="PyPI"></a>
  <a href="https://github.com/Lin830326/oxidereel/releases/latest"><img src="https://img.shields.io/github/v/release/Lin830326/oxidereel?color=0b7285" alt="Latest Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/engine-Pure%20Rust%20%2B%20wgpu%2024-orange.svg" alt="Pure Rust + wgpu 24"></a>
  <a href="https://github.com/Lin830326/oxidereel"><img src="https://img.shields.io/github/stars/Lin830326/oxidereel?style=social" alt="Star on GitHub"></a>
</p>

<p align="center">
  <a href="#quickstart"><b>Quickstart</b></a> ·
  <a href="#measured-benchmark">Measured benchmark</a> ·
  <a href="#deep-head-to-head">4-Way Ecosystem Benchmark</a> ·
  <a href="#why-oxidereel">Why OxideReel</a> ·
  <a href="#whats-new-in-v030">What's New in v0.3.0</a> ·
  <a href="#v020-capabilities">Core Capabilities</a> ·
  <a href="#mcp-tools-reference">MCP Tools (8)</a> ·
  <a href="#contributing">Contributing</a> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="docs/DEEP_BENCHMARK_REPORT.md">Deep Benchmark Report</a>
</p>

---

> **100% pure Rust core · 7 Cargo crates · Zero C/FFmpeg dev headers · Zero telemetry.** Single native binary running on **Windows (Vulkan/DX12), macOS (Metal), and Linux (Vulkan)** with 8 built-in stdio MCP tools, local HTTP/WebSocket live preview, and deterministic GPU rendering.

**Give this to your coding agent** (Claude Code, Cursor, Codex, Antigravity, Gemini CLI):

```text
Clone https://github.com/Lin830326/oxidereel, run `cargo test`, then run `oxidereel contact-sheet examples/demo_film.json -o sheet.png` or mount `oxidereel mcp` as a stdio MCP server.
```

If OxideReel speeds up your video or AI agent pipeline, consider starring the repository: [![Star on GitHub](https://img.shields.io/github/stars/Lin830326/oxidereel?style=social)](https://github.com/Lin830326/oxidereel)

https://github.com/user-attachments/assets/528b13cc-0602-48d4-ba56-55a2d3a7d13b

*1080p 30 fps 99-part 6-wheel Cyber Racer exploded-view showcase — composited with English HUD, 18 px syntax-highlighted telemetry card, and broadcast ITU-R BS.1770-4 (`-14.3 LUFS`) audio in **5.91 s (50.75 fps, 4-shard)** / **10.39 s (28.87 fps, single process)** on RTX 3060 Ti.*

---

<a id="why-oxidereel"></a>

## Why OxideReel?

| Engine | Runtime | Windows NVIDIA GPU | Measured 1080p Composite Speed | AI Agent Ready |
| :--- | :--- | :---: | :---: | :---: |
| **Remotion** | Headless Chromium + React | ANGLE / WebGL / swangle | Browser render overhead | Skills / Studio WebMCP |
| **MoviePy / Pillow** | Python + NumPy + Pillow | CPU only | ~4-6 fps typical CPU | Script only |
| **Bloodshot** | Blood `0.0.23` native binary | Experimental on Windows | Fast on Apple Silicon | CLI + external MCP |
| **OxideReel v0.3.0** | **Single Rust binary + `wgpu` 24** | **Native Vulkan / DX12** | **126.8 fps procedural / 50.75 fps 4-shard 1080p plates (RTX 3060 Ti)** | **Built-in 8-tool MCP + HTTP/WS preview** |

---

<a id="measured-benchmark"></a>

## Measured Benchmark (v0.2.0 on Windows 11, NVIDIA RTX 3060 Ti, Vulkan)

Every metric below was measured on `2026-12-31` by running `scripts/run_benchmark.ps1` and recorded verbatim in `target/benchmark_report.json` (see [Local Benchmark Run](docs/LOCAL_BENCHMARK_RUN.md) for full hardware, toolchain, and `ffprobe` details):

| Benchmark Scenario | Measured Result | Verification Notes |
| :--- | :--- | :--- |
| **Full test suite** (`cargo test` & `--test-threads=1`) | **83 passed, 0 failed** | `40.35 s` parallel / `33.19 s` single-threaded; zero GPU tests skipped |
| **Single 1080p frame** (`oxidereel frame`, Frame #45, N=3) | **25.44 ms** repeat mean (**27.77 ms** cold) | `1,020.16 ms` repeat CLI wall-clock; **100% SHA-256 identical** across all 3 runs |
| **Full 369-frame 1080p MP4** (`oxidereel render`) | **2.91 s** stream (**126.8 fps**, **4.23x** real-time) | `4.029 s` CLI wall-clock (**91.59 fps**); `4,006,003 bytes` `h264 High` (`yuv420p`) |
| **90-frame 720p MP4** (`oxidereel render`) | **0.45 s** stream (**198.0 fps**, **6.67x** real-time) | `1.019 s` CLI wall-clock (**88.32 fps**); `647,091 bytes` `h264 High` |
| **Intermediate disk PNGs during `render`** | **0 bytes** | Direct GPU readback streamed via `rawvideo` pipe to `ffmpeg` |
| **MCP stdio 5-call round-trip** | **560.45 ms** total wall-clock | `initialize` + `tools/list` + `validate` + `frame` (`7.77 ms`) + `render` (`196.75 fps`) |
| **Contact sheet** (`4x2`, 320px thumbs, `demo_film.json`) | **1,006.74 ms** CLI wall-clock | Output PNG `693,836 bytes` |
| **Sharded render + stream-copy merge** (`2 x 45` 720p shards) | **90 frames** verified (`642,543 bytes`) | `1,014.42 ms` + `1,013.77 ms` shards, `1,015.16 ms` merge (`ffprobe` parity) |
| **BS.1770-4 loudness meter** (`oxidereel loudness`) | **-33.11 LUFS** / **-33.11 dBTP** | Measured on 2s `1 kHz` tone in `1,016.06 ms` CLI wall-clock |

---

<a id="deep-head-to-head"></a>

## Deep 4-Way Ecosystem Benchmark (Cyber Racer 6W Exploded View)

Apples-to-apples test on the exact same **300-frame (10.0 s) 1080p 30 fps 99-part 3D Exploded-View Cyber Racer** sequence + English engineering HUD + 128 BPM audio (all engines configured with official optimizations; full methodology, VMAF/SSIM/PSNR, 400% sharpness crops, and raw JSON telemetry in [Deep Benchmark Report](docs/DEEP_BENCHMARK_REPORT.md)):

<p align="center"><img src="docs/assets/benchmark_4way_visual.png" width="900" alt="OxideReel v0.2.1 4-Way Ecosystem Benchmark Chart"></p>

### Why OxideReel Wins at a Glance (5 Verified Advantages)

1. **100x–235x Faster AI Agent Visual Loop**: Persistent `oxidereel mcp` renders a live 1080p PNG plate + HUD preview in **`44.42 ms`** (`559 ms` / `55.7 MB` RAM cold CLI) vs. **`4,437 ms`–`10,451 ms`** and **`1.28–1.96 GB` RAM** for `remotion still` (MoviePy & PyAV have no built-in MCP loop). Iterating 20 layouts takes under 1 second instead of ~2 minutes.
2. **#1 Render Throughput (Single & 4-Shard Parallel)**: Beats every competitor on the exact same 300-frame 1.78 GB plate sequence — **`5.91 s` (`50.75 fps`, 4-shard)** and **`10.39 s` (`28.87 fps`, single)** vs. MoviePy v2 (`11.81 s`), PyAV+Pillow (`12.67 s`), and Remotion v4 (`13.68 s`), plus **`126.8 fps`** pure GPU procedural ceiling.
3. **2.7x Less RAM & 10.5x Less VRAM than Chromium (Zero Dependency Hell)**: Single native Rust binary (`cargo install oxidereel`) — no Node.js, no 130 MB Headless Chromium, no Python venv conflicts — producing a smaller MP4 (`5.38 MB` vs. `8.38 MB`) at higher SSIM (`0.9455` vs. `0.9327`).
4. **Only Engine with Built-In Native 3D (`.glb`/SDF) & Broadcast Loudness**: Renders 14 segmented `.glb` assemblies (63K tris) + SDF in **`33.60 s` (`8.93 fps`, `132 MiB` VRAM, `0 MB` disk temp)** — **10.1x faster** than Blender OptiX (`338.93 s`) — and is the only engine natively delivering YouTube/streaming-compliant **`-14.3 LUFS / -1.2 dBTP`** (ITU-R BS.1770-4) audio.
5. **Zero-Drift Determinism & Hardened Fault Defense**: **`0.0%`** repeat error rate, **`0.0%`** SHA-256 drift across runs, **`10/10` (`100%`)** adversarial CLI/MCP fault defense with `0` panics, `VMAF 97.52 / SSIM 0.9953` 4-shard parity, and proven 16K (`16384x16384`) rendering (`4.01 s`) with 32K preflight protection.

<p align="center"><img src="docs/assets/cyber_racer_contact_sheet.jpg" width="880" alt="OxideReel 99-Part Cyber Racer Exploded-View Contact Sheet"></p>

| Engine | 300f 1080p Wall Time | Effective FPS | AI Single-Frame Loop | Peak RAM | Delta VRAM | Broadcast Loudness | Error / Drift Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OxideReel v0.2 (4-Shard)** | **5.91 s** | **50.75 fps** | **44.42 ms** (MCP warm) | — | ~53 MiB/shard | **`-14.3 LUFS`** (`-1.2 dBTP`) | **0.0% / 0.0%** |
| **OxideReel v0.2 (Single)** | **10.39 s** (`31.9 fps` stream) | **28.87 fps** | **44.42 ms** (MCP warm) | 1,235.8 MB (`55.7 MB` still) | 53 MiB | **`-14.3 LUFS`** (`-1.2 dBTP`) | **0.0% / 0.0%** |
| **MoviePy v2 (`threads=8`)** | 11.81 s | 25.41 fps | N/A | 423.1 MB | 6 MiB | `-15.7 LUFS` (raw) | — |
| **PyAV + Pillow (C bindings)** | 12.67 s | 23.68 fps | N/A | **269.2 MB** | 0 MiB | `-15.6 LUFS` (raw) | — |
| **Remotion v4 (`--concurrency=8`)** | 13.68 s | 21.93 fps | `4,437 ms`–`10,451 ms` | 3,383.2 MB | 556 MiB | `-15.7 LUFS` (raw) | — |

- **Native 3D Track (`wgpu` vs. Blender 5.3 OptiX)**: OxideReel renders the 14-assembly `.glb` (63K tris) + Sparse SDF + Rust CodeCard exploded-view animation in **33.60 s (`8.93 fps`, `132 MiB` VRAM, `0 MB` disk temp)** vs. **338.93 s (`0.885 fps`, `1,669 MiB` VRAM, `1.78 GB` disk plates)** in Blender OptiX (**10.1x faster**, **12.6x less VRAM**).
- **Fault-Injection & Stress Proof**: **10/10 (`100.0%`)** adversarial CLI/MCP fault cases handled with `0` panics and `0` timeouts; 16K (`16384x16384`) frame rendered in `4.01 s`, 32K safely rejected at preflight; **4-shard vs. single parity `VMAF 97.52 / SSIM 0.9953 / PSNR 46.05 dB`**.

> **Full disclosure (roasting ourselves before Hacker News does):**
> 1. **Why is single-process `10.39 s` only ~14% faster than MoviePy's `11.81 s` here?** Because this track feeds **1.78 GB of raw 1080p PNG plates from disk** into the same CPU `libx264` encoder — even Rust can't cheat physics on disk PNG decoding and shared H.264 encoding in a single lane. The real gap blows open once you aren't disk-bound (**`126.8 fps` procedural GPU**), use **4-shard parallel rendering (`5.91 s` / `50.75 fps` — 2.0x faster than MoviePy, 2.3x faster than Remotion)**, or let an AI agent iterate via MCP (**`44.42 ms`** vs. Remotion's **`4.4–10.5 s`** — a 100x–235x speedup).
> 2. **Memory & 3D headroom (already improved in `v0.3.0`!):** In the original `v0.2.1` run above, `image_sequence` kept a large decoded-frame LRU cache (`1.24 GB` RAM; single-frame still stayed at `55.7 MB`). In **`v0.3.0`**, we shipped the streaming FFmpeg video decoder (`< 250 MB` engine footprint), GPU Stage B compositor, GPU-side `model_matrix` 3D instancing, glTF `baseColorTexture` + 4x MSAA + ACES HDR, and opt-in hardware encoders (`--encoder auto|h264_nvenc|hevc_videotoolbox|h264_vaapi`).

---

<a id="quickstart"></a>

## Quickstart

### Install

```bash
# Rust (crates.io)
cargo install oxidereel

# Node.js / AI Agents (zero-Rust prebuilt binary launcher)
npx oxidereel frame examples/demo_film.json 45 -o preview.png
npx -y oxidereel mcp

# Python (zero-Rust prebuilt binary launcher + Python API)
pip install oxidereel
# or: uvx oxidereel frame examples/demo_film.json 45 -o preview.png
```

Prebuilt single-file binaries for **Windows (`x64`)**, **macOS (`arm64` / `x64`)**, and **Linux (`x64`)** are also attached directly to [GitHub Releases](https://github.com/Lin830326/oxidereel/releases/latest).

### Prerequisites

- **FFmpeg & FFprobe** on `PATH` (runtime subprocesses only — zero C/FFmpeg dev libraries required to compile)
- **GPU driver** (Vulkan, DX12, or Metal) or `--fallback-adapter` / `OXIDEREEL_FORCE_FALLBACK_ADAPTER=1` for software rasterization (Mesa Lavapipe / Windows WARP)
- *(Only if building from source)* **Rust** 1.80+ (`cargo`, `rustc`)

### Build & Run

```bash
cargo build --release

# 1. Inspect a single frame in milliseconds (ideal for AI visual verification gates)
./target/release/oxidereel frame examples/demo_film.json 45 -o preview.png

# 2. Override timeline or shader parameters without editing film.json
./target/release/oxidereel frame examples/demo_film.json 45 -o preview_clean.png --set crt_strength=0.15 --set exposure=1.1

# 3. Pick multiple key frames in one cached GPU pass
./target/release/oxidereel frame examples/demo_film.json --pick 0,45,90 -o frames_out
./target/release/oxidereel pick examples/demo_film.json --frames 0,45,90 -o frames_out

# 4. Generate a labeled visual contact sheet
./target/release/oxidereel contact-sheet examples/demo_film.json -o contact_sheet.png --cols 4 --rows 3 --thumb-width 480

# 5. Stream full 1080p MP4 directly from GPU to FFmpeg (zero intermediate PNGs; opt-in HW encoder)
./target/release/oxidereel render examples/demo_film.json -o demo_out.mp4
./target/release/oxidereel render examples/demo_film.json -o demo_out_nvenc.mp4 --encoder auto

# 6. Sharded multi-worker rendering and stream-copy merge
./target/release/oxidereel shard examples/demo_film.json --start-frame 0 --end-frame 180 -o shard_0.mp4
./target/release/oxidereel shard examples/demo_film.json --start-frame 180 --end-frame 369 -o shard_1.mp4
./target/release/oxidereel merge shard_0.mp4 shard_1.mp4 -o merged.mp4 --film examples/demo_film.json

# 7. Start the zero-dependency local HTTP + RFC 6455 WebSocket live preview server
./target/release/oxidereel preview examples/demo_film.json --host 127.0.0.1 --port 7878

# 8. Measure ITU-R BS.1770-4 loudness (LUFS / LRA / 4x True Peak dBTP)
./target/release/oxidereel loudness examples/demo_film.json --target-lufs -14.0

# 9. Run as a native stdio JSON-RPC 2.0 MCP server
./target/release/oxidereel mcp
```

---

<a id="whats-new-in-v030"></a>

## What's New in v0.3.0

- **Textured 3D glTF 2.0 PBR, 4x MSAA & ACES HDR**: Loads embedded GLB, base64 `data:` URI, and external relative `baseColorTexture` PNG/JPEG maps onto GPU (`Rgba8UnormSrgb`), adds `AlphaMode` (`Opaque`/`Mask`/`Blend`) + `doubleSided` back-face normal flipping, 4x MSAA with depth-resolve compute pass (`OXIDEREEL_3D_MSAA=1` override), glTF 2.0 §3.7.2.1 flat normals, GPU `model_matrix` instancing, and ACES HDR tonemapping.
- **GPU Stage B Compositor, Streaming Video & HW Encoders**: Moves Stage B layer compositing onto GPU (`stage_b.wgsl`) with O(1) box blur, streams video layers via sequential FFmpeg decoding (`< 250 MB` RAM), and adds opt-in `--encoder` (`auto`, `h264_nvenc`, `hevc_nvenc`, `h264_videotoolbox`, `hevc_videotoolbox`, `h264_vaapi`, `h264_qsv`, `h264_amf`) with BT.709 color tagging.
- **Audio, Animation & Subtitle Hardening**: 4x oversampled True Peak lookahead limiter, topological sidechain ducking validation, `f64` exact `BeatGrid`, O(1) analytical damped harmonic `SpringSpec`, half-open `[start, end)` vertical subtitle stacking, ASS karaoke/CJK spacing fixes, and SVG/CodeCard edge-case hardening.
- **Acyclic Modular Engine & Full Test Suite**: Refactored `src/engine.rs` into an acyclic `src/engine/{mod,stage_b,scene3d,overlay,encode}.rs` DAG (0 import cycles) with **113 passing unit & GPU integration tests** and `(size, mtime)` hot-reload cache invalidation. See [CHANGELOG.md](CHANGELOG.md) for the complete list.

---

<a id="v020-capabilities"></a>

## Core Capabilities (v0.2.0 – v0.3.0)

### P0 Core Robustness & Contract Fixes
- **Unbounded overlay duration**: `TextOverlay::end` is `Option<f32>`, defaulting to the full scene duration via `effective_end(scene_duration)` instead of truncating at `999.0s`.
- **Rich text layout & Porter-Duff compositing**: Multi-line `\n` splitting, greedy `max_width` wrapping (space-free CJK character wrapping + Latin word wrapping), `left`/`center`/`right` alignment, and zero-division-safe Porter-Duff `over` alpha blending.
- **Complete overlay cache key**: `OverlaySig` hashes all text, quantized alpha, position, size, color, tracking, alignment, `max_width`, `line_height`, `font_path`, timing, and active count.
- **Custom fonts & cross-platform CJK fallback**: Per-film and per-overlay `font_path` with `HashMap<PathBuf, Vec<u8>>` engine cache plus automatic Windows/macOS/Linux CJK `.ttc`/`.ttf` glyph fallback.
- **128-byte `Uniforms` & shader wiring**: `FilmSpec::params` / `SceneSpec::params`, `progress`, `global_time`, `total_duration`, and `BeatGrid` phase/pulse/index map deterministically into `compositor.wgsl` (`--set speed=2.0`, `--set intensity=...`, `--set exposure=...`, `--set grain=...`, `--set vignette=...`, `--set hue_shift=...`, plus `p0..p7` and custom keys).
- **4K/8K `wgpu::Limits` pre-check & software fallback**: Validates canvas buffer size against `adapter.limits()` before device creation, raises storage buffer limits where supported, and supports `--fallback-adapter` / `OXIDEREEL_FORCE_FALLBACK_ADAPTER=1`.
- **Relative asset resolution & FFmpeg diagnostics**: Resolves `spec.audio` and all media/font paths relative to `film.json`'s parent directory and captures `ffmpeg` `stderr` tails on failure.
- **Graceful CLI & hardened MCP server**: Clean exit code `1` `[ERROR]` messages on bad flags; persistent `GpuEngine` cache across MCP calls, `overrides` support, standard JSON-RPC `-32601` on unknown methods with `id`, and `"isError": true` on tool failures.

### P1 Media I/O, Hierarchical Layer Tree & Motion Graphics
- **4-Stage GPU Compositor**: Stage A (procedural background + overlapping scene transitions) -> Stage B (z-sorted hierarchical Layer Tree + hybrid 3D) -> Stage C (`TextOverlay` & subtitles with 9-tap bloom + contrast halo + 1.45x boost) -> Stage D (ACES Filmic tonemapping + CRT scanlines/vignette + sRGB gamma + film grain).
- **Image, Video & Blender PNG Sequences**: Pure-Rust `png` fast-path and `ffmpeg`/`ffprobe` decoding for JPEG/WebP/MP4/MOV/WebM/PNG sequences (`image`, `video`, `image_sequence`) with `contain`/`cover`/`stretch` fitting, normalized `crop`, **Ken Burns** (`zoom_start/end`, `pan_start/end`), chroma key, and pixel filters (`brightness`, `contrast`, `saturation`, `blur`, `grayscale`, `sepia`, `vignette`).
- **Native Monospace Syntax-Highlighted CodeCard**: Pure-Rust tokenizer (`rust`, `ts`/`tsx`/`js`/`jsx`, `python`, `wgsl`, `json`, `bash`, `generic`), themes (`tokyo_night`, `dracula`, `github_dark`, `light`), window chrome, `focus_lines` highlight band + `dim_opacity`, line numbers, `scroll_y` animation, and pill-shaped line annotation `badges`.
- **Hierarchical Layer Tree**: `parent` 2D affine inheritance (`x`, `y`, `anchor`, `rotation`, `scale_x`, `scale_y`, multiplicative `opacity`), cycle detection on load, `Alpha`/`Luma`/`InvertedAlpha` `mask_layer` mattes, `border_radius`, and `Normal`/`Multiply`/`Screen`/`Overlay`/`Add` blend modes.
- **Declarative Animation & Transitions**: Keyframe `linear`, `easeIn`, `easeOut`, `easeInOut`, `easeInOutCubic`, `cubicBezier(x1, y1, x2, y2)`, damped `spring` RK4 physics, `BeatReactive` animation, and overlapping `crossfade`/`slide`/`wipe`/`glitch`/`dissolve` scene transitions.
- **2D Vector Paths & Subtitles**: Pure-Rust SVG path `d` parser (`M/L/H/V/Q/T/C/S/A/Z`) with 4x4 supersampled anti-aliased fill/stroke rasterization (`NonZero` & `EvenOdd`), plus `.srt`/`.vtt`/`.ass` subtitles with word-level karaoke highlighting.
- **Multi-Track Audio Mixing**: `ffmpeg` 48 kHz stereo `f32` PCM decode, clip trimming, `fade_in`/`fade_out`, volume gain, and RMS envelope sidechain `duck_under` (`duck_db`, `duck_attack`, `duck_release`).

### P2 Ecosystem Parity
- **3D Scene, glTF 2.0, PBR & Sparse SDF**: `Scene3D` layer supporting pure-Rust `.glb`/`.gltf` loading (embedded BIN, base64 data URI, external `.bin`), primitive meshes (`Box`, `Sphere`, `Plane`, `Cylinder`, `Torus`), Cook-Torrance PBR materials, depth-occluded sparse SDF raymarching (`Union`, `SmoothUnion`, `Subtract`, `Intersect`), and animated/orbit cameras.
- **ITU-R BS.1770-4 Loudness & BeatGrid**: Two-stage 48 kHz K-weighting biquads, 400 ms 75%-overlap gating blocks, integrated LUFS, LRA, 4x polyphase oversampled True Peak (`dBTP`), target loudness normalization (verified within `±0.5 LU` of `ffmpeg ebur128`), and BPM `beat_grid` synchronization.
- **Parameterized `inputProps` Templates**: Reusable sub-timelines in `FilmSpec::templates` with recursive cycle-guarded expansion (`{{prop}}` & `{"$prop": "..."}`).
- **Sharded Render, Live Preview & Inspection**: Half-open `[start_frame, end_frame)` shard rendering + stream-copy `merge`, zero-dependency TCP HTTP + RFC 6455 WebSocket `preview` server (`GET /`, `/api/spec`, `/api/frame/<idx>`, `/ws`), and `--pick` / `contact-sheet` visual gates.

---

<a id="mcp-tools-reference"></a>

## MCP Tools Reference

Mount `oxidereel mcp` in any stdio MCP client (Claude Code, Cursor, Codex, Antigravity). Engine instances are cached in-memory by `(width, height, fallback_adapter)` for ~7-26 ms repeat frame turnaround:

| Tool | Required Arguments | Optional Arguments | Description |
| :--- | :--- | :--- | :--- |
| `oxidereel_validate` | `film_path` | `overrides` | Validate timeline schema, templates, layer graph, duration, and frame count. |
| `oxidereel_frame` | `film_path`, `frame`, `out_path` | `overrides`, `fallback_adapter` | Render a single RGBA PNG preview frame on GPU. |
| `oxidereel_render` | `film_path`, `out_path` | `start_frame`, `end_frame`, `overrides`, `fallback_adapter` | Stream full film (or frame range) directly to FFmpeg H.264 MP4. |
| `oxidereel_pick` | `film_path`, `frames`, `out_dir` | `overrides`, `fallback_adapter` | Batch-render explicit frame indices into `frame_XXXX.png` using one cached engine. |
| `oxidereel_contact_sheet` | `film_path`, `out_path` | `cols`, `rows`, `frames`, `thumb_width`, `overrides`, `fallback_adapter` | Render a labeled visual contact-sheet grid PNG. |
| `oxidereel_shard` | `film_path`, `start_frame`, `end_frame`, `out_path` | `overrides`, `fallback_adapter` | Render a video-only half-open `[start_frame, end_frame)` MP4 shard. |
| `oxidereel_merge` | `shards`, `out_path` | `film_path`, `overrides` | Concatenate MP4 shards via FFmpeg stream copy and optionally mux master audio. |
| `oxidereel_loudness` | `input_path` | `target_lufs`, `overrides` | Measure ITU-R BS.1770-4 integrated LUFS, LRA, and 4x True Peak dBTP. |

---

---

<a id="contributing"></a>

## Contributing

Contributions, bug reports, shader presets, and cross-platform benchmark runs are very welcome! OxideReel is built in the open to give Rust, AI-agent, and creative-coding workflows a fast, zero-bloat GPU rendering alternative.

### Ways to Contribute

| Channel | Link | Best For |
| :--- | :--- | :--- |
| **Bug Reports** | [Open a Bug Report](https://github.com/Lin830326/oxidereel/issues/new?template=bug_report.yml) | Render glitches, GPU/driver edge cases, CLI or MCP errors |
| **Feature & RFC Ideas** | [Request a Feature](https://github.com/Lin830326/oxidereel/issues/new?template=feature_request.yml) | New shaders, timeline primitives, encoders, or MCP tools |
| **Open Issues** | [Browse Issues](https://github.com/Lin830326/oxidereel/issues) | Picking up an existing task or discussing design trade-offs |
| **Pull Requests** | [Submit a PR](https://github.com/Lin830326/oxidereel/pulls) | Bug fixes, optimizations, tests, docs, and new examples |
| **Security Reports** | [SECURITY.md](SECURITY.md) | Reporting vulnerabilities privately (please do not open public issues) |

### High-Impact Community Areas (Open `good first issue` / `v0.4` Roadmap)

- **CLI & MCP Ergonomics**: `--version` / `--help` stdout flags ([#14](https://github.com/Lin830326/oxidereel/issues/14)), Frame 0 `start: 0.0` / `fade: 0.0` overlay visibility ([#15](https://github.com/Lin830326/oxidereel/issues/15)), and auto-creating parent output directories in MCP tools ([#16](https://github.com/Lin830326/oxidereel/issues/16)).
- **Packaging & Cross-Platform CI**: MSRV `rust-version` + CI package-version sync ([#17](https://github.com/Lin830326/oxidereel/issues/17)), macOS runner + npm/PyPI wrapper tests ([#18](https://github.com/Lin830326/oxidereel/issues/18)).
- **Shaders, Languages & Cross-Platform Benchmarks**: New WGSL post-processing presets, `CodeCard` syntax highlighters, and reproducible macOS (Apple Silicon Metal) / Linux (Vulkan) benchmark runs ([#19](https://github.com/Lin830326/oxidereel/issues/19)).

### Quick Contributor Workflow

1. Fork the repository and create a focused feature/fix branch from `main`.
2. Keep the core **100% pure Rust** (no C/FFmpeg dev libraries, Node.js, Python, or headless browser runtime dependencies) and all public docs/code in **English**.
3. Verify locally before opening your PR (use `OXIDEREEL_FORCE_FALLBACK_ADAPTER=1` on headless CI machines without a hardware GPU):

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test -- --test-threads=1
```

4. Open a [Pull Request](https://github.com/Lin830326/oxidereel/pulls) referencing any related issue. Full guidelines and community standards live in [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

---

## Documentation & Verification

- [Changelog (v0.2.0 – v0.3.0)](CHANGELOG.md)
- [Deep 4-Way Ecosystem Benchmark Report (Time, RAM/VRAM, Error Rate, VMAF & 400% Sharpness)](docs/DEEP_BENCHMARK_REPORT.md)
- [Ecosystem Benchmark & v0.2.0 Architecture Report](docs/ECOSYSTEM_BENCHMARK_REPORT.md)
- [Local Benchmark Run & Verified Measurements](docs/LOCAL_BENCHMARK_RUN.md)
- Run the automated test suite: `cargo test` (and `cargo test -- --test-threads=1`)
- Run the reproducible benchmark suite (Windows PowerShell): `powershell -ExecutionPolicy Bypass -File scripts/run_benchmark.ps1`

## License

MIT — see [LICENSE](LICENSE).
