# OxideReel Local Test & Benchmark Run Report (`v0.2.0`)

> **Specification Reference**: `docs/ECOSYSTEM_BENCHMARK_REPORT.md` Chapters 3–4  
> **Measured Data Source**: `target/benchmark_report.json` (generated automatically by `scripts/run_benchmark.ps1`)  
> **Execution Timestamp (UTC)**: `2026-12-31T20:21:08.3101927Z`

---

## 1. Local Hardware & Toolchain Environment

| Component | Measured Specification / Version |
| :--- | :--- |
| **OS** | `Microsoft Windows 11 Pro` (`10.0.26300`, `64-bit`) |
| **CPU** | `12th Gen Intel(R) Core(TM) i5-12600K` (`10` Cores / `16` Logical Processors) |
| **GPU** | `NVIDIA GeForce RTX 3060 Ti` (Driver `32.0.16.1088`, `AdapterRAM: 4293918720` bytes; `wgpu` backend: `NVIDIA GeForce RTX 3060 Ti (Vulkan)`) |
| **Rust Toolchain** | `rustc 1.101.0 (4fe83d837 2026-12-22)` / `cargo 1.101.0 (6b5fa4792 2026-12-16)` |
| **FFmpeg / FFprobe** | `ffmpeg version 8.0.1-essentials_build-www.gyan.dev` / `ffprobe version 8.0.1-essentials_build-www.gyan.dev` |

---

## 2. Reproduction Commands & Build / Test Results

Executed at `c:\Users\USER\Documents\GitHub\oxidereel` (all exited with code `0`):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_benchmark.ps1
cargo check
cargo build --release
cargo test
cargo test -- --test-threads=1
```

### 2.1 Release Build & 83-Test Suite Summary (`target/benchmark_report.json`)

| Step | Command | Exit Code | Measured Elapsed | Breakdown |
| :--- | :--- | :---: | :---: | :--- |
| **Release Build** | `cargo build --release` | `0` | `19.25 s` | Clean optimized binary (`target/release/oxidereel.exe`) |
| **Parallel Tests** | `cargo test` | `0` | `40.35 s` | **83 passed, 0 failed** (`lib`: 43 in `2.65s`; `bin`: 1 in `0.00s`; `cli_mcp_tests`: 6 in `3.96s`; `engine_render_tests`: 11 in `9.67s`; `p1_p2_tests`: 11 in `11.52s`; `timeline_tests`: 11 in `0.02s`) |
| **Single-Threaded Tests** | `cargo test -- --test-threads=1` | `0` | `33.19 s` | **83 passed, 0 failed** (`lib`: 43 in `5.53s`; `bin`: 1 in `0.00s`; `cli_mcp_tests`: 6 in `4.26s`; `engine_render_tests`: 11 in `9.47s`; `p1_p2_tests`: 11 in `11.74s`; `timeline_tests`: 11 in `0.05s`) |

### 2.2 Test Suite Coverage (83 Tests Total)

- **Library Unit Tests (`src/*`, 43 tests)**: `timeline`, `animation` (easing/bezier/RK4 spring), `vector` (SVG path parser + AA fill/stroke), `subtitle` (SRT/VTT/ASS + karaoke), `code_card` (syntax tokenizer & badges), `media` (Ken Burns & crop), `gltf_scene` (`.glb`/base64/PBR), `audio` (BS.1770-4 K-weighting & mixing), `template` (`inputProps` expansion), `preview` (RFC 6455 handshake/frame masking).
- **Binary CLI Unit Tests (`src/main.rs`, 1 test)**: Malformed `--set`, invalid `frame_idx`, and dangling flag rejection without panicking.
- **`tests/timeline_tests.rs` (11 tests)**: `demo_film.json` invariants, `TextOverlay::end: Option<f32>` (`effective_end`), `--set` overrides, `resolve_frame`, cycle/unknown-reference rejection, transitions, `inputProps` templates, and error boundaries.
- **`tests/engine_render_tests.rs` (11 tests)**: RGBA invariants, byte-for-byte determinism, 6-shader & `crt_strength` L1 diffs, `params` (`speed` & custom keys) shader diffs, multi-line & CJK wrapping + Porter-Duff blending + `OverlaySig` cache invalidation, 4K/8K `wgpu::Limits` pre-check, PNG/H.264 MP4 container validation, Layer Tree masks/blend modes, `CodeCard`, `Vector`, `ImageSequence` Ken Burns, transitions, and `Scene3D` glTF/SDF rendering (all GPU tests executed natively on `NVIDIA GeForce RTX 3060 Ti (Vulkan)` with zero skips).
- **`tests/cli_mcp_tests.rs` (6 tests)**: CLI `frame` (`--set`), `render` MP4, nonzero error exits, `pick`, `contact-sheet`, `shard`+`merge`, `loudness`, and full MCP stdio lifecycle (8 tools, cached `GpuEngine`, `overrides`, `-32601` unknown method with `id`, `"isError": true`, malformed JSON recovery).
- **`tests/p1_p2_tests.rs` (11 tests)**: Multi-track audio mixing & sidechain ducking, BS.1770-4 loudness normalization cross-verified within `±0.5 LU` of `ffmpeg -af ebur128`, `BeatGrid` + `BeatReactive`, `.glb` + sparse SDF occlusion, `shard`/`merge` parity, and live HTTP + RFC 6455 WebSocket `preview` server end-to-end verification.

---

## 3. Single-Frame 1080p GPU Benchmark (`N=3`: Cold Run #1 vs Repeat Runs #2–#3)

Target: `examples/demo_film.json` (`1920x1080`), running 3 independent CLI invocations at **Frame #45** and **Frame #0** and hashing every PNG output with SHA-256:

| Target Frame | Timing Metric | Run #1 (Cold) | Runs #2–#3 (Repeat Mean) | Overall Mean (Min – Max) | Output Size | 3-Run SHA-256 Match |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Frame #45** | Engine `rendered in` | `27.77 ms` | `25.44 ms` | `26.22 ms` (`24.21 – 27.77 ms`) | `3,053,854 bytes` | **Yes (`true`)**<br>`83939C2B6A51F01287EBC628282D8ED0B72687F183083ED6461A405EA9D99CDD` |
| **Frame #45** | Full CLI Wall-Clock | `1345.86 ms` | `1020.16 ms` | `1128.72 ms` (`1014.17 – 1345.86 ms`) | — | — |
| **Frame #0** | Engine `rendered in` | `26.64 ms` | `23.62 ms` | `24.63 ms` (`21.71 – 26.64 ms`) | `2,968,480 bytes` | **Yes (`true`)**<br>`CD65B1D4F762B5244FB19B3B8483665569988F0E5877B4A39F19C7D0619C52D4` |
| **Frame #0** | Full CLI Wall-Clock | `1015.01 ms` | `1022.82 ms` | `1020.21 ms` (`1015.01 – 1025.70 ms`) | — | — |

> **Key Observation**: Of the ~`1.02 s` per-process CLI wall-clock time on repeat runs, GPU rendering and PNG encoding take ~`24–25 ms`; the remaining ~`995 ms` is one-time process startup, `wgpu` Vulkan adapter/device initialization, and system font loading — directly confirming the benefit of `oxidereel mcp`'s persistent `EngineCache` (`7.77 ms` frame turnaround).

---

## 4. Full MP4 Streaming Benchmark (`1080p` & `720p`) + `ffprobe` Validation

| Benchmark | Input Spec | Engine Stream Time / Rate | CLI Wall-Clock / Effective Rate | Real-Time Factor | Output Size | `ffprobe` Metadata |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1080p Demo Full Render** | `examples/demo_film.json`<br>`1920x1080 @ 30fps`, `369 frames` (`12.3s`) | `2.91 s`<br>(`126.8 fps`) | `4.029 s`<br>(`91.59 fps`) | **`4.23x`** (engine stream) | `4,006,003 bytes` | `codec_name=h264`, `profile=High`, `pix_fmt=yuv420p`, `1920x1080`, `r_frame_rate=30/1`, `nb_frames=369`, `duration=12.3`, `bit_rate=2602690`, `format=mov,mp4,m4a,3gp,3g2,mj2` |
| **720p Synthetic Short** | `target/bench_tmp/short_720p.json`<br>`1280x720 @ 30fps`, `90 frames` (`3.0s`) | `0.45 s`<br>(`198.0 fps`) | `1.019 s`<br>(`88.32 fps`) | **`6.67x`** (engine stream) | `647,091 bytes` | `codec_name=h264`, `profile=High`, `pix_fmt=yuv420p`, `1280x720`, `r_frame_rate=30/1`, `nb_frames=90`, `duration=3`, `bit_rate=1721242`, `format=mov,mp4,m4a,3gp,3g2,mj2` |

---

## 5. MCP Stdio JSON-RPC 2.0 Round-Trip Benchmark

Spawning `target/release/oxidereel.exe mcp` and sending 5 JSON-RPC requests (`initialize`, `tools/list`, `oxidereel_validate`, `oxidereel_frame`, `oxidereel_render`):

- **Total Round-Trip Wall-Clock**: `560.45 ms` (all 5 responses received, exit code `0`)
- **Protocol & Tools**: `protocolVersion = "2024-11-05"`; 8 registered tools (`oxidereel_validate`, `oxidereel_frame`, `oxidereel_render`, `oxidereel_pick`, `oxidereel_contact_sheet`, `oxidereel_shard`, `oxidereel_merge`, `oxidereel_loudness`)
- **`oxidereel_validate`** (`examples/demo_film.json`): `ok = true`, `resolution = "1920x1080"`, `fps = 30`, `scenes = 5`, `total_frames = 369`, `duration_sec = 12.3`
- **`oxidereel_frame`** (`320x180`, frame `5`): `ok = true`, engine `7.77 ms` (`NVIDIA GeForce RTX 3060 Ti (Vulkan)`), PNG `107,111 bytes`
- **`oxidereel_render`** (`320x180 @ 15fps`, `15 frames`): `ok = true`, engine `0.0762 s` (`196.75 fps`), MP4 `56,652 bytes`; `ffprobe`: `h264 (High)`, `yuv420p`, `320x180`, `15/1`, `nb_frames=15`, `duration=1`, `bit_rate=445624`

---

## 6. v0.2.0 Feature Benchmarks (`contact-sheet`, `shard`+`merge`, `loudness`)

| Feature | Command / Workload | Measured Result | Verification |
| :--- | :--- | :--- | :--- |
| **`contact-sheet`** | `oxidereel contact-sheet examples/demo_film.json --cols 4 --rows 2 --thumb-width 320` | `1,006.74 ms` CLI wall-clock | PNG `693,836 bytes` |
| **`shard` + `merge`** | `shard [0..45)` + `shard [45..90)` on `short_720p.json` (90f) + `merge` | `shard_0`: `1,014.42 ms`, `shard_1`: `1,013.77 ms`, `merge`: `1,015.16 ms` | `ffprobe` verified `h264 (High)`, `yuv420p`, `1280x720`, `30/1`, `nb_frames=90`, `duration=3`, `bit_rate=1709114`, `642,543 bytes` |
| **`loudness`** | `oxidereel loudness <2s 1kHz stereo 48kHz tone @ volume=0.25> --target-lufs -14.0` | `1,016.06 ms` CLI wall-clock | `integrated_lufs = -33.108 LUFS`, `true_peak_dbtp = -33.114 dBTP` |

---

## 7. Cleanup & Working Tree Hygiene

- `scripts/run_benchmark.ps1` removes `target/bench_tmp/` in its `finally` block (`Test-Path target\bench_tmp` is `False`).
- All integration tests clean up `std::env::temp_dir()` artifacts via RAII `TempFileGuard` implementations.
