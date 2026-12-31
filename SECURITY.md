# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.2.x   | :white_check_mark: |
| < 0.2   | :x:                |

## Reporting a Vulnerability

**Please do not open a public issue.** Report security vulnerabilities privately via GitHub's [private vulnerability reporting](https://github.com/Lin830326/oxidereel/security/advisories/new) and include:

- The OxideReel version, operating system, GPU adapter (or `OXIDEREEL_FORCE_FALLBACK_ADAPTER=1`), and `ffmpeg` / `ffprobe` version
- Minimal reproduction steps using synthetic/sample media (do not attach private keys, credentials, or proprietary assets)
- A description of the impact and what an attacker can achieve

We aim to acknowledge reports within 72 hours and publish details only after a coordinated fix is released.

## What Counts as a Vulnerability

Security reports are in scope when an untrusted `film.json` specification, media asset, CLI argument, MCP request, or live-preview client can trigger any of the following through OxideReel's own interfaces:

- Arbitrary command or argument injection when invoking external `ffmpeg` or `ffprobe` subprocesses
- Unintended filesystem read/write traversal outside expected asset/output paths via crafted `film.json`, `.gltf`, or MCP parameters
- Denial of service, unbounded memory growth, or process panics from malformed JSON, `.glb`/`.gltf`, `.srt`/`.vtt`/`.ass`, SVG paths, or oversized canvas dimensions bypassing `wgpu::Limits` validation
- Protocol framing bugs or crashes in the local HTTP/WebSocket live preview server (`oxidereel preview`)

## Known Limitations (Not Vulnerabilities)

These are documented design boundaries rather than vulnerabilities. Issues proposing hardening improvements are welcome:

- **`oxidereel preview` binds `127.0.0.1` without built-in authentication or TLS.** It is intended for local development and loopback previewing only; place an authenticated HTTPS reverse proxy in front of it if accessed across a network.
- **Timeline specifications reference local files** (media clips, audio tracks, fonts, `.glb`/`.gltf` meshes, and subtitle tracks) relative to the `.json` spec directory. Run OxideReel inside an isolated container or OS sandbox if processing untrusted third-party specifications.
- **Host driver and media tool boundaries:** Vulnerabilities inside host GPU drivers (Vulkan/DX12/Metal/lavapipe/WARP) or host `ffmpeg`/`ffprobe` binaries should be reported to their respective upstream maintainers.
