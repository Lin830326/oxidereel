# Contributing to OxideReel

Thank you for your interest in contributing to OxideReel!

## Architecture & Repository Rules

1. **Pure-Rust Core + External `ffmpeg` / `ffprobe`:** OxideReel keeps a minimal, pure-Rust dependency footprint (`wgpu`, `pollster`, `bytemuck`, `serde`, `serde_json`, `png`, `ab_glyph`). Do not introduce C/FFmpeg FFI bindings (`libav*`), Node.js, Python, or headless browser dependencies.
2. **100% Pure English Public Repository:** All tracked files -- including Rust source, comments, WGSL shaders, tests, documentation, scripts, commit messages, and PR descriptions -- must be written in clear English. Tests that verify Unicode or CJK glyph fallback and line wrapping must encode non-ASCII characters via Rust Unicode escapes (for example, `"\u{4E2D}\u{6587}"`) so source files stay pure ASCII/English.
3. **Human Commit Attribution Only:** Do not include AI assistant `Co-Authored-By` trailers in commit messages or pull request descriptions.
4. **Security Vulnerabilities:** Please do not open public issues for security bugs. Follow [`SECURITY.md`](SECURITY.md) to report privately.

## Local Setup & Verification

Prerequisites:

- **Rust** stable toolchain (`edition = "2021"`)
- **`ffmpeg` and `ffprobe`** available on `PATH`
- A **Vulkan, DX12, or Metal** GPU adapter (or set `OXIDEREEL_FORCE_FALLBACK_ADAPTER=1` to test with a software fallback adapter such as Mesa `lavapipe` on Linux or Microsoft WARP on Windows)

Run the standard checks before opening a pull request:

```sh
cargo check
cargo clippy --all-targets -- -D warnings
cargo test
```

On Windows, also verify the end-to-end benchmark harness:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_benchmark.ps1
```

## Pull Request Guidelines

- **Focused scope:** Keep pull requests small, cohesive, and well-tested.
- **Backwards compatibility:** Preserve existing CLI flags, MCP tool schemas, and `examples/demo_film.json` rendering behavior unless an intentional contract change is documented.
- **Tests first:** Include unit and integration tests for bug fixes, shader/compositor changes, and new timeline or media features.
- **License:** By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
