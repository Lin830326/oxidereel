## Summary
<!-- Briefly describe what this PR changes and why (e.g. Fixes #12). -->

## Verification
- [ ] `cargo check` passes
- [ ] `cargo clippy --all-targets -- -D warnings` passes
- [ ] `cargo test` passes
- [ ] `scripts/run_benchmark.ps1` passes (if rendering or performance paths changed)
- [ ] Pure-Rust dependency boundary preserved (no C/FFmpeg FFI or unapproved runtime dependencies)
- [ ] All changed files, tests, docs, and commit messages are 100% English
- [ ] Commit messages and PR description contain no AI assistant `Co-Authored-By` trailers
