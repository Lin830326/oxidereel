# oxidereel (PyPI)

Zero-dependency Python CLI & API wrapper for **[OxideReel](https://github.com/Lin830326/oxidereel)** — the pure-Rust + `wgpu` headless GPU video & motion-graphics engine for AI agents.

Automatically fetches the native prebuilt OxideReel binary for Windows (`x64`), macOS (`arm64` / `x64`), or Linux (`x64`) from GitHub Releases — **no Rust compiler, no Headless Chromium, no MoviePy CPU bottleneck**.

## Quickstart

```bash
pip install oxidereel
# or run without installing via uvx:
uvx oxidereel frame film.json 45 -o preview.png
```

### CLI & MCP Server

```bash
oxidereel frame film.json 45 -o preview.png
oxidereel render film.json -o out.mp4
oxidereel mcp
```

### Python API

```python
import oxidereel

oxidereel.frame("film.json", 45, "preview.png", overrides={"crt_strength": 0.15})
oxidereel.render("film.json", "out.mp4", encoder="auto")
```

## License

MIT — see https://github.com/Lin830326/oxidereel/blob/main/LICENSE
