# oxidereel (npm)

Zero-dependency npm CLI & MCP launcher for **[OxideReel](https://github.com/Lin830326/oxidereel)** — the pure-Rust + `wgpu` headless GPU video & motion-graphics engine for AI agents.

Automatically fetches the native prebuilt OxideReel binary for Windows (`x64`), macOS (`arm64` / `x64`), or Linux (`x64`) from GitHub Releases — **no Rust toolchain, no Headless Chromium, no Python required**.

## Quickstart

```bash
# Run directly with npx (no global install needed)
npx oxidereel frame film.json 45 -o preview.png
npx oxidereel render film.json -o out.mp4

# Mount directly as a stdio MCP server in Claude Code / Cursor / Codex / Antigravity
npx -y oxidereel mcp

# Or install globally
npm install -g oxidereel
oxidereel contact-sheet film.json -o sheet.png
```

## Programmatic Node.js Helper

```js
const { ensureBinary } = require("oxidereel");
const { execFileSync } = require("child_process");

(async () => {
  const bin = await ensureBinary();
  execFileSync(bin, ["render", "film.json", "-o", "out.mp4"], { stdio: "inherit" });
})();
```

## License

MIT — see https://github.com/Lin830326/oxidereel/blob/main/LICENSE
