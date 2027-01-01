"use strict";

const { spawnSync } = require("child_process");
const fs = require("fs");
const https = require("https");
const os = require("os");
const path = require("path");

const PKG = require("../package.json");
const VERSION = PKG.version;
const REPO = "Lin830326/oxidereel";

function resolveTarget() {
  const plat = process.platform;
  const arch = process.arch;
  if (plat === "win32" && arch === "x64") {
    return { triple: "x86_64-pc-windows-msvc", archive: "zip", binName: "oxidereel.exe" };
  }
  if (plat === "darwin" && arch === "arm64") {
    return { triple: "aarch64-apple-darwin", archive: "tar.gz", binName: "oxidereel" };
  }
  if (plat === "darwin" && arch === "x64") {
    return { triple: "x86_64-apple-darwin", archive: "tar.gz", binName: "oxidereel" };
  }
  if (plat === "linux" && arch === "x64") {
    return { triple: "x86_64-unknown-linux-gnu", archive: "tar.gz", binName: "oxidereel" };
  }
  throw new Error(
    `No prebuilt OxideReel binary for ${plat}/${arch}. Install from source with: cargo install oxidereel`
  );
}

function cacheDir() {
  if (process.env.OXIDEREEL_CACHE_DIR) {
    return path.join(process.env.OXIDEREEL_CACHE_DIR, `v${VERSION}`);
  }
  if (process.platform === "win32") {
    const base = process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local");
    return path.join(base, "oxidereel", `v${VERSION}`);
  }
  const base = process.env.XDG_CACHE_HOME || path.join(os.homedir(), ".cache");
  return path.join(base, "oxidereel", `v${VERSION}`);
}

function downloadFile(url, destPath, redirects = 0) {
  return new Promise((resolve, reject) => {
    if (redirects > 8) {
      return reject(new Error(`Too many redirects while downloading ${url}`));
    }
    const req = https.get(
      url,
      { headers: { "User-Agent": `oxidereel-npm/${VERSION}` } },
      (res) => {
        if (
          res.statusCode &&
          res.statusCode >= 300 &&
          res.statusCode < 400 &&
          res.headers.location
        ) {
          res.resume();
          return resolve(downloadFile(res.headers.location, destPath, redirects + 1));
        }
        if (res.statusCode !== 200) {
          res.resume();
          return reject(
            new Error(`Download failed (HTTP ${res.statusCode}) for ${url}`)
          );
        }
        const tmp = `${destPath}.part`;
        const file = fs.createWriteStream(tmp);
        res.pipe(file);
        file.on("finish", () => {
          file.close(() => {
            fs.renameSync(tmp, destPath);
            resolve();
          });
        });
        file.on("error", (err) => {
          try {
            fs.unlinkSync(tmp);
          } catch (_) {}
          reject(err);
        });
      }
    );
    req.on("error", reject);
  });
}

function extractArchive(archivePath, destDir, archiveType) {
  if (archiveType === "zip") {
    const res = spawnSync(
      "powershell",
      [
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        `Expand-Archive -Force -Path '${archivePath.replace(/'/g, "''")}' -DestinationPath '${destDir.replace(/'/g, "''")}'`,
      ],
      { stdio: ["ignore", "ignore", "pipe"] }
    );
    if (res.status !== 0) {
      throw new Error(
        `Failed to extract ZIP archive: ${(res.stderr || "").toString("utf8")}`
      );
    }
  } else {
    const res = spawnSync("tar", ["-xzf", archivePath, "-C", destDir], {
      stdio: ["ignore", "ignore", "pipe"],
    });
    if (res.status !== 0) {
      throw new Error(
        `Failed to extract tar.gz archive: ${(res.stderr || "").toString("utf8")}`
      );
    }
  }
}

async function ensureBinary() {
  if (process.env.OXIDEREEL_BIN && fs.existsSync(process.env.OXIDEREEL_BIN)) {
    return process.env.OXIDEREEL_BIN;
  }

  const target = resolveTarget();
  const dir = cacheDir();
  const binPath = path.join(dir, target.binName);
  if (fs.existsSync(binPath)) {
    return binPath;
  }

  fs.mkdirSync(dir, { recursive: true });
  const archiveName = `oxidereel-v${VERSION}-${target.triple}.${target.archive}`;
  const baseUrl =
    process.env.OXIDEREEL_DOWNLOAD_BASE ||
    `https://github.com/${REPO}/releases/download/v${VERSION}`;
  const url = `${baseUrl.replace(/\/$/, "")}/${archiveName}`;
  const archivePath = path.join(dir, archiveName);

  // IMPORTANT: Always log status to stderr so stdout stays 100% clean for `oxidereel mcp` JSON-RPC!
  process.stderr.write(`[oxidereel] Downloading prebuilt binary ${archiveName}...\n`);
  await downloadFile(url, archivePath);
  extractArchive(archivePath, dir, target.archive);
  try {
    fs.unlinkSync(archivePath);
  } catch (_) {}

  if (!fs.existsSync(binPath)) {
    throw new Error(`Expected binary '${binPath}' missing after extraction`);
  }
  if (process.platform !== "win32") {
    fs.chmodSync(binPath, 0o755);
  }
  return binPath;
}

module.exports = { ensureBinary, VERSION, resolveTarget };
