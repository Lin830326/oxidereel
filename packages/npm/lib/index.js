"use strict";

const { spawnSync } = require("child_process");
const crypto = require("crypto");
const fs = require("fs");
const http = require("http");
const https = require("https");
const os = require("os");
const path = require("path");

const PKG = require("../package.json");
const VERSION = PKG.version;
const REPO = "Lin830326/oxidereel";
const DOWNLOAD_TIMEOUT_MS = 120000;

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

function assertHttpUrl(urlStr) {
  let parsed;
  try {
    parsed = new URL(urlStr);
  } catch (err) {
    throw new Error(`Invalid download URL '${urlStr}': ${err.message}`);
  }
  if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
    throw new Error(`Unsupported URL protocol '${parsed.protocol}' (only https/http allowed)`);
  }
  return parsed;
}

function downloadFile(urlStr, destPath, redirects = 0) {
  return new Promise((resolve, reject) => {
    if (redirects > 8) {
      return reject(new Error(`Too many redirects while downloading ${urlStr}`));
    }
    let parsed;
    try {
      parsed = assertHttpUrl(urlStr);
    } catch (err) {
      return reject(err);
    }
    const client = parsed.protocol === "https:" ? https : http;
    let settled = false;
    const fail = (err) => {
      if (settled) return;
      settled = true;
      reject(err);
    };

    const req = client.get(
      parsed,
      { headers: { "User-Agent": `oxidereel-npm/${VERSION}` }, timeout: DOWNLOAD_TIMEOUT_MS },
      (res) => {
        if (
          res.statusCode &&
          res.statusCode >= 300 &&
          res.statusCode < 400 &&
          res.headers.location
        ) {
          res.resume();
          const nextUrl = new URL(res.headers.location, parsed).toString();
          settled = true;
          return resolve(downloadFile(nextUrl, destPath, redirects + 1));
        }
        if (res.statusCode !== 200) {
          res.resume();
          return fail(new Error(`Download failed (HTTP ${res.statusCode}) for ${urlStr}`));
        }
        const expectedLen = res.headers["content-length"]
          ? Number(res.headers["content-length"])
          : null;
        let receivedBytes = 0;
        const tmp = `${destPath}.${process.pid}.${crypto.randomBytes(4).toString("hex")}.part`;
        const file = fs.createWriteStream(tmp);

        const cleanupTmp = () => {
          try {
            fs.unlinkSync(tmp);
          } catch (_) {}
        };

        res.on("data", (chunk) => {
          receivedBytes += chunk.length;
        });
        res.on("error", (err) => {
          file.destroy();
          cleanupTmp();
          fail(err);
        });
        file.on("error", (err) => {
          cleanupTmp();
          fail(err);
        });
        file.on("finish", () => {
          file.close((closeErr) => {
            if (closeErr) {
              cleanupTmp();
              return fail(closeErr);
            }
            if (expectedLen !== null && Number.isFinite(expectedLen) && receivedBytes !== expectedLen) {
              cleanupTmp();
              return fail(
                new Error(
                  `Truncated download for ${urlStr}: got ${receivedBytes} bytes, expected ${expectedLen}`
                )
              );
            }
            try {
              fs.renameSync(tmp, destPath);
              if (!settled) {
                settled = true;
                resolve();
              }
            } catch (renameErr) {
              cleanupTmp();
              fail(renameErr);
            }
          });
        });
        res.pipe(file);
      }
    );
    req.setTimeout(DOWNLOAD_TIMEOUT_MS, () => {
      req.destroy(new Error(`Download timed out after ${DOWNLOAD_TIMEOUT_MS} ms for ${urlStr}`));
    });
    req.on("error", fail);
  });
}

function sha256File(filePath) {
  const hash = crypto.createHash("sha256");
  hash.update(fs.readFileSync(filePath));
  return hash.digest("hex").toLowerCase();
}

function parseChecksumForFile(sumsText, fileName) {
  for (const rawLine of sumsText.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    const match = line.match(/^([a-fA-F0-9]{64})\s+\*?(.+)$/);
    if (!match) continue;
    const digest = match[1].toLowerCase();
    const candidate = path.basename(match[2].trim());
    if (candidate === fileName) {
      return digest;
    }
  }
  return null;
}

function extractArchive(archivePath, destDir, archiveType) {
  if (archiveType === "zip") {
    const res = spawnSync(
      "powershell",
      [
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        `Expand-Archive -Force -LiteralPath '${archivePath.replace(/'/g, "''")}' -DestinationPath '${destDir.replace(/'/g, "''")}'`,
      ],
      { stdio: ["ignore", "ignore", "pipe"] }
    );
    if (res.error) {
      throw new Error(`Failed to invoke PowerShell to extract ZIP: ${res.error.message}`);
    }
    if (res.status !== 0) {
      throw new Error(
        `Failed to extract ZIP archive: ${(res.stderr || "").toString("utf8")}`
      );
    }
  } else {
    const res = spawnSync("tar", ["-xzf", archivePath, "-C", destDir], {
      stdio: ["ignore", "ignore", "pipe"],
    });
    if (res.error) {
      throw new Error(`Failed to invoke tar to extract archive: ${res.error.message}`);
    }
    if (res.status !== 0) {
      throw new Error(
        `Failed to extract tar.gz archive: ${(res.stderr || "").toString("utf8")}`
      );
    }
  }
}

async function ensureBinary() {
  if (process.env.OXIDEREEL_BIN) {
    const overridePath = process.env.OXIDEREEL_BIN;
    let st = null;
    try {
      st = fs.statSync(overridePath);
    } catch (_) {}
    if (!st || !st.isFile()) {
      throw new Error(`OXIDEREEL_BIN does not point to an existing file: '${overridePath}'`);
    }
    return overridePath;
  }

  const target = resolveTarget();
  const dir = cacheDir();
  const binPath = path.join(dir, target.binName);
  try {
    if (fs.statSync(binPath).isFile()) {
      return binPath;
    }
  } catch (_) {}

  fs.mkdirSync(dir, { recursive: true });
  const archiveName = `oxidereel-v${VERSION}-${target.triple}.${target.archive}`;
  const baseUrl = (
    process.env.OXIDEREEL_DOWNLOAD_BASE ||
    `https://github.com/${REPO}/releases/download/v${VERSION}`
  ).replace(/\/$/, "");
  const url = `${baseUrl}/${archiveName}`;

  const stageDir = fs.mkdtempSync(path.join(dir, `.tmp-${process.pid}-`));
  const archivePath = path.join(stageDir, archiveName);

  try {
    // IMPORTANT: Always log status to stderr so stdout stays 100% clean for `oxidereel mcp` JSON-RPC!
    process.stderr.write(`[oxidereel] Downloading prebuilt binary ${archiveName}...\n`);
    await downloadFile(url, archivePath);

    if (process.env.OXIDEREEL_SKIP_CHECKSUM !== "1") {
      const sumsPath = path.join(stageDir, "SHA256SUMS.txt");
      await downloadFile(`${baseUrl}/SHA256SUMS.txt`, sumsPath);
      const expectedHash = parseChecksumForFile(fs.readFileSync(sumsPath, "utf8"), archiveName);
      if (!expectedHash) {
        throw new Error(`Checksum entry for '${archiveName}' not found in SHA256SUMS.txt`);
      }
      const actualHash = sha256File(archivePath);
      if (actualHash !== expectedHash) {
        throw new Error(
          `SHA-256 mismatch for ${archiveName}: expected ${expectedHash}, got ${actualHash}`
        );
      }
    }

    const extractDir = path.join(stageDir, "extracted");
    fs.mkdirSync(extractDir, { recursive: true });
    extractArchive(archivePath, extractDir, target.archive);

    const stagedBin = path.join(extractDir, target.binName);
    if (!fs.existsSync(stagedBin)) {
      throw new Error(`Expected binary '${target.binName}' missing after extraction`);
    }
    if (process.platform !== "win32") {
      fs.chmodSync(stagedBin, 0o755);
    }

    try {
      fs.renameSync(stagedBin, binPath);
    } catch (renameErr) {
      // Another concurrent process may have already populated binPath atomically.
      if (!fs.existsSync(binPath)) {
        throw renameErr;
      }
    }
    return binPath;
  } finally {
    try {
      fs.rmSync(stageDir, { recursive: true, force: true });
    } catch (_) {}
  }
}

module.exports = { ensureBinary, VERSION, resolveTarget, parseChecksumForFile };
