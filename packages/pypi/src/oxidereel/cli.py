"""Zero-dependency CLI & Python API launcher for prebuilt OxideReel Rust binaries."""

from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

VERSION = "0.3.0"
REPO = "Lin830326/oxidereel"
_SHA256_LINE_RE = re.compile(r"^([a-fA-F0-9]{64})\s+\*?(.+)$")


def resolve_target() -> Tuple[str, str, str]:
    """Return (rust_target_triple, archive_ext, binary_filename)."""
    sys_name = platform.system().lower()
    mach = platform.machine().lower()
    is_arm64 = mach in ("arm64", "aarch64")
    is_x64 = mach in ("x86_64", "amd64", "x64")

    if sys_name == "windows" and is_x64:
        return ("x86_64-pc-windows-msvc", "zip", "oxidereel.exe")
    if sys_name == "darwin" and is_arm64:
        return ("aarch64-apple-darwin", "tar.gz", "oxidereel")
    if sys_name == "darwin" and is_x64:
        return ("x86_64-apple-darwin", "tar.gz", "oxidereel")
    if sys_name == "linux" and is_x64:
        return ("x86_64-unknown-linux-gnu", "tar.gz", "oxidereel")

    raise RuntimeError(
        f"No prebuilt OxideReel binary for {sys_name}/{mach}. "
        "Install from source with: cargo install oxidereel"
    )


def _cache_dir() -> Path:
    override = os.environ.get("OXIDEREEL_CACHE_DIR")
    if override:
        return Path(override) / f"v{VERSION}"
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "oxidereel" / f"v{VERSION}"
    base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return base / "oxidereel" / f"v{VERSION}"


def _assert_http_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("https", "http"):
        raise RuntimeError(
            f"Unsupported URL scheme '{parsed.scheme}' in '{url}' (only https/http allowed)"
        )
    return url


def _download_file(url: str, dest_path: Path) -> None:
    _assert_http_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": f"oxidereel-pypi/{VERSION}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        expected_len = resp.headers.get("Content-Length")
        received = 0
        with dest_path.open("wb") as out_f:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                out_f.write(chunk)
                received += len(chunk)
        if expected_len is not None and expected_len.isdigit() and received != int(expected_len):
            raise RuntimeError(
                f"Truncated download for {url}: got {received} bytes, expected {expected_len}"
            )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def _parse_checksum(sums_text: str, archive_name: str) -> Optional[str]:
    for raw_line in sums_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _SHA256_LINE_RE.match(line)
        if not m:
            continue
        if Path(m.group(2).strip()).name == archive_name:
            return m.group(1).lower()
    return None


def _safe_extract_zip(archive_path: Path, extract_dir: Path) -> None:
    root = extract_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            member_path = (root / info.filename).resolve()
            if member_path != root and root not in member_path.parents:
                raise RuntimeError(f"Blocked unsafe ZIP entry path: {info.filename}")
        zf.extractall(root)


def _safe_extract_tar(archive_path: Path, extract_dir: Path) -> None:
    root = extract_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise RuntimeError(f"Blocked link entry in tar archive: {member.name}")
            member_path = (root / member.name).resolve()
            if member_path != root and root not in member_path.parents:
                raise RuntimeError(f"Blocked unsafe tar entry path: {member.name}")
        if sys.version_info >= (3, 12):
            tf.extractall(root, filter="data")
        else:
            tf.extractall(root)


def ensure_binary() -> Path:
    """Return path to the cached native OxideReel binary, downloading & verifying it on first run."""
    env_bin = os.environ.get("OXIDEREEL_BIN")
    if env_bin:
        p = Path(env_bin)
        if not p.is_file():
            raise RuntimeError(f"OXIDEREEL_BIN does not point to an existing file: '{env_bin}'")
        return p

    triple, archive_ext, bin_name = resolve_target()
    dest_dir = _cache_dir()
    bin_path = dest_dir / bin_name
    if bin_path.is_file():
        return bin_path

    dest_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"oxidereel-v{VERSION}-{triple}.{archive_ext}"
    base_url = os.environ.get(
        "OXIDEREEL_DOWNLOAD_BASE",
        f"https://github.com/{REPO}/releases/download/v{VERSION}",
    ).rstrip("/")
    url = f"{base_url}/{archive_name}"

    stage_dir = Path(tempfile.mkdtemp(prefix=f".tmp-{os.getpid()}-", dir=str(dest_dir)))
    try:
        archive_path = stage_dir / archive_name

        # Write status strictly to stderr so stdout remains clean for `oxidereel mcp` stdio JSON-RPC.
        sys.stderr.write(f"[oxidereel] Downloading prebuilt binary {archive_name}...\n")
        sys.stderr.flush()
        _download_file(url, archive_path)

        if os.environ.get("OXIDEREEL_SKIP_CHECKSUM") != "1":
            sums_path = stage_dir / "SHA256SUMS.txt"
            _download_file(f"{base_url}/SHA256SUMS.txt", sums_path)
            expected = _parse_checksum(sums_path.read_text(encoding="utf-8"), archive_name)
            if not expected:
                raise RuntimeError(f"Checksum entry for '{archive_name}' not found in SHA256SUMS.txt")
            actual = _sha256_file(archive_path)
            if actual != expected:
                raise RuntimeError(
                    f"SHA-256 mismatch for {archive_name}: expected {expected}, got {actual}"
                )

        extract_dir = stage_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        if archive_ext == "zip":
            _safe_extract_zip(archive_path, extract_dir)
        else:
            _safe_extract_tar(archive_path, extract_dir)

        staged_bin = extract_dir / bin_name
        if not staged_bin.is_file():
            raise RuntimeError(f"Expected binary '{bin_name}' missing after extraction")

        if os.name != "nt":
            staged_bin.chmod(
                staged_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
            )

        try:
            os.replace(staged_bin, bin_path)
        except OSError:
            if not bin_path.is_file():
                raise
        return bin_path
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def run(args: Sequence[str], check: bool = True) -> subprocess.CompletedProcess:
    """Invoke the native OxideReel CLI with the given argument list."""
    bin_path = ensure_binary()
    return subprocess.run([str(bin_path), *args], check=check)


def _override_args(overrides: Optional[Dict[str, float]]) -> list[str]:
    out: list[str] = []
    if overrides:
        for k, v in overrides.items():
            out.extend(["--set", f"{k}={v}"])
    return out


def frame(
    film_path: str | os.PathLike[str],
    frame_idx: int,
    out_path: str | os.PathLike[str],
    overrides: Optional[Dict[str, float]] = None,
) -> Path:
    """Render a single preview PNG frame on GPU via OxideReel."""
    out = Path(out_path)
    run(["frame", str(film_path), str(int(frame_idx)), "-o", str(out), *_override_args(overrides)])
    return out


def render(
    film_path: str | os.PathLike[str],
    out_path: str | os.PathLike[str],
    overrides: Optional[Dict[str, float]] = None,
    encoder: Optional[str] = None,
) -> Path:
    """Render a full declarative film.json timeline to MP4 via OxideReel."""
    out = Path(out_path)
    args = ["render", str(film_path), "-o", str(out), *_override_args(overrides)]
    if encoder:
        args.extend(["--encoder", encoder])
    run(args)
    return out


def main() -> None:
    try:
        bin_path = ensure_binary()
        proc = subprocess.run([str(bin_path), *sys.argv[1:]])
        sys.exit(proc.returncode)
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        sys.stderr.write(f"[oxidereel] {exc}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
