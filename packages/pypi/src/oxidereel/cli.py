"""Zero-dependency CLI & Python API launcher for prebuilt OxideReel Rust binaries."""

from __future__ import annotations

import os
import platform
import stat
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

VERSION = "0.2.1"
REPO = "Lin830326/oxidereel"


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


def ensure_binary() -> Path:
    """Return path to the cached native OxideReel binary, downloading it on first run."""
    env_bin = os.environ.get("OXIDEREEL_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)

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
    archive_path = dest_dir / archive_name
    tmp_path = dest_dir / f"{archive_name}.part"

    # Write status strictly to stderr so stdout remains clean for `oxidereel mcp` stdio JSON-RPC.
    sys.stderr.write(f"[oxidereel] Downloading prebuilt binary {archive_name}...\n")
    sys.stderr.flush()

    req = urllib.request.Request(url, headers={"User-Agent": f"oxidereel-pypi/{VERSION}"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out_f:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            out_f.write(chunk)
    tmp_path.replace(archive_path)

    if archive_ext == "zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(dest_dir)
    else:
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(dest_dir)

    try:
        archive_path.unlink()
    except OSError:
        pass

    if not bin_path.is_file():
        raise RuntimeError(f"Expected binary '{bin_path}' missing after extraction")

    if os.name != "nt":
        bin_path.chmod(bin_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    return bin_path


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
) -> Path:
    """Render a full declarative film.json timeline to MP4 via OxideReel."""
    out = Path(out_path)
    run(["render", str(film_path), "-o", str(out), *_override_args(overrides)])
    return out


def main() -> None:
    try:
        bin_path = ensure_binary()
        proc = subprocess.run([str(bin_path), *sys.argv[1:]])
        sys.exit(proc.returncode)
    except Exception as exc:
        sys.stderr.write(f"[oxidereel] {exc}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
