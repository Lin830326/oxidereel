"""OxideReel Cross-Ecosystem Deep Benchmark Telemetry & Quality Harness.

Measures wall-clock latency, full process-tree RAM/CPU usage, NVIDIA GPU
utilization and VRAM via nvidia-smi, intermediate disk write amplification,
determinism (SHA-256), visual fidelity (Netflix VMAF, SSIM, PSNR, Laplacian
sharpness, 400% 1:1 crop sheets), and broadcast audio loudness (ITU-R BS.1770-4
via FFmpeg ebur128).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import psutil
from PIL import Image, ImageDraw, ImageFont


def query_nvidia_gpu() -> Tuple[Optional[float], Optional[float]]:
    """Return (gpu_util_pct, vram_used_mib) via nvidia-smi, or (None, None)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        return float(parts[0]), float(parts[1])
    except Exception:
        return None, None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def dir_size_bytes(path: Optional[Path]) -> int:
    if path is None or not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += (Path(root) / fn).stat().st_size
            except OSError:
                pass
    return total


@dataclass
class RunTelemetry:
    label: str
    command: List[str]
    exit_code: int
    wall_clock_sec: float
    peak_ram_mb: float
    mean_ram_mb: float
    ram_slope_mb_per_sec: float
    peak_cpu_pct: float
    mean_cpu_pct: float
    baseline_vram_mb: Optional[float]
    peak_vram_mb: Optional[float]
    delta_vram_mb: Optional[float]
    peak_gpu_pct: Optional[float]
    mean_gpu_pct: Optional[float]
    peak_temp_disk_mb: float
    samples_count: int
    output_bytes: Optional[int] = None
    output_sha256: Optional[str] = None
    stdout_tail: str = ""
    stderr_tail: str = ""


def run_monitored(
    label: str,
    cmd: Sequence[str],
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    output_path: Optional[Path] = None,
    temp_watch_dir: Optional[Path] = None,
    sample_interval_sec: float = 0.25,
    timeout_sec: float = 600.0,
) -> RunTelemetry:
    """Execute a command and sample full process-tree RAM/CPU + GPU VRAM/util."""
    _, base_vram = query_nvidia_gpu()

    ram_samples: List[Tuple[float, float]] = []
    cpu_samples: List[float] = []
    vram_samples: List[float] = []
    gpu_samples: List[float] = []
    peak_temp_bytes = 0

    stop_evt = threading.Event()
    t0 = time.perf_counter()

    proc = subprocess.Popen(
        list(cmd),
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    def sampler() -> None:
        nonlocal peak_temp_bytes
        seen_procs: Dict[int, psutil.Process] = {}
        try:
            root = psutil.Process(proc.pid)
            root.cpu_percent(interval=None)
            seen_procs[proc.pid] = root
        except psutil.Error:
            return

        while not stop_evt.is_set():
            elapsed = time.perf_counter() - t0
            total_rss = 0
            total_cpu = 0.0
            try:
                alive = [root] + root.children(recursive=True)
            except psutil.Error:
                alive = []

            for p in alive:
                try:
                    if p.pid not in seen_procs:
                        p.cpu_percent(interval=None)
                        seen_procs[p.pid] = p
                    sp = seen_procs[p.pid]
                    total_rss += sp.memory_info().rss
                    total_cpu += sp.cpu_percent(interval=None)
                except psutil.Error:
                    pass

            if total_rss > 0:
                ram_samples.append((elapsed, total_rss / (1024.0 * 1024.0)))
                cpu_samples.append(total_cpu)

            gu, gv = query_nvidia_gpu()
            if gu is not None:
                gpu_samples.append(gu)
            if gv is not None:
                vram_samples.append(gv)

            if temp_watch_dir is not None:
                cur_temp = dir_size_bytes(temp_watch_dir)
                if cur_temp > peak_temp_bytes:
                    peak_temp_bytes = cur_temp

            stop_evt.wait(sample_interval_sec)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()

    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        exit_code = -999
    finally:
        stop_evt.set()
        th.join(timeout=2.0)

    wall = time.perf_counter() - t0

    rams = [r for _, r in ram_samples]
    peak_ram = max(rams) if rams else 0.0
    mean_ram = float(np.mean(rams)) if rams else 0.0
    ram_slope = 0.0
    if len(ram_samples) >= 3:
        xs = np.array([x for x, _ in ram_samples], dtype=np.float64)
        ys = np.array(rams, dtype=np.float64)
        if xs[-1] - xs[0] > 0.5:
            ram_slope = float(np.polyfit(xs, ys, 1)[0])

    peak_cpu = max(cpu_samples) if cpu_samples else 0.0
    mean_cpu = float(np.mean(cpu_samples)) if cpu_samples else 0.0
    peak_vram = max(vram_samples) if vram_samples else None
    delta_vram = (
        max(0.0, peak_vram - base_vram)
        if (peak_vram is not None and base_vram is not None)
        else None
    )
    peak_gpu = max(gpu_samples) if gpu_samples else None
    mean_gpu = float(np.mean(gpu_samples)) if gpu_samples else None

    out_bytes = None
    out_sha = None
    if output_path is not None and output_path.exists():
        out_bytes = output_path.stat().st_size
        out_sha = sha256_file(output_path)

    return RunTelemetry(
        label=label,
        command=list(cmd),
        exit_code=exit_code,
        wall_clock_sec=round(wall, 4),
        peak_ram_mb=round(peak_ram, 2),
        mean_ram_mb=round(mean_ram, 2),
        ram_slope_mb_per_sec=round(ram_slope, 3),
        peak_cpu_pct=round(peak_cpu, 1),
        mean_cpu_pct=round(mean_cpu, 1),
        baseline_vram_mb=round(base_vram, 1) if base_vram is not None else None,
        peak_vram_mb=round(peak_vram, 1) if peak_vram is not None else None,
        delta_vram_mb=round(delta_vram, 1) if delta_vram is not None else None,
        peak_gpu_pct=round(peak_gpu, 1) if peak_gpu is not None else None,
        mean_gpu_pct=round(mean_gpu, 1) if mean_gpu is not None else None,
        peak_temp_disk_mb=round(peak_temp_bytes / (1024.0 * 1024.0), 3),
        samples_count=len(ram_samples),
        output_bytes=out_bytes,
        output_sha256=out_sha,
        stdout_tail="\n".join(stdout.splitlines()[-10:]),
        stderr_tail="\n".join(stderr.splitlines()[-10:]),
    )


def ffprobe_video(mp4_path: Path) -> Dict[str, Any]:
    """Extract authoritative stream and container metadata via ffprobe."""
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(mp4_path),
        ],
        text=True,
    )
    info = json.loads(out)
    vstream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})
    astream = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), {})
    fmt = info.get("format", {})
    return {
        "codec": vstream.get("codec_name"),
        "profile": vstream.get("profile"),
        "pix_fmt": vstream.get("pix_fmt"),
        "width": vstream.get("width"),
        "height": vstream.get("height"),
        "fps": vstream.get("r_frame_rate"),
        "nb_frames": int(vstream["nb_frames"]) if vstream.get("nb_frames") else None,
        "video_duration_sec": float(vstream["duration"]) if vstream.get("duration") else None,
        "audio_codec": astream.get("codec_name"),
        "audio_duration_sec": float(astream["duration"]) if astream.get("duration") else None,
        "bit_rate_bps": int(fmt["bit_rate"]) if fmt.get("bit_rate") else None,
        "size_bytes": mp4_path.stat().st_size,
    }


def measure_video_quality(distorted_mp4: Path, reference_mp4: Path) -> Dict[str, Optional[float]]:
    """Measure Netflix VMAF, SSIM, and PSNR between distorted and reference streams."""
    metrics: Dict[str, Optional[float]] = {
        "vmaf": None,
        "ssim": None,
        "psnr_avg": None,
    }

    # SSIM + PSNR
    res_sp = subprocess.run(
        [
            "ffmpeg",
            "-i",
            str(distorted_mp4),
            "-i",
            str(reference_mp4),
            "-lavfi",
            "[0:v]setpts=PTS-STARTPTS[dist];[1:v]setpts=PTS-STARTPTS[ref];[dist][ref]split=2[d1][d2];[ref]split=2[r1][r2];[d1][r1]ssim;[d2][r2]psnr",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    # Run cleanly as two simple filtergraphs to avoid multi-input split edge cases
    res_ssim = subprocess.run(
        [
            "ffmpeg",
            "-i",
            str(distorted_mp4),
            "-i",
            str(reference_mp4),
            "-lavfi",
            "[0:v]setpts=PTS-STARTPTS[d];[1:v]setpts=PTS-STARTPTS[r];[d][r]ssim",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    m_ssim = re.search(r"All:([0-9.]+)", res_ssim.stderr)
    if m_ssim:
        metrics["ssim"] = round(float(m_ssim.group(1)), 6)

    res_psnr = subprocess.run(
        [
            "ffmpeg",
            "-i",
            str(distorted_mp4),
            "-i",
            str(reference_mp4),
            "-lavfi",
            "[0:v]setpts=PTS-STARTPTS[d];[1:v]setpts=PTS-STARTPTS[r];[d][r]psnr",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    m_psnr = re.search(r"average:([0-9.]+|inf)", res_psnr.stderr)
    if m_psnr:
        val = m_psnr.group(1)
        metrics["psnr_avg"] = 99.99 if val == "inf" else round(float(val), 3)

    # Netflix VMAF (subsampled every 3 frames for fast high-confidence estimation)
    res_vmaf = subprocess.run(
        [
            "ffmpeg",
            "-i",
            str(distorted_mp4),
            "-i",
            str(reference_mp4),
            "-lavfi",
            "[0:v]setpts=PTS-STARTPTS[d];[1:v]setpts=PTS-STARTPTS[r];[d][r]libvmaf=n_subsample=3:n_threads=8",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    m_vmaf = re.search(r"VMAF score:\s*([0-9.]+)", res_vmaf.stderr)
    if m_vmaf:
        metrics["vmaf"] = round(float(m_vmaf.group(1)), 3)

    return metrics


def measure_loudness_ebur128(media_path: Path) -> Dict[str, Optional[float]]:
    """Measure ITU-R BS.1770-4 Integrated LUFS and True Peak dBTP via FFmpeg ebur128."""
    res = subprocess.run(
        [
            "ffmpeg",
            "-i",
            str(media_path),
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    lufs = None
    tp = None
    # Summary block appears at the bottom of ebur128 stderr
    summary_idx = res.stderr.rfind("Summary:")
    tail = res.stderr[summary_idx:] if summary_idx >= 0 else res.stderr
    m_i = re.search(r"I:\s*(-?[0-9.]+)\s*LUFS", tail)
    m_tp = re.search(r"Peak:\s*(-?[0-9.]+)\s*dBFS", tail)
    if m_i:
        lufs = round(float(m_i.group(1)), 2)
    if m_tp:
        tp = round(float(m_tp.group(1)), 2)
    return {"integrated_lufs": lufs, "true_peak_dbtp": tp}


def measure_sharpness_and_build_400_crop(
    labeled_frames: Sequence[Tuple[str, Path]],
    crop_box: Tuple[int, int, int, int],
    out_png: Path,
    zoom: int = 4,
) -> Dict[str, float]:
    """Compute Laplacian variance sharpness on crop_box and save a 400% comparison sheet."""
    x0, y0, x1, y1 = crop_box
    cw, ch = x1 - x0, y1 - y0
    zw, zh = cw * zoom, ch * zoom
    header_h = 44
    pad = 12

    scores: Dict[str, float] = {}
    tiles: List[Image.Image] = []

    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\consolab.ttf", 20)
    except Exception:
        font = ImageFont.load_default()

    for label, img_path in labeled_frames:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        crop_bgr = bgr[y0:y1, x0:x1]
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        scores[label] = round(lap_var, 2)

        pil_crop = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        zoomed = pil_crop.resize((zw, zh), Image.NEAREST)
        tile = Image.new("RGB", (zw, zh + header_h), (14, 18, 24))
        draw = ImageDraw.Draw(tile)
        draw.text((10, 10), f"{label} | Sharpness(LapVar): {lap_var:.1f}", fill=(225, 248, 255), font=font)
        tile.paste(zoomed, (0, header_h))
        tiles.append(tile)

    if tiles:
        cols = min(2, len(tiles))
        rows = (len(tiles) + cols - 1) // cols
        sheet_w = cols * zw + (cols + 1) * pad
        sheet_h = rows * (zh + header_h) + (rows + 1) * pad
        sheet = Image.new("RGB", (sheet_w, sheet_h), (8, 10, 14))
        for idx, tile in enumerate(tiles):
            r, c = divmod(idx, cols)
            sheet.paste(tile, (pad + c * (zw + pad), pad + r * (zh + header_h + pad)))
        out_png.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out_png, "PNG")

    return scores


if __name__ == "__main__":
    gu, gv = query_nvidia_gpu()
    print(json.dumps({"nvidia_gpu_util_pct": gu, "nvidia_vram_used_mib": gv}, indent=2))
