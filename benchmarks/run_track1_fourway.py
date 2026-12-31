"""OxideReel Track 1 Four-Way Ecosystem Deep Benchmark Suite.

Compares four engines head-to-head on the exact same 300-frame (10.0s) 1080p
30fps 99-part Cyber Racer 3D Exploded-View PNG sequence + English engineering
HUD + 128-BPM synchronized audio track:
  1. OxideReel v0.2.0 (Pure Rust + wgpu Vulkan)
  2. MoviePy v2 (Python + Pillow/NumPy + FFmpeg, threads=8)
  3. PyAV + Pillow/NumPy (In-process C libavcodec Python pipeline)
  4. Remotion v4 (Node.js + Headless Chromium, --concurrency=8 --gl=angle)

Records: Time (Cold/Warm/Full/FPS), Process-Tree Peak RAM & Leak Slope, GPU
VRAM & Utilization %, Disk Write Amplification, Error/Determinism Rate, Netflix
VMAF / SSIM / PSNR, 400% Sharpness Crops, and ITU-R BS.1770-4 Loudness.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from telemetry_harness import (
    ffprobe_video,
    measure_loudness_ebur128,
    measure_sharpness_and_build_400_crop,
    measure_video_quality,
    run_monitored,
    sha256_file,
)


def build_oxidereel_track1_json(plates_dir: Path, audio_path: Path, out_json: Path) -> None:
    pattern = str(plates_dir / "frame_%04d.png")
    film = {
        "title": "OxideReel Cyber Racer 6W Exploded-View Flagship",
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "crt_strength": 0.0,
        "params": {
            "tonemap": 0.0,
            "vignette": 0.0,
            "grain": 0.0,
            "exposure": 1.0,
        },
        "audio_tracks": [
            {
                "path": str(audio_path),
                "start": 0.0,
                "volume": 1.0,
            }
        ],
        "target_lufs": -14.0,
        "target_true_peak": -1.0,
        "beat_grid": {
            "bpm": 128.0,
            "offset": 0.0,
            "beats_per_bar": 4,
        },
        "scenes": [
            {
                "id": "cyber_racer_exploded_plate",
                "duration": 10.0,
                "shader": "crystal_field",
                "accent": [0.18, 0.90, 0.96],
                "layers": [
                    {
                        "id": "optix_plate_seq",
                        "z_index": 0,
                        "kind": {
                            "type": "image_sequence",
                            "pattern": pattern,
                            "sequence_fps": 30.0,
                            "start_index": 1,
                            "end_index": 300,
                            "fit": "cover",
                        },
                    },
                    {
                        "id": "hud_brackets",
                        "z_index": 5,
                        "start": 0.0,
                        "end": 10.0,
                        "fade": 0.35,
                        "kind": {
                            "type": "vector",
                            "paths": [
                                {
                                    "d": "M 48 36 L 520 36 L 502 86 L 48 86 Z",
                                    "fill": [8, 16, 26, 188],
                                    "stroke": [48, 225, 240, 220],
                                    "stroke_width": 2.0,
                                    "viewbox": [0.0, 0.0, 1920.0, 1080.0],
                                },
                                {
                                    "d": "M 48 88 L 502 88 L 522 68",
                                    "stroke": [235, 65, 75, 235],
                                    "stroke_width": 3.0,
                                    "viewbox": [0.0, 0.0, 1920.0, 1080.0],
                                },
                                {
                                    "d": "M 1400 36 L 1872 36 L 1872 86 L 1400 86 Z",
                                    "fill": [8, 16, 26, 196],
                                    "stroke": [80, 235, 255, 220],
                                    "stroke_width": 2.0,
                                    "viewbox": [0.0, 0.0, 1920.0, 1080.0],
                                },
                                {
                                    "d": "M 1530 988 L 1872 988 L 1872 1032 L 1510 1032 Z",
                                    "fill": [10, 16, 26, 196],
                                    "stroke": [235, 70, 82, 225],
                                    "stroke_width": 2.0,
                                    "viewbox": [0.0, 0.0, 1920.0, 1080.0],
                                },
                            ],
                        },
                    },
                    {
                        "id": "telemetry_card",
                        "z_index": 10,
                        "x": 0.1875,
                        "y": 0.875,
                        "width": 0.325,
                        "height": 0.175,
                        "start": 0.0,
                        "end": 10.0,
                        "fade": 0.35,
                        "kind": {
                            "type": "code_card",
                            "language": "rust",
                            "title": "TELEMETRY // cyber_racer_6w.json",
                            "code": "CHASSIS : CARBON MONOCOQUE 6-WHEEL\nAXLES   : 4x FRONT STEER + 2x REAR SLICK\nBOOST   : TWIN TURBO PODS [128 BPM SYNC]\nCANOPY  : ENCLOSED AERO SMOKED GLASS\nPIPELINE: 1920x1080 @ 30FPS H.264 CRF20",
                            "font_size": 18.0,
                            "line_numbers": False,
                            "focus_lines": [2, 3],
                            "dim_opacity": 0.72,
                            "border_radius": 10.0,
                            "padding": 14.0,
                            "badges": [
                                {"line": 2, "text": "99 PARTS", "color": [56, 225, 245]},
                                {"line": 5, "text": "GPU PIPE", "color": [110, 255, 190]},
                            ],
                        },
                    },
                ],
                "overlays": [
                    {
                        "text": "OXIDEREEL // CYBER-6W SPEC",
                        "x": 0.145,
                        "y": 0.056,
                        "size": 26.0,
                        "color": [242, 250, 255],
                        "start": 0.0,
                        "end": 10.0,
                        "fade": 0.35,
                    },
                    {
                        "text": "PHASE 01 // HANGAR REVEAL",
                        "x": 0.852,
                        "y": 0.056,
                        "size": 21.0,
                        "color": [80, 235, 255],
                        "start": 0.0,
                        "end": 2.48,
                        "fade": 0.2,
                    },
                    {
                        "text": "PHASE 02 // EXPLODED DECONSTRUCTION",
                        "x": 0.852,
                        "y": 0.056,
                        "size": 20.0,
                        "color": [255, 110, 95],
                        "start": 2.50,
                        "end": 6.48,
                        "fade": 0.2,
                    },
                    {
                        "text": "PHASE 03 // MAGNETIC REASSEMBLY",
                        "x": 0.852,
                        "y": 0.056,
                        "size": 20.0,
                        "color": [110, 255, 195],
                        "start": 6.50,
                        "end": 8.18,
                        "fade": 0.2,
                    },
                    {
                        "text": "PHASE 04 // TWIN BOOST IGNITION",
                        "x": 0.852,
                        "y": 0.056,
                        "size": 20.0,
                        "color": [255, 210, 90],
                        "start": 8.20,
                        "end": 10.0,
                        "fade": 0.2,
                    },
                    {
                        "text": "PURE RUST + WGPU  |  300 FRAMES",
                        "x": 0.885,
                        "y": 0.935,
                        "size": 17.0,
                        "color": [245, 250, 255],
                        "start": 0.0,
                        "end": 10.0,
                        "fade": 0.35,
                    },
                ],
            }
        ],
    }
    out_json.write_text(json.dumps(film, indent=2), encoding="utf-8")


def measure_mcp_warm_frame_latency(exe: Path, film_json: Path, out_dir: Path) -> Dict[str, Any]:
    """Measure persistent MCP EngineCache cold vs warm single-frame latency (ms)."""
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
    ]
    for i in range(4):
        reqs.append({
            "jsonrpc": "2.0",
            "id": 10 + i,
            "method": "tools/call",
            "params": {
                "name": "oxidereel_frame",
                "arguments": {
                    "film_path": str(film_json),
                    "frame": 145 + i,
                    "out_path": str(out_dir / f"mcp_warm_{i}.png"),
                },
            },
        })

    proc = subprocess.Popen(
        [str(exe), "mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert proc.stdin and proc.stdout
    timings_ms: List[float] = []
    # Initialize first
    proc.stdin.write(json.dumps(reqs[0]) + "\n")
    proc.stdin.flush()
    _ = proc.stdout.readline()

    for r in reqs[1:]:
        t0 = time.perf_counter()
        proc.stdin.write(json.dumps(r) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        timings_ms.append(dt)

    proc.stdin.close()
    proc.wait(timeout=15)
    return {
        "cold_first_call_ms": timings_ms[0] if timings_ms else None,
        "warm_calls_ms": timings_ms[1:],
        "warm_mean_ms": round(sum(timings_ms[1:]) / max(1, len(timings_ms[1:])), 2) if len(timings_ms) > 1 else None,
    }


def extract_frame_png(mp4_path: Path, frame_idx: int, out_png: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(mp4_path),
            "-vf",
            f"select=eq(n\\,{frame_idx})",
            "-frames:v",
            "1",
            str(out_png),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def main() -> None:
    repo = Path(r"c:\Users\USER\Documents\GitHub\oxidereel")
    root = Path(r"C:\Users\USER\.gemini\antigravity\brain\e78a7fdb-0524-4864-b21f-2bf7b72a68da\scratch\cyber-racer-bench")
    exe = repo / "target" / "release" / "oxidereel.exe"
    py = root / ".venv" / "Scripts" / "python.exe"
    plates_dir = root / "optix_plates"
    audio_wav = root / "assets" / "cyber_racer_sfx_10s.wav"
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    n_plates = len(list(plates_dir.glob("frame_*.png")))
    if n_plates < 300:
        raise SystemExit(f"Expected 300 plates in {plates_dir}, found {n_plates}")

    # 1. Prepare OxideReel Track 1 JSON
    oxide_json = root / "assets" / "cyber_racer_track1_oxidereel.json"
    build_oxidereel_track1_json(plates_dir, audio_wav, oxide_json)

    # 2. Prepare Remotion public/ directory (junction plates + copy audio)
    rem_dir = root / "remotion-bench"
    rem_pub = rem_dir / "public"
    rem_pub.mkdir(parents=True, exist_ok=True)
    rem_plates = rem_pub / "plates"
    if not rem_plates.exists():
        subprocess.run(["cmd", "/c", "mklink", "/J", str(rem_plates), str(plates_dir)], check=True)
    shutil.copy2(audio_wav, rem_pub / "cyber_racer_sfx_10s.wav")

    results: Dict[str, Any] = {
        "plates_count": n_plates,
        "resolution": "1920x1080",
        "fps": 30,
        "duration_sec": 10.0,
        "engines": {},
    }

    # --- ENGINE 1: OxideReel v0.2.0 (N=3 full runs + MCP warm + 4-shard parallel) ---
    print("=== [1/4] Benchmarking OxideReel v0.2.0 ===")
    oxide_mp4 = out_dir / "track1_oxidereel.mp4"
    oxide_runs = []
    oxide_hashes = []
    for i in range(3):
        out_i = oxide_mp4 if i == 0 else (out_dir / f"track1_oxidereel_run{i+1}.mp4")
        tel = run_monitored(f"oxidereel_run_{i+1}", [str(exe), "render", str(oxide_json), "-o", str(out_i)], output_path=out_i)
        oxide_runs.append(asdict(tel))
        if tel.output_sha256:
            oxide_hashes.append(tel.output_sha256)
    oxide_still_cold = run_monitored(
        "oxidereel_single_frame_cold",
        [str(exe), "frame", str(oxide_json), "145", "-o", str(out_dir / "t1_oxide_f145_still.png")],
        output_path=out_dir / "t1_oxide_f145_still.png",
    )
    oxide_mcp_warm = measure_mcp_warm_frame_latency(exe, oxide_json, out_dir)

    # 4-Shard Render + Merge verification
    shard_dir = out_dir / "shards"
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_t0 = time.perf_counter()
    shard_files = []
    shard_procs = []
    for idx, (s_f, e_f) in enumerate([(0, 75), (75, 150), (150, 225), (225, 300)]):
        sf = shard_dir / f"shard_{idx}.mp4"
        shard_files.append(sf)
        p = subprocess.Popen(
            [str(exe), "shard", str(oxide_json), "--start-frame", str(s_f), "--end-frame", str(e_f), "-o", str(sf)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        shard_procs.append(p)
    shard_rc = [p.wait() for p in shard_procs]
    merged_mp4 = out_dir / "track1_oxidereel_sharded.mp4"
    merge_tel = run_monitored(
        "oxidereel_merge_4shards",
        [str(exe), "merge"] + [str(sf) for sf in shard_files] + ["-o", str(merged_mp4)],
        output_path=merged_mp4,
    )
    shard_total_sec = round(time.perf_counter() - shard_t0, 4)
    shard_vs_single = measure_video_quality(merged_mp4, oxide_mp4) if all(r == 0 for r in shard_rc) and merged_mp4.exists() else {}

    results["engines"]["oxidereel"] = {
        "runs": oxide_runs,
        "mean_wall_sec": round(sum(r["wall_clock_sec"] for r in oxide_runs) / len(oxide_runs), 4),
        "effective_fps": round(300.0 / (sum(r["wall_clock_sec"] for r in oxide_runs) / len(oxide_runs)), 2),
        "peak_ram_mb": max(r["peak_ram_mb"] for r in oxide_runs),
        "single_frame_cold": asdict(oxide_still_cold),
        "mcp_warm_frame": oxide_mcp_warm,
        "sharded_4x": {
            "shard_exit_codes": shard_rc,
            "total_wall_sec": shard_total_sec,
            "effective_fps": round(300.0 / max(shard_total_sec, 0.01), 2),
            "merge_sec": merge_tel.wall_clock_sec,
            "vs_single_quality": shard_vs_single,
        },
        "ffprobe": ffprobe_video(oxide_mp4),
        "loudness": measure_loudness_ebur128(oxide_mp4),
        "deterministic_runs_sha256_unique": len(set(oxide_hashes)),
    }
    print("OxideReel mean wall:", results["engines"]["oxidereel"]["mean_wall_sec"], "s | FPS:", results["engines"]["oxidereel"]["effective_fps"])

    # --- ENGINE 2: PyAV + Pillow/NumPy (N=2) ---
    print("=== [2/4] Benchmarking PyAV + Pillow ===")
    pyav_mp4 = out_dir / "track1_pyav.mp4"
    pyav_runs = []
    for i in range(2):
        out_i = pyav_mp4 if i == 0 else (out_dir / f"track1_pyav_run{i+1}.mp4")
        tel = run_monitored(
            f"pyav_run_{i+1}",
            [str(py), str(repo / "benchmarks" / "bench_pyav.py"), "--plates-dir", str(plates_dir), "--audio", str(audio_wav), "--out", str(out_i)],
            output_path=out_i,
        )
        pyav_runs.append(asdict(tel))
    results["engines"]["pyav_pillow"] = {
        "runs": pyav_runs,
        "mean_wall_sec": round(sum(r["wall_clock_sec"] for r in pyav_runs) / len(pyav_runs), 4),
        "effective_fps": round(300.0 / (sum(r["wall_clock_sec"] for r in pyav_runs) / len(pyav_runs)), 2),
        "peak_ram_mb": max(r["peak_ram_mb"] for r in pyav_runs),
        "ffprobe": ffprobe_video(pyav_mp4),
        "loudness": measure_loudness_ebur128(pyav_mp4),
    }
    print("PyAV mean wall:", results["engines"]["pyav_pillow"]["mean_wall_sec"], "s | FPS:", results["engines"]["pyav_pillow"]["effective_fps"])

    # --- ENGINE 3: MoviePy v2 (N=2, threads=8) ---
    print("=== [3/4] Benchmarking MoviePy v2 (threads=8) ===")
    mpy_mp4 = out_dir / "track1_moviepy.mp4"
    mpy_runs = []
    for i in range(2):
        out_i = mpy_mp4 if i == 0 else (out_dir / f"track1_moviepy_run{i+1}.mp4")
        tel = run_monitored(
            f"moviepy_run_{i+1}",
            [str(py), str(repo / "benchmarks" / "bench_moviepy.py"), "--plates-dir", str(plates_dir), "--audio", str(audio_wav), "--out", str(out_i), "--threads", "8"],
            output_path=out_i,
        )
        mpy_runs.append(asdict(tel))
    results["engines"]["moviepy_v2"] = {
        "runs": mpy_runs,
        "mean_wall_sec": round(sum(r["wall_clock_sec"] for r in mpy_runs) / len(mpy_runs), 4),
        "effective_fps": round(300.0 / (sum(r["wall_clock_sec"] for r in mpy_runs) / len(mpy_runs)), 2),
        "peak_ram_mb": max(r["peak_ram_mb"] for r in mpy_runs),
        "ffprobe": ffprobe_video(mpy_mp4),
        "loudness": measure_loudness_ebur128(mpy_mp4),
    }
    print("MoviePy v2 mean wall:", results["engines"]["moviepy_v2"]["mean_wall_sec"], "s | FPS:", results["engines"]["moviepy_v2"]["effective_fps"])

    # --- ENGINE 4: Remotion v4 (concurrency=8, --gl=angle + single still cold latency) ---
    print("=== [4/4] Benchmarking Remotion v4 (--concurrency=8 --gl=angle) ===")
    rem_mp4 = out_dir / "track1_remotion.mp4"
    npx_cmd = "npx.cmd" if os.name == "nt" else "npx"
    rem_still = run_monitored(
        "remotion_single_frame_cold",
        [npx_cmd, "remotion", "still", "src/index.ts", "CyberRacerBench", str(out_dir / "t1_remotion_f145_still.png"), "--frame=145", "--gl=angle"],
        cwd=rem_dir,
        output_path=out_dir / "t1_remotion_f145_still.png",
    )
    rem_runs = []
    for i in range(2):
        out_i = rem_mp4 if i == 0 else (out_dir / f"track1_remotion_run{i+1}.mp4")
        tel = run_monitored(
            f"remotion_run_{i+1}",
            [npx_cmd, "remotion", "render", "src/index.ts", "CyberRacerBench", str(out_i), "--codec=h264", "--crf=20", "--pixel-format=yuv420p", "--concurrency=8", "--gl=angle"],
            cwd=rem_dir,
            output_path=out_i,
        )
        rem_runs.append(asdict(tel))
    results["engines"]["remotion_v4"] = {
        "runs": rem_runs,
        "mean_wall_sec": round(sum(r["wall_clock_sec"] for r in rem_runs) / len(rem_runs), 4),
        "effective_fps": round(300.0 / (sum(r["wall_clock_sec"] for r in rem_runs) / len(rem_runs)), 2),
        "peak_ram_mb": max(r["peak_ram_mb"] for r in rem_runs),
        "single_frame_cold": asdict(rem_still),
        "ffprobe": ffprobe_video(rem_mp4) if rem_mp4.exists() else {},
        "loudness": measure_loudness_ebur128(rem_mp4) if rem_mp4.exists() else {},
    }
    print("Remotion v4 mean wall:", results["engines"]["remotion_v4"]["mean_wall_sec"], "s | FPS:", results["engines"]["remotion_v4"]["effective_fps"])

    # --- QUALITY AUDIT: Lossless Plate Reference VMAF/SSIM/PSNR + 400% Sharpness Crop ---
    print("=== Running Quality Audit (Netflix VMAF / SSIM / PSNR + 400% Sharpness Crop) ===")
    lossless_ref = out_dir / "ref_lossless_plates.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "30",
            "-i", str(plates_dir / "frame_%04d.png"),
            "-c:v", "libx264", "-crf", "0", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(lossless_ref),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    quality_vs_ref = {}
    extracted_frames = []
    for name, mp4_p in [
        ("OxideReel v0.2", oxide_mp4),
        ("PyAV + Pillow", pyav_mp4),
        ("MoviePy v2", mpy_mp4),
        ("Remotion v4", rem_mp4),
    ]:
        if mp4_p.exists():
            quality_vs_ref[name] = measure_video_quality(mp4_p, lossless_ref)
            f_png = out_dir / f"crop_src_{name.lower().replace(' ', '_').replace('+', '').replace('.', '')}.png"
            extract_frame_png(mp4_p, 145, f_png)
            extracted_frames.append((name, f_png))

    crop_png = out_dir / "sharpness_400pct_4way.png"
    sharpness_scores = measure_sharpness_and_build_400_crop(
        extracted_frames,
        crop_box=(52, 852, 412, 1022),
        out_png=crop_png,
        zoom=4,
    )
    results["quality"] = {
        "vs_lossless_plate_reference": quality_vs_ref,
        "sharpness_laplacian_variance_hud_crop": sharpness_scores,
        "sharpness_400pct_sheet": str(crop_png),
    }

    # Build 6-frame flagship contact sheet for visual verification!
    contact_png = out_dir / "track1_oxidereel_contact_sheet.png"
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(oxide_mp4),
            "-vf", "select='eq(n,20)+eq(n,85)+eq(n,145)+eq(n,215)+eq(n,260)+eq(n,292)',scale=640:360,tile=3x2",
            "-frames:v", "1", str(contact_png),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    out_report = out_dir / "track1_fourway_results.json"
    out_report.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("TRACK1_FOURWAY_COMPLETE:", out_report)


if __name__ == "__main__":
    main()
