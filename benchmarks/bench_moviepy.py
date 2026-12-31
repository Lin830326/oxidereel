"""MoviePy v2 Head-to-Head Benchmark Runner (Track 1: 1080p 3D Plate + HUD Composite).

Uses official MoviePy v2 APIs with multi-threaded FFmpeg encoding (`threads=8`)
and identical 1080p PNG plate sequence + English engineering HUD overlay + audio.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from moviepy import AudioFileClip, ImageSequenceClip, VideoClip


def load_fonts() -> Tuple[ImageFont.FreeTypeFont, ImageFont.FreeTypeFont, ImageFont.FreeTypeFont]:
    sans_candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    mono_candidates = [
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ]
    sans_path = next((p for p in sans_candidates if os.path.exists(p)), None)
    mono_path = next((p for p in mono_candidates if os.path.exists(p)), None)
    f_title = ImageFont.truetype(sans_path, 28) if sans_path else ImageFont.load_default()
    f_badge = ImageFont.truetype(sans_path, 22) if sans_path else ImageFont.load_default()
    f_mono = ImageFont.truetype(mono_path, 18) if mono_path else ImageFont.load_default()
    return f_title, f_badge, f_mono


def phase_label(t: float) -> Tuple[str, Tuple[int, int, int]]:
    if t < 2.5:
        return "PHASE 01 // HANGAR REVEAL", (80, 235, 255)
    if t < 6.5:
        return "PHASE 02 // EXPLODED DECONSTRUCTION", (255, 110, 95)
    if t < 8.2:
        return "PHASE 03 // MAGNETIC REASSEMBLY", (110, 255, 195)
    return "PHASE 04 // TWIN BOOST IGNITION", (255, 210, 90)


def build_hud_rgba(width: int, height: int, t: float, fonts) -> Image.Image:
    f_title, f_badge, f_mono = fonts
    hud = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(hud)

    # Global intro/outro fade alpha
    alpha = 1.0
    if t < 0.35:
        alpha = max(0.0, t / 0.35)
    elif t > 9.65:
        alpha = max(0.0, (10.0 - t) / 0.35)

    def a(val: int) -> int:
        return int(max(0, min(255, round(val * alpha))))

    # Top-left title + diagonal vector bracket
    draw.polygon([(48, 36), (520, 36), (502, 86), (48, 86)], fill=(8, 16, 26, a(188)), outline=(48, 225, 240, a(220)))
    draw.line([(48, 88), (502, 88), (522, 68)], fill=(235, 65, 75, a(235)), width=3)
    draw.text((66, 46), "OXIDEREEL // CYBER-6W SPEC", fill=(242, 250, 255, a(255)), font=f_title)

    # Top-right phase badge
    p_text, p_col = phase_label(t)
    draw.rounded_rectangle([width - 520, 36, width - 48, 86], radius=8, fill=(8, 16, 26, a(196)), outline=(*p_col, a(230)), width=2)
    draw.text((width - 498, 48), p_text, fill=(*p_col, a(255)), font=f_badge)

    # Bottom-left 14pt/18px monospace engineering card (Q1 400% sharpness audit region)
    cx0, cy0, cx1, cy1 = 48, height - 228, 668, height - 48
    draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=10, fill=(10, 15, 24, a(205)), outline=(46, 220, 235, a(210)), width=2)
    draw.rectangle([cx0 + 1, cy0 + 1, cx1 - 1, cy0 + 34], fill=(22, 34, 52, a(220)))
    draw.text((cx0 + 16, cy0 + 7), "TELEMETRY // cyber_racer_6w.json", fill=(120, 240, 250, a(255)), font=f_mono)

    lines = [
        ("CHASSIS :", "CARBON MONOCOQUE 6-WHEEL", (230, 242, 250)),
        ("AXLES   :", "4x FRONT STEER + 2x REAR SLICK", (110, 235, 255)),
        ("BOOST   :", "TWIN TURBO PODS [128 BPM SYNC]", (255, 195, 95)),
        ("CANOPY  :", "ENCLOSED AERO SMOKED GLASS", (230, 242, 250)),
        ("PIPELINE:", "1920x1080 @ 30FPS H.264 CRF20", (135, 255, 190)),
    ]
    focus_idx = int((t * 0.8) % len(lines))
    for i, (k, v, col) in enumerate(lines):
        ly = cy0 + 46 + i * 26
        is_focus = (i == focus_idx)
        if is_focus:
            draw.rectangle([cx0 + 10, ly - 3, cx1 - 10, ly + 22], fill=(40, 190, 220, a(48)))
            draw.rectangle([cx0 + 10, ly - 3, cx0 + 15, ly + 22], fill=(60, 240, 255, a(245)))
        dim = 1.0 if is_focus else 0.72
        draw.text((cx0 + 24, ly), k, fill=(int(150 * dim), int(185 * dim), int(215 * dim), a(255)), font=f_mono)
        draw.text((cx0 + 132, ly), v, fill=(int(col[0] * dim), int(col[1] * dim), int(col[2] * dim), a(255)), font=f_mono)

    # Bottom-right callout & timecode
    draw.polygon([(width - 390, height - 92), (width - 48, height - 92), (width - 48, height - 48), (width - 410, height - 48)], fill=(10, 16, 26, a(196)), outline=(235, 70, 82, a(225)))
    draw.text((width - 376, height - 81), f"T+{t:05.2f}s  |  FRAME {int(round(t * 30.0)):03d}/300", fill=(245, 250, 255, a(255)), font=f_mono)
    return hud


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plates-dir", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    plates = sorted(Path(args.plates_dir).glob("frame_*.png"))
    if not plates:
        raise SystemExit(f"No plates found in {args.plates_dir}")

    sample = Image.open(plates[0])
    w, h = sample.size
    sample.close()
    fonts = load_fonts()
    dur = len(plates) / float(args.fps)

    # Cache HUD per quantized time bucket (matching OxideReel's 25-step overlay cache!)
    hud_cache = {"key": None, "img": None}

    def make_frame(t: float) -> np.ndarray:
        idx = min(len(plates) - 1, max(0, int(round(t * args.fps))))
        base = Image.open(plates[idx]).convert("RGBA")
        # Rebuild HUD whenever phase, focus line, or timecode changes
        key = idx
        if hud_cache["key"] != key:
            hud_cache["key"] = key
            hud_cache["img"] = build_hud_rgba(w, h, idx / float(args.fps), fonts)
        comp = Image.alpha_composite(base, hud_cache["img"]).convert("RGB")
        return np.asarray(comp, dtype=np.uint8)

    clip = VideoClip(make_frame, duration=dur)
    audio = AudioFileClip(args.audio).subclipped(0, dur)
    clip = clip.with_audio(audio)
    clip.write_videofile(
        args.out,
        fps=args.fps,
        codec="libx264",
        audio_codec="aac",
        audio_bitrate="192k",
        preset="veryfast",
        ffmpeg_params=["-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        threads=args.threads,
        logger=None,
    )
    audio.close()
    clip.close()


if __name__ == "__main__":
    main()
