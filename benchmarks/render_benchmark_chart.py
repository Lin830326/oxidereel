"""Generate the publication-grade 4-panel OxideReel Ecosystem Benchmark visual chart.

Produces a crisp 1600x920 dark-mode PNG (`docs/assets/benchmark_4way_visual.png`)
from verified Track 1, Track 2, and Error-Rate benchmark measurements.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def draw_rounded_card(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], radius: int = 16) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=(15, 22, 34), outline=(36, 54, 78), width=2)


def main() -> None:
    repo = Path(r"c:\Users\USER\Documents\GitHub\oxidereel")
    out_path = repo / "docs" / "assets" / "benchmark_4way_visual.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    W, H = 1600, 920
    img = Image.new("RGB", (W, H), (9, 13, 21))
    draw = ImageDraw.Draw(img)

    sans_b = [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
    sans_r = [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    mono_b = [r"C:\Windows\Fonts\consolab.ttf", r"C:\Windows\Fonts\consola.ttf"]

    f_h1 = load_font(sans_b, 30)
    f_sub = load_font(sans_r, 17)
    f_card_t = load_font(sans_b, 20)
    f_card_sub = load_font(sans_r, 14)
    f_label = load_font(sans_b, 16)
    f_val = load_font(mono_b, 16)
    f_small = load_font(sans_r, 14)
    f_mono_sm = load_font(mono_b, 14)
    f_pill = load_font(mono_b, 13)

    # Top accent bar & Header
    draw.rectangle([0, 0, W, 5], fill=(38, 220, 238))
    draw.text((40, 22), "OXIDEREEL v0.2.1  —  4-WAY ECOSYSTEM BENCHMARK", fill=(242, 250, 255), font=f_h1)
    draw.text(
        (40, 60),
        "Windows 11 · Intel i5-12600K · NVIDIA RTX 3060 Ti (Vulkan) · 300f 1080p 30fps 99-Part Cyber Racer + HUD + 128 BPM Audio",
        fill=(145, 172, 198),
        font=f_sub,
    )
    # Right badge
    draw.rounded_rectangle([W - 338, 26, W - 40, 72], radius=10, fill=(14, 44, 56), outline=(45, 220, 238), width=2)
    draw.text((W - 318, 40), "PURE RUST + WGPU 24  |  0% ERROR", fill=(115, 245, 255), font=f_mono_sm)

    # Grid geometry (2x2 panels)
    pad = 32
    top_y = 98
    card_w = (W - pad * 3) // 2
    card_h = (H - top_y - pad * 2 - 42) // 2

    p1 = (pad, top_y, pad + card_w, top_y + card_h)
    p2 = (pad * 2 + card_w, top_y, pad * 2 + card_w * 2, top_y + card_h)
    p3 = (pad, top_y + card_h + pad, pad + card_w, top_y + card_h * 2 + pad)
    p4 = (pad * 2 + card_w, top_y + card_h + pad, pad * 2 + card_w * 2, top_y + card_h * 2 + pad)

    for box in (p1, p2, p3, p4):
        draw_rounded_card(draw, box)

    # =========================================================================
    # PANEL 1: AI Agent Single-Frame Iteration Loop (Lower is Better, Log Scale)
    # =========================================================================
    x0, y0, x1, y1 = p1
    draw.text((x0 + 24, y0 + 18), "1. AI Agent Single-Frame Loop Latency", fill=(238, 248, 255), font=f_card_t)
    draw.text((x0 + 24, y0 + 46), "Lower is better (log scale) · 1080p PNG plate + HUD visual check", fill=(138, 165, 192), font=f_card_sub)
    draw.rounded_rectangle([x1 - 210, y0 + 18, x1 - 22, y0 + 48], radius=8, fill=(14, 52, 60), outline=(56, 232, 245), width=1)
    draw.text((x1 - 196, y0 + 25), "100x - 235x FASTER", fill=(110, 248, 255), font=f_pill)

    items_p1 = [
        ("OxideReel MCP (Warm)", 44.42, "44.4 ms", (40, 232, 245), True),
        ("OxideReel CLI (Cold)", 559.2, "559 ms  (55.7 MB RAM)", (58, 178, 225), False),
        ("Remotion v4 (Cached)", 4437.2, "4,437 ms (1.28 GB RAM)", (235, 145, 72), False),
        ("Remotion v4 (Cold)", 10450.7, "10,451 ms (1.96 GB RAM)", (232, 78, 88), False),
    ]
    bar_x = x0 + 225
    bar_max_w = (x1 - 30) - bar_x
    log_min, log_max = math.log10(20.0), math.log10(15000.0)
    for i, (name, ms, vtxt, col, highlight) in enumerate(items_p1):
        ry = y0 + 92 + i * 60
        draw.text((x0 + 24, ry + 8), name, fill=(242, 250, 255) if highlight else (188, 206, 224), font=f_label)
        frac = (math.log10(ms) - log_min) / (log_max - log_min)
        bw = max(18, int(bar_max_w * frac))
        draw.rounded_rectangle([bar_x, ry + 4, bar_x + bar_max_w, ry + 34], radius=6, fill=(22, 31, 46))
        draw.rounded_rectangle([bar_x, ry + 4, bar_x + bw, ry + 34], radius=6, fill=col)
        tx = bar_x + bw + 10 if (bw + 215 < bar_max_w) else (bar_x + 12)
        tcol = (120, 250, 255) if (highlight and tx > bar_x + bw) else ((10, 18, 28) if tx < bar_x + bw else (225, 236, 248))
        draw.text((tx, ry + 10), vtxt, fill=tcol, font=f_val)

    draw.text(
        (x0 + 24, y1 - 32),
        "* MoviePy v2 and PyAV have no built-in MCP server or single-frame preview protocol.",
        fill=(120, 144, 168),
        font=f_small,
    )

    # =========================================================================
    # PANEL 2: Full 300-Frame 1080p Render Throughput (Higher is Better)
    # =========================================================================
    x0, y0, x1, y1 = p2
    draw.text((x0 + 24, y0 + 18), "2. Full 300-Frame 1080p Render Speed", fill=(238, 248, 255), font=f_card_t)
    draw.text((x0 + 24, y0 + 46), "Higher is better · Exact same 1.78 GB plates + HUD + H.264 CRF20", fill=(138, 165, 192), font=f_card_sub)
    draw.rounded_rectangle([x1 - 216, y0 + 18, x1 - 22, y0 + 48], radius=8, fill=(14, 52, 60), outline=(56, 232, 245), width=1)
    draw.text((x1 - 202, y0 + 25), "#1 SINGLE & 4-SHARD", fill=(110, 248, 255), font=f_pill)

    items_p2 = [
        ("OxideReel (4-Shard)", 50.75, "50.75 fps  (5.91 s)", (40, 235, 245), True),
        ("OxideReel (Single)", 28.87, "28.87 fps  (10.39 s)", (68, 195, 235), True),
        ("MoviePy v2 (8T)", 25.41, "25.41 fps  (11.81 s)", (118, 148, 185), False),
        ("PyAV + Pillow (C)", 23.68, "23.68 fps  (12.67 s)", (102, 132, 168), False),
        ("Remotion v4 (8C)", 21.93, "21.93 fps  (13.68 s)", (215, 118, 92), False),
    ]
    bar_x = x0 + 215
    bar_max_w = (x1 - 30) - bar_x
    max_fps = 56.0
    for i, (name, fps, vtxt, col, highlight) in enumerate(items_p2):
        ry = y0 + 84 + i * 50
        draw.text((x0 + 24, ry + 7), name, fill=(242, 250, 255) if highlight else (188, 206, 224), font=f_label)
        bw = max(18, int(bar_max_w * (fps / max_fps)))
        draw.rounded_rectangle([bar_x, ry + 3, bar_x + bar_max_w, ry + 31], radius=6, fill=(22, 31, 46))
        draw.rounded_rectangle([bar_x, ry + 3, bar_x + bw, ry + 31], radius=6, fill=col)
        tx = bar_x + bw + 10 if (bw + 195 < bar_max_w) else (bar_x + 12)
        tcol = (10, 18, 28) if tx < bar_x + bw else (225, 238, 250)
        draw.text((tx, ry + 8), vtxt, fill=tcol, font=f_val)

    draw.text(
        (x0 + 24, y1 - 32),
        "* Pure GPU procedural ceiling (zero disk PNG decode): 126.8 fps (4.2x real-time @ 1080p).",
        fill=(120, 144, 168),
        font=f_small,
    )

    # =========================================================================
    # PANEL 3: Peak RAM & VRAM Footprint (Lower is Better)
    # =========================================================================
    x0, y0, x1, y1 = p3
    draw.text((x0 + 24, y0 + 18), "3. Peak Process-Tree RAM & GPU VRAM", fill=(238, 248, 255), font=f_card_t)
    draw.text((x0 + 24, y0 + 46), "Lower is better · 250 ms full child-process tree + nvidia-smi polling", fill=(138, 165, 192), font=f_card_sub)
    draw.rounded_rectangle([x1 - 246, y0 + 18, x1 - 22, y0 + 48], radius=8, fill=(22, 48, 42), outline=(85, 235, 175), width=1)
    draw.text((x1 - 232, y0 + 25), "2.7x LESS RAM vs CHROME", fill=(130, 255, 200), font=f_pill)

    items_p3 = [
        ("OxideReel Still", 55.7, "55.7 MB RAM  |  46 MiB VRAM", (40, 235, 245), True),
        ("PyAV + Pillow", 269.2, "269 MB RAM   |   0 MiB VRAM", (105, 210, 165), False),
        ("MoviePy v2 (8T)", 423.1, "423 MB RAM   |   6 MiB VRAM", (118, 152, 188), False),
        ("OxideReel Stream*", 1235.8, "1,236 MB RAM |  53 MiB VRAM", (68, 185, 232), True),
        ("Remotion v4 (8C)", 3383.2, "3,383 MB RAM | 556 MiB VRAM", (232, 78, 88), False),
    ]
    bar_x = x0 + 210
    bar_max_w = (x1 - 30) - bar_x
    max_ram = 3600.0
    for i, (name, mb, vtxt, col, highlight) in enumerate(items_p3):
        ry = y0 + 84 + i * 50
        draw.text((x0 + 24, ry + 7), name, fill=(242, 250, 255) if highlight else (188, 206, 224), font=f_label)
        bw = max(14, int(bar_max_w * (mb / max_ram)))
        draw.rounded_rectangle([bar_x, ry + 3, bar_x + bar_max_w, ry + 31], radius=6, fill=(22, 31, 46))
        draw.rounded_rectangle([bar_x, ry + 3, bar_x + bw, ry + 31], radius=6, fill=col)
        tx = bar_x + bw + 10 if (bw + 265 < bar_max_w) else (bar_x + 12)
        tcol = (10, 18, 28) if tx < bar_x + bw else (225, 238, 250)
        draw.text((tx, ry + 8), vtxt, fill=tcol, font=f_mono_sm)

    draw.text(
        (x0 + 24, y1 - 32),
        "* v0.3 roadmap: zero-LRU sequential plate streaming targeting < 300 MB stream RAM.",
        fill=(120, 144, 168),
        font=f_small,
    )

    # =========================================================================
    # PANEL 4: Built-in Capabilities, 3D Track & Reliability Scorecard
    # =========================================================================
    x0, y0, x1, y1 = p4
    draw.text((x0 + 24, y0 + 18), "4. Built-in 3D, Broadcast Audio & Reliability", fill=(238, 248, 255), font=f_card_t)
    draw.text((x0 + 24, y0 + 46), "Verified out-of-the-box wins with zero extra plugins or browsers", fill=(138, 165, 192), font=f_card_sub)

    cards_p4 = [
        ("NATIVE 3D (.GLB + SDF)", "33.6 s (8.93 fps) · 132 MiB VRAM · 0 MB temp", "10.1x faster & 12.6x less VRAM than Blender OptiX (338.9 s)", (40, 232, 245)),
        ("BROADCAST LOUDNESS", "-14.3 LUFS / -1.2 dBTP (ITU-R BS.1770-4)", "Only engine built-in; PyAV/MoviePy/Remotion output -15.7 LUFS", (105, 245, 185)),
        ("ZERO-DRIFT RELIABILITY", "0.0% repeat error · 0.0% SHA-256 drift", "10/10 fault-injection defense · 0 panics · 16K frame in 4.01 s", (255, 200, 88)),
        ("SHARDED PARITY & SIZE", "VMAF 97.52 / SSIM 0.9953 (4-shard vs single)", "5.38 MB MP4 (SSIM 0.9455) vs Remotion 8.38 MB (SSIM 0.9327)", (155, 185, 255)),
    ]
    for i, (tag, metric, sub, accent) in enumerate(cards_p4):
        ry = y0 + 82 + i * 68
        draw.rounded_rectangle([x0 + 22, ry, x1 - 22, ry + 58], radius=10, fill=(20, 29, 44), outline=(38, 56, 80), width=1)
        draw.rectangle([x0 + 22, ry + 8, x0 + 28, ry + 50], fill=accent)
        draw.text((x0 + 42, ry + 8), tag, fill=accent, font=f_pill)
        draw.text((x0 + 240, ry + 7), metric, fill=(242, 250, 255), font=f_label)
        draw.text((x0 + 42, ry + 32), sub, fill=(154, 178, 204), font=f_small)

    # Footer
    draw.text(
        (40, H - 30),
        "Reproducible scripts & raw telemetry JSON: github.com/Lin830326/oxidereel/tree/main/benchmarks  ·  MIT License",
        fill=(112, 138, 166),
        font=f_small,
    )

    img.save(out_path, "PNG", optimize=True)
    print("CHART_OK", out_path.stat().st_size, out_path)


if __name__ == "__main__":
    main()
