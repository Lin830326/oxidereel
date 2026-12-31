"""PyAV + Pillow High-Speed Python Benchmark Runner (Track 1: 1080p Plate + HUD Composite).

Represents the fastest idiomatic Python in-process video pipeline using PyAV
(direct libavcodec/libavformat C bindings) + Pillow HUD compositing, sharing the
exact same 1080p plate sequence, HUD renderer, and encoding parameters as MoviePy.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image

from bench_moviepy import build_hud_rgba, load_fonts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plates-dir", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    plates = sorted(Path(args.plates_dir).glob("frame_*.png"))
    if not plates:
        raise SystemExit(f"No plates found in {args.plates_dir}")

    sample = Image.open(plates[0])
    w, h = sample.size
    sample.close()
    fonts = load_fonts()

    out_container = av.open(args.out, mode="w", options={"movflags": "faststart"})
    vstream = out_container.add_stream("libx264", rate=args.fps)
    vstream.width = w
    vstream.height = h
    vstream.pix_fmt = "yuv420p"
    vstream.options = {"preset": "veryfast", "crf": "20"}

    in_audio = av.open(args.audio)
    in_astream = in_audio.streams.audio[0]
    astream = out_container.add_stream("aac", rate=in_astream.rate)
    astream.bit_rate = 192000

    for idx, plate_path in enumerate(plates):
        t = idx / float(args.fps)
        base = Image.open(plate_path).convert("RGBA")
        hud = build_hud_rgba(w, h, t, fonts)
        comp = Image.alpha_composite(base, hud).convert("RGB")
        arr = np.asarray(comp, dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
        frame.pts = idx
        frame.time_base = Fraction(1, args.fps)
        for pkt in vstream.encode(frame):
            out_container.mux(pkt)

    for pkt in vstream.encode():
        out_container.mux(pkt)

    max_audio_pts = int(len(plates) / float(args.fps) * in_astream.rate)
    written_samples = 0
    for aframe in in_audio.decode(in_astream):
        if written_samples >= max_audio_pts:
            break
        aframe.pts = None
        for pkt in astream.encode(aframe):
            out_container.mux(pkt)
        written_samples += aframe.samples

    for pkt in astream.encode():
        out_container.mux(pkt)

    in_audio.close()
    out_container.close()


if __name__ == "__main__":
    main()
