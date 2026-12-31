"""Generate the 100% Native OxideReel GPU 3D Exploded-View Cyber Racer Film JSON.

Loads all 14 segmented mechanical GLB assemblies directly into OxideReel's
native Scene3D pipeline with animated explode/reassemble keyframes, Cook-Torrance
PBR materials, hybrid Sparse SDF turbine/boost cores, orbital camera, English
engineering HUD, and ITU-R BS.1770-4 (-14 LUFS) mastered audio.
"""

from __future__ import annotations

import json
from pathlib import Path


def anim_axis(rest: float, exploded: float) -> dict:
    """Keyframe animation curve: assembled (0..2.5s) -> burst (2.5..4.0s) -> hold (4.0..6.5s) -> snap (6.5..8.2s) -> boost (8.2..10.0s)."""
    return {
        "keyframes": [
            {"time": 0.0, "value": rest, "easing": "linear"},
            {"time": 2.5, "value": rest, "easing": "easeOut"},
            {"time": 4.0, "value": exploded, "easing": "ease_in_out_cubic"},
            {"time": 6.5, "value": exploded, "easing": "ease_in_out_cubic"},
            {"time": 8.0, "value": rest, "easing": "linear"},
            {"time": 10.0, "value": rest, "easing": "linear"},
        ]
    }


def build_native3d_spec(manifest_path: Path, audio_path: Path, out_json: Path) -> None:
    parts = json.loads(manifest_path.read_text(encoding="utf-8"))

    meshes = []
    # Hangar floor plane
    meshes.append({
        "primitive": "plane",
        "position": [0.0, 0.0, 0.0],
        "rotation": [0.0, 0.0, 0.0],
        "scale": [18.0, 1.0, 18.0],
        "material": {
            "base_color": [0.025, 0.035, 0.055, 1.0],
            "metallic": 0.35,
            "roughness": 0.25,
            "emissive": [0.0, 0.0, 0.0],
        },
    })

    for idx, p in enumerate(parts):
        ex, ey, ez = p["explode"]
        # Scale explosion slightly so all 14 assemblies remain cleanly framed in 16:9
        ex *= 0.65
        ey = ey * 0.65 + 0.35  # Lift cleanly above floor during explosion
        ez *= 0.65
        tilt = 7.0 if (idx % 2 == 0) else -7.0
        meshes.append({
            "gltf_path": p["glb"],
            "position": [
                anim_axis(0.0, ex),
                anim_axis(0.0, ey),
                anim_axis(0.0, ez),
            ],
            "rotation": [
                anim_axis(0.0, tilt * 0.6),
                anim_axis(0.0, tilt * 0.4),
                anim_axis(0.0, tilt * 0.5),
            ],
            "scale": [1.0, 1.0, 1.0],
            "material": {
                "base_color": p["base_color"],
                "metallic": p["metallic"],
                "roughness": p["roughness"],
                "emissive": p["emissive"],
            },
        })

    # Hybrid Sparse SDF: Central glowing cyan turbine core (revealed during explosion) + twin boost plasma pulses at ignition
    def anim_scale(t_on: float, t_peak: float, t_off: float, s_max: float) -> dict:
        return {
            "keyframes": [
                {"time": 0.0, "value": 0.005, "easing": "linear"},
                {"time": t_on, "value": 0.005, "easing": "easeOut"},
                {"time": t_peak, "value": s_max, "easing": "ease_in_out_cubic"},
                {"time": t_off, "value": 0.005, "easing": "linear"},
                {"time": 10.0, "value": 0.005, "easing": "linear"},
            ]
        }

    def anim_boost(s_max: float) -> dict:
        return {
            "keyframes": [
                {"time": 0.0, "value": 0.005, "easing": "linear"},
                {"time": 8.1, "value": 0.005, "easing": "easeOut"},
                {"time": 8.5, "value": s_max, "easing": "linear"},
                {"time": 10.0, "value": s_max * 1.15, "easing": "linear"},
            ]
        }

    sdfs = [
        {
            "shape": "sphere",
            "op": "union",
            "position": [-0.15, anim_axis(0.22, 0.56), 0.0],
            "size": [anim_scale(2.5, 3.8, 7.6, 0.11), anim_scale(2.5, 3.8, 7.6, 0.11), anim_scale(2.5, 3.8, 7.6, 0.11)],
            "material": {
                "base_color": [0.06, 0.85, 1.0, 1.0],
                "metallic": 0.2,
                "roughness": 0.2,
                "emissive": [0.18, 0.92, 1.0],
            },
        },
        {
            "shape": "sphere",
            "op": "smooth_union",
            "smooth_k": 0.06,
            "position": [-0.88, 0.36, -0.18],
            "size": [anim_boost(0.11), anim_boost(0.065), anim_boost(0.065)],
            "material": {
                "base_color": [0.10, 0.90, 1.0, 1.0],
                "metallic": 0.0,
                "roughness": 0.2,
                "emissive": [0.35, 0.96, 1.0],
            },
        },
        {
            "shape": "sphere",
            "op": "smooth_union",
            "smooth_k": 0.06,
            "position": [-0.88, 0.36, 0.18],
            "size": [anim_boost(0.11), anim_boost(0.065), anim_boost(0.065)],
            "material": {
                "base_color": [0.10, 0.90, 1.0, 1.0],
                "metallic": 0.0,
                "roughness": 0.2,
                "emissive": [0.35, 0.96, 1.0],
            },
        },
    ]

    film = {
        "title": "OxideReel Native 3D Cyber Racer Exploded View",
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "crt_strength": 0.08,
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
                "id": "cyber_racer_native_3d",
                "duration": 10.0,
                "shader": "crystal_field",
                "accent": [0.15, 0.90, 0.96],
                "layers": [
                    {
                        "id": "scene3d_car",
                        "z_index": 0,
                        "kind": {
                            "type": "scene3d",
                            "background": [0.014, 0.020, 0.034, 1.0],
                            "camera": {
                                "fov_deg": 42.0,
                                "orbit": {
                                    "center": [0.0, 0.42, 0.0],
                                    "radius": {
                                        "keyframes": [
                                            {"time": 0.0, "value": 3.25, "easing": "ease_in_out_cubic"},
                                            {"time": 2.5, "value": 3.35, "easing": "easeOut"},
                                            {"time": 4.0, "value": 4.45, "easing": "ease_in_out_cubic"},
                                            {"time": 6.5, "value": 4.45, "easing": "ease_in_out_cubic"},
                                            {"time": 8.2, "value": 3.20, "easing": "ease_in_out_cubic"},
                                            {"time": 10.0, "value": 3.05, "easing": "linear"},
                                        ]
                                    },
                                    "azimuth_deg": {
                                        "keyframes": [
                                            {"time": 0.0, "value": 32.0, "easing": "linear"},
                                            {"time": 10.0, "value": 205.0, "easing": "linear"},
                                        ]
                                    },
                                    "elevation_deg": {
                                        "keyframes": [
                                            {"time": 0.0, "value": 18.0, "easing": "ease_in_out_cubic"},
                                            {"time": 4.0, "value": 26.0, "easing": "ease_in_out_cubic"},
                                            {"time": 8.2, "value": 16.0, "easing": "ease_in_out_cubic"},
                                            {"time": 10.0, "value": 14.0, "easing": "linear"},
                                        ]
                                    },
                                },
                            },
                            "lights": [
                                {"direction": [-0.35, -1.0, -0.30], "color": [0.96, 0.98, 1.0], "intensity": 1.65},
                                {"position": [-2.4, 2.2, -3.2], "color": [0.18, 0.88, 1.0], "intensity": 2.4},
                                {"position": [2.8, 1.8, 3.2], "color": [1.0, 0.24, 0.28], "intensity": 2.1},
                                {"position": [3.5, 1.5, -1.6], "color": [0.85, 0.92, 1.0], "intensity": 1.45},
                            ],
                            "meshes": meshes,
                            "sdf_nodes": sdfs,
                        },
                    },
                    {
                        "id": "telemetry_code_card",
                        "z_index": 10,
                        "x": 0.20,
                        "y": 0.85,
                        "width": 0.34,
                        "height": 0.20,
                        "start": 0.3,
                        "end": 9.7,
                        "fade": 0.3,
                        "kind": {
                            "type": "code_card",
                            "language": "rust",
                            "title": "OXIDEREEL NATIVE 3D // 14 GLB PARTS + SDF",
                            "code": "let chassis = gltf::load(\"cyber_racer_6w/*.glb\");\nlet axles   = WheelConfig::SixWheel { front: 4, rear: 2 };\nlet boost   = SdfTwinPods::ignite(128.0 /* BPM */);\nlet master  = Loudness::bs1770_4(-14.0 /* LUFS */);",
                            "font_size": 17.0,
                            "focus_lines": [2, 3],
                            "badges": [
                                {"line": 1, "text": "63K TRIS", "color": [56, 225, 245]},
                                {"line": 3, "text": "PURE WGPU", "color": [110, 255, 190]},
                            ],
                        },
                    },
                ],
                "overlays": [
                    {
                        "text": "OXIDEREEL // NATIVE WGPU 3D ENGINE",
                        "x": 0.21,
                        "y": 0.06,
                        "size": 28.0,
                        "color": [240, 250, 255],
                        "start": 0.2,
                        "end": 9.8,
                        "fade": 0.3,
                    },
                    {
                        "text": "PHASE 01 // HANGAR REVEAL",
                        "x": 0.82,
                        "y": 0.06,
                        "size": 22.0,
                        "color": [80, 235, 255],
                        "start": 0.2,
                        "end": 2.45,
                        "fade": 0.2,
                    },
                    {
                        "text": "PHASE 02 // EXPLODED DECONSTRUCTION",
                        "x": 0.80,
                        "y": 0.06,
                        "size": 22.0,
                        "color": [255, 110, 95],
                        "start": 2.5,
                        "end": 6.45,
                        "fade": 0.2,
                    },
                    {
                        "text": "PHASE 03 // MAGNETIC REASSEMBLY",
                        "x": 0.80,
                        "y": 0.06,
                        "size": 22.0,
                        "color": [110, 255, 195],
                        "start": 6.5,
                        "end": 8.15,
                        "fade": 0.2,
                    },
                    {
                        "text": "PHASE 04 // TWIN BOOST IGNITION",
                        "x": 0.80,
                        "y": 0.06,
                        "size": 22.0,
                        "color": [255, 210, 90],
                        "start": 8.2,
                        "end": 9.85,
                        "fade": 0.2,
                    },
                ],
            }
        ],
    }

    out_json.write_text(json.dumps(film, indent=2), encoding="utf-8")
    print("WROTE_NATIVE3D_JSON:", out_json, f"({len(meshes)} meshes, {len(sdfs)} sdfs)")


if __name__ == "__main__":
    root = Path(r"C:\Users\USER\.gemini\antigravity\brain\e78a7fdb-0524-4864-b21f-2bf7b72a68da\scratch\cyber-racer-bench")
    build_native3d_spec(
        root / "parts" / "parts_manifest.json",
        root / "assets" / "cyber_racer_sfx_10s.wav",
        root / "assets" / "cyber_racer_native3d.json",
    )
