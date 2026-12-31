import React from "react";
import {
  AbsoluteFill,
  Audio,
  Img,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";

const LINES: Array<[string, string, string]> = [
  ["CHASSIS :", "CARBON MONOCOQUE 6-WHEEL", "rgb(230,242,250)"],
  ["AXLES   :", "4x FRONT STEER + 2x REAR SLICK", "rgb(110,235,255)"],
  ["BOOST   :", "TWIN TURBO PODS [128 BPM SYNC]", "rgb(255,195,95)"],
  ["CANOPY  :", "ENCLOSED AERO SMOKED GLASS", "rgb(230,242,250)"],
  ["PIPELINE:", "1920x1080 @ 30FPS H.264 CRF20", "rgb(135,255,190)"],
];

function phaseInfo(t: number): { label: string; color: string } {
  if (t < 2.5) return { label: "PHASE 01 // HANGAR REVEAL", color: "rgb(80,235,255)" };
  if (t < 6.5) return { label: "PHASE 02 // EXPLODED DECONSTRUCTION", color: "rgb(255,110,95)" };
  if (t < 8.2) return { label: "PHASE 03 // MAGNETIC REASSEMBLY", color: "rgb(110,255,195)" };
  return { label: "PHASE 04 // TWIN BOOST IGNITION", color: "rgb(255,210,90)" };
}

export const CyberRacerBench: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const t = frame / fps;
  const frameNum = String(frame + 1).padStart(4, "0");

  let alpha = 1.0;
  if (t < 0.35) alpha = Math.max(0, t / 0.35);
  else if (t > 9.65) alpha = Math.max(0, (10.0 - t) / 0.35);

  const phase = phaseInfo(t);
  const focusIdx = Math.floor(t * 0.8) % LINES.length;

  return (
    <AbsoluteFill style={{ backgroundColor: "#06080d" }}>
      <Img
        src={staticFile(`plates/frame_${frameNum}.png`)}
        style={{ width: 1920, height: 1080, objectFit: "cover" }}
      />
      <Audio src={staticFile("cyber_racer_sfx_10s.wav")} />

      <AbsoluteFill style={{ opacity: alpha, pointerEvents: "none" }}>
        {/* Top-left title + diagonal vector bracket */}
        <svg
          width={1920}
          height={1080}
          style={{ position: "absolute", inset: 0 }}
        >
          <polygon
            points="48,36 520,36 502,86 48,86"
            fill="rgba(8,16,26,0.74)"
            stroke="rgba(48,225,240,0.86)"
            strokeWidth={2}
          />
          <polyline
            points="48,88 502,88 522,68"
            fill="none"
            stroke="rgba(235,65,75,0.92)"
            strokeWidth={3}
          />
          <polygon
            points="1530,988 1872,988 1872,1032 1510,1032"
            fill="rgba(10,16,26,0.77)"
            stroke="rgba(235,70,82,0.88)"
            strokeWidth={2}
          />
        </svg>

        <div
          style={{
            position: "absolute",
            left: 66,
            top: 44,
            fontFamily: "Segoe UI, Arial, sans-serif",
            fontWeight: 700,
            fontSize: 28,
            color: "rgb(242,250,255)",
            letterSpacing: "0.5px",
          }}
        >
          OXIDEREEL // CYBER-6W SPEC
        </div>

        {/* Top-right phase badge */}
        <div
          style={{
            position: "absolute",
            right: 48,
            top: 36,
            width: 472,
            height: 50,
            borderRadius: 8,
            backgroundColor: "rgba(8,16,26,0.77)",
            border: `2px solid ${phase.color}`,
            display: "flex",
            alignItems: "center",
            paddingLeft: 20,
            fontFamily: "Segoe UI, Arial, sans-serif",
            fontWeight: 700,
            fontSize: 22,
            color: phase.color,
            boxSizing: "border-box",
          }}
        >
          {phase.label}
        </div>

        {/* Bottom-left monospace telemetry card (Q1 400% sharpness target) */}
        <div
          style={{
            position: "absolute",
            left: 48,
            bottom: 48,
            width: 620,
            height: 180,
            borderRadius: 10,
            backgroundColor: "rgba(10,15,24,0.80)",
            border: "2px solid rgba(46,220,235,0.82)",
            overflow: "hidden",
            fontFamily: "Consolas, monospace",
            fontWeight: 700,
            fontSize: 18,
            boxSizing: "border-box",
          }}
        >
          <div
            style={{
              height: 34,
              backgroundColor: "rgba(22,34,52,0.86)",
              display: "flex",
              alignItems: "center",
              paddingLeft: 16,
              color: "rgb(120,240,250)",
            }}
          >
            TELEMETRY // cyber_racer_6w.json
          </div>
          <div style={{ padding: "8px 10px" }}>
            {LINES.map(([k, v, col], i) => {
              const isFocus = i === focusIdx;
              return (
                <div
                  key={k}
                  style={{
                    height: 26,
                    display: "flex",
                    alignItems: "center",
                    paddingLeft: 12,
                    backgroundColor: isFocus ? "rgba(40,190,220,0.19)" : "transparent",
                    borderLeft: isFocus ? "5px solid rgb(60,240,255)" : "5px solid transparent",
                    opacity: isFocus ? 1.0 : 0.72,
                  }}
                >
                  <span style={{ width: 108, color: "rgb(150,185,215)" }}>{k}</span>
                  <span style={{ color: col }}>{v}</span>
                </div>
              );
            })}
          </div>
        </div>

        {/* Bottom-right timecode */}
        <div
          style={{
            position: "absolute",
            right: 64,
            bottom: 58,
            fontFamily: "Consolas, monospace",
            fontWeight: 700,
            fontSize: 18,
            color: "rgb(245,250,255)",
          }}
        >
          {`T+${t.toFixed(2).padStart(5, "0")}s  |  FRAME ${String(frame).padStart(3, "0")}/300`}
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
