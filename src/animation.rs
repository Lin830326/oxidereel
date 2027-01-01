use serde::{Deserialize, Serialize};

/// An animatable scalar property supporting constants, keyframe curves,
/// damped spring physics, and BeatGrid-reactive modulation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AnimatableF32 {
    Scalar(f32),
    Keyframes { keyframes: Vec<Keyframe> },
    Spring { spring: SpringSpec },
    BeatReactive { beat: BeatExprSpec },
}

impl Default for AnimatableF32 {
    fn default() -> Self {
        Self::Scalar(0.0)
    }
}

impl From<f32> for AnimatableF32 {
    fn from(v: f32) -> Self {
        Self::Scalar(v)
    }
}

impl AnimatableF32 {
    pub fn scalar(v: f32) -> Self {
        Self::Scalar(v)
    }

    pub fn is_scalar(&self) -> bool {
        matches!(self, Self::Scalar(_))
    }

    pub fn as_scalar(&self) -> Option<f32> {
        match self {
            Self::Scalar(v) => Some(*v),
            _ => None,
        }
    }

    /// Evaluate the animated value at scene-local time `local_t` (seconds)
    /// and current `beat_pulse` (`0.0..=1.0`).
    pub fn evaluate(&self, local_t: f32, beat_pulse: f32) -> f32 {
        match self {
            Self::Scalar(v) => *v,
            Self::Keyframes { keyframes } => evaluate_keyframes(keyframes, local_t),
            Self::Spring { spring } => spring.evaluate(local_t),
            Self::BeatReactive { beat } => beat.evaluate(beat_pulse),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Keyframe {
    pub time: f32,
    pub value: f32,
    #[serde(default)]
    pub easing: EasingSpec,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum EasingSpec {
    #[default]
    #[serde(alias = "Linear")]
    Linear,
    #[serde(alias = "ease_in", alias = "EaseIn")]
    EaseIn,
    #[serde(alias = "ease_out", alias = "EaseOut")]
    EaseOut,
    #[serde(alias = "ease_in_out", alias = "EaseInOut")]
    EaseInOut,
    #[serde(alias = "ease_in_out_cubic", alias = "EaseInOutCubic")]
    EaseInOutCubic,
    #[serde(alias = "cubic_bezier", alias = "CubicBezier")]
    CubicBezier(f32, f32, f32, f32),
}

impl EasingSpec {
    /// Apply the easing curve to normalized progress `t` in `[0.0, 1.0]`.
    pub fn apply(self, t: f32) -> f32 {
        let u = t.clamp(0.0, 1.0);
        match self {
            Self::Linear => u,
            Self::EaseIn => u * u,
            Self::EaseOut => 1.0 - (1.0 - u) * (1.0 - u),
            Self::EaseInOut => {
                if u < 0.5 {
                    2.0 * u * u
                } else {
                    1.0 - (-2.0 * u + 2.0).powi(2) * 0.5
                }
            }
            Self::EaseInOutCubic => {
                if u < 0.5 {
                    4.0 * u * u * u
                } else {
                    1.0 - (-2.0 * u + 2.0).powi(3) * 0.5
                }
            }
            Self::CubicBezier(x1, y1, x2, y2) => solve_cubic_bezier(u, x1, y1, x2, y2),
        }
    }
}

/// Deterministic Newton-Raphson + bisection solver for a CSS-style cubic Bezier
/// curve with endpoints `(0, 0)` and `(1, 1)` and control points `(x1, y1)`, `(x2, y2)`.
fn solve_cubic_bezier(t: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> f32 {
    if t <= 0.0 {
        return 0.0;
    }
    if t >= 1.0 {
        return 1.0;
    }

    let x1c = x1.clamp(0.0, 1.0);
    let x2c = x2.clamp(0.0, 1.0);

    let cx = 3.0 * x1c;
    let bx = 3.0 * (x2c - x1c) - cx;
    let ax = 1.0 - cx - bx;

    let cy = 3.0 * y1;
    let by = 3.0 * (y2 - y1) - cy;
    let ay = 1.0 - cy - by;

    let sample_x = |u: f32| -> f32 { ((ax * u + bx) * u + cx) * u };
    let sample_dx = |u: f32| -> f32 { (3.0 * ax * u + 2.0 * bx) * u + cx };
    let sample_y = |u: f32| -> f32 { ((ay * u + by) * u + cy) * u };

    let mut lo = 0.0f32;
    let mut hi = 1.0f32;
    let mut u = t;

    // Bracketed Newton-Raphson iterations
    for _ in 0..8 {
        let err = sample_x(u) - t;
        if err.abs() < 1e-6 {
            return sample_y(u);
        }
        if err < 0.0 {
            lo = lo.max(u);
        } else {
            hi = hi.min(u);
        }
        let d = sample_dx(u);
        if d.abs() < 1e-6 {
            break;
        }
        let next = u - err / d;
        if next > lo && next < hi {
            u = next;
        } else {
            u = 0.5 * (lo + hi);
        }
    }

    // Bisection fallback guarantees monotonic convergence within 1e-6
    for _ in 0..24 {
        let err = sample_x(u) - t;
        if err.abs() < 1e-6 || (hi - lo) < 1e-6 {
            break;
        }
        if err < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        u = 0.5 * (lo + hi);
    }

    sample_y(u)
}

fn evaluate_keyframes(keyframes: &[Keyframe], t: f32) -> f32 {
    if keyframes.is_empty() {
        return 0.0;
    }
    if keyframes.len() == 1 {
        return keyframes[0].value;
    }

    // Find enclosing keyframes without heap allocation.
    let mut prev: Option<&Keyframe> = None;
    let mut next: Option<&Keyframe> = None;
    let mut earliest = &keyframes[0];
    let mut latest = &keyframes[0];

    for kf in keyframes {
        if kf.time < earliest.time {
            earliest = kf;
        }
        // Use `>=` so duplicate final timestamps resolve to the latest keyframe value.
        if kf.time >= latest.time {
            latest = kf;
        }
        if kf.time <= t && prev.is_none_or(|p| kf.time >= p.time) {
            prev = Some(kf);
        }
        if kf.time > t && next.is_none_or(|n| kf.time < n.time) {
            next = Some(kf);
        }
    }

    let k0 = match prev {
        Some(p) => p,
        None => return earliest.value,
    };
    let k1 = match next {
        Some(n) => n,
        None => return latest.value,
    };

    let dt = k1.time - k0.time;
    if dt <= 1e-6 {
        return k1.value;
    }

    let u = ((t - k0.time) / dt).clamp(0.0, 1.0);
    // Respect `k0.easing` directly (do not let `k1.easing` override an intentional Linear segment).
    let eased = k0.easing.apply(u);
    k0.value + (k1.value - k0.value) * eased
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpringSpec {
    #[serde(default)]
    pub from: f32,
    #[serde(default = "default_spring_to")]
    pub to: f32,
    #[serde(default = "default_stiffness")]
    pub stiffness: f32,
    #[serde(default = "default_damping")]
    pub damping: f32,
    #[serde(default = "default_mass")]
    pub mass: f32,
    #[serde(default)]
    pub start: f32,
    #[serde(default)]
    pub initial_velocity: f32,
}

fn default_spring_to() -> f32 {
    1.0
}
fn default_stiffness() -> f32 {
    100.0
}
fn default_damping() -> f32 {
    10.0
}
fn default_mass() -> f32 {
    1.0
}

impl Default for SpringSpec {
    fn default() -> Self {
        Self {
            from: 0.0,
            to: 1.0,
            stiffness: default_stiffness(),
            damping: default_damping(),
            mass: default_mass(),
            start: 0.0,
            initial_velocity: 0.0,
        }
    }
}

impl SpringSpec {
    /// Exact O(1) closed-form analytical solution of `m * x'' + c * x' + k * (x - to) = 0`
    /// in `f64` precision. Unconditionally stable at any stiffness or duration (no RK4 step blowup
    /// and no 60 s cutoff).
    pub fn evaluate(&self, local_t: f32) -> f32 {
        if !local_t.is_finite() || !self.start.is_finite() || local_t <= self.start {
            return self.from;
        }

        let t = (local_t as f64) - (self.start as f64);
        let from = self.from as f64;
        let to = self.to as f64;
        let y0 = from - to;
        let v0 = if self.initial_velocity.is_finite() {
            self.initial_velocity as f64
        } else {
            0.0
        };
        let k = if self.stiffness.is_finite() {
            (self.stiffness as f64).max(0.0)
        } else {
            0.0
        };
        let c = if self.damping.is_finite() {
            (self.damping as f64).max(0.0)
        } else {
            0.0
        };
        let m = if self.mass.is_finite() {
            (self.mass as f64).max(1e-6)
        } else {
            1.0
        };

        let y = if k <= 1e-12 {
            // Degenerate zero-stiffness spring: pure viscous damping or ballistic coasting.
            if c <= 1e-12 {
                y0 + v0 * t
            } else {
                let gamma = c / m;
                y0 + v0 * (1.0 - (-gamma * t).exp()) / gamma
            }
        } else {
            let w0 = (k / m).sqrt();
            let zeta = c / (2.0 * (k * m).sqrt());
            if zeta < 1.0 - 1e-7 {
                // Underdamped oscillation
                let wd = w0 * (1.0 - zeta * zeta).sqrt();
                let decay = (-zeta * w0 * t).exp();
                let a = y0;
                let b = (v0 + zeta * w0 * y0) / wd;
                decay * (a * (wd * t).cos() + b * (wd * t).sin())
            } else if (zeta - 1.0).abs() <= 1e-7 {
                // Critically damped
                let decay = (-w0 * t).exp();
                decay * (y0 + (v0 + w0 * y0) * t)
            } else {
                // Overdamped
                let s = (zeta * zeta - 1.0).sqrt();
                let r1 = -w0 * (zeta - s);
                let r2 = -w0 * (zeta + s);
                let c1 = (v0 - r2 * y0) / (r1 - r2);
                let c2 = y0 - c1;
                c1 * (r1 * t).exp() + c2 * (r2 * t).exp()
            }
        };

        let res = to + y;
        if res.is_finite() {
            res as f32
        } else {
            self.to
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeatExprSpec {
    #[serde(default)]
    pub base: f32,
    #[serde(default = "default_beat_amplitude")]
    pub amplitude: f32,
    #[serde(default = "default_beat_decay")]
    pub decay: f32,
    #[serde(default = "default_beat_subdivision")]
    pub subdivision: f32,
}

fn default_beat_amplitude() -> f32 {
    1.0
}
fn default_beat_decay() -> f32 {
    4.0
}
fn default_beat_subdivision() -> f32 {
    1.0
}

impl Default for BeatExprSpec {
    fn default() -> Self {
        Self {
            base: 0.0,
            amplitude: default_beat_amplitude(),
            decay: default_beat_decay(),
            subdivision: default_beat_subdivision(),
        }
    }
}

impl BeatExprSpec {
    pub fn evaluate(&self, beat_pulse: f32) -> f32 {
        if !beat_pulse.is_finite() || beat_pulse <= 0.0 {
            return self.base;
        }
        let sub = if self.subdivision.is_finite() {
            self.subdivision.max(1e-3)
        } else {
            1.0
        };
        let decay = if self.decay.is_finite() {
            self.decay.max(0.0)
        } else {
            4.0
        };
        if (decay - 4.0).abs() < 1e-5 && (sub - 1.0).abs() < 1e-5 {
            return self.base + self.amplitude * beat_pulse;
        }
        let approx_phase = (-beat_pulse.clamp(1e-6, 1.0).ln() / 4.0).clamp(0.0, 1.0);
        let sub_phase = if sub >= 1.0 {
            (approx_phase * sub).fract()
        } else {
            // Sub-beat subdivisions (< 1.0) stretch the decay envelope smoothly across the beat.
            approx_phase * sub
        };
        let pulse = (-sub_phase * decay).exp();
        self.base + self.amplitude * pulse
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyframes_preserve_linear_k0_and_duplicate_final_timestamp() {
        let kfs = vec![
            Keyframe {
                time: 0.0,
                value: 0.0,
                easing: EasingSpec::Linear,
            },
            Keyframe {
                time: 1.0,
                value: 10.0,
                easing: EasingSpec::EaseOut,
            },
            Keyframe {
                time: 1.0,
                value: 20.0,
                easing: EasingSpec::Linear,
            },
        ];
        // Midpoint of [0, 1] must stay linear (5.0), not stolen by k1's EaseOut.
        assert!((evaluate_keyframes(&kfs, 0.5) - 5.0).abs() < 1e-4);
        // At and past duplicate final timestamp t=1.0, return the latest keyframe (20.0).
        assert!((evaluate_keyframes(&kfs, 1.0) - 20.0).abs() < 1e-4);
        assert!((evaluate_keyframes(&kfs, 2.0) - 20.0).abs() < 1e-4);
    }

    #[test]
    fn analytical_spring_handles_extreme_stiffness_and_long_durations() {
        let stiff = SpringSpec {
            from: 0.0,
            to: 1.0,
            stiffness: 50_000.0,
            damping: 200.0,
            mass: 1.0,
            start: 0.0,
            initial_velocity: 0.0,
        };
        let v_mid = stiff.evaluate(0.05);
        assert!(v_mid.is_finite());
        assert!((stiff.evaluate(1.0) - 1.0).abs() < 1e-4);

        // Critically damped & overdamped long duration (> 60s) must never freeze early.
        let slow = SpringSpec {
            from: 0.0,
            to: 10.0,
            stiffness: 0.01,
            damping: 0.2,
            mass: 1.0,
            start: 0.0,
            initial_velocity: 0.0,
        };
        let at_60 = slow.evaluate(60.0);
        let at_120 = slow.evaluate(120.0);
        assert!(at_120 > at_60 && (at_120 - 10.0).abs() < 0.01);
    }

    #[test]
    fn beat_expr_subdivision_below_one_decays_smoothly() {
        let beat = BeatExprSpec {
            base: 1.0,
            amplitude: 1.0,
            decay: 4.0,
            subdivision: 0.5,
        };
        let p0 = beat.evaluate(1.0);
        let p_mid = beat.evaluate((-0.5_f32 * 4.0).exp());
        assert!((p0 - 2.0).abs() < 1e-4);
        assert!(p_mid > 1.2 && p_mid < p0);
    }
}
