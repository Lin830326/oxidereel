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
        if kf.time > latest.time {
            latest = kf;
        }
        if kf.time <= t && prev.is_none_or(|p| kf.time >= p.time) {
            prev = Some(kf);
        }
        if kf.time >= t && next.is_none_or(|n| kf.time <= n.time) {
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
    let easing = if k0.easing != EasingSpec::Linear {
        k0.easing
    } else {
        k1.easing
    };
    let eased = easing.apply(u);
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
    /// Integrate the damped spring ODE deterministically via sub-stepped RK4.
    pub fn evaluate(&self, local_t: f32) -> f32 {
        if local_t <= self.start {
            return self.from;
        }

        let k = self.stiffness.max(0.0);
        let c = self.damping.max(0.0);
        let m = self.mass.max(1e-4);

        let mut x = self.from;
        let mut v = self.initial_velocity;
        let mut remaining = (local_t - self.start).min(60.0);
        const STEP: f32 = 1.0 / 240.0;

        let accel = |px: f32, pv: f32| -> f32 { (-k * (px - self.to) - c * pv) / m };

        while remaining > 0.0 {
            let dt = remaining.min(STEP);
            let k1_x = v;
            let k1_v = accel(x, v);

            let k2_x = v + 0.5 * dt * k1_v;
            let k2_v = accel(x + 0.5 * dt * k1_x, k2_x);

            let k3_x = v + 0.5 * dt * k2_v;
            let k3_v = accel(x + 0.5 * dt * k2_x, k3_x);

            let k4_x = v + dt * k3_v;
            let k4_v = accel(x + dt * k3_x, k4_x);

            x += (dt / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x);
            v += (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v);
            remaining -= dt;

            if (x - self.to).abs() < 1e-6 && v.abs() < 1e-6 {
                return self.to;
            }
        }

        x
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
        if beat_pulse <= 0.0 {
            return self.base;
        }
        if (self.decay - 4.0).abs() < 1e-5 && (self.subdivision - 1.0).abs() < 1e-5 {
            return self.base + self.amplitude * beat_pulse;
        }
        let approx_phase = (-beat_pulse.clamp(1e-6, 1.0).ln() / 4.0).clamp(0.0, 1.0);
        let sub = self.subdivision.max(0.25);
        let sub_phase = (approx_phase * sub).fract();
        let pulse = (-sub_phase * self.decay.max(0.0)).exp();
        self.base + self.amplitude * pulse
    }
}
