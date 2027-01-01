//! Pure-Rust 2D SVG path parser and 4x4 supersampled anti-aliased scanline rasterizer.

use crate::media::RgbaBuffer;
use crate::timeline::{FillRule, VectorPathSpec};

/// Join style for stroked polylines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LineJoin {
    #[default]
    Miter,
    Bevel,
    Round,
}

/// Cap style for open stroked subpath endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LineCap {
    #[default]
    Butt,
    Round,
    Square,
}

/// Additional stroke styling options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrokeStyle {
    pub width: f32,
    pub join: LineJoin,
    pub cap: LineCap,
    pub miter_limit: f32,
}

impl Default for StrokeStyle {
    fn default() -> Self {
        Self {
            width: 2.0,
            join: LineJoin::Miter,
            cap: LineCap::Butt,
            miter_limit: 4.0,
        }
    }
}

/// A flattened 2D polyline subpath in pixel coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct Subpath {
    pub points: Vec<[f32; 2]>,
    pub closed: bool,
}

/// Render a list of `VectorPathSpec` items into a straight RGBA buffer of `width x height`.
pub fn render_vector_paths(
    paths: &[VectorPathSpec],
    width: u32,
    height: u32,
) -> Result<RgbaBuffer, String> {
    let mut canvas = RgbaBuffer::new(width, height);
    if width == 0 || height == 0 {
        return Ok(canvas);
    }

    for path in paths {
        rasterize_vector_path_into(
            &mut canvas,
            path,
            StrokeStyle {
                width: path.stroke_width,
                ..Default::default()
            },
        )?;
    }

    Ok(canvas)
}

/// Rasterize a single `VectorPathSpec` (fill and/or stroke) onto an existing `RgbaBuffer`.
pub fn rasterize_vector_path_into(
    canvas: &mut RgbaBuffer,
    spec: &VectorPathSpec,
    stroke_style: StrokeStyle,
) -> Result<(), String> {
    if canvas.width == 0 || canvas.height == 0 {
        return Ok(());
    }

    let subpaths = parse_and_flatten_svg_path(&spec.d, spec.viewbox, canvas.width, canvas.height)?;

    if let Some(fill_rgba) = spec.fill {
        if fill_rgba[3] > 0 {
            rasterize_fill(canvas, &subpaths, spec.fill_rule, fill_rgba);
        }
    }

    if let Some(stroke_rgba) = spec.stroke {
        if stroke_rgba[3] > 0 && stroke_style.width > 0.0 {
            rasterize_stroke(canvas, &subpaths, stroke_style, stroke_rgba);
        }
    }

    Ok(())
}

/// Parse an SVG `d` path string, apply optional `viewbox` mapping to `(width, height)`,
/// and adaptively flatten all curves and elliptical arcs into polylines.
pub fn parse_and_flatten_svg_path(
    d: &str,
    viewbox: Option<[f32; 4]>,
    width: u32,
    height: u32,
) -> Result<Vec<Subpath>, String> {
    let (vx, vy, sx, sy) = match viewbox {
        Some([x, y, vw, vh]) => {
            if vw.abs() < 1e-6 || vh.abs() < 1e-6 {
                return Err("Vector viewbox width and height must be non-zero".into());
            }
            (x, y, width.max(1) as f32 / vw, height.max(1) as f32 / vh)
        }
        None => (0.0, 0.0, 1.0, 1.0),
    };

    let map_pt = |p: [f32; 2]| -> [f32; 2] { [(p[0] - vx) * sx, (p[1] - vy) * sy] };

    let mut scanner = SvgScanner::new(d);
    let mut subpaths: Vec<Subpath> = Vec::new();
    let mut cur_subpath: Option<Subpath> = None;

    let mut cur = [0.0f32, 0.0f32];
    let mut start = [0.0f32, 0.0f32];
    let mut last_cubic_ctrl: Option<[f32; 2]> = None;
    let mut last_quad_ctrl: Option<[f32; 2]> = None;
    let mut cmd: Option<char> = None;

    while !scanner.is_eof() {
        scanner.skip_separators();
        if scanner.is_eof() {
            break;
        }

        if let Some(ch) = scanner.peek_command() {
            scanner.advance();
            cmd = Some(ch);
            if ch == 'Z' || ch == 'z' {
                if let Some(mut sp) = cur_subpath.take() {
                    // Deduplicate redundant closing vertex equal to start point so vertex 0
                    // gets a proper corner join instead of a zero-length closing segment.
                    while sp.points.len() >= 2 {
                        let first = sp.points[0];
                        let last = *sp.points.last().unwrap();
                        let d2 = (last[0] - first[0]).powi(2) + (last[1] - first[1]).powi(2);
                        if d2 < 1e-6 {
                            sp.points.pop();
                        } else {
                            break;
                        }
                    }
                    sp.closed = true;
                    subpaths.push(sp);
                }
                cur = start;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                continue;
            }
        }

        let active_cmd = cmd.ok_or_else(|| {
            format!(
                "SVG path must start with a command at byte {}",
                scanner.pos
            )
        })?;

        match active_cmd {
            'M' | 'm' => {
                let x = scanner.next_number()?;
                let y = scanner.next_number()?;
                let target = if active_cmd == 'm' {
                    [cur[0] + x, cur[1] + y]
                } else {
                    [x, y]
                };
                if let Some(sp) = cur_subpath.take() {
                    if !sp.points.is_empty() {
                        subpaths.push(sp);
                    }
                }
                cur = target;
                start = target;
                cur_subpath = Some(Subpath {
                    points: vec![map_pt(target)],
                    closed: false,
                });
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                // Implicit subsequent coordinate pairs after M/m are treated as L/l.
                cmd = Some(if active_cmd == 'm' { 'l' } else { 'L' });
            }
            'L' | 'l' => {
                let x = scanner.next_number()?;
                let y = scanner.next_number()?;
                let target = if active_cmd == 'l' {
                    [cur[0] + x, cur[1] + y]
                } else {
                    [x, y]
                };
                ensure_subpath(&mut cur_subpath, map_pt(cur));
                if let Some(ref mut sp) = cur_subpath {
                    push_unique_point(&mut sp.points, map_pt(target));
                }
                cur = target;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            'H' | 'h' => {
                let x = scanner.next_number()?;
                let target = [if active_cmd == 'h' { cur[0] + x } else { x }, cur[1]];
                ensure_subpath(&mut cur_subpath, map_pt(cur));
                if let Some(ref mut sp) = cur_subpath {
                    push_unique_point(&mut sp.points, map_pt(target));
                }
                cur = target;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            'V' | 'v' => {
                let y = scanner.next_number()?;
                let target = [cur[0], if active_cmd == 'v' { cur[1] + y } else { y }];
                ensure_subpath(&mut cur_subpath, map_pt(cur));
                if let Some(ref mut sp) = cur_subpath {
                    push_unique_point(&mut sp.points, map_pt(target));
                }
                cur = target;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            'Q' | 'q' => {
                let cx = scanner.next_number()?;
                let cy = scanner.next_number()?;
                let x = scanner.next_number()?;
                let y = scanner.next_number()?;
                let (c1, target) = if active_cmd == 'q' {
                    ([cur[0] + cx, cur[1] + cy], [cur[0] + x, cur[1] + y])
                } else {
                    ([cx, cy], [x, y])
                };
                ensure_subpath(&mut cur_subpath, map_pt(cur));
                if let Some(ref mut sp) = cur_subpath {
                    flatten_quad(map_pt(cur), map_pt(c1), map_pt(target), &mut sp.points, 0);
                }
                cur = target;
                last_quad_ctrl = Some(c1);
                last_cubic_ctrl = None;
            }
            'T' | 't' => {
                let x = scanner.next_number()?;
                let y = scanner.next_number()?;
                let target = if active_cmd == 't' {
                    [cur[0] + x, cur[1] + y]
                } else {
                    [x, y]
                };
                let c1 = match last_quad_ctrl {
                    Some(prev) => [2.0 * cur[0] - prev[0], 2.0 * cur[1] - prev[1]],
                    None => cur,
                };
                ensure_subpath(&mut cur_subpath, map_pt(cur));
                if let Some(ref mut sp) = cur_subpath {
                    flatten_quad(map_pt(cur), map_pt(c1), map_pt(target), &mut sp.points, 0);
                }
                cur = target;
                last_quad_ctrl = Some(c1);
                last_cubic_ctrl = None;
            }
            'C' | 'c' => {
                let x1 = scanner.next_number()?;
                let y1 = scanner.next_number()?;
                let x2 = scanner.next_number()?;
                let y2 = scanner.next_number()?;
                let x = scanner.next_number()?;
                let y = scanner.next_number()?;
                let (c1, c2, target) = if active_cmd == 'c' {
                    (
                        [cur[0] + x1, cur[1] + y1],
                        [cur[0] + x2, cur[1] + y2],
                        [cur[0] + x, cur[1] + y],
                    )
                } else {
                    ([x1, y1], [x2, y2], [x, y])
                };
                ensure_subpath(&mut cur_subpath, map_pt(cur));
                if let Some(ref mut sp) = cur_subpath {
                    flatten_cubic(
                        map_pt(cur),
                        map_pt(c1),
                        map_pt(c2),
                        map_pt(target),
                        &mut sp.points,
                        0,
                    );
                }
                cur = target;
                last_cubic_ctrl = Some(c2);
                last_quad_ctrl = None;
            }
            'S' | 's' => {
                let x2 = scanner.next_number()?;
                let y2 = scanner.next_number()?;
                let x = scanner.next_number()?;
                let y = scanner.next_number()?;
                let (c2, target) = if active_cmd == 's' {
                    ([cur[0] + x2, cur[1] + y2], [cur[0] + x, cur[1] + y])
                } else {
                    ([x2, y2], [x, y])
                };
                let c1 = match last_cubic_ctrl {
                    Some(prev) => [2.0 * cur[0] - prev[0], 2.0 * cur[1] - prev[1]],
                    None => cur,
                };
                ensure_subpath(&mut cur_subpath, map_pt(cur));
                if let Some(ref mut sp) = cur_subpath {
                    flatten_cubic(
                        map_pt(cur),
                        map_pt(c1),
                        map_pt(c2),
                        map_pt(target),
                        &mut sp.points,
                        0,
                    );
                }
                cur = target;
                last_cubic_ctrl = Some(c2);
                last_quad_ctrl = None;
            }
            'A' | 'a' => {
                let rx = scanner.next_number()?;
                let ry = scanner.next_number()?;
                let x_axis_rot = scanner.next_number()?;
                let large_arc = scanner.next_flag()?;
                let sweep = scanner.next_flag()?;
                let x = scanner.next_number()?;
                let y = scanner.next_number()?;
                let target = if active_cmd == 'a' {
                    [cur[0] + x, cur[1] + y]
                } else {
                    [x, y]
                };
                ensure_subpath(&mut cur_subpath, map_pt(cur));
                if let Some(ref mut sp) = cur_subpath {
                    flatten_svg_arc(
                        cur,
                        target,
                        rx,
                        ry,
                        x_axis_rot,
                        large_arc,
                        sweep,
                        &map_pt,
                        &mut sp.points,
                    );
                }
                cur = target;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            other => {
                return Err(format!("Unsupported SVG path command '{}'", other));
            }
        }
    }

    if let Some(sp) = cur_subpath.take() {
        if !sp.points.is_empty() {
            subpaths.push(sp);
        }
    }

    Ok(subpaths)
}

fn ensure_subpath(cur_subpath: &mut Option<Subpath>, mapped_cur: [f32; 2]) {
    if cur_subpath.is_none() {
        *cur_subpath = Some(Subpath {
            points: vec![mapped_cur],
            closed: false,
        });
    }
}

fn push_unique_point(points: &mut Vec<[f32; 2]>, pt: [f32; 2]) {
    if let Some(last) = points.last() {
        let dx = pt[0] - last[0];
        let dy = pt[1] - last[1];
        if dx * dx + dy * dy < 1e-8 {
            return;
        }
    }
    points.push(pt);
}

const FLATNESS_TOL: f32 = 0.25;
const MAX_SUBDIV_DEPTH: u8 = 12;

fn flatten_quad(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], out: &mut Vec<[f32; 2]>, depth: u8) {
    let mid_x = 0.5 * (p0[0] + p2[0]);
    let mid_y = 0.5 * (p0[1] + p2[1]);
    let dev = ((p1[0] - mid_x).powi(2) + (p1[1] - mid_y).powi(2)).sqrt();

    if dev <= FLATNESS_TOL || depth >= MAX_SUBDIV_DEPTH {
        push_unique_point(out, p2);
        return;
    }

    let p01 = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
    let p12 = [0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])];
    let p012 = [0.5 * (p01[0] + p12[0]), 0.5 * (p01[1] + p12[1])];

    flatten_quad(p0, p01, p012, out, depth + 1);
    flatten_quad(p012, p12, p2, out, depth + 1);
}

fn flatten_cubic(
    p0: [f32; 2],
    p1: [f32; 2],
    p2: [f32; 2],
    p3: [f32; 2],
    out: &mut Vec<[f32; 2]>,
    depth: u8,
) {
    let dx = p3[0] - p0[0];
    let dy = p3[1] - p0[1];
    let len_sq = dx * dx + dy * dy;

    let mut needs_cusp_subdiv = false;
    let (d1, d2) = if len_sq < 1e-6 {
        let d1 = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2)).sqrt();
        let d2 = ((p2[0] - p0[0]).powi(2) + (p2[1] - p0[1]).powi(2)).sqrt();
        (d1, d2)
    } else {
        let inv_len = 1.0 / len_sq.sqrt();
        let d1 = ((p1[0] - p0[0]) * dy - (p1[1] - p0[1]) * dx).abs() * inv_len;
        let d2 = ((p2[0] - p0[0]) * dy - (p2[1] - p0[1]) * dx).abs() * inv_len;
        // Guard collinear 180-degree foldback cusps where control points overshoot outside [p0, p3].
        let proj1 = ((p1[0] - p0[0]) * dx + (p1[1] - p0[1]) * dy) / len_sq;
        let proj2 = ((p2[0] - p0[0]) * dx + (p2[1] - p0[1]) * dy) / len_sq;
        if proj1 < -1e-4 || proj1 > 1.0 + 1e-4 || proj2 < -1e-4 || proj2 > 1.0 + 1e-4 {
            needs_cusp_subdiv = true;
        }
        (d1, d2)
    };

    if (!needs_cusp_subdiv && (d1 + d2) <= FLATNESS_TOL) || depth >= MAX_SUBDIV_DEPTH {
        push_unique_point(out, p3);
        return;
    }

    let p01 = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
    let p12 = [0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])];
    let p23 = [0.5 * (p2[0] + p3[0]), 0.5 * (p2[1] + p3[1])];
    let p012 = [0.5 * (p01[0] + p12[0]), 0.5 * (p01[1] + p12[1])];
    let p123 = [0.5 * (p12[0] + p23[0]), 0.5 * (p12[1] + p23[1])];
    let p0123 = [0.5 * (p012[0] + p123[0]), 0.5 * (p012[1] + p123[1])];

    flatten_cubic(p0, p01, p012, p0123, out, depth + 1);
    flatten_cubic(p0123, p123, p23, p3, out, depth + 1);
}

/// Convert W3C SVG elliptical arc parameterization into adaptive polyline points.
#[allow(clippy::too_many_arguments)]
fn flatten_svg_arc(
    p0: [f32; 2],
    p1: [f32; 2],
    rx_in: f32,
    ry_in: f32,
    x_axis_rot_deg: f32,
    large_arc: bool,
    sweep: bool,
    map_pt: &impl Fn([f32; 2]) -> [f32; 2],
    out: &mut Vec<[f32; 2]>,
) {
    let dx2 = (p0[0] - p1[0]) * 0.5;
    let dy2 = (p0[1] - p1[1]) * 0.5;
    if dx2.abs() < 1e-6 && dy2.abs() < 1e-6 {
        return;
    }

    let mut rx = rx_in.abs();
    let mut ry = ry_in.abs();
    if rx < 1e-6 || ry < 1e-6 {
        push_unique_point(out, map_pt(p1));
        return;
    }

    let phi = x_axis_rot_deg.to_radians();
    let (sin_phi, cos_phi) = phi.sin_cos();

    let x1p = cos_phi * dx2 + sin_phi * dy2;
    let y1p = -sin_phi * dx2 + cos_phi * dy2;

    let rx_sq = rx * rx;
    let ry_sq = ry * ry;
    let x1p_sq = x1p * x1p;
    let y1p_sq = y1p * y1p;

    let lambda = x1p_sq / rx_sq + y1p_sq / ry_sq;
    if lambda > 1.0 {
        let s = lambda.sqrt();
        rx *= s;
        ry *= s;
    }

    let rx_sq = rx * rx;
    let ry_sq = ry * ry;

    let num = (rx_sq * ry_sq - rx_sq * y1p_sq - ry_sq * x1p_sq).max(0.0);
    let den = rx_sq * y1p_sq + ry_sq * x1p_sq;
    let coef_mag = if den > 1e-12 { (num / den).sqrt() } else { 0.0 };
    let coef = if large_arc == sweep {
        -coef_mag
    } else {
        coef_mag
    };

    let cxp = coef * (rx * y1p / ry);
    let cyp = coef * -(ry * x1p / rx);

    let cx = cos_phi * cxp - sin_phi * cyp + (p0[0] + p1[0]) * 0.5;
    let cy = sin_phi * cxp + cos_phi * cyp + (p0[1] + p1[1]) * 0.5;

    let ux = (x1p - cxp) / rx;
    let uy = (y1p - cyp) / ry;
    let vx = (-x1p - cxp) / rx;
    let vy = (-y1p - cyp) / ry;

    let theta1 = vec_angle(1.0, 0.0, ux, uy);
    let mut dtheta = vec_angle(ux, uy, vx, vy);
    if !sweep && dtheta > 0.0 {
        dtheta -= std::f32::consts::TAU;
    } else if sweep && dtheta < 0.0 {
        dtheta += std::f32::consts::TAU;
    }

    // Estimate pixel-space radius to pick adaptive segment count.
    let p_center = map_pt([cx, cy]);
    let p_x = map_pt([cx + rx * cos_phi, cy + rx * sin_phi]);
    let p_y = map_pt([cx - ry * sin_phi, cy + ry * cos_phi]);
    let px_rx = ((p_x[0] - p_center[0]).powi(2) + (p_x[1] - p_center[1]).powi(2)).sqrt();
    let px_ry = ((p_y[0] - p_center[0]).powi(2) + (p_y[1] - p_center[1]).powi(2)).sqrt();
    let max_r = px_rx.max(px_ry).max(1.0);
    let max_step_angle = (2.0 * (1.0 - (FLATNESS_TOL / max_r).min(0.5)).acos()).max(0.02);
    let steps = ((dtheta.abs() / max_step_angle).ceil() as usize).clamp(4, 512);

    for i in 1..steps {
        let t = i as f32 / steps as f32;
        let ang = theta1 + dtheta * t;
        let (sa, ca) = ang.sin_cos();
        let ex = rx * ca;
        let ey = ry * sa;
        let px = cos_phi * ex - sin_phi * ey + cx;
        let py = sin_phi * ex + cos_phi * ey + cy;
        push_unique_point(out, map_pt([px, py]));
    }
    push_unique_point(out, map_pt(p1));
}

fn vec_angle(ux: f32, uy: f32, vx: f32, vy: f32) -> f32 {
    let dot = ux * vx + uy * vy;
    let len = ((ux * ux + uy * uy) * (vx * vx + vy * vy)).sqrt();
    let cos_v = if len > 1e-12 {
        (dot / len).clamp(-1.0, 1.0)
    } else {
        1.0
    };
    let ang = cos_v.acos();
    if ux * vy - uy * vx < 0.0 {
        -ang
    } else {
        ang
    }
}

struct SvgScanner<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
}

impl<'a> SvgScanner<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            src,
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn skip_separators(&mut self) {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_whitespace() || b == b',' {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek_command(&self) -> Option<char> {
        if self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_alphabetic() {
                return Some(b as char);
            }
        }
        None
    }

    fn advance(&mut self) {
        self.pos += 1;
    }

    fn next_flag(&mut self) -> Result<bool, String> {
        self.skip_separators();
        if self.pos >= self.bytes.len() {
            return Err("Unexpected end of SVG path while reading arc flag".into());
        }
        match self.bytes[self.pos] {
            b'0' => {
                self.pos += 1;
                Ok(false)
            }
            b'1' => {
                self.pos += 1;
                Ok(true)
            }
            other => Err(format!(
                "Invalid SVG arc flag '{}' at byte {}",
                other as char, self.pos
            )),
        }
    }

    fn next_number(&mut self) -> Result<f32, String> {
        self.skip_separators();
        if self.pos >= self.bytes.len() {
            return Err("Unexpected end of SVG path while reading number".into());
        }
        let start = self.pos;

        if self.bytes[self.pos] == b'+' || self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }

        let mut has_digits = false;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            has_digits = true;
            self.pos += 1;
        }

        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                has_digits = true;
                self.pos += 1;
            }
        }

        if !has_digits {
            return Err(format!(
                "Expected number in SVG path at byte {}",
                start
            ));
        }

        if self.pos < self.bytes.len()
            && (self.bytes[self.pos] == b'e' || self.bytes[self.pos] == b'E')
        {
            let exp_pos = self.pos;
            self.pos += 1;
            if self.pos < self.bytes.len()
                && (self.bytes[self.pos] == b'+' || self.bytes[self.pos] == b'-')
            {
                self.pos += 1;
            }
            let mut exp_digits = false;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                exp_digits = true;
                self.pos += 1;
            }
            if !exp_digits {
                self.pos = exp_pos;
            }
        }

        let slice = &self.src[start..self.pos];
        let val = slice
            .parse::<f32>()
            .map_err(|e| format!("Invalid number '{}' in SVG path: {}", slice, e))?;
        if !val.is_finite() {
            return Err(format!("Non-finite number '{}' in SVG path", slice));
        }
        Ok(val)
    }
}

#[derive(Debug, Clone, Copy)]
struct Edge {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    dir: i32,
}

/// 4x4 supersampled anti-aliased scanline fill rasterizer.
fn rasterize_fill(canvas: &mut RgbaBuffer, subpaths: &[Subpath], rule: FillRule, rgba: [u8; 4]) {
    let mut edges = Vec::new();
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for sp in subpaths {
        if sp.points.len() < 2 {
            continue;
        }
        let n = sp.points.len();
        for i in 0..n {
            let p0 = sp.points[i];
            let p1 = sp.points[(i + 1) % n];
            if (p0[1] - p1[1]).abs() < 1e-6 {
                continue;
            }
            let (top, bot, dir) = if p0[1] < p1[1] {
                (p0, p1, 1)
            } else {
                (p1, p0, -1)
            };
            min_y = min_y.min(top[1]);
            max_y = max_y.max(bot[1]);
            edges.push(Edge {
                x0: top[0],
                y0: top[1],
                x1: bot[0],
                y1: bot[1],
                dir,
            });
        }
    }

    if edges.is_empty() {
        return;
    }

    let y_start = (min_y.floor() as i32).max(0) as u32;
    let y_end = ((max_y.ceil() as i32).min(canvas.height as i32)).max(0) as u32;
    if y_start >= y_end {
        return;
    }

    let mut row_cov = vec![0u8; canvas.width as usize];
    let mut crossings: Vec<(f32, i32)> = Vec::new();

    for y in y_start..y_end {
        row_cov.fill(0);

        for sub_y in 0..4u32 {
            let sy = y as f32 + (sub_y as f32 + 0.5) * 0.25;
            crossings.clear();

            for e in &edges {
                if sy >= e.y0 && sy < e.y1 {
                    let t = (sy - e.y0) / (e.y1 - e.y0);
                    let x = e.x0 + (e.x1 - e.x0) * t;
                    crossings.push((x, e.dir));
                }
            }

            crossings.sort_by(|a, b| a.0.total_cmp(&b.0));

            match rule {
                FillRule::EvenOdd => {
                    for &[a, b] in crossings.as_chunks::<2>().0 {
                        add_subrow_span(&mut row_cov, a.0, b.0, canvas.width);
                    }
                }
                FillRule::NonZero => {
                    let mut winding = 0i32;
                    let mut span_start = 0.0f32;
                    for &(x, dir) in &crossings {
                        let prev = winding;
                        winding += dir;
                        if prev == 0 && winding != 0 {
                            span_start = x;
                        } else if prev != 0 && winding == 0 {
                            add_subrow_span(&mut row_cov, span_start, x, canvas.width);
                        }
                    }
                }
            }
        }

        let base_alpha = rgba[3] as f32 / 255.0;
        for (x, &cov) in row_cov.iter().enumerate() {
            if cov > 0 {
                let eff_a = (base_alpha * (cov as f32 / 16.0) * 255.0)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                if eff_a > 0 {
                    canvas.blend_over(x as u32, y, [rgba[0], rgba[1], rgba[2], eff_a]);
                }
            }
        }
    }
}

#[inline]
fn add_subrow_span(row_cov: &mut [u8], x_start: f32, x_end: f32, width: u32) {
    if x_end <= x_start || width == 0 {
        return;
    }
    let px0 = (x_start.floor() as i32).max(0) as u32;
    let px1 = ((x_end.ceil() as i32).min(width as i32)).max(0) as u32;
    for px in px0..px1 {
        let mut hits = 0u8;
        let fx = px as f32;
        for sub_x in 0..4u32 {
            let sx = fx + (sub_x as f32 + 0.5) * 0.25;
            if sx >= x_start && sx < x_end {
                hits += 1;
            }
        }
        row_cov[px as usize] = row_cov[px as usize].saturating_add(hits);
    }
}

/// 4x4 supersampled thick polyline stroke rasterizer supporting joins & caps without
/// self-intersection alpha doubling.
fn rasterize_stroke(
    canvas: &mut RgbaBuffer,
    subpaths: &[Subpath],
    style: StrokeStyle,
    rgba: [u8; 4],
) {
    let half_w = style.width * 0.5;
    if half_w <= 0.0 {
        return;
    }

    // Compute tight pixel bounding box across all subpaths.
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let pad = half_w * style.miter_limit.max(1.0) + 2.0;

    for sp in subpaths {
        for p in &sp.points {
            min_x = min_x.min(p[0] - pad);
            min_y = min_y.min(p[1] - pad);
            max_x = max_x.max(p[0] + pad);
            max_y = max_y.max(p[1] + pad);
        }
    }

    let bx0 = (min_x.floor() as i32).max(0) as u32;
    let by0 = (min_y.floor() as i32).max(0) as u32;
    let bx1 = ((max_x.ceil() as i32).min(canvas.width as i32)).max(0) as u32;
    let by1 = ((max_y.ceil() as i32).min(canvas.height as i32)).max(0) as u32;
    if bx0 >= bx1 || by0 >= by1 {
        return;
    }

    let bw = (bx1 - bx0) as usize;
    let bh = (by1 - by0) as usize;
    let mut masks = vec![0u16; bw * bh];

    let mut mark_region = |rx0: f32, ry0: f32, rx1: f32, ry1: f32, pred: &dyn Fn(f32, f32) -> bool| {
        let px0 = ((rx0.floor() as i32).max(bx0 as i32)) as u32;
        let py0 = ((ry0.floor() as i32).max(by0 as i32)) as u32;
        let px1 = ((rx1.ceil() as i32).min(bx1 as i32)).max(px0 as i32) as u32;
        let py1 = ((ry1.ceil() as i32).min(by1 as i32)).max(py0 as i32) as u32;

        for py in py0..py1 {
            let row_off = ((py - by0) as usize) * bw;
            for px in px0..px1 {
                let idx = row_off + (px - bx0) as usize;
                if masks[idx] == 0xFFFF {
                    continue;
                }
                let mut m = masks[idx];
                for sy in 0..4u32 {
                    let y = py as f32 + (sy as f32 + 0.5) * 0.25;
                    for sx in 0..4u32 {
                        let bit = 1u16 << (sy * 4 + sx);
                        if (m & bit) != 0 {
                            continue;
                        }
                        let x = px as f32 + (sx as f32 + 0.5) * 0.25;
                        if pred(x, y) {
                            m |= bit;
                        }
                    }
                }
                masks[idx] = m;
            }
        }
    };

    for sp in subpaths {
        let n = sp.points.len();
        if n == 0 {
            continue;
        }
        if n == 1 {
            if style.cap != LineCap::Butt {
                let p = sp.points[0];
                let r_sq = half_w * half_w;
                mark_region(
                    p[0] - half_w - 1.0,
                    p[1] - half_w - 1.0,
                    p[0] + half_w + 1.0,
                    p[1] + half_w + 1.0,
                    &|x, y| {
                        let dx = x - p[0];
                        let dy = y - p[1];
                        dx * dx + dy * dy <= r_sq
                    },
                );
            }
            continue;
        }

        let seg_count = if sp.closed { n } else { n - 1 };
        let mut seg_dirs: Vec<[f32; 2]> = Vec::with_capacity(seg_count);

        for i in 0..seg_count {
            let a = sp.points[i];
            let b = sp.points[(i + 1) % n];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len = (dx * dx + dy * dy).sqrt();
            if len < 1e-6 {
                seg_dirs.push([0.0, 0.0]);
                continue;
            }
            let dir = [dx / len, dy / len];
            seg_dirs.push(dir);

            let ext_start = if !sp.closed && i == 0 && style.cap == LineCap::Square {
                half_w
            } else {
                0.0
            };
            let ext_end = if !sp.closed && i == seg_count - 1 && style.cap == LineCap::Square {
                half_w
            } else {
                0.0
            };

            let x0 = a[0].min(b[0]) - half_w - ext_start.max(ext_end) - 1.0;
            let y0 = a[1].min(b[1]) - half_w - ext_start.max(ext_end) - 1.0;
            let x1 = a[0].max(b[0]) + half_w + ext_start.max(ext_end) + 1.0;
            let y1 = a[1].max(b[1]) + half_w + ext_start.max(ext_end) + 1.0;

            mark_region(x0, y0, x1, y1, &|px, py| {
                let vx = px - a[0];
                let vy = py - a[1];
                let along = vx * dir[0] + vy * dir[1];
                let perp = (-vx * dir[1] + vy * dir[0]).abs();
                along >= -ext_start && along <= len + ext_end && perp <= half_w
            });
        }

        // Open endpoint round caps
        if !sp.closed && style.cap == LineCap::Round {
            let r_sq = half_w * half_w;
            for &end_pt in &[sp.points[0], sp.points[n - 1]] {
                mark_region(
                    end_pt[0] - half_w - 1.0,
                    end_pt[1] - half_w - 1.0,
                    end_pt[0] + half_w + 1.0,
                    end_pt[1] + half_w + 1.0,
                    &|px, py| {
                        let dx = px - end_pt[0];
                        let dy = py - end_pt[1];
                        dx * dx + dy * dy <= r_sq
                    },
                );
            }
        }

        // Internal joins (and closing join for closed subpaths)
        let join_start = if sp.closed { 0 } else { 1 };
        let join_end = if sp.closed { n } else { n - 1 };
        for (i, &v) in sp.points.iter().enumerate().take(join_end).skip(join_start) {
            let prev_seg = if i == 0 { seg_count - 1 } else { i - 1 };
            let next_seg = i % seg_count;
            let d0 = seg_dirs[prev_seg];
            let d1 = seg_dirs[next_seg];
            if (d0[0] == 0.0 && d0[1] == 0.0) || (d1[0] == 0.0 && d1[1] == 0.0) {
                continue;
            }
            match style.join {
                LineJoin::Round => {
                    let r_sq = half_w * half_w;
                    mark_region(
                        v[0] - half_w - 1.0,
                        v[1] - half_w - 1.0,
                        v[0] + half_w + 1.0,
                        v[1] + half_w + 1.0,
                        &|px, py| {
                            let dx = px - v[0];
                            let dy = py - v[1];
                            dx * dx + dy * dy <= r_sq
                        },
                    );
                }
                LineJoin::Bevel | LineJoin::Miter => {
                    let cross = d0[0] * d1[1] - d0[1] * d1[0];
                    if cross.abs() < 1e-5 {
                        continue;
                    }
                    // Pick outer normals pointing away from the inner bend.
                    let sign = if cross > 0.0 { 1.0 } else { -1.0 };
                    let n0 = [d0[1] * sign, -d0[0] * sign];
                    let n1 = [d1[1] * sign, -d1[0] * sign];
                    let p_a = [v[0] + n0[0] * half_w, v[1] + n0[1] * half_w];
                    let p_b = [v[0] + n1[0] * half_w, v[1] + n1[1] * half_w];

                    // Always fill bevel triangle (v, p_a, p_b).
                    let min_tx = v[0].min(p_a[0]).min(p_b[0]) - 1.0;
                    let min_ty = v[1].min(p_a[1]).min(p_b[1]) - 1.0;
                    let max_tx = v[0].max(p_a[0]).max(p_b[0]) + 1.0;
                    let max_ty = v[1].max(p_a[1]).max(p_b[1]) + 1.0;
                    mark_region(min_tx, min_ty, max_tx, max_ty, &|px, py| {
                        point_in_triangle([px, py], v, p_a, p_b)
                    });

                    if style.join == LineJoin::Miter {
                        let mx = n0[0] + n1[0];
                        let my = n0[1] + n1[1];
                        let m_len_sq = mx * mx + my * my;
                        if m_len_sq > 1e-6 {
                            let inv = 2.0 * half_w / m_len_sq;
                            let miter_pt = [v[0] + mx * inv, v[1] + my * inv];
                            let dist = ((miter_pt[0] - v[0]).powi(2)
                                + (miter_pt[1] - v[1]).powi(2))
                            .sqrt();
                            if dist <= style.miter_limit * half_w {
                                let mx0 = p_a[0].min(p_b[0]).min(miter_pt[0]) - 1.0;
                                let my0 = p_a[1].min(p_b[1]).min(miter_pt[1]) - 1.0;
                                let mx1 = p_a[0].max(p_b[0]).max(miter_pt[0]) + 1.0;
                                let my1 = p_a[1].max(p_b[1]).max(miter_pt[1]) + 1.0;
                                mark_region(mx0, my0, mx1, my1, &|px, py| {
                                    point_in_triangle([px, py], p_a, miter_pt, p_b)
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    let base_alpha = rgba[3] as f32 / 255.0;
    for py in by0..by1 {
        let row_off = ((py - by0) as usize) * bw;
        for px in bx0..bx1 {
            let cov = masks[row_off + (px - bx0) as usize].count_ones();
            if cov > 0 {
                let eff_a = (base_alpha * (cov as f32 / 16.0) * 255.0)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                if eff_a > 0 {
                    canvas.blend_over(px, py, [rgba[0], rgba[1], rgba[2], eff_a]);
                }
            }
        }
    }
}

#[inline]
fn point_in_triangle(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let d1 = (p[0] - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (p[1] - b[1]);
    let d2 = (p[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (p[1] - c[1]);
    let d3 = (p[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (p[1] - a[1]);
    let has_neg = (d1 < 0.0) || (d2 < 0.0) || (d3 < 0.0);
    let has_pos = (d1 > 0.0) || (d2 > 0.0) || (d3 > 0.0);
    !(has_neg && has_pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_compact_svg_numbers_and_implicit_lineto() {
        let subpaths =
            parse_and_flatten_svg_path("M10-20.5.5 30 40 50Z", None, 100, 100).expect("valid SVG");
        assert_eq!(subpaths.len(), 1);
        assert!(subpaths[0].closed);
        assert_eq!(subpaths[0].points.len(), 3);
        assert!((subpaths[0].points[0][0] - 10.0).abs() < 1e-4);
        assert!((subpaths[0].points[0][1] - (-20.5)).abs() < 1e-4);
        assert!((subpaths[0].points[1][0] - 0.5).abs() < 1e-4);
        assert!((subpaths[0].points[1][1] - 30.0).abs() < 1e-4);
        assert!((subpaths[0].points[2][0] - 40.0).abs() < 1e-4);
        assert!((subpaths[0].points[2][1] - 50.0).abs() < 1e-4);
    }

    #[test]
    fn parses_bezier_curves_and_viewbox_mapping() {
        let subpaths = parse_and_flatten_svg_path(
            "M 0 5 Q 5 0 10 5 T 20 5 C 20 10 10 10 10 5 S 0 0 0 5 Z",
            Some([0.0, 0.0, 20.0, 10.0]),
            200,
            100,
        )
        .expect("valid bezier path");
        assert_eq!(subpaths.len(), 1);
        assert!(subpaths[0].closed);
        assert!(subpaths[0].points.len() > 10);
        assert!((subpaths[0].points[0][0] - 0.0).abs() < 1e-3);
        assert!((subpaths[0].points[0][1] - 50.0).abs() < 1e-3);
    }

    #[test]
    fn parses_elliptical_arc_compact_flags() {
        let subpaths =
            parse_and_flatten_svg_path("M10 50 A40 40 0 0190 50", None, 100, 100)
                .expect("valid arc");
        assert_eq!(subpaths.len(), 1);
        assert!(subpaths[0].points.len() > 8);
        let last = subpaths[0].points.last().unwrap();
        assert!((last[0] - 90.0).abs() < 1e-3);
        assert!((last[1] - 50.0).abs() < 1e-3);
    }

    #[test]
    fn even_odd_leaves_hole_while_nonzero_fills_same_winding() {
        // Two concentric squares with identical clockwise winding.
        let d = "M10 10 H90 V90 H10 Z M30 30 H70 V70 H30 Z";
        let even_odd = render_vector_paths(
            &[VectorPathSpec {
                d: d.to_string(),
                fill: Some([255, 0, 0, 255]),
                stroke: None,
                stroke_width: 0.0,
                fill_rule: FillRule::EvenOdd,
                viewbox: None,
            }],
            100,
            100,
        )
        .unwrap();
        assert_eq!(even_odd.pixel(50, 50)[3], 0);
        assert_eq!(even_odd.pixel(20, 20), [255, 0, 0, 255]);

        let non_zero = render_vector_paths(
            &[VectorPathSpec {
                d: d.to_string(),
                fill: Some([0, 255, 0, 255]),
                stroke: None,
                stroke_width: 0.0,
                fill_rule: FillRule::NonZero,
                viewbox: None,
            }],
            100,
            100,
        )
        .unwrap();
        assert_eq!(non_zero.pixel(50, 50), [0, 255, 0, 255]);
    }

    #[test]
    fn stroke_renders_thick_antialiased_line() {
        let buf = render_vector_paths(
            &[VectorPathSpec {
                d: "M10 50 L90 50".to_string(),
                fill: None,
                stroke: Some([255, 255, 255, 255]),
                stroke_width: 6.0,
                fill_rule: FillRule::NonZero,
                viewbox: None,
            }],
            100,
            100,
        )
        .unwrap();
        assert_eq!(buf.pixel(50, 50), [255, 255, 255, 255]);
        assert_eq!(buf.pixel(50, 10)[3], 0);
    }

    #[test]
    fn closed_path_dedups_closing_vertex_rejects_inf_and_preserves_collinear_cusp() {
        // Explicit return to start before Z must not create a duplicate closing point.
        let subpaths = parse_and_flatten_svg_path("M0 0 L10 0 L10 10 L0 0 Z", None, 100, 100).unwrap();
        assert_eq!(subpaths.len(), 1);
        assert!(subpaths[0].closed);
        assert_eq!(subpaths[0].points.len(), 3);

        // Overflowing float ("1e999") must return Err rather than producing Inf/NaN vertices.
        assert!(parse_and_flatten_svg_path("M 0 0 L 1e999 0", None, 100, 100).is_err());

        // Collinear 180-degree foldback cubic must subdivide past x=10 rather than collapsing.
        let cusp = parse_and_flatten_svg_path("M 0 50 C 100 50 -100 50 10 50", None, 200, 100).unwrap();
        assert!(cusp[0].points.len() > 2);
        let max_x = cusp[0].points.iter().map(|p| p[0]).fold(0.0f32, f32::max);
        assert!(max_x > 15.0, "collinear cubic cusp should reach beyond x=10, got max_x={max_x}");
    }
}
