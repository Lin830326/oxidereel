//! External image, video, and image-sequence decoding via pure Rust PNG and FFmpeg.

use crate::timeline::FitMode;
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::thread::{self, JoinHandle};

/// Straight 8-bit RGBA pixel buffer (`data.len() == width * height * 4`).
///
/// Alpha is stored un-premultiplied (straight RGBA) so layers, chroma keys,
/// and GPU uploads share a consistent representation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaBuffer {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl RgbaBuffer {
    /// Allocate a transparent black buffer of `width x height`.
    pub fn new(width: u32, height: u32) -> Self {
        let len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        Self {
            width,
            height,
            data: vec![0u8; len],
        }
    }

    /// Allocate a solid-color buffer of `width x height`.
    pub fn filled(width: u32, height: u32, rgba: [u8; 4]) -> Self {
        let px_count = (width as usize).saturating_mul(height as usize);
        let mut data = Vec::with_capacity(px_count.saturating_mul(4));
        for _ in 0..px_count {
            data.extend_from_slice(&rgba);
        }
        Self {
            width,
            height,
            data,
        }
    }

    /// Construct from an existing byte buffer, validating exact RGBA byte length.
    pub fn from_raw(width: u32, height: u32, data: Vec<u8>) -> Result<Self, String> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "Image dimensions overflow byte size".to_string())?;
        if data.len() != expected {
            return Err(format!(
                "Invalid RGBA buffer length: expected {} bytes ({}x{}x4), got {}",
                expected,
                width,
                height,
                data.len()
            ));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Sample normalized coordinates `(u, v)` in `[0.0, 1.0]` using bilinear filtering.
    pub fn sample_bilinear(&self, u: f32, v: f32) -> [u8; 4] {
        if self.width == 0 || self.height == 0 || self.data.is_empty() {
            return [0, 0, 0, 0];
        }
        let fx = u.clamp(0.0, 1.0) * (self.width - 1) as f32;
        let fy = v.clamp(0.0, 1.0) * (self.height - 1) as f32;

        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);

        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let p00 = self.pixel(x0, y0);
        let p10 = self.pixel(x1, y0);
        let p01 = self.pixel(x0, y1);
        let p11 = self.pixel(x1, y1);

        let mut out = [0u8; 4];
        for c in 0..4 {
            let top = p00[c] as f32 + (p10[c] as f32 - p00[c] as f32) * tx;
            let bot = p01[c] as f32 + (p11[c] as f32 - p01[c] as f32) * tx;
            let val = top + (bot - top) * ty;
            out[c] = val.round().clamp(0.0, 255.0) as u8;
        }
        out
    }

    #[inline]
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        [
            self.data[idx],
            self.data[idx + 1],
            self.data[idx + 2],
            self.data[idx + 3],
        ]
    }

    #[inline]
    pub fn set_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        if x < self.width && y < self.height {
            let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
            self.data[idx..idx + 4].copy_from_slice(&rgba);
        }
    }

    /// Composite a straight RGBA source pixel over `(x, y)` using Porter-Duff `over`.
    #[inline]
    pub fn blend_over(&mut self, x: u32, y: u32, src: [u8; 4]) {
        if x >= self.width || y >= self.height || src[3] == 0 {
            return;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        if src[3] == 255 {
            self.data[idx..idx + 4].copy_from_slice(&src);
            return;
        }
        let sa = src[3] as f32 / 255.0;
        let da = self.data[idx + 3] as f32 / 255.0;
        let out_a = sa + da * (1.0 - sa);
        if out_a <= 1e-6 {
            self.data[idx..idx + 4].copy_from_slice(&[0, 0, 0, 0]);
            return;
        }
        for c in 0..3 {
            let sc = src[c] as f32 / 255.0;
            let dc = self.data[idx + c] as f32 / 255.0;
            let out_c = (sc * sa + dc * da * (1.0 - sa)) / out_a;
            self.data[idx + c] = (out_c * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        self.data[idx + 3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
    }

    /// Approximate memory footprint in bytes.
    pub fn byte_len(&self) -> usize {
        self.data.len()
    }
}

/// Probed metadata for a video or raster media file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoProbeInfo {
    pub width: u32,
    pub height: u32,
    pub duration_sec: f32,
    pub fps: f32,
}

/// Normalized source UV rectangle and destination placement box for fit/crop/Ken Burns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourceTransform {
    /// Normalized source UV bounds `[u0, v0, u1, v1]` inside the source texture.
    pub src_uv: [f32; 4],
    /// Normalized destination quad `[x0, y0, x1, y1]` inside the target layer (`0..1`).
    pub dst_rect: [f32; 4],
}

/// Compute source UV sub-rectangle and destination placement for `FitMode`,
/// normalized `crop`, and Ken Burns `zoom`/`pan` at `progress` (`0.0..=1.0`).
#[allow(clippy::too_many_arguments)]
pub fn compute_source_transform(
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    fit: FitMode,
    crop: Option<[f32; 4]>,
    zoom_start: f32,
    zoom_end: f32,
    pan_start: [f32; 2],
    pan_end: [f32; 2],
    progress: f32,
) -> SourceTransform {
    let p = progress.clamp(0.0, 1.0);

    // Base crop sub-rectangle in normalized [0, 1] source space.
    let [cx, cy, cw, ch] = crop.unwrap_or([0.0, 0.0, 1.0, 1.0]);
    let base_u0 = cx.clamp(0.0, 1.0);
    let base_v0 = cy.clamp(0.0, 1.0);
    let base_uw = cw.max(1e-4).min(1.0 - base_u0);
    let base_vh = ch.max(1e-4).min(1.0 - base_v0);

    // Interpolate Ken Burns zoom and pan inside the cropped region.
    let zoom = (zoom_start + (zoom_end - zoom_start) * p).max(0.05);
    let pan_x = pan_start[0] + (pan_end[0] - pan_start[0]) * p;
    let pan_y = pan_start[1] + (pan_end[1] - pan_start[1]) * p;

    let eff_uw = (base_uw / zoom).min(base_uw);
    let eff_vh = (base_vh / zoom).min(base_vh);
    let slack_u = (base_uw - eff_uw).max(0.0);
    let slack_v = (base_vh - eff_vh).max(0.0);

    let mut u0 = base_u0 + slack_u * (0.5 + pan_x.clamp(-0.5, 0.5));
    let mut v0 = base_v0 + slack_v * (0.5 + pan_y.clamp(-0.5, 0.5));
    u0 = u0.clamp(base_u0, (base_u0 + base_uw - eff_uw).max(base_u0));
    v0 = v0.clamp(base_v0, (base_v0 + base_vh - eff_vh).max(base_v0));
    let mut u1 = (u0 + eff_uw).min(1.0);
    let mut v1 = (v0 + eff_vh).min(1.0);

    let eff_src_w = (src_w.max(1) as f32) * (u1 - u0).max(1e-4);
    let eff_src_h = (src_h.max(1) as f32) * (v1 - v0).max(1e-4);
    let src_aspect = eff_src_w / eff_src_h.max(1e-4);
    let dst_aspect = (dst_w.max(1) as f32) / (dst_h.max(1) as f32);

    let mut dst_rect = [0.0f32, 0.0, 1.0, 1.0];
    match fit {
        FitMode::Stretch => {}
        FitMode::Contain => {
            if src_aspect > dst_aspect {
                let h_ratio = (dst_aspect / src_aspect).clamp(0.0, 1.0);
                let pad = (1.0 - h_ratio) * 0.5;
                dst_rect = [0.0, pad, 1.0, 1.0 - pad];
            } else if src_aspect < dst_aspect {
                let w_ratio = (src_aspect / dst_aspect).clamp(0.0, 1.0);
                let pad = (1.0 - w_ratio) * 0.5;
                dst_rect = [pad, 0.0, 1.0 - pad, 1.0];
            }
        }
        FitMode::Cover => {
            if src_aspect > dst_aspect {
                let keep_w = (dst_aspect / src_aspect).clamp(0.0, 1.0);
                let cur_w = u1 - u0;
                let new_w = cur_w * keep_w;
                let center_u = 0.5 * (u0 + u1);
                u0 = center_u - new_w * 0.5;
                u1 = center_u + new_w * 0.5;
            } else if src_aspect < dst_aspect {
                let keep_h = (src_aspect / dst_aspect).clamp(0.0, 1.0);
                let cur_h = v1 - v0;
                let new_h = cur_h * keep_h;
                let center_v = 0.5 * (v0 + v1);
                v0 = center_v - new_h * 0.5;
                v1 = center_v + new_h * 0.5;
            }
        }
    }

    SourceTransform {
        src_uv: [u0, v0, u1, v1],
        dst_rect,
    }
}

/// Resample `src` into a `dst_w x dst_h` RGBA buffer applying `FitMode`,
/// `crop`, and Ken Burns `zoom`/`pan` at `progress`.
#[allow(clippy::too_many_arguments)]
pub fn sample_transformed(
    src: &RgbaBuffer,
    dst_w: u32,
    dst_h: u32,
    fit: FitMode,
    crop: Option<[f32; 4]>,
    zoom_start: f32,
    zoom_end: f32,
    pan_start: [f32; 2],
    pan_end: [f32; 2],
    progress: f32,
) -> RgbaBuffer {
    if dst_w == 0 || dst_h == 0 {
        return RgbaBuffer::new(dst_w, dst_h);
    }
    let tf = compute_source_transform(
        src.width,
        src.height,
        dst_w,
        dst_h,
        fit,
        crop,
        zoom_start,
        zoom_end,
        pan_start,
        pan_end,
        progress,
    );

    let [u0, v0, u1, v1] = tf.src_uv;
    let [dx0, dy0, dx1, dy1] = tf.dst_rect;

    // Fast path BEFORE allocating `out`: 1:1 identity copy (zero throwaway full-frame allocation!)
    if src.width == dst_w
        && src.height == dst_h
        && u0.abs() < 1e-5
        && v0.abs() < 1e-5
        && (u1 - 1.0).abs() < 1e-5
        && (v1 - 1.0).abs() < 1e-5
        && dx0.abs() < 1e-5
        && dy0.abs() < 1e-5
        && (dx1 - 1.0).abs() < 1e-5
        && (dy1 - 1.0).abs() < 1e-5
    {
        return src.clone();
    }

    let mut out = RgbaBuffer::new(dst_w, dst_h);

    let x_start = (dx0 * dst_w as f32).floor().max(0.0) as u32;
    let y_start = (dy0 * dst_h as f32).floor().max(0.0) as u32;
    let x_end = (dx1 * dst_w as f32).ceil().min(dst_w as f32) as u32;
    let y_end = (dy1 * dst_h as f32).ceil().min(dst_h as f32) as u32;

    let dw = (dx1 - dx0).max(1e-5);
    let dh = (dy1 - dy0).max(1e-5);

    for y in y_start..y_end {
        let ny = ((y as f32 + 0.5) / dst_h as f32 - dy0) / dh;
        if !(0.0..=1.0).contains(&ny) {
            continue;
        }
        let v = v0 + (v1 - v0) * ny;
        for x in x_start..x_end {
            let nx = ((x as f32 + 0.5) / dst_w as f32 - dx0) / dw;
            if !(0.0..=1.0).contains(&nx) {
                continue;
            }
            let u = u0 + (u1 - u0) * nx;
            out.set_pixel(x, y, src.sample_bilinear(u, v));
        }
    }

    out
}

/// Decode a static raster image (`.png` via pure-Rust `png`, others via `ffprobe` + `ffmpeg`).
pub fn decode_static_image(path: &Path) -> Result<RgbaBuffer, String> {
    if !path.exists() {
        return Err(format!("Image file not found: {}", path.display()));
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    if ext == "png" {
        decode_png(path)
    } else {
        decode_image_via_ffmpeg(path)
    }
}

/// Decode a `.png` file into straight 8-bit RGBA using the `png` crate.
pub fn decode_png(path: &Path) -> Result<RgbaBuffer, String> {
    let file = File::open(path)
        .map_err(|e| format!("Failed to open PNG '{}': {}", path.display(), e))?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);

    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("Failed to read PNG header '{}': {}", path.display(), e))?;
    let mut raw = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut raw)
        .map_err(|e| format!("Failed to decode PNG '{}': {}", path.display(), e))?;

    let buf_size = info.buffer_size();
    let px_count = (info.width as usize)
        .checked_mul(info.height as usize)
        .ok_or_else(|| format!("PNG dimensions overflow in '{}'", path.display()))?;
    let expected_rgba_bytes = px_count
        .checked_mul(4)
        .ok_or_else(|| format!("PNG RGBA byte size overflow in '{}'", path.display()))?;

    // Zero-copy fast path for standard 8-bit RGBA PNGs: move `raw` directly without cloning!
    if matches!(info.color_type, png::ColorType::Rgba) && buf_size == expected_rgba_bytes {
        raw.truncate(buf_size);
        return RgbaBuffer::from_raw(info.width, info.height, raw);
    }

    let bytes = &raw[..buf_size];
    let mut rgba = Vec::with_capacity(expected_rgba_bytes);
    match info.color_type {
        png::ColorType::Rgba => {
            if bytes.len() == px_count * 8 {
                for ch in bytes.as_chunks::<2>().0 {
                    rgba.push(ch[0]);
                }
            } else {
                rgba.extend_from_slice(bytes);
            }
        }
        png::ColorType::Rgb => {
            let stride = if bytes.len() == px_count * 6 { 6 } else { 3 };
            for px in bytes.chunks_exact(stride) {
                if stride == 6 {
                    rgba.extend_from_slice(&[px[0], px[2], px[4], 255]);
                } else {
                    rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
            }
        }
        png::ColorType::GrayscaleAlpha => {
            let stride = if bytes.len() == px_count * 4 { 4 } else { 2 };
            for px in bytes.chunks_exact(stride) {
                if stride == 4 {
                    rgba.extend_from_slice(&[px[0], px[0], px[0], px[2]]);
                } else {
                    rgba.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
                }
            }
        }
        png::ColorType::Grayscale => {
            let stride = if bytes.len() == px_count * 2 { 2 } else { 1 };
            for px in bytes.chunks_exact(stride) {
                rgba.extend_from_slice(&[px[0], px[0], px[0], 255]);
            }
        }
        png::ColorType::Indexed => {
            return Err(format!(
                "PNG '{}' remained in indexed color mode after expansion",
                path.display()
            ));
        }
    }

    RgbaBuffer::from_raw(info.width, info.height, rgba)
}

fn decode_image_via_ffmpeg(path: &Path) -> Result<RgbaBuffer, String> {
    let probe = probe_video(path)?;
    let path_str = path.to_string_lossy();
    let args = [
        "-v",
        "error",
        "-i",
        path_str.as_ref(),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-",
    ];
    run_ffmpeg_raw_rgba(&args, probe.width, probe.height)
}

/// Probe media dimensions, duration, and frame rate using `ffprobe`.
pub fn probe_video(path: &Path) -> Result<VideoProbeInfo, String> {
    if !path.exists() {
        return Err(format!("Media file not found: {}", path.display()));
    }
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .map_err(|e| format!("Failed to spawn ffprobe for '{}': {}", path.display(), e))?;

    if !output.status.success() {
        let stderr = tail_stderr(&output.stderr);
        return Err(format!(
            "ffprobe failed for '{}' (exit {:?}): {}",
            path.display(),
            output.status.code(),
            stderr
        ));
    }

    let json: serde_json::Value = serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("Invalid ffprobe JSON for '{}': {}", path.display(), e))?;

    let streams = json
        .get("streams")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("ffprobe returned no streams for '{}'", path.display()))?;

    let video_stream = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(|v| v.as_str()) == Some("video"))
        .ok_or_else(|| format!("No video stream found in '{}'", path.display()))?;

    let mut width = video_stream
        .get("width")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u32;
    let mut height = video_stream
        .get("height")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u32;

    // Respect display matrix / rotate metadata because FFmpeg auto-rotates decoded rawvideo frames.
    let mut rot_deg: i64 = video_stream
        .get("tags")
        .and_then(|t| t.get("rotate"))
        .and_then(|v| v.as_str())
        .and_then(|s| s.trim().parse::<i64>().ok())
        .unwrap_or(0);
    if rot_deg == 0 {
        if let Some(side_list) = video_stream.get("side_data_list").and_then(|v| v.as_array()) {
            for sd in side_list {
                if let Some(r) = sd.get("rotation").and_then(|v| v.as_i64()) {
                    rot_deg = r;
                    break;
                }
                if let Some(r) = sd.get("rotation").and_then(|v| v.as_f64()) {
                    rot_deg = r.round() as i64;
                    break;
                }
            }
        }
    }
    if (rot_deg.abs() % 180) == 90 {
        std::mem::swap(&mut width, &mut height);
    }

    if width == 0 || height == 0 {
        return Err(format!(
            "ffprobe reported zero dimensions for '{}'",
            path.display()
        ));
    }

    let fps = video_stream
        .get("avg_frame_rate")
        .and_then(|v| v.as_str())
        .and_then(parse_ffprobe_rate)
        .filter(|&f| f > 0.0)
        .or_else(|| {
            video_stream
                .get("r_frame_rate")
                .and_then(|v| v.as_str())
                .and_then(parse_ffprobe_rate)
        })
        .filter(|&f| f > 0.0)
        .unwrap_or(30.0);

    let duration_sec = json
        .get("format")
        .and_then(|f| f.get("duration"))
        .and_then(|v| v.as_str())
        .and_then(|s| s.parse::<f32>().ok())
        .or_else(|| {
            video_stream
                .get("duration")
                .and_then(|v| v.as_str())
                .and_then(|s| s.parse::<f32>().ok())
        })
        .filter(|&d| d.is_finite() && d >= 0.0)
        .unwrap_or(0.0);

    Ok(VideoProbeInfo {
        width,
        height,
        duration_sec,
        fps,
    })
}

fn parse_ffprobe_rate(rate: &str) -> Option<f32> {
    if let Some((num_s, den_s)) = rate.split_once('/') {
        let num = num_s.trim().parse::<f64>().ok()?;
        let den = den_s.trim().parse::<f64>().ok()?;
        if den > 0.0 {
            let val = (num / den) as f32;
            if val.is_finite() && val > 0.0 {
                return Some(val);
            }
        }
        None
    } else {
        let val = rate.trim().parse::<f32>().ok()?;
        if val.is_finite() && val > 0.0 {
            Some(val)
        } else {
            None
        }
    }
}

/// Compute the effective source timestamp (seconds) for a video layer at `local_t`.
pub fn compute_video_source_time(
    local_t: f32,
    duration_sec: f32,
    trim_start: f32,
    trim_end: Option<f32>,
    playback_rate: f32,
    loop_video: bool,
) -> f32 {
    let start = trim_start.max(0.0);
    let max_dur = if duration_sec > 0.0 {
        duration_sec
    } else {
        f32::MAX
    };
    let end = trim_end
        .map(|e| e.min(max_dur).max(start))
        .unwrap_or(max_dur);
    let rate = if playback_rate.is_finite() && playback_rate > 0.0 {
        playback_rate
    } else {
        1.0
    };
    let elapsed = local_t.max(0.0) * rate;
    let span = (end - start).max(0.0);

    if loop_video && span > 1e-4 && span < 1e9 {
        start + (elapsed % span)
    } else {
        let clamped = (start + elapsed).min(end);
        if duration_sec > 0.0 && clamped >= duration_sec {
            (duration_sec - 0.001).max(0.0)
        } else {
            clamped
        }
    }
}

/// Decode a single video frame at `source_t` seconds via `ffmpeg`.
pub fn decode_video_frame(
    path: &Path,
    source_t: f32,
    probe: Option<VideoProbeInfo>,
) -> Result<RgbaBuffer, String> {
    let info = match probe {
        Some(p) => p,
        None => probe_video(path)?,
    };
    let ts = format!("{:.6}", source_t.max(0.0));
    let path_str = path.to_string_lossy();
    let args = [
        "-v",
        "error",
        "-ss",
        ts.as_str(),
        "-i",
        path_str.as_ref(),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-",
    ];
    run_ffmpeg_raw_rgba(&args, info.width, info.height)
}

fn run_ffmpeg_raw_rgba(args: &[&str], width: u32, height: u32) -> Result<RgbaBuffer, String> {
    let mut child = Command::new("ffmpeg")
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to spawn ffmpeg: {}", e))?;

    let mut stderr = child.stderr.take().ok_or("Missing ffmpeg stderr pipe")?;
    let stderr_thread = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr.read_to_end(&mut buf);
        buf
    });

    let mut stdout = child.stdout.take().ok_or("Missing ffmpeg stdout pipe")?;
    let mut raw = Vec::new();
    stdout
        .read_to_end(&mut raw)
        .map_err(|e| format!("Failed to read ffmpeg rawvideo output: {}", e))?;

    let status = child
        .wait()
        .map_err(|e| format!("Failed to wait on ffmpeg: {}", e))?;
    let stderr_bytes = stderr_thread.join().unwrap_or_default();

    if !status.success() {
        return Err(format!(
            "ffmpeg failed (exit {:?}): {}",
            status.code(),
            tail_stderr(&stderr_bytes)
        ));
    }

    RgbaBuffer::from_raw(width, height, raw).map_err(|e| {
        let tail = tail_stderr(&stderr_bytes);
        if tail.is_empty() {
            e
        } else {
            format!("{e} (ffmpeg stderr: {tail})")
        }
    })
}

fn tail_stderr(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(30);
    let joined = lines[start..].join("\n");
    if joined.len() > 4096 {
        let mut cut = joined.len() - 4096;
        while cut < joined.len() && !joined.is_char_boundary(cut) {
            cut += 1;
        }
        joined[cut..].to_string()
    } else {
        joined
    }
}

/// Format an image sequence path pattern supporting Rust-style (`{:04}`, `{}`)
/// and C-style (`%04d`, `%d`) index placeholders.
pub fn format_sequence_path(pattern: &str, index: u32) -> String {
    // Handle `{:0Nd}` / `{:0N}` / `{}` placeholders.
    if let Some(open) = pattern.find('{') {
        if let Some(rel_close) = pattern[open + 1..].find('}') {
            let close = open + 1 + rel_close;
            let spec = &pattern[open + 1..close];
            let valid = spec.is_empty()
                || spec
                    .strip_prefix(':')
                    .map(|s| {
                        let s = s.strip_suffix('d').unwrap_or(s);
                        !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
                    })
                    .unwrap_or(false);
            if valid {
                let width = spec
                    .strip_prefix(':')
                    .map(|s| s.strip_suffix('d').unwrap_or(s))
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(0);
                let formatted = if width > 0 {
                    format!("{:0width$}", index, width = width)
                } else {
                    index.to_string()
                };
                let mut out = String::with_capacity(pattern.len() + 8);
                out.push_str(&pattern[..open]);
                out.push_str(&formatted);
                out.push_str(&pattern[close + 1..]);
                return out;
            }
        }
    }

    // Handle C-style `%0Nd` / `%d` placeholders.
    let bytes = pattern.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'd' {
                let width_str = &pattern[i + 1..j];
                let width = width_str.parse::<usize>().unwrap_or(0);
                let formatted = if width > 0 {
                    format!("{:0width$}", index, width = width)
                } else {
                    index.to_string()
                };
                let mut out = String::with_capacity(pattern.len() + 8);
                out.push_str(&pattern[..i]);
                out.push_str(&formatted);
                out.push_str(&pattern[j + 1..]);
                return out;
            }
        }
        i += 1;
    }

    pattern.to_string()
}

/// Resolve the sequence index for `local_t` across `[start_index, end_index]`.
pub fn resolve_sequence_index(
    local_t: f32,
    sequence_fps: f32,
    start_index: u32,
    end_index: Option<u32>,
    loop_sequence: bool,
) -> u32 {
    let fps = if sequence_fps.is_finite() && sequence_fps > 0.0 {
        sequence_fps as f64
    } else {
        30.0
    };
    let offset_u64 = if local_t.is_finite() && local_t > 0.0 {
        ((local_t as f64) * fps + 1e-3).floor() as u64
    } else {
        0
    };
    let raw = (start_index as u64)
        .saturating_add(offset_u64)
        .min(u32::MAX as u64) as u32;

    match end_index {
        Some(end) if end >= start_index => {
            if loop_sequence {
                let span = (end as u64) - (start_index as u64) + 1;
                ((start_index as u64) + (offset_u64 % span)) as u32
            } else {
                raw.min(end)
            }
        }
        Some(_) => start_index,
        None => raw,
    }
}

/// Persistent streaming `ffmpeg` video decoder avoiding per-frame subprocess spawns.
struct VideoStreamDecoder {
    path: PathBuf,
    width: u32,
    height: u32,
    next_frame_idx: u64,
    last_frame: Option<RgbaBuffer>,
    scratch: Vec<u8>,
    child: Child,
    stdout: BufReader<ChildStdout>,
    _stderr_thread: Option<JoinHandle<Vec<u8>>>,
}

impl std::fmt::Debug for VideoStreamDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoStreamDecoder")
            .field("path", &self.path)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("next_frame_idx", &self.next_frame_idx)
            .finish()
    }
}

impl Drop for VideoStreamDecoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl VideoStreamDecoder {
    fn spawn(path: &Path, probe: VideoProbeInfo, start_frame_idx: u64) -> Result<Self, String> {
        let fps = probe.fps.max(1.0);
        let start_t = (start_frame_idx as f64) / (fps as f64);
        let ts = format!("{start_t:.6}");
        let fps_str = format!("{fps:.6}");
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-v", "error"]);
        if start_frame_idx > 0 {
            cmd.args(["-ss", &ts]);
        }
        cmd.arg("-i")
            .arg(path)
            .args([
                "-vf",
                &format!("fps={fps_str}"),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgba",
                "-",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn streaming ffmpeg decoder: {e}"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or("Missing streaming ffmpeg stdout pipe")?;
        let stderr_thread = child.stderr.take().map(|mut stderr| {
            thread::spawn(move || {
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                while let Ok(n) = stderr.read(&mut tmp) {
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if buf.len() > 16384 {
                        let excess = buf.len() - 8192;
                        buf.drain(..excess);
                    }
                }
                buf
            })
        });
        let frame_bytes = (probe.width as usize)
            .checked_mul(probe.height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or("Video frame byte size overflow")?;

        Ok(Self {
            path: path.to_path_buf(),
            width: probe.width,
            height: probe.height,
            next_frame_idx: start_frame_idx,
            last_frame: None,
            scratch: vec![0u8; frame_bytes],
            child,
            stdout: BufReader::with_capacity(frame_bytes.min(4 * 1024 * 1024), stdout),
            _stderr_thread: stderr_thread,
        })
    }

    fn read_next_into_scratch(&mut self) -> Result<bool, String> {
        let mut offset = 0usize;
        while offset < self.scratch.len() {
            match self.stdout.read(&mut self.scratch[offset..]) {
                Ok(0) => return Ok(false), // clean EOF
                Ok(n) => offset += n,
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("Streaming ffmpeg read error: {e}")),
            }
        }
        self.next_frame_idx = self.next_frame_idx.saturating_add(1);
        Ok(true)
    }

    /// Advance stream to `target_frame_idx` (must be >= `self.next_frame_idx`) and return decoded RGBA.
    fn read_frame(&mut self, target_frame_idx: u64) -> Result<Option<RgbaBuffer>, String> {
        while self.next_frame_idx <= target_frame_idx {
            let got = self.read_next_into_scratch()?;
            if !got {
                // Reached EOF near clip end: repeat last valid frame if available.
                return Ok(self.last_frame.clone());
            }
            if self.next_frame_idx - 1 == target_frame_idx {
                let buf = RgbaBuffer::from_raw(self.width, self.height, self.scratch.clone())?;
                self.last_frame = Some(buf.clone());
                return Ok(Some(buf));
            }
        }
        Ok(self.last_frame.clone())
    }
}

const DEFAULT_MAX_STATIC_ENTRIES: usize = 16;
const DEFAULT_MAX_STATIC_BYTES: usize = 64 * 1024 * 1024;
const MAX_VIDEO_STREAMS: usize = 4;
const MAX_VIDEO_PROBES: usize = 64;

/// Return a lightweight `(byte_len, mtime_nanos)` stamp for asset cache invalidation on hot-reload.
pub fn file_stamp(path: &Path) -> (u64, u128) {
    fs::metadata(path)
        .map(|m| {
            let mt = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            (m.len(), mt)
        })
        .unwrap_or((0, 0))
}

/// Bounded media cache for static images, video probe metadata, streaming video decoders,
/// and decoded video/sequence frames.
#[derive(Debug)]
pub struct MediaCache {
    static_images: HashMap<PathBuf, ((u64, u128), RgbaBuffer)>,
    static_order: VecDeque<PathBuf>,
    max_static_entries: usize,
    max_static_bytes: usize,
    current_static_bytes: usize,
    probes: HashMap<PathBuf, ((u64, u128), VideoProbeInfo)>,
    probe_order: VecDeque<PathBuf>,
    frames: HashMap<(PathBuf, u64), ((u64, u128), RgbaBuffer)>,
    frame_order: VecDeque<(PathBuf, u64)>,
    max_frame_entries: usize,
    max_frame_bytes: usize,
    current_frame_bytes: usize,
    streaming_mode: bool,
    video_streams: HashMap<PathBuf, VideoStreamDecoder>,
    video_stream_order: VecDeque<PathBuf>,
}

impl Default for MediaCache {
    fn default() -> Self {
        Self::new(16, 128 * 1024 * 1024)
    }
}

impl MediaCache {
    /// Create a bounded `MediaCache` capping cached frame entries and total bytes.
    pub fn new(max_frame_entries: usize, max_frame_bytes: usize) -> Self {
        Self {
            static_images: HashMap::new(),
            static_order: VecDeque::new(),
            max_static_entries: DEFAULT_MAX_STATIC_ENTRIES,
            max_static_bytes: DEFAULT_MAX_STATIC_BYTES,
            current_static_bytes: 0,
            probes: HashMap::new(),
            probe_order: VecDeque::new(),
            frames: HashMap::new(),
            frame_order: VecDeque::new(),
            max_frame_entries: max_frame_entries.max(1),
            max_frame_bytes: max_frame_bytes.max(1024 * 1024),
            current_frame_bytes: 0,
            streaming_mode: false,
            video_streams: HashMap::new(),
            video_stream_order: VecDeque::new(),
        }
    }

    /// Close all active streaming video decoders, killing and reaping their FFmpeg children.
    pub fn close_video_streams(&mut self) {
        self.video_streams.clear();
        self.video_stream_order.clear();
    }

    /// Retain only streaming video decoders whose paths appear in `active_paths`.
    pub fn retain_video_streams(&mut self, active_paths: &[PathBuf]) {
        if self.video_streams.is_empty() {
            return;
        }
        let active_keys: Vec<PathBuf> = active_paths
            .iter()
            .map(|p| Self::canonical_key(p))
            .collect();
        self.video_streams
            .retain(|p, _| active_keys.iter().any(|ap| ap == p));
        self.video_stream_order
            .retain(|p| self.video_streams.contains_key(p));
    }

    /// Enable or disable sequential streaming mode (caps sequence/video frame cache to 1 slot
    /// so full-timeline renders stay under <300 MB RAM).
    pub fn set_streaming_mode(&mut self, enabled: bool) {
        self.streaming_mode = enabled;
        if enabled {
            self.frames.clear();
            self.frame_order.clear();
            self.current_frame_bytes = 0;
        } else {
            self.video_streams.clear();
            self.video_stream_order.clear();
        }
    }

    pub fn streaming_mode(&self) -> bool {
        self.streaming_mode
    }

    pub fn cached_static_count(&self) -> usize {
        self.static_images.len()
    }

    fn canonical_key(path: &Path) -> PathBuf {
        fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
    }

    /// Load or fetch a cached static image decoded to straight RGBA (bounded LRU, invalidated on mtime/size change).
    pub fn load_static_image(&mut self, path: &Path) -> Result<&RgbaBuffer, String> {
        let key = Self::canonical_key(path);
        let stamp = file_stamp(path);
        let hit = self
            .static_images
            .get(&key)
            .map(|(s, _)| *s == stamp && stamp != (0, 0))
            .unwrap_or(false);
        if !hit {
            let decoded = decode_static_image(path)?;
            self.insert_static_image(key.clone(), stamp, decoded);
        } else if let Some(pos) = self.static_order.iter().position(|k| k == &key) {
            let item = self.static_order.remove(pos).expect("valid index");
            self.static_order.push_back(item);
        }
        Ok(&self.static_images.get(&key).expect("inserted").1)
    }

    fn insert_static_image(&mut self, key: PathBuf, stamp: (u64, u128), buf: RgbaBuffer) {
        if let Some((_, old)) = self.static_images.remove(&key) {
            self.current_static_bytes = self.current_static_bytes.saturating_sub(old.byte_len());
            if let Some(pos) = self.static_order.iter().position(|k| k == &key) {
                self.static_order.remove(pos);
            }
        }
        let bytes = buf.byte_len();
        while self.static_images.len() >= self.max_static_entries
            || (self.current_static_bytes + bytes > self.max_static_bytes
                && !self.static_images.is_empty())
        {
            if let Some(oldest) = self.static_order.pop_front() {
                if let Some((_, removed)) = self.static_images.remove(&oldest) {
                    self.current_static_bytes =
                        self.current_static_bytes.saturating_sub(removed.byte_len());
                }
            } else {
                break;
            }
        }
        self.current_static_bytes += bytes;
        self.static_images.insert(key.clone(), (stamp, buf));
        self.static_order.push_back(key);
    }

    /// Probe or fetch cached video metadata (bounded LRU, invalidated on mtime/size change).
    pub fn probe_video_cached(&mut self, path: &Path) -> Result<VideoProbeInfo, String> {
        let key = Self::canonical_key(path);
        let stamp = file_stamp(path);
        if let Some(&(cached_stamp, info)) = self.probes.get(&key) {
            if cached_stamp == stamp && stamp != (0, 0) {
                if let Some(pos) = self.probe_order.iter().position(|k| k == &key) {
                    let item = self.probe_order.remove(pos).expect("valid index");
                    self.probe_order.push_back(item);
                }
                return Ok(info);
            }
            // Video file changed on disk: invalidate stale stream and decoded frames for this path.
            self.video_streams.remove(&key);
            self.video_stream_order.retain(|p| p != &key);
            self.evict_frames_for_path(&key);
        }
        let info = probe_video(path)?;
        self.insert_probe(key, stamp, info);
        Ok(info)
    }

    fn insert_probe(&mut self, key: PathBuf, stamp: (u64, u128), info: VideoProbeInfo) {
        if self.probes.remove(&key).is_some() {
            if let Some(pos) = self.probe_order.iter().position(|k| k == &key) {
                self.probe_order.remove(pos);
            }
        }
        while self.probes.len() >= MAX_VIDEO_PROBES {
            if let Some(oldest) = self.probe_order.pop_front() {
                self.probes.remove(&oldest);
            } else {
                break;
            }
        }
        self.probes.insert(key.clone(), (stamp, info));
        self.probe_order.push_back(key);
    }

    fn evict_frames_for_path(&mut self, key_path: &Path) {
        let to_remove: Vec<(PathBuf, u64)> = self
            .frames
            .keys()
            .filter(|(p, _)| p == key_path)
            .cloned()
            .collect();
        for k in to_remove {
            if let Some((_, removed)) = self.frames.remove(&k) {
                self.current_frame_bytes =
                    self.current_frame_bytes.saturating_sub(removed.byte_len());
            }
            self.frame_order.retain(|x| x != &k);
        }
    }

    fn decode_video_frame_streaming(
        &mut self,
        key_path: &PathBuf,
        path: &Path,
        probe: VideoProbeInfo,
        frame_idx: u64,
        source_t: f32,
    ) -> Result<RgbaBuffer, String> {
        let can_reuse = self
            .video_streams
            .get(key_path)
            .map(|d| frame_idx >= d.next_frame_idx && frame_idx.saturating_sub(d.next_frame_idx) <= 30)
            .unwrap_or(false);

        if !can_reuse {
            // Drop old stream for this path if any, and bound total concurrent stream processes.
            self.video_streams.remove(key_path);
            if let Some(pos) = self.video_stream_order.iter().position(|k| k == key_path) {
                self.video_stream_order.remove(pos);
            }
            while self.video_streams.len() >= MAX_VIDEO_STREAMS {
                if let Some(oldest) = self.video_stream_order.pop_front() {
                    self.video_streams.remove(&oldest);
                } else {
                    break;
                }
            }
            let stream = VideoStreamDecoder::spawn(path, probe, frame_idx)?;
            self.video_streams.insert(key_path.clone(), stream);
            self.video_stream_order.push_back(key_path.clone());
        } else if let Some(pos) = self.video_stream_order.iter().position(|k| k == key_path) {
            let item = self.video_stream_order.remove(pos).expect("valid index");
            self.video_stream_order.push_back(item);
        }

        let stream_res = self
            .video_streams
            .get_mut(key_path)
            .expect("video stream inserted")
            .read_frame(frame_idx)?;

        if let Some(buf) = stream_res {
            return Ok(buf);
        }

        // EOF fallback near exact clip boundary: clamp back by one frame duration.
        let safe_t = if probe.duration_sec > 0.0 {
            source_t.min((probe.duration_sec - 1.0 / probe.fps.max(1.0)).max(0.0))
        } else {
            source_t
        };
        decode_video_frame(path, safe_t, Some(probe))
    }

    /// Decode or fetch a cached frame of a video file at `local_t`.
    pub fn load_video_frame(
        &mut self,
        path: &Path,
        local_t: f32,
        trim_start: f32,
        trim_end: Option<f32>,
        playback_rate: f32,
        loop_video: bool,
    ) -> Result<&RgbaBuffer, String> {
        let key_path = Self::canonical_key(path);
        let stamp = if self.streaming_mode {
            (0, 0)
        } else {
            file_stamp(path)
        };
        let probe = if self.streaming_mode {
            if let Some(&(_, info)) = self.probes.get(&key_path) {
                info
            } else {
                let st = file_stamp(path);
                let info = probe_video(path)?;
                self.insert_probe(key_path.clone(), st, info);
                info
            }
        } else {
            self.probe_video_cached(path)?
        };
        let source_t = compute_video_source_time(
            local_t,
            probe.duration_sec,
            trim_start,
            trim_end,
            playback_rate,
            loop_video,
        );
        let frame_idx = ((source_t as f64) * (probe.fps.max(1.0) as f64) + 1e-3)
            .floor()
            .max(0.0) as u64;
        let cache_key = (key_path.clone(), frame_idx);

        let hit = self
            .frames
            .get(&cache_key)
            .map(|(s, _)| self.streaming_mode || (*s == stamp && stamp != (0, 0)))
            .unwrap_or(false);
        if !hit {
            if self.streaming_mode {
                self.frames.clear();
                self.frame_order.clear();
                self.current_frame_bytes = 0;
            }
            let decoded =
                self.decode_video_frame_streaming(&key_path, path, probe, frame_idx, source_t)?;
            self.insert_frame(cache_key.clone(), stamp, decoded);
        } else {
            self.touch_frame(&cache_key);
        }
        Ok(&self.frames.get(&cache_key).expect("inserted").1)
    }

    /// Decode or fetch a cached frame from an image/Blender PNG sequence.
    #[allow(clippy::too_many_arguments)]
    pub fn load_sequence_frame(
        &mut self,
        pattern: &str,
        resolve_fn: impl Fn(&str) -> PathBuf,
        local_t: f32,
        sequence_fps: f32,
        start_index: u32,
        end_index: Option<u32>,
        loop_sequence: bool,
    ) -> Result<&RgbaBuffer, String> {
        let idx = resolve_sequence_index(
            local_t,
            sequence_fps,
            start_index,
            end_index,
            loop_sequence,
        );
        let formatted = format_sequence_path(pattern, idx);
        let path = resolve_fn(&formatted);
        let (key_path, stamp) = if self.streaming_mode {
            (path.clone(), (0, 0))
        } else {
            (Self::canonical_key(&path), file_stamp(&path))
        };
        let cache_key = (key_path, idx as u64);

        let hit = self
            .frames
            .get(&cache_key)
            .map(|(s, _)| self.streaming_mode || (*s == stamp && stamp != (0, 0)))
            .unwrap_or(false);
        if !hit {
            // In sequential streaming mode, drop previous frame BEFORE allocating the new one!
            if self.streaming_mode {
                self.frames.clear();
                self.frame_order.clear();
                self.current_frame_bytes = 0;
            }
            let decoded = decode_static_image(&path)?;
            self.insert_frame(cache_key.clone(), stamp, decoded);
        } else {
            self.touch_frame(&cache_key);
        }
        Ok(&self.frames.get(&cache_key).expect("inserted").1)
    }

    pub fn cached_frame_count(&self) -> usize {
        self.frames.len()
    }

    pub fn clear(&mut self) {
        self.static_images.clear();
        self.static_order.clear();
        self.current_static_bytes = 0;
        self.probes.clear();
        self.probe_order.clear();
        self.frames.clear();
        self.frame_order.clear();
        self.current_frame_bytes = 0;
        self.video_streams.clear();
        self.video_stream_order.clear();
    }

    fn touch_frame(&mut self, key: &(PathBuf, u64)) {
        if let Some(pos) = self.frame_order.iter().position(|k| k == key) {
            let item = self.frame_order.remove(pos).expect("valid index");
            self.frame_order.push_back(item);
        }
    }

    fn insert_frame(&mut self, key: (PathBuf, u64), stamp: (u64, u128), buf: RgbaBuffer) {
        if let Some((_, old)) = self.frames.remove(&key) {
            self.current_frame_bytes = self.current_frame_bytes.saturating_sub(old.byte_len());
            if let Some(pos) = self.frame_order.iter().position(|k| k == &key) {
                self.frame_order.remove(pos);
            }
        }
        let bytes = buf.byte_len();
        let entry_cap = if self.streaming_mode {
            1
        } else {
            self.max_frame_entries
        };
        while self.frames.len() >= entry_cap
            || (self.current_frame_bytes + bytes > self.max_frame_bytes && !self.frames.is_empty())
        {
            if let Some(oldest) = self.frame_order.pop_front() {
                if let Some((_, removed)) = self.frames.remove(&oldest) {
                    self.current_frame_bytes =
                        self.current_frame_bytes.saturating_sub(removed.byte_len());
                }
            } else {
                break;
            }
        }
        self.current_frame_bytes += bytes;
        self.frames.insert(key.clone(), (stamp, buf));
        self.frame_order.push_back(key);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequence_path_supports_rust_and_c_placeholders() {
        assert_eq!(
            format_sequence_path("frames/shot_{:04}.png", 42),
            "frames/shot_0042.png"
        );
        assert_eq!(
            format_sequence_path("frames/shot_{}.png", 7),
            "frames/shot_7.png"
        );
        assert_eq!(
            format_sequence_path("frames/shot_%04d.png", 15),
            "frames/shot_0015.png"
        );
        assert_eq!(
            format_sequence_path("frames/shot_%d.png", 3),
            "frames/shot_3.png"
        );
    }

    #[test]
    fn sequence_index_clamps_and_loops() {
        assert_eq!(resolve_sequence_index(0.5, 24.0, 1, Some(10), false), 10);
        assert_eq!(resolve_sequence_index(0.5, 24.0, 1, Some(10), true), 3);
    }

    #[test]
    fn sequence_index_exact_frames_at_24_30_60_fps_and_u32_max_no_overflow() {
        for fps in [24.0f32, 30.0f32, 60.0f32] {
            for f in 0..2000u32 {
                let local_t = (f as f32) / fps;
                assert_eq!(
                    resolve_sequence_index(local_t, fps, 1, Some(5000), false),
                    f + 1,
                    "dropped/duplicated frame at fps={fps} f={f}"
                );
            }
        }
        // Must not overflow or panic when end_index == u32::MAX and start_index == 0.
        assert_eq!(resolve_sequence_index(1.0, 30.0, 0, Some(u32::MAX), true), 30);
    }

    #[test]
    fn tail_stderr_handles_multibyte_utf8_without_panic() {
        // Build >4096 bytes of 3-byte UTF-8 characters so len - 4096 lands mid-char.
        let payload = "\u{4E2D}\u{6587}".repeat(1000);
        assert!(payload.len() > 4096);
        let tailed = tail_stderr(payload.as_bytes());
        assert!(!tailed.is_empty());
        assert!(tailed.len() <= 4096);
    }

    #[test]
    fn ken_burns_and_contain_transform_work() {
        let tf = compute_source_transform(
            1600,
            900,
            1000,
            1000,
            FitMode::Contain,
            None,
            1.0,
            2.0,
            [0.0, 0.0],
            [0.0, 0.0],
            1.0,
        );
        assert!((tf.src_uv[2] - tf.src_uv[0] - 0.5).abs() < 1e-4);
        assert!((tf.src_uv[3] - tf.src_uv[1] - 0.5).abs() < 1e-4);
        assert!(tf.dst_rect[1] > 0.2 && tf.dst_rect[3] < 0.8);
    }

    #[test]
    fn media_cache_evicts_when_over_capacity() {
        let mut cache = MediaCache::new(2, 1024 * 1024);
        cache.insert_frame((PathBuf::from("a.mp4"), 0), (1, 1), RgbaBuffer::new(4, 4));
        cache.insert_frame((PathBuf::from("a.mp4"), 1), (1, 1), RgbaBuffer::new(4, 4));
        cache.insert_frame((PathBuf::from("a.mp4"), 2), (1, 1), RgbaBuffer::new(4, 4));
        assert_eq!(cache.cached_frame_count(), 2);
        assert!(!cache.frames.contains_key(&(PathBuf::from("a.mp4"), 0)));
    }

    #[test]
    fn media_cache_streaming_mode_and_bounded_static_images() {
        let mut cache = MediaCache::new(16, 128 * 1024 * 1024);
        cache.set_streaming_mode(true);
        cache.insert_frame((PathBuf::from("seq"), 0), (1, 1), RgbaBuffer::new(16, 16));
        cache.insert_frame((PathBuf::from("seq"), 1), (1, 1), RgbaBuffer::new(16, 16));
        assert_eq!(cache.cached_frame_count(), 1);
        assert!(cache.frames.contains_key(&(PathBuf::from("seq"), 1)));

        // Duplicate key insert must not double-count bytes.
        let bytes_before = cache.current_frame_bytes;
        cache.insert_frame((PathBuf::from("seq"), 1), (1, 1), RgbaBuffer::new(16, 16));
        assert_eq!(cache.current_frame_bytes, bytes_before);

        // Static image cache must evict once over entry cap.
        for i in 0..24 {
            cache.insert_static_image(
                PathBuf::from(format!("img_{i}.png")),
                (1, i as u128),
                RgbaBuffer::new(8, 8),
            );
        }
        assert!(cache.cached_static_count() <= DEFAULT_MAX_STATIC_ENTRIES);
    }

    #[test]
    fn media_cache_invalidates_static_image_on_disk_overwrite() {
        let tmp = std::env::temp_dir().join(format!(
            "oxidereel_media_hotreload_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let img_path = tmp.join("tex.png");

        let write_solid_png = |path: &Path, w: u32, h: u32, rgba: [u8; 4]| {
            let mut f = fs::File::create(path).unwrap();
            let mut enc = png::Encoder::new(&mut f, w, h);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().unwrap();
            let mut pixels = Vec::with_capacity((w * h * 4) as usize);
            for _ in 0..(w * h) {
                pixels.extend_from_slice(&rgba);
            }
            writer.write_image_data(&pixels).unwrap();
        };

        write_solid_png(&img_path, 4, 4, [240, 20, 20, 255]);
        let mut cache = MediaCache::default();
        let first = cache.load_static_image(&img_path).unwrap().clone();
        assert_eq!(&first.data[0..4], &[240, 20, 20, 255]);

        // Overwrite with different dimensions (guaranteed size change even within same FS mtime tick).
        write_solid_png(&img_path, 6, 6, [20, 80, 245, 255]);
        let second = cache.load_static_image(&img_path).unwrap().clone();
        assert_eq!(second.width, 6);
        assert_eq!(&second.data[0..4], &[20, 80, 245, 255]);

        let _ = fs::remove_dir_all(&tmp);
    }
}
