//! Video encoder selection, BT.709 FFmpeg streaming export, PNG encoding, and contact sheets.

use super::overlay::rasterize_text;
use crate::audio::{self, TempWavGuard};
use crate::media::RgbaBuffer;
use crate::timeline::{FilmSpec, TextAlign, TextOverlay};
use ab_glyph::FontRef;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::Instant;

/// Video encoder backend for FFmpeg MP4 streaming (`libx264` is the deterministic default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VideoEncoder {
    #[default]
    Libx264,
    H264Nvenc,
    HevcVideotoolbox,
    H264Vaapi,
    Auto,
}

impl VideoEncoder {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "libx264" | "x264" | "software" | "cpu" => Ok(Self::Libx264),
            "h264_nvenc" | "nvenc" => Ok(Self::H264Nvenc),
            "hevc_videotoolbox" | "videotoolbox" | "vt" => Ok(Self::HevcVideotoolbox),
            "h264_vaapi" | "vaapi" => Ok(Self::H264Vaapi),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "Unsupported video encoder '{other}'. Expected one of: libx264, h264_nvenc, hevc_videotoolbox, h264_vaapi, auto"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Libx264 => "libx264",
            Self::H264Nvenc => "h264_nvenc",
            Self::HevcVideotoolbox => "hevc_videotoolbox",
            Self::H264Vaapi => "h264_vaapi",
            Self::Auto => "auto",
        }
    }

    fn probe_hw_encoder(candidate: Self) -> bool {
        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:d=0.04:r=25",
        ]);
        match candidate {
            Self::H264Nvenc => {
                cmd.args(["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "20", "-b:v", "0", "-pix_fmt", "yuv420p"]);
            }
            Self::HevcVideotoolbox => {
                cmd.args(["-c:v", "hevc_videotoolbox", "-q:v", "65", "-pix_fmt", "yuv420p"]);
            }
            Self::H264Vaapi => {
                if !Path::new("/dev/dri/renderD128").exists() {
                    return false;
                }
                cmd.args(["-vaapi_device", "/dev/dri/renderD128", "-vf", "format=nv12,hwupload", "-c:v", "h264_vaapi", "-qp", "20"]);
            }
            Self::Libx264 | Self::Auto => return true,
        }
        cmd.args(["-f", "null", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        cmd.status().map(|s| s.success()).unwrap_or(false)
    }

    pub fn resolve(self) -> Self {
        if self != Self::Auto {
            return self;
        }
        static AUTO_RESOLVED: OnceLock<VideoEncoder> = OnceLock::new();
        *AUTO_RESOLVED.get_or_init(|| {
            #[cfg(target_os = "macos")]
            let candidates = [Self::HevcVideotoolbox];
            #[cfg(target_os = "windows")]
            let candidates = [Self::H264Nvenc];
            #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
            let candidates = [Self::H264Nvenc, Self::H264Vaapi];

            for cand in candidates {
                if Self::probe_hw_encoder(cand) {
                    return cand;
                }
            }
            Self::Libx264
        })
    }
}


    pub fn encode_rgba_to_png_bytes(
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "PNG dimensions overflow byte length".to_string())?;
        if rgba.len() != expected {
            return Err(format!(
                "Invalid RGBA buffer length for PNG encode: expected {}, got {}",
                expected,
                rgba.len()
            ));
        }

        let mut out = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut out, width, height);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc
                .write_header()
                .map_err(|e| format!("PNG header failed: {e}"))?;
            writer
                .write_image_data(rgba)
                .map_err(|e| format!("PNG write failed: {e}"))?;
        }
        Ok(out)
    }

#[allow(clippy::too_many_arguments)]
pub(super) fn stream_mp4_range(
    width: u32,
    height: u32,
    spec: &FilmSpec,
    start_frame: u32,
    end_frame: u32,
    out_mp4: &Path,
    include_audio: bool,
    encoder: VideoEncoder,
    mut render_frame: impl FnMut(u32) -> Result<Vec<u8>, String>,
) -> Result<(u32, f64), String> {
        let mut _temp_wav_guard: Option<TempWavGuard> = None;
        let mut audio_input_path: Option<PathBuf> = None;

        if include_audio {
            if audio::needs_audio_mix(spec) {
                if let Some((guard, _report)) =
                    audio::write_temp_mix_wav(spec, spec.total_duration())?
                {
                    audio_input_path = Some(guard.path().to_path_buf());
                    _temp_wav_guard = Some(guard);
                }
            } else if let Some(resolved) = audio::direct_audio_path(spec) {
                if !resolved.exists() {
                    return Err(format!(
                        "Audio file not found: {}",
                        resolved.display()
                    ));
                }
                audio_input_path = Some(resolved);
            }
        }

        let mut cmd = Command::new("ffmpeg");
        cmd.arg("-y");
        if encoder == VideoEncoder::H264Vaapi {
            cmd.args(["-vaapi_device", "/dev/dri/renderD128"]);
        }
        cmd.args([
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            &format!("{}x{}", width, height),
            "-r",
            &spec.fps.to_string(),
            "-i",
            "-",
        ]);
        if let Some(ref a_path) = audio_input_path {
            if start_frame > 0 {
                let start_sec = (start_frame as f64) / (spec.fps.max(1) as f64);
                let range_dur = ((end_frame - start_frame) as f64) / (spec.fps.max(1) as f64);
                cmd.args([
                    "-ss",
                    &format!("{start_sec:.6}"),
                    "-t",
                    &format!("{range_dur:.6}"),
                ]);
            }
            cmd.arg("-i").arg(a_path);
        }

        const BT709_VF: &str =
            "scale=out_color_matrix=bt709:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv";
        const BT709_VAAPI_VF: &str =
            "scale=out_color_matrix=bt709:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv,format=nv12,hwupload";

        cmd.args(["-filter_threads", "4"]);
        match encoder {
            VideoEncoder::Libx264 | VideoEncoder::Auto => {
                cmd.args([
                    "-vf",
                    BT709_VF,
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "20",
                    "-threads",
                    "6",
                    "-x264-params",
                    "rc-lookahead=12:threads=6",
                    "-pix_fmt",
                    "yuv420p",
                ]);
            }
            VideoEncoder::H264Nvenc => {
                cmd.args([
                    "-vf",
                    BT709_VF,
                    "-c:v",
                    "h264_nvenc",
                    "-preset",
                    "p4",
                    "-rc",
                    "vbr",
                    "-cq",
                    "20",
                    "-b:v",
                    "0",
                    "-pix_fmt",
                    "yuv420p",
                ]);
            }
            VideoEncoder::HevcVideotoolbox => {
                cmd.args([
                    "-vf",
                    BT709_VF,
                    "-c:v",
                    "hevc_videotoolbox",
                    "-q:v",
                    "65",
                    "-tag:v",
                    "hvc1",
                    "-pix_fmt",
                    "yuv420p",
                ]);
            }
            VideoEncoder::H264Vaapi => {
                cmd.args([
                    "-vf",
                    BT709_VAAPI_VF,
                    "-c:v",
                    "h264_vaapi",
                    "-qp",
                    "20",
                ]);
            }
        }

        cmd.args([
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-movflags",
            "+faststart",
        ]);
        if audio_input_path.is_some() {
            cmd.args(["-c:a", "aac", "-b:a", "192k", "-shortest"]);
        }
        cmd.arg(out_mp4);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        // RAII guard ensures ffmpeg is killed & reaped BEFORE `_temp_wav_guard` drops on Windows.
        struct ChildGuard(Option<std::process::Child>);
        impl Drop for ChildGuard {
            fn drop(&mut self) {
                if let Some(mut c) = self.0.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
        }

        let mut child_guard = ChildGuard(Some(
            cmd.spawn()
                .map_err(|e| format!("Failed to spawn ffmpeg (is ffmpeg on PATH?): {e}"))?,
        ));
        let child = child_guard.0.as_mut().expect("child spawned");
        let mut stdin = child.stdin.take().ok_or("Failed to open ffmpeg stdin")?;
        let stderr_handle = audio::spawn_stderr_tail_reader(child.stderr.take());

        // Decouple GPU frame production from FFmpeg pipe I/O with a bounded 2-frame ring channel
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(2);
        let writer_handle = std::thread::spawn(move || -> Result<(), String> {
            for (idx, frame_bytes) in rx.into_iter().enumerate() {
                stdin
                    .write_all(&frame_bytes)
                    .map_err(|e| format!("FFmpeg pipe write error at frame {idx}: {e}"))?;
            }
            drop(stdin);
            Ok(())
        });

        let t0 = Instant::now();
        let mut render_err: Option<String> = None;
        for f in start_frame..end_frame {
            match render_frame(f) {
                Ok(rgba) => {
                    if tx.send(rgba).is_err() {
                        render_err = Some(format!(
                            "FFmpeg writer thread terminated early at frame {f}"
                        ));
                        break;
                    }
                }
                Err(e) => {
                    render_err = Some(e);
                    break;
                }
            }
        }
        drop(tx);

        let mut child = child_guard.0.take().expect("child present");
        let writer_res = match writer_handle.join() {
            Ok(r) => r,
            Err(_) => {
                let _ = child.kill();
                Err("FFmpeg writer thread panicked".to_string())
            }
        };
        let status = child.wait().map_err(|e| format!("FFmpeg wait error: {e}"))?;
        let stderr_tail = stderr_handle.join().unwrap_or_default();
        let stderr_clean = stderr_tail.trim();

        if let Some(err) = render_err {
            let mut parts = vec![err];
            if let Err(w_err) = writer_res {
                parts.push(w_err);
            }
            if !stderr_clean.is_empty() {
                parts.push(format!("ffmpeg stderr: {stderr_clean}"));
            }
            return Err(parts.join(" | "));
        }
        if let Err(w_err) = writer_res {
            if !stderr_clean.is_empty() {
                return Err(format!("{w_err} (ffmpeg stderr: {stderr_clean})"));
            }
            return Err(w_err);
        }
        if !status.success() {
            let detail = if stderr_clean.is_empty() {
                format!("status {status}")
            } else {
                format!("status {status}: {stderr_clean}")
            };
            return Err(format!("FFmpeg exited with {detail}"));
        }

        let count = end_frame - start_frame;
        Ok((count, t0.elapsed().as_secs_f64()))
    }

#[allow(clippy::too_many_arguments)]
pub(super) fn render_contact_sheet(
    width: u32,
    height: u32,
    default_font_bytes: &[u8],
    cjk_fallback_fonts: Option<&[Vec<u8>]>,
    spec: &FilmSpec,
    frame_indices: &[u32],
    cols: u32,
    thumb_width: u32,
    out_path: &Path,
    mut render_frame: impl FnMut(u32) -> Result<Vec<u8>, String>,
) -> Result<f64, String> {
        if frame_indices.is_empty() {
            return Err("Contact sheet requires at least one frame index".to_string());
        }
        if cols == 0 || thumb_width == 0 {
            return Err("Contact sheet cols and thumb_width must be > 0".to_string());
        }

        let t0 = Instant::now();
        let thumb_height = ((thumb_width as f32 * height as f32) / width as f32)
            .round()
            .max(1.0) as u32;
        let rows = (frame_indices.len() as u32).div_ceil(cols);
        let pad = 12u32;
        let label_h = 26u32;

        let sheet_w = cols * thumb_width + (cols + 1) * pad;
        let sheet_h = rows * (thumb_height + label_h) + (rows + 1) * pad;
        let mut sheet = RgbaBuffer::filled(sheet_w, sheet_h, [14, 18, 26, 255]);

        let font = FontRef::try_from_slice_and_index(default_font_bytes, 0)
            .map_err(|e| format!("Contact sheet font error: {e}"))?;
        let fallback_refs: Vec<FontRef<'_>> = cjk_fallback_fonts
            .map(|fonts| {
                fonts
                    .iter()
                    .filter_map(|b| FontRef::try_from_slice_and_index(b, 0).ok())
                    .collect()
            })
            .unwrap_or_default();

        for (i, &f_idx) in frame_indices.iter().enumerate() {
            let rgba = render_frame(f_idx)?;
            let src = RgbaBuffer::from_raw(width, height, rgba)?;
            let thumb = downsample_rgba(&src, thumb_width, thumb_height);

            let col = (i as u32) % cols;
            let row = (i as u32) / cols;
            let x0 = pad + col * (thumb_width + pad);
            let y0 = pad + row * (thumb_height + label_h + pad);

            // Subtle 1px border around thumbnail cell
            for y in 0..thumb_height {
                for x in 0..thumb_width {
                    let is_border = x == 0 || y == 0 || x + 1 == thumb_width || y + 1 == thumb_height;
                    let px = if is_border {
                        [48, 62, 82, 255]
                    } else {
                        thumb.pixel(x, y)
                    };
                    sheet.set_pixel(x0 + x, y0 + y, px);
                }
            }

            let secs = f_idx as f32 / spec.fps.max(1) as f32;
            let label = format!("F{:04}  {:.2}s", f_idx, secs);
            let label_ov = TextOverlay {
                text: label,
                x: (x0 as f32 + 4.0) / (sheet_w as f32),
                y: (y0 + thumb_height + 14) as f32 / (sheet_h as f32),
                size: 16.0,
                color: [215, 228, 240],
                align: TextAlign::Left,
                ..Default::default()
            };
            rasterize_text(
                &mut sheet.data,
                sheet_w,
                sheet_h,
                &font,
                &fallback_refs,
                &label_ov,
                1.0,
            );
        }

        let png_bytes = encode_rgba_to_png_bytes(&sheet.data, sheet_w, sheet_h)?;
        let file = File::create(out_path)
            .map_err(|e| format!("Create contact sheet PNG failed: {e}"))?;
        let mut writer = BufWriter::new(file);
        writer
            .write_all(&png_bytes)
            .map_err(|e| format!("Contact sheet PNG write failed: {e}"))?;
        writer
            .flush()
            .map_err(|e| format!("Contact sheet PNG flush failed: {e}"))?;

        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

fn downsample_rgba(src: &RgbaBuffer, dst_w: u32, dst_h: u32) -> RgbaBuffer {
    let mut out = RgbaBuffer::new(dst_w, dst_h);
    for y in 0..dst_h {
        let v = (y as f32 + 0.5) / (dst_h as f32);
        for x in 0..dst_w {
            let u = (x as f32 + 0.5) / (dst_w as f32);
            out.set_pixel(x, y, src.sample_bilinear(u, v));
        }
    }
    out
}

