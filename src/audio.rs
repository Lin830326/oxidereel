//! Multi-track audio decoding, editing, sidechain ducking, WAV I/O,
//! and native ITU-R BS.1770-4 loudness metering & normalization.

use crate::timeline::{AudioTrackSpec, FilmSpec};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{ChildStderr, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

/// Standard internal mixing and metering sample rate (Hz).
pub const SAMPLE_RATE: u32 = 48_000;

/// Standard interleaved stereo channel count.
pub const CHANNELS: usize = 2;

/// Maximum stderr tail bytes retained from external `ffmpeg` invocations.
const STDERR_TAIL_MAX_BYTES: usize = 4096;

/// Maximum stderr tail lines retained from external `ffmpeg` invocations.
const STDERR_TAIL_MAX_LINES: usize = 30;

/// Global monotonic counter for unique temporary WAV filenames.
static TEMP_WAV_COUNTER: AtomicU64 = AtomicU64::new(0);

/// ITU-R BS.1770-4 loudness and 4x oversampled true-peak measurement report.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LoudnessReport {
    pub integrated_lufs: f32,
    pub true_peak_dbtp: f32,
    pub lra_lu: f32,
    pub duration_sec: f32,
    pub sample_rate: u32,
}

/// RAII guard for a temporary WAV file that deletes the file when dropped.
#[derive(Debug)]
pub struct TempWavGuard {
    path: PathBuf,
}

/// Alias matching design specification naming for RAII temporary files.
pub type TempFileGuard = TempWavGuard;

impl TempWavGuard {
    /// Create a unique temporary WAV file path under the system temp directory.
    pub fn new(prefix: &str) -> Self {
        let pid = std::process::id();
        let seq = TEMP_WAV_COUNTER.fetch_add(1, Ordering::Relaxed);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let sanitized: String = prefix
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let name = format!("{}_{}_{}_{}.wav", sanitized, pid, ts, seq);
        Self {
            path: std::env::temp_dir().join(name),
        }
    }

    /// Wrap an existing file path in an RAII cleanup guard.
    pub fn from_path(path: PathBuf) -> Self {
        Self { path }
    }

    /// Borrow the underlying temporary WAV file path.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempWavGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Spawn a reader thread to drain `stderr` and retain the last 4 KB / 30 lines.
pub fn spawn_stderr_tail_reader(
    stderr: Option<ChildStderr>,
) -> thread::JoinHandle<String> {
    thread::spawn(move || {
        let Some(mut err) = stderr else {
            return String::new();
        };
        let mut buf = Vec::new();
        let _ = err.read_to_end(&mut buf);
        format_stderr_tail(&buf)
    })
}

/// Format the tail of raw `stderr` bytes (last 4 KB, capped to last 30 lines).
pub fn format_stderr_tail(raw: &[u8]) -> String {
    let slice = if raw.len() > STDERR_TAIL_MAX_BYTES {
        &raw[raw.len() - STDERR_TAIL_MAX_BYTES..]
    } else {
        raw
    };
    let text = String::from_utf8_lossy(slice);
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() > STDERR_TAIL_MAX_LINES {
        lines[lines.len() - STDERR_TAIL_MAX_LINES..].join("\n")
    } else {
        lines.join("\n")
    }
}

/// Run an `ffmpeg` command while draining `stderr` on a worker thread and surfacing
/// the `stderr` tail in `Err` on non-zero exit.
pub fn run_ffmpeg_with_stderr_tail(cmd: &mut Command, context: &str) -> Result<(), String> {
    cmd.stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("{}: failed to spawn ffmpeg: {}", context, e))?;
    let err_handle = spawn_stderr_tail_reader(child.stderr.take());
    let status = child
        .wait()
        .map_err(|e| format!("{}: failed waiting for ffmpeg: {}", context, e))?;
    let stderr_tail = err_handle.join().unwrap_or_default();
    if !status.success() {
        let detail = if stderr_tail.trim().is_empty() {
            format!("exit status {}", status)
        } else {
            format!("exit status {}: {}", status, stderr_tail.trim())
        };
        return Err(format!("{}: ffmpeg failed ({})", context, detail));
    }
    Ok(())
}

/// Decode any audio or video file into interleaved stereo 48000 Hz `f32` PCM samples.
///
/// Standard 48 kHz mono/stereo WAV files are decoded directly in pure Rust; all other
/// formats, sample rates, and channel layouts are decoded via `ffmpeg`.
pub fn decode_audio_f32(path: &Path) -> Result<Vec<f32>, String> {
    if !path.exists() {
        return Err(format!("Audio file not found: {}", path.display()));
    }

    if path
        .extension()
        .and_then(|e| e.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("wav"))
        .unwrap_or(false)
    {
        if let Ok((samples, sr, ch)) = read_wav_f32(path) {
            if sr == SAMPLE_RATE {
                if ch == 2 {
                    return Ok(samples);
                }
                if ch == 1 {
                    let mut stereo = Vec::with_capacity(samples.len() * 2);
                    for s in samples {
                        stereo.push(s);
                        stereo.push(s);
                    }
                    return Ok(stereo);
                }
            }
        }
    }

    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-vn",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "2",
            "-ar",
            "48000",
            "-",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            format!(
                "Failed to spawn ffmpeg to decode '{}': {}",
                path.display(),
                e
            )
        })?;

    let err_handle = spawn_stderr_tail_reader(child.stderr.take());

    let mut raw_pcm = Vec::new();
    if let Some(mut stdout) = child.stdout.take() {
        if let Err(e) = stdout.read_to_end(&mut raw_pcm) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = err_handle.join();
            return Err(format!(
                "Failed reading decoded PCM stdout from ffmpeg for '{}': {}",
                path.display(),
                e
            ));
        }
    }

    let status = child.wait().map_err(|e| {
        format!(
            "Failed waiting for ffmpeg decode of '{}': {}",
            path.display(),
            e
        )
    })?;
    let stderr_tail = err_handle.join().unwrap_or_default();

    if !status.success() {
        let detail = if stderr_tail.trim().is_empty() {
            format!("exit status {}", status)
        } else {
            format!("exit status {}: {}", status, stderr_tail.trim())
        };
        return Err(format!(
            "ffmpeg failed decoding '{}': {}",
            path.display(),
            detail
        ));
    }

    let frame_bytes = CHANNELS * std::mem::size_of::<f32>();
    let usable_bytes = raw_pcm.len() - (raw_pcm.len() % frame_bytes);
    let mut samples = Vec::with_capacity(usable_bytes / 4);
    for &chunk in raw_pcm[..usable_bytes].as_chunks::<4>().0 {
        let s = f32::from_le_bytes(chunk);
        samples.push(if s.is_finite() { s } else { 0.0 });
    }
    Ok(samples)
}

/// Read a standard RIFF WAVE file (16/24/32-bit integer PCM or 32/64-bit IEEE float)
/// in pure Rust, returning `(interleaved_samples, sample_rate, channels)`.
pub fn read_wav_f32(path: &Path) -> Result<(Vec<f32>, u32, u16), String> {
    let bytes =
        fs::read(path).map_err(|e| format!("Failed to read WAV '{}': {}", path.display(), e))?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("Invalid RIFF/WAVE header in '{}'", path.display()));
    }

    let mut audio_format: Option<u16> = None;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = pos.saturating_add(chunk_size).min(bytes.len());
        let chunk_data = &bytes[pos..end];

        if chunk_id == b"fmt " {
            if chunk_data.len() < 16 {
                return Err(format!("Truncated WAV fmt chunk in '{}'", path.display()));
            }
            let raw_fmt = u16::from_le_bytes([chunk_data[0], chunk_data[1]]);
            channels = u16::from_le_bytes([chunk_data[2], chunk_data[3]]);
            sample_rate =
                u32::from_le_bytes([chunk_data[4], chunk_data[5], chunk_data[6], chunk_data[7]]);
            bits_per_sample = u16::from_le_bytes([chunk_data[14], chunk_data[15]]);
            audio_format = Some(if raw_fmt == 0xFFFE && chunk_data.len() >= 26 {
                u16::from_le_bytes([chunk_data[24], chunk_data[25]])
            } else {
                raw_fmt
            });
        } else if chunk_id == b"data" {
            data_slice = Some(chunk_data);
        }

        // RIFF chunks are word-aligned (padded to even byte count).
        pos = end + (chunk_size & 1);
    }

    let fmt = audio_format.ok_or_else(|| format!("Missing fmt chunk in '{}'", path.display()))?;
    let data = data_slice.ok_or_else(|| format!("Missing data chunk in '{}'", path.display()))?;
    if channels == 0 || sample_rate == 0 {
        return Err(format!(
            "Invalid WAV format parameters in '{}'",
            path.display()
        ));
    }

    let samples = match (fmt, bits_per_sample) {
        (1, 16) => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| i16::from_le_bytes(b) as f32 / 32768.0)
            .collect(),
        (1, 24) => data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&b| {
                let sign = if (b[2] & 0x80) != 0 { 0xFF } else { 0x00 };
                let val = i32::from_le_bytes([b[0], b[1], b[2], sign]);
                val as f32 / 8_388_608.0
            })
            .collect(),
        (1, 32) => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| i32::from_le_bytes(b) as f32 / 2_147_483_648.0)
            .collect(),
        (3, 32) => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| {
                let v = f32::from_le_bytes(b);
                if v.is_finite() {
                    v
                } else {
                    0.0
                }
            })
            .collect(),
        (3, 64) => data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&b| {
                let v = f64::from_le_bytes(b) as f32;
                if v.is_finite() {
                    v
                } else {
                    0.0
                }
            })
            .collect(),
        _ => {
            return Err(format!(
                "Unsupported WAV format={} bits={} in '{}'",
                fmt,
                bits_per_sample,
                path.display()
            ));
        }
    };

    Ok((samples, sample_rate, channels))
}

/// Write interleaved stereo `f32` samples as a 32-bit IEEE float WAV file.
pub fn write_wav_f32(path: &Path, samples: &[f32], sample_rate: u32) -> Result<(), String> {
    write_wav_f32_channels(path, samples, sample_rate, CHANNELS as u16)
}

/// Write interleaved `f32` samples with explicit channel count as a 32-bit IEEE float WAV file.
pub fn write_wav_f32_channels(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
) -> Result<(), String> {
    if channels == 0 || sample_rate == 0 {
        return Err("WAV sample_rate and channels must be > 0".into());
    }
    let ch = channels as usize;
    let usable = samples.len() - (samples.len() % ch);
    let data_bytes_usize = usable
        .checked_mul(4)
        .ok_or_else(|| "WAV file exceeds 4 GB RIFF limit".to_string())?;
    let data_bytes = u32::try_from(data_bytes_usize)
        .map_err(|_| "WAV file exceeds 4 GB RIFF limit".to_string())?;
    let riff_size = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| "WAV file exceeds 4 GB RIFF limit".to_string())?;
    let block_align = channels
        .checked_mul(4)
        .ok_or_else(|| "WAV channel count overflows block_align".to_string())?;
    let byte_rate = sample_rate
        .checked_mul(block_align as u32)
        .ok_or_else(|| "WAV byte rate exceeds u32 limit".to_string())?;

    let file = File::create(path)
        .map_err(|e| format!("Failed to create WAV '{}': {}", path.display(), e))?;
    let mut w = BufWriter::new(file);

    w.write_all(b"RIFF").map_err(|e| e.to_string())?;
    w.write_all(&riff_size.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(b"WAVE").map_err(|e| e.to_string())?;
    w.write_all(b"fmt ").map_err(|e| e.to_string())?;
    w.write_all(&16u32.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&3u16.to_le_bytes()).map_err(|e| e.to_string())?; // IEEE float
    w.write_all(&channels.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&sample_rate.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&byte_rate.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&block_align.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&32u16.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(b"data").map_err(|e| e.to_string())?;
    w.write_all(&data_bytes.to_le_bytes())
        .map_err(|e| e.to_string())?;

    for &s in &samples[..usable] {
        let clamped = if s.is_finite() { s } else { 0.0 };
        w.write_all(&clamped.to_le_bytes())
            .map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

/// Write interleaved stereo `f32` samples to a temporary or output WAV file using
/// lossless 32-bit IEEE float PCM.
pub fn write_wav_f32_or_i16(path: &Path, samples: &[f32], sample_rate: u32) -> Result<(), String> {
    write_wav_f32(path, samples, sample_rate)
}

/// Return true when `FilmSpec` requires multi-track mixing or loudness normalization
/// rather than the direct single-file `ffmpeg` muxing fast path.
pub fn needs_audio_mix(spec: &FilmSpec) -> bool {
    if spec.target_lufs.is_some() || spec.target_true_peak.is_some() {
        return !spec.audio_tracks.is_empty() || spec.audio.is_some();
    }
    if spec.audio_tracks.is_empty() {
        return false;
    }
    if spec.audio_tracks.len() == 1 {
        let t = &spec.audio_tracks[0];
        let unmodified = t.start.abs() < 1e-4
            && t.trim_start.abs() < 1e-4
            && t.trim_end.is_none()
            && (t.volume - 1.0).abs() < 1e-4
            && t.fade_in <= 0.0
            && t.fade_out <= 0.0
            && t.duck_under.is_none();
        return !unmodified;
    }
    true
}

/// Return the single unmodified audio path when direct FFmpeg passthrough can bypass decoding/mixing.
pub fn direct_audio_path(spec: &FilmSpec) -> Option<PathBuf> {
    if needs_audio_mix(spec) {
        return None;
    }
    if spec.audio_tracks.len() == 1 {
        return Some(spec.resolve_path(&spec.audio_tracks[0].path));
    }
    spec.audio.as_ref().map(|rel| spec.resolve_path(rel))
}

/// Render all audio tracks in `spec` into a master 48 kHz stereo `f32` buffer,
/// applying trim, fades, volume, sidechain ducking, optional BS.1770-4 normalization,
/// and soft peak limiting.
pub fn render_film_audio(
    spec: &FilmSpec,
    total_duration: f32,
) -> Result<Option<(Vec<f32>, LoudnessReport)>, String> {
    let tracks: Vec<AudioTrackSpec> = if !spec.audio_tracks.is_empty() {
        spec.audio_tracks.clone()
    } else if let Some(ref legacy_path) = spec.audio {
        vec![AudioTrackSpec {
            path: legacy_path.clone(),
            ..Default::default()
        }]
    } else {
        return Ok(None);
    };

    if let Some(lufs) = spec.target_lufs {
        if !lufs.is_finite() {
            return Err("target_lufs must be finite".to_string());
        }
    }
    if let Some(tp) = spec.target_true_peak {
        if !tp.is_finite() {
            return Err("target_true_peak must be finite".to_string());
        }
    }

    let track_ids: std::collections::HashSet<&str> = tracks
        .iter()
        .filter_map(|t| t.id.as_deref())
        .collect();
    for track in &tracks {
        if !track.volume.is_finite() || track.volume < 0.0 {
            return Err(format!("Audio track '{}' volume must be finite and >= 0", track.path));
        }
        if !track.fade_in.is_finite() || !track.fade_out.is_finite() {
            return Err(format!("Audio track '{}' fade_in/fade_out must be finite", track.path));
        }
        if !track.duck_db.is_finite() || track.duck_db > 0.0 {
            return Err(format!(
                "Audio track '{}' duck_db must be finite and <= 0.0 dB (got {})",
                track.path, track.duck_db
            ));
        }
        if !track.duck_attack.is_finite()
            || track.duck_attack < 0.0
            || !track.duck_release.is_finite()
            || track.duck_release < 0.0
        {
            return Err(format!(
                "Audio track '{}' duck_attack/duck_release must be finite and >= 0",
                track.path
            ));
        }
        if let Some(ref trig) = track.duck_under {
            if track.id.as_deref() == Some(trig.as_str()) {
                return Err(format!("Audio track '{}' cannot duck under itself", trig));
            }
            if !track_ids.contains(trig.as_str()) {
                return Err(format!(
                    "Audio track '{}' references unknown duck_under trigger '{}'",
                    track.path, trig
                ));
            }
        }
    }

    let total_frames = ((total_duration.max(0.0) as f64) * SAMPLE_RATE as f64).ceil() as usize;
    if total_frames == 0 {
        let empty = Vec::new();
        let report = measure_loudness(&empty, SAMPLE_RATE);
        return Ok(Some((empty, report)));
    }

    let total_samples = total_frames * CHANNELS;
    // Identify track IDs actually referenced as sidechain triggers so non-sidechain
    // tracks accumulate directly into `master` without holding extra full-length buffers.
    let mut trigger_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    for t in &tracks {
        if let Some(ref trig) = t.duck_under {
            trigger_ids.insert(trig.clone());
        }
    }

    let mut master = vec![0.0f32; total_samples];
    let mut trigger_buffers: HashMap<String, Vec<f32>> = HashMap::new();
    let mut ducked_tracks: Vec<(AudioTrackSpec, Vec<f32>)> = Vec::new();

    for track in tracks {
        let resolved = spec.resolve_path(&track.path);
        let decoded = decode_audio_f32(&resolved)?;
        let src_frames = decoded.len() / CHANNELS;

        let trim_start_frame =
            ((track.trim_start.max(0.0) as f64) * SAMPLE_RATE as f64).round() as usize;
        let trim_end_frame = track
            .trim_end
            .map(|t| ((t.max(0.0) as f64) * SAMPLE_RATE as f64).round() as usize)
            .unwrap_or(src_frames)
            .min(src_frames);

        let is_trigger = track
            .id
            .as_ref()
            .is_some_and(|id| trigger_ids.contains(id));
        let is_ducked = track.duck_under.is_some();

        let mut target_buf = if is_ducked {
            Some(vec![0.0f32; total_samples])
        } else {
            None
        };
        // Only accumulate non-ducked trigger tracks immediately; ducked trigger tracks
        // populate `trigger_buffers` AFTER their own ducking pass so chained ducking reads post-duck audio.
        let mut trig_buf_opt = if is_trigger && !is_ducked {
            Some(
                trigger_buffers
                    .remove(track.id.as_ref().unwrap())
                    .unwrap_or_else(|| vec![0.0f32; total_samples]),
            )
        } else {
            None
        };

        if trim_start_frame < trim_end_frame {
            let clip_frames = trim_end_frame - trim_start_frame;
            let fade_in_frames =
                ((track.fade_in.max(0.0) as f64) * SAMPLE_RATE as f64).round() as usize;
            let fade_out_frames =
                ((track.fade_out.max(0.0) as f64) * SAMPLE_RATE as f64).round() as usize;
            let start_offset_frames =
                ((track.start as f64) * SAMPLE_RATE as f64).round() as isize;

            // Clamp fade windows to the effective visible timeline range [first_vis..end_vis)
            // so long BGM tracks under shorter films fade smoothly to silence before film end.
            let first_vis = if start_offset_frames < 0 {
                (-start_offset_frames) as usize
            } else {
                0
            };
            let end_vis = if start_offset_frames >= total_frames as isize {
                0
            } else {
                ((total_frames as isize) - start_offset_frames)
                    .min(clip_frames as isize)
                    .max(0) as usize
            };
            let visible_frames = end_vis.saturating_sub(first_vis);
            let eff_fade_in = fade_in_frames.min(visible_frames);
            let eff_fade_out = fade_out_frames.min(visible_frames);

            for i in first_vis..end_vis {
                let dst_frame = (start_offset_frames + i as isize) as usize;
                let vis_i = i - first_vis;

                let mut env = 1.0f32;
                if eff_fade_in > 0 && vis_i < eff_fade_in {
                    let u = (vis_i as f64 + 0.5) / eff_fade_in as f64;
                    env *= (0.5 * (1.0 - (PI * u).cos())) as f32;
                }
                if eff_fade_out > 0 && vis_i >= visible_frames.saturating_sub(eff_fade_out) {
                    let rem = visible_frames - 1 - vis_i;
                    let u = (rem as f64 + 0.5) / eff_fade_out as f64;
                    env *= (0.5 * (1.0 - (PI * u).cos())) as f32;
                }

                let gain = track.volume * env;
                let src_idx = (trim_start_frame + i) * CHANNELS;
                let dst_idx = dst_frame * CHANNELS;
                let sl = decoded[src_idx] * gain;
                let sr = decoded[src_idx + 1] * gain;

                if let Some(ref mut tb) = trig_buf_opt {
                    tb[dst_idx] += sl;
                    tb[dst_idx + 1] += sr;
                }
                if let Some(ref mut db) = target_buf {
                    db[dst_idx] = sl;
                    db[dst_idx + 1] = sr;
                } else {
                    master[dst_idx] += sl;
                    master[dst_idx + 1] += sr;
                }
            }
        }
        drop(decoded);

        if let Some(tb) = trig_buf_opt {
            trigger_buffers.insert(track.id.clone().unwrap(), tb);
        }
        if let Some(db) = target_buf {
            ducked_tracks.push((track, db));
        }
    }

    // Resolve sidechain ducking in topological order so chained ducking (C -> B -> A)
    // reads post-ducked trigger buffers and rejects cyclic ducking graphs.
    let mut pending = ducked_tracks;
    while !pending.is_empty() {
        let mut next_pending = Vec::new();
        let mut progressed = false;
        for (ducked_spec, mut ducked_buf) in pending {
            let trigger_id = ducked_spec
                .duck_under
                .as_deref()
                .expect("ducked track has duck_under");
            if let Some(trigger_buf) = trigger_buffers.get(trigger_id) {
                apply_sidechain_duck_in_place(&mut ducked_buf, trigger_buf, total_frames, &ducked_spec);
                for i in 0..total_samples {
                    master[i] += ducked_buf[i];
                }
                if let Some(ref own_id) = ducked_spec.id {
                    if trigger_ids.contains(own_id) {
                        let entry = trigger_buffers
                            .entry(own_id.clone())
                            .or_insert_with(|| vec![0.0f32; total_samples]);
                        for i in 0..total_samples {
                            entry[i] += ducked_buf[i];
                        }
                    }
                }
                progressed = true;
            } else {
                next_pending.push((ducked_spec, ducked_buf));
            }
        }
        if !progressed {
            return Err("Cyclic audio sidechain duck_under dependency detected".to_string());
        }
        pending = next_pending;
    }
    drop(trigger_buffers);

    if spec.target_lufs.is_some() || spec.target_true_peak.is_some() {
        let target_lufs = spec.target_lufs.unwrap_or(-14.0);
        let target_tp = spec.target_true_peak.unwrap_or(-1.0);
        normalize_to_lufs(&mut master, SAMPLE_RATE, target_lufs, target_tp);
    }

    soft_limit_stereo(&mut master);
    let report = measure_loudness(&master, SAMPLE_RATE);
    Ok(Some((master, report)))
}

/// Render film audio directly into an RAII temporary WAV file for `ffmpeg` muxing.
pub fn write_temp_mix_wav(
    spec: &FilmSpec,
    total_duration: f32,
) -> Result<Option<(TempWavGuard, LoudnessReport)>, String> {
    let Some((samples, report)) = render_film_audio(spec, total_duration)? else {
        return Ok(None);
    };
    let guard = TempWavGuard::new("oxidereel_mix");
    write_wav_f32_or_i16(guard.path(), &samples, SAMPLE_RATE)?;
    Ok(Some((guard, report)))
}

/// Apply O(1)-memory sliding-window sidechain gain reduction in place on `ducked_buf`.
fn apply_sidechain_duck_in_place(
    ducked_buf: &mut [f32],
    trigger_buf: &[f32],
    total_frames: usize,
    ducked_spec: &AudioTrackSpec,
) {
    if total_frames == 0 {
        return;
    }
    // 20 ms centered RMS window at 48 kHz = 960 frames.
    let win_frames = ((0.020 * SAMPLE_RATE as f64).round() as usize).max(1);
    let half_win = win_frames / 2;
    let threshold_sq = 0.01f64 * 0.01f64;
    let safe_db = if ducked_spec.duck_db.is_finite() {
        ducked_spec.duck_db.min(0.0) as f64
    } else {
        -12.0
    };
    let duck_gain = 10.0_f64.powf(safe_db / 20.0).clamp(0.0, 1.0);
    let attack_coeff =
        (-3.0 / (ducked_spec.duck_attack.max(1e-4) as f64 * SAMPLE_RATE as f64)).exp();
    let release_coeff =
        (-3.0 / (ducked_spec.duck_release.max(1e-4) as f64 * SAMPLE_RATE as f64)).exp();

    let frame_sq = |f: usize| -> f64 {
        let base = f * CHANNELS;
        let l = trigger_buf[base] as f64;
        let r = trigger_buf[base + 1] as f64;
        let l = if l.is_finite() { l } else { 0.0 };
        let r = if r.is_finite() { r } else { 0.0 };
        0.5 * (l * l + r * r)
    };

    let init_hi = (half_win + 1).min(total_frames);
    let mut win_sum = 0.0f64;
    for f in 0..init_hi {
        win_sum += frame_sq(f);
    }
    let mut lo = 0usize;
    let mut hi = init_hi;
    let mut env = 1.0f64;

    for f in 0..total_frames {
        let want_lo = f.saturating_sub(half_win);
        let want_hi = (f + half_win + 1).min(total_frames);
        while hi < want_hi {
            win_sum += frame_sq(hi);
            hi += 1;
        }
        while lo < want_lo {
            win_sum -= frame_sq(lo);
            lo += 1;
        }
        let count = (hi - lo).max(1) as f64;
        let mean_sq = (win_sum / count).max(0.0);

        let target = if mean_sq > threshold_sq {
            duck_gain
        } else {
            1.0
        };
        let coeff = if target < env {
            attack_coeff
        } else {
            release_coeff
        };
        env = (coeff * env + (1.0 - coeff) * target).clamp(0.0, 1.0);
        let g = env as f32;
        let base = f * CHANNELS;
        ducked_buf[base] *= g;
        ducked_buf[base + 1] *= g;
    }
}

/// Apply transparent soft-knee saturation above 0.98 and hard-clamp to `[-1.0, 1.0]`.
fn soft_limit_stereo(samples: &mut [f32]) {
    const KNEE: f32 = 0.98;
    const HEADROOM: f32 = 0.02;
    for s in samples.iter_mut() {
        if !s.is_finite() {
            *s = 0.0;
            continue;
        }
        let abs = s.abs();
        if abs > KNEE {
            let excess = (abs - KNEE) / HEADROOM;
            let limited = KNEE + HEADROOM * excess.tanh();
            *s = limited.copysign(*s).clamp(-1.0, 1.0);
        }
    }
}

/// Second-order Direct Form I / II-T biquad filter in `f64` precision.
#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl Biquad {
    fn new(b: [f64; 3], a: [f64; 3]) -> Self {
        let inv_a0 = 1.0 / a[0];
        Self {
            b0: b[0] * inv_a0,
            b1: b[1] * inv_a0,
            b2: b[2] * inv_a0,
            a1: a[1] * inv_a0,
            a2: a[2] * inv_a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// Construct the two-stage ITU-R BS.1770-4 K-weighting filter pair for `sample_rate`.
fn k_weighting_stages(sample_rate: u32) -> (Biquad, Biquad) {
    if sample_rate == 48_000 {
        // Exact ITU-R BS.1770-4 48 kHz coefficients.
        let stage1 = Biquad::new(
            [1.53512485958697, -2.69169618940638, 1.19839281085285],
            [1.0, -1.69065929318241, 0.73248077421585],
        );
        let stage2 = Biquad::new(
            [1.0, -2.0, 1.0],
            [1.0, -1.99004745483398, 0.99007225036621],
        );
        return (stage1, stage2);
    }

    // Generalized bilinear transform of the BS.1770-4 analog prototypes for non-48 kHz rates.
    let fs = sample_rate.max(8000) as f64;

    // Stage 1: High-shelf pre-filter (+3.99984385 dB).
    let db = 3.999843853973347_f64;
    let f0_1 = 1681.974450955533_f64;
    let q_1 = 0.7071752369554196_f64;
    let k1 = (PI * f0_1 / fs).tan();
    let vh = 10.0_f64.powf(db / 20.0);
    let vb = vh.powf(0.4996667741545416);
    let a0_1 = 1.0 + k1 / q_1 + k1 * k1;
    let stage1 = Biquad::new(
        [
            (vh + vb * k1 / q_1 + k1 * k1) / a0_1,
            2.0 * (k1 * k1 - vh) / a0_1,
            (vh - vb * k1 / q_1 + k1 * k1) / a0_1,
        ],
        [
            1.0,
            2.0 * (k1 * k1 - 1.0) / a0_1,
            (1.0 - k1 / q_1 + k1 * k1) / a0_1,
        ],
    );

    // Stage 2: Revised Low-frequency B-weighting (RLB) 2nd-order high-pass filter.
    let f0_2 = 38.13547087602444_f64;
    let q_2 = 0.5003270373238773_f64;
    let k2 = (PI * f0_2 / fs).tan();
    let a0_2 = 1.0 + k2 / q_2 + k2 * k2;
    let stage2 = Biquad::new(
        [1.0, -2.0, 1.0],
        [
            1.0,
            2.0 * (k2 * k2 - 1.0) / a0_2,
            (1.0 - k2 / q_2 + k2 * k2) / a0_2,
        ],
    );

    (stage1, stage2)
}

/// Measure ITU-R BS.1770-4 integrated loudness (LUFS), EBU R128 Loudness Range (LU),
/// and 4x oversampled True Peak (dBTP) on interleaved stereo `f32` PCM samples.
pub fn measure_loudness(samples: &[f32], sample_rate: u32) -> LoudnessReport {
    let sr = sample_rate.max(1);
    let frames = samples.len() / CHANNELS;
    let duration_sec = frames as f32 / sr as f32;
    if frames == 0 {
        return LoudnessReport {
            integrated_lufs: -70.0,
            true_peak_dbtp: -120.0,
            lra_lu: 0.0,
            duration_sec: 0.0,
            sample_rate: sr,
        };
    }

    let (mut l_s1, mut l_s2) = k_weighting_stages(sr);
    let (mut r_s1, mut r_s2) = k_weighting_stages(sr);

    // Store cumulative K-weighted energy at 100 ms step boundaries only (~4,800x less RAM
    // than per-sample prefix arrays while remaining exact for 400 ms & 3.0 s BS.1770-4 blocks).
    let step_len = ((0.1 * sr as f64).round() as usize).max(1);
    let n_steps = frames / step_len;
    let mut step_sq_l = Vec::with_capacity(n_steps + 1);
    let mut step_sq_r = Vec::with_capacity(n_steps + 1);
    step_sq_l.push(0.0f64);
    step_sq_r.push(0.0f64);
    let mut acc_l = 0.0f64;
    let mut acc_r = 0.0f64;
    let mut next_mark = step_len;

    for f in 0..frames {
        let idx = f * CHANNELS;
        let xl = samples[idx] as f64;
        let xr = samples[idx + 1] as f64;
        let yl = l_s2.process(l_s1.process(if xl.is_finite() { xl } else { 0.0 }));
        let yr = r_s2.process(r_s1.process(if xr.is_finite() { xr } else { 0.0 }));
        acc_l += yl * yl;
        acc_r += yr * yr;
        if f + 1 == next_mark {
            step_sq_l.push(acc_l);
            step_sq_r.push(acc_r);
            next_mark += step_len;
        }
    }

    let integrated_lufs =
        compute_gated_integrated_lufs(&step_sq_l, &step_sq_r, acc_l, acc_r, frames, step_len);
    let lra_lu = compute_lra_lu(&step_sq_l, &step_sq_r, step_len);
    let true_peak_dbtp = compute_true_peak_dbtp(samples, frames);

    LoudnessReport {
        integrated_lufs,
        true_peak_dbtp,
        lra_lu,
        duration_sec,
        sample_rate: sr,
    }
}

/// Compute BS.1770-4 two-stage gated integrated loudness from 100 ms-stepped K-weighted energy.
fn compute_gated_integrated_lufs(
    step_sq_l: &[f64],
    step_sq_r: &[f64],
    total_sq_l: f64,
    total_sq_r: f64,
    frames: usize,
    step_len: usize,
) -> f32 {
    const BLOCK_STEPS: usize = 4; // 4 * 0.1s = 400 ms BS.1770-4 momentary block
    let block_len = BLOCK_STEPS * step_len;

    let mut block_powers = Vec::new();
    if step_sq_l.len() <= BLOCK_STEPS {
        let n = frames.max(1) as f64;
        block_powers.push(total_sq_l / n + total_sq_r / n);
    } else {
        let n = block_len as f64;
        for s in 0..=(step_sq_l.len() - 1 - BLOCK_STEPS) {
            let z_l = (step_sq_l[s + BLOCK_STEPS] - step_sq_l[s]) / n;
            let z_r = (step_sq_r[s + BLOCK_STEPS] - step_sq_r[s]) / n;
            block_powers.push(z_l + z_r);
        }
    }

    // Absolute gate at -70.0 LKFS.
    let abs_power_thresh = 10.0_f64.powf((-70.0 + 0.691) / 10.0);
    let abs_gated: Vec<f64> = block_powers
        .into_iter()
        .filter(|&p| p > abs_power_thresh)
        .collect();

    if abs_gated.is_empty() {
        return -70.0;
    }

    let mean_abs = abs_gated.iter().sum::<f64>() / abs_gated.len() as f64;
    let rel_threshold_lufs = -0.691 + 10.0 * mean_abs.log10() - 10.0;
    let rel_power_thresh = 10.0_f64.powf((rel_threshold_lufs + 0.691) / 10.0);

    let mut rel_sum = 0.0f64;
    let mut rel_count = 0usize;
    for p in abs_gated {
        if p > rel_power_thresh {
            rel_sum += p;
            rel_count += 1;
        }
    }

    if rel_count == 0 {
        return -70.0;
    }

    let mean_rel = rel_sum / rel_count as f64;
    (-0.691 + 10.0 * mean_rel.log10()) as f32
}

/// Compute EBU R128 / Tech 3342 Loudness Range (10th to 95th percentile over 3s sliding blocks).
fn compute_lra_lu(step_sq_l: &[f64], step_sq_r: &[f64], step_len: usize) -> f32 {
    const BLOCK_STEPS: usize = 30; // 30 * 0.1s = 3.0 s short-term block
    if step_sq_l.len() <= BLOCK_STEPS {
        return 0.0;
    }

    let block_len = (BLOCK_STEPS * step_len) as f64;
    let abs_power_thresh = 10.0_f64.powf((-70.0 + 0.691) / 10.0);
    let mut abs_powers = Vec::new();
    for s in 0..=(step_sq_l.len() - 1 - BLOCK_STEPS) {
        let z_l = (step_sq_l[s + BLOCK_STEPS] - step_sq_l[s]) / block_len;
        let z_r = (step_sq_r[s + BLOCK_STEPS] - step_sq_r[s]) / block_len;
        let p = z_l + z_r;
        if p > abs_power_thresh {
            abs_powers.push(p);
        }
    }

    if abs_powers.len() < 2 {
        return 0.0;
    }

    let mean_abs = abs_powers.iter().sum::<f64>() / abs_powers.len() as f64;
    let rel_thresh_lufs = -0.691 + 10.0 * mean_abs.log10() - 20.0;
    let rel_power_thresh = 10.0_f64.powf((rel_thresh_lufs + 0.691) / 10.0);

    let mut st_lufs: Vec<f64> = abs_powers
        .into_iter()
        .filter(|&p| p > rel_power_thresh)
        .map(|p| -0.691 + 10.0 * p.log10())
        .collect();

    if st_lufs.len() < 2 {
        return 0.0;
    }

    st_lufs.sort_by(|a, b| a.total_cmp(b));
    let p10 = linear_percentile(&st_lufs, 0.10);
    let p95 = linear_percentile(&st_lufs, 0.95);
    (p95 - p10).max(0.0) as f32
}

fn linear_percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Build the 3 non-trivial phases (1/4, 2/4, 3/4 sample offsets) of a 48-tap 4x
/// polyphase windowed-sinc FIR interpolator (12 taps per phase, unity DC gain).
fn build_4x_polyphase_taps() -> [[f64; 12]; 3] {
    let mut phases = [[0.0f64; 12]; 3];
    for (p_idx, phase) in phases.iter_mut().enumerate() {
        let frac = (p_idx + 1) as f64 / 4.0;
        let mut sum = 0.0f64;
        for (k, slot) in phase.iter_mut().enumerate() {
            let x = (k as f64 - 5.0) - frac;
            let sinc = if x.abs() < 1e-12 {
                1.0
            } else {
                (PI * x).sin() / (PI * x)
            };
            // Hann-cosine / Blackman-Harris style smooth taper over [-6, 6].
            let win_arg = 0.5 * (1.0 + x / 6.0);
            let win = if win_arg > 0.0 && win_arg < 1.0 {
                0.42 - 0.5 * (2.0 * PI * win_arg).cos() + 0.08 * (4.0 * PI * win_arg).cos()
            } else {
                0.0
            };
            let tap = sinc * win;
            *slot = tap;
            sum += tap;
        }
        if sum.abs() > 1e-12 {
            for slot in phase.iter_mut() {
                *slot /= sum;
            }
        }
    }
    phases
}

/// Compute 4x oversampled True Peak in dBTP across both stereo channels.
pub fn compute_true_peak_dbtp(samples: &[f32], frames: usize) -> f32 {
    if frames == 0 {
        return -120.0;
    }
    let phases = build_4x_polyphase_taps();
    let mut max_peak = 0.0f64;

    for ch in 0..CHANNELS {
        for f in 0..frames {
            let center = samples[f * CHANNELS + ch] as f64;
            let c_abs = if center.is_finite() {
                center.abs()
            } else {
                0.0
            };
            if c_abs > max_peak {
                max_peak = c_abs;
            }

            for taps in &phases {
                let mut acc = 0.0f64;
                for (k, &w) in taps.iter().enumerate() {
                    let src_signed = f as isize + (k as isize - 5);
                    if src_signed >= 0 && (src_signed as usize) < frames {
                        let s = samples[src_signed as usize * CHANNELS + ch] as f64;
                        if s.is_finite() {
                            acc += w * s;
                        }
                    }
                }
                let p = acc.abs();
                if p > max_peak {
                    max_peak = p;
                }
            }
        }
    }

    if max_peak > 1e-12 {
        (20.0 * max_peak.log10()) as f32
    } else {
        -120.0
    }
}

/// Decode an audio/video file (or mix a `.json` film timeline) and return its `LoudnessReport`.
pub fn measure_file_loudness(path: &Path) -> Result<LoudnessReport, String> {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("json"))
        .unwrap_or(false)
    {
        let spec = FilmSpec::load(path)?;
        let dur = spec.total_duration();
        return match render_film_audio(&spec, dur)? {
            Some((_, report)) => Ok(report),
            None => Ok(LoudnessReport {
                integrated_lufs: -70.0,
                true_peak_dbtp: -120.0,
                lra_lu: 0.0,
                duration_sec: dur,
                sample_rate: SAMPLE_RATE,
            }),
        };
    }

    let samples = decode_audio_f32(path)?;
    Ok(measure_loudness(&samples, SAMPLE_RATE))
}

/// Normalize interleaved stereo `samples` in place to `target_lufs` while enforcing
/// `true_peak_dbtp <= target_true_peak_dbtp`, returning the final `LoudnessReport`.
pub fn normalize_to_lufs(
    samples: &mut [f32],
    sample_rate: u32,
    target_lufs: f32,
    target_true_peak_dbtp: f32,
) -> LoudnessReport {
    let initial = measure_loudness(samples, sample_rate);
    if samples.is_empty() || initial.integrated_lufs <= -69.9 {
        return initial;
    }

    let gain_db = target_lufs - initial.integrated_lufs;
    let gain_lin = 10.0_f64.powf(gain_db as f64 / 20.0);
    for s in samples.iter_mut() {
        if s.is_finite() {
            *s = (*s as f64 * gain_lin) as f32;
        } else {
            *s = 0.0;
        }
    }

    let frames = samples.len() / CHANNELS;
    // Apply transparent lookahead peak limiting if true peak exceeds ceiling.
    let tp_after_gain = compute_true_peak_dbtp(samples, frames);
    if tp_after_gain > target_true_peak_dbtp {
        // Reserve a tiny 0.05 dB margin before lookahead limiting to account for 4x intersample overshoot.
        let ceiling_lin = 10.0_f64.powf((target_true_peak_dbtp as f64 - 0.05) / 20.0);
        apply_lookahead_limiter(samples, sample_rate, ceiling_lin);

        // One makeup iteration if limiting reduced integrated loudness noticeably (> 0.15 LU).
        let after_limit = measure_loudness(samples, sample_rate);
        let residual_db = target_lufs - after_limit.integrated_lufs;
        if residual_db > 0.15 && after_limit.integrated_lufs > -69.9 {
            let makeup_lin = 10.0_f64.powf(residual_db as f64 / 20.0);
            for s in samples.iter_mut() {
                *s = (*s as f64 * makeup_lin) as f32;
            }
            apply_lookahead_limiter(samples, sample_rate, ceiling_lin);
        }
    }

    // Final exact true-peak ceiling guarantee.
    let final_tp = compute_true_peak_dbtp(samples, frames);
    if final_tp > target_true_peak_dbtp {
        let trim_lin = 10.0_f64.powf((target_true_peak_dbtp - final_tp) as f64 / 20.0);
        for s in samples.iter_mut() {
            *s = (*s as f64 * trim_lin) as f32;
        }
    }

    measure_loudness(samples, sample_rate)
}

/// Smooth 5 ms lookahead, 60 ms release stereo-linked 4x True Peak limiter.
/// Uses 4x oversampled per-frame True Peak detection and a smooth attack ramp across
/// the lookahead window (preventing both inter-sample overshoot and 1-sample hard steps).
fn apply_lookahead_limiter(samples: &mut [f32], sample_rate: u32, ceiling_lin: f64) {
    let frames = samples.len() / CHANNELS;
    if frames == 0 || !ceiling_lin.is_finite() || ceiling_lin <= 0.0 {
        return;
    }

    let sr = sample_rate.max(1) as f64;
    let lookahead = ((0.005 * sr).round() as usize).max(1);
    let release_coeff = (-3.0 / (0.060 * sr)).exp();
    let phases = build_4x_polyphase_taps();

    // Compute per-frame 4x oversampled stereo True Peak envelope.
    let mut target_gain = vec![1.0f64; frames];
    for f in 0..frames {
        let mut tp = 0.0f64;
        for ch in 0..CHANNELS {
            let c = samples[f * CHANNELS + ch] as f64;
            if c.is_finite() {
                tp = tp.max(c.abs());
            }
            for taps in &phases {
                let mut acc = 0.0f64;
                for (k, &w) in taps.iter().enumerate() {
                    let src_signed = f as isize + (k as isize - 5);
                    if src_signed >= 0 && (src_signed as usize) < frames {
                        let s = samples[src_signed as usize * CHANNELS + ch] as f64;
                        if s.is_finite() {
                            acc += w * s;
                        }
                    }
                }
                tp = tp.max(acc.abs());
            }
        }
        if tp > ceiling_lin {
            target_gain[f] = (ceiling_lin / tp).clamp(0.0, 1.0);
        }
    }

    // Smooth lookahead attack: linearly ramp gain down over `lookahead` frames preceding each peak
    // so the ceiling is reached smoothly at the peak with zero 1-sample discontinuity.
    let mut smooth_gain = target_gain.clone();
    for f in (0..frames).rev() {
        let g_here = target_gain[f];
        if g_here < 1.0 {
            let start = f.saturating_sub(lookahead);
            let span = (f - start).max(1) as f64;
            for (j, slot) in smooth_gain.iter_mut().enumerate().take(f).skip(start) {
                let u = (j - start) as f64 / span;
                // Cosine ease-in from 1.0 down to g_here across lookahead window
                let eased = 0.5 * (1.0 - (PI * u).cos());
                let ramped = 1.0 - (1.0 - g_here) * eased;
                if ramped < *slot {
                    *slot = ramped;
                }
            }
        }
    }

    // Forward release smoothing while guaranteeing gain never exceeds `smooth_gain[f]`.
    let mut env = 1.0f64;
    for (f, &sg) in smooth_gain.iter().enumerate().take(frames) {
        if sg <= env {
            env = sg;
        } else {
            env = (release_coeff * env + (1.0 - release_coeff) * sg).min(sg);
        }
        let base = f * CHANNELS;
        samples[base] = (samples[base] as f64 * env) as f32;
        samples[base + 1] = (samples[base + 1] as f64 * env) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::SceneSpec;

    #[test]
    fn long_track_fade_out_clamps_to_film_end_and_duck_validation_rejects_bad_configs() {
        let guard_bgm = TempFileGuard::new("issue11_long_bgm");
        let guard_vo = TempFileGuard::new("issue11_vo");
        let bgm = sine_stereo(220.0, 0.5, 4.0, SAMPLE_RATE);
        let vo = sine_stereo(880.0, 0.5, 1.0, SAMPLE_RATE);
        write_wav_f32(guard_bgm.path(), &bgm, SAMPLE_RATE).unwrap();
        write_wav_f32(guard_vo.path(), &vo, SAMPLE_RATE).unwrap();

        // 4s BGM under a 1.0s film with fade_out: 0.25s must fade to near-zero by t=1.0s.
        let spec = FilmSpec {
            scenes: vec![SceneSpec {
                id: "s0".to_string(),
                duration: 1.0,
                ..Default::default()
            }],
            audio_tracks: vec![AudioTrackSpec {
                path: guard_bgm.path().to_string_lossy().into_owned(),
                fade_out: 0.25,
                ..Default::default()
            }],
            ..Default::default()
        };
        let (mixed, _) = render_film_audio(&spec, 1.0).unwrap().unwrap();
        let tail_samples = &mixed[mixed.len() - 200..];
        let tail_peak = tail_samples.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(
            tail_peak < 0.02,
            "4s track under 1s film must fade out smoothly at film end, got tail_peak={tail_peak}"
        );

        // Positive duck_db must be rejected.
        let mut bad_pos = spec.clone();
        bad_pos.audio_tracks = vec![
            AudioTrackSpec {
                id: Some("vo".to_string()),
                path: guard_vo.path().to_string_lossy().into_owned(),
                ..Default::default()
            },
            AudioTrackSpec {
                path: guard_bgm.path().to_string_lossy().into_owned(),
                duck_under: Some("vo".to_string()),
                duck_db: 6.0,
                ..Default::default()
            },
        ];
        assert!(render_film_audio(&bad_pos, 1.0).is_err());

        // Missing trigger ID and self-ducking must be rejected.
        let mut bad_missing = spec.clone();
        bad_missing.audio_tracks[0].duck_under = Some("nonexistent".to_string());
        assert!(render_film_audio(&bad_missing, 1.0).is_err());

        let mut bad_self = spec.clone();
        bad_self.audio_tracks[0].id = Some("bgm".to_string());
        bad_self.audio_tracks[0].duck_under = Some("bgm".to_string());
        assert!(render_film_audio(&bad_self, 1.0).is_err());

        // Chained ducking (C -> B -> A) must resolve cleanly without error.
        let chained = FilmSpec {
            scenes: vec![SceneSpec {
                id: "s0".to_string(),
                duration: 1.0,
                ..Default::default()
            }],
            audio_tracks: vec![
                AudioTrackSpec {
                    id: Some("a".to_string()),
                    path: guard_vo.path().to_string_lossy().into_owned(),
                    ..Default::default()
                },
                AudioTrackSpec {
                    id: Some("b".to_string()),
                    path: guard_bgm.path().to_string_lossy().into_owned(),
                    duck_under: Some("a".to_string()),
                    duck_db: -12.0,
                    ..Default::default()
                },
                AudioTrackSpec {
                    id: Some("c".to_string()),
                    path: guard_bgm.path().to_string_lossy().into_owned(),
                    duck_under: Some("b".to_string()),
                    duck_db: -6.0,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let (ch_mix, _) = render_film_audio(&chained, 1.0).unwrap().unwrap();
        assert!(ch_mix.iter().all(|s| s.is_finite()));
    }

    fn sine_stereo(freq_hz: f32, amp: f32, duration_sec: f32, sr: u32) -> Vec<f32> {
        let frames = (duration_sec * sr as f32).round() as usize;
        let mut out = Vec::with_capacity(frames * CHANNELS);
        for i in 0..frames {
            let t = i as f64 / sr as f64;
            let v = (amp as f64 * (2.0 * PI * freq_hz as f64 * t).sin()) as f32;
            out.push(v);
            out.push(v);
        }
        out
    }

    #[test]
    fn bs1770_1khz_minus20dbfs_sine_accuracy() {
        // Stereo 1 kHz sine with amplitude 0.1 (-20 dBFS peak):
        // Power per channel = 0.005, sum = 0.01 (-20 dB), K-weight at 1 kHz ~ +0.691 dB,
        // offset -0.691 => ~ -20.0 LUFS.
        let samples = sine_stereo(1000.0, 0.1, 2.0, SAMPLE_RATE);
        let report = measure_loudness(&samples, SAMPLE_RATE);
        assert!(
            (report.integrated_lufs - (-20.0)).abs() < 0.2,
            "expected ~-20.0 LUFS, got {}",
            report.integrated_lufs
        );
        assert!(
            (report.true_peak_dbtp - (-20.0)).abs() < 0.1,
            "expected ~-20.0 dBTP, got {}",
            report.true_peak_dbtp
        );
    }

    #[test]
    fn true_peak_detects_intersample_overshoot() {
        // 12 kHz sine sampled at 48 kHz shifted by pi/4 hits +/-0.707 at sample points
        // while true analog peak is 1.0 (0.0 dBTP).
        let frames = 4800usize;
        let mut samples = Vec::with_capacity(frames * CHANNELS);
        for i in 0..frames {
            let phase = 2.0 * PI * 12000.0 * (i as f64 / 48000.0) + PI / 4.0;
            let v = phase.sin() as f32;
            samples.push(v);
            samples.push(v);
        }
        let tp = compute_true_peak_dbtp(&samples, frames);
        assert!(
            tp > -0.2 && tp < 0.2,
            "expected true peak near 0.0 dBTP (above -3 dBFS sample peak), got {}",
            tp
        );
    }

    #[test]
    fn normalize_to_lufs_respects_lufs_and_true_peak_ceiling() {
        let mut samples = sine_stereo(1000.0, 0.05, 2.0, SAMPLE_RATE);
        let report = normalize_to_lufs(&mut samples, SAMPLE_RATE, -14.0, -1.0);
        assert!(
            (report.integrated_lufs - (-14.0)).abs() < 0.3,
            "expected -14.0 LUFS, got {}",
            report.integrated_lufs
        );
        assert!(
            report.true_peak_dbtp <= -0.99,
            "expected true peak <= -1.0 dBTP, got {}",
            report.true_peak_dbtp
        );
    }

    #[test]
    fn wav_roundtrip_and_raii_cleanup() {
        let guard = TempWavGuard::new("unit_wav_test");
        let path = guard.path().to_path_buf();
        let samples = sine_stereo(440.0, 0.25, 0.5, SAMPLE_RATE);
        write_wav_f32_or_i16(&path, &samples, SAMPLE_RATE).expect("write wav");
        assert!(path.exists());

        let (decoded, sr, ch) = read_wav_f32(&path).expect("read wav");
        assert_eq!(sr, SAMPLE_RATE);
        assert_eq!(ch, 2);
        assert_eq!(decoded.len(), samples.len());
        assert!((decoded[100] - samples[100]).abs() < 1e-6);

        drop(guard);
        assert!(!path.exists(), "TempWavGuard must remove temp file on drop");
    }

    #[test]
    fn multitrack_mix_and_sidechain_ducking() {
        let voice_guard = TempWavGuard::new("voice_trigger");
        let music_guard = TempWavGuard::new("music_bed");

        // Trigger active during [0.0, 1.0) at 0.25 amplitude (-12 dBFS >> -40 dBFS).
        let voice = sine_stereo(500.0, 0.25, 1.0, SAMPLE_RATE);
        // Bed active during [0.0, 2.0) at 0.4 amplitude.
        let music = sine_stereo(220.0, 0.4, 2.0, SAMPLE_RATE);

        write_wav_f32(voice_guard.path(), &voice, SAMPLE_RATE).expect("write voice");
        write_wav_f32(music_guard.path(), &music, SAMPLE_RATE).expect("write music");

        let spec = FilmSpec {
            scenes: vec![SceneSpec {
                id: "s1".into(),
                duration: 2.0,
                ..Default::default()
            }],
            audio_tracks: vec![
                AudioTrackSpec {
                    id: Some("voice".into()),
                    path: voice_guard.path().to_string_lossy().into_owned(),
                    start: 0.0,
                    volume: 1.0,
                    ..Default::default()
                },
                AudioTrackSpec {
                    id: Some("music".into()),
                    path: music_guard.path().to_string_lossy().into_owned(),
                    start: 0.0,
                    volume: 1.0,
                    duck_under: Some("voice".into()),
                    duck_db: -12.0,
                    duck_attack: 0.04,
                    duck_release: 0.15,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };

        // Measure ducking indirectly by disabling voice contribution? No, mix has both:
        // verify decode + trim + ducking by comparing against a silent-trigger vs active-trigger,
        // or inspect energy in [1.4, 2.0] vs [0.3, 0.8] with voice muted after ducking?
        // Actually during [0.3, 0.8] voice (0.25) + ducked music (0.4 * 0.251 = 0.100) has RMS ~ 0.194,
        // whereas at [1.5, 2.0] music has released back to 0.4 (RMS ~ 0.283)!
        let (mixed, _report) = render_film_audio(&spec, 2.0)
            .expect("render audio")
            .expect("some audio");
        assert_eq!(mixed.len(), 2 * SAMPLE_RATE as usize * CHANNELS);

        let rms_window = |start_s: f32, end_s: f32| -> f32 {
            let a = (start_s * SAMPLE_RATE as f32) as usize;
            let b = (end_s * SAMPLE_RATE as f32) as usize;
            let mut sum = 0.0f64;
            for f in a..b {
                let s = mixed[f * CHANNELS] as f64;
                sum += s * s;
            }
            (sum / (b - a) as f64).sqrt() as f32
        };

        let rms_ducked = rms_window(0.3, 0.8);
        let rms_released = rms_window(1.5, 2.0);
        assert!(
            rms_ducked < rms_released * 0.85,
            "expected ducked region RMS ({}) < released music RMS ({})",
            rms_ducked,
            rms_released
        );
    }

    #[test]
    fn ffmpeg_ebur128_agreement_within_half_lu() {
        let guard = TempWavGuard::new("ebur128_cmp");
        // Mix two sine tones at different frequencies to test K-weighting across spectrum.
        let frames = (3.0 * SAMPLE_RATE as f32) as usize;
        let mut samples = Vec::with_capacity(frames * CHANNELS);
        for i in 0..frames {
            let t = i as f64 / SAMPLE_RATE as f64;
            let v = (0.12 * (2.0 * PI * 440.0 * t).sin()
                + 0.06 * (2.0 * PI * 2500.0 * t).sin()) as f32;
            samples.push(v);
            samples.push(v * 0.8);
        }
        write_wav_f32(guard.path(), &samples, SAMPLE_RATE).expect("write cmp wav");

        let ours = measure_file_loudness(guard.path()).expect("measure ours");

        let output = Command::new("ffmpeg")
            .args(["-nostats", "-i"])
            .arg(guard.path())
            .args(["-af", "ebur128=peak=true", "-f", "null", "-"])
            .output()
            .expect("run ffmpeg ebur128");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "ffmpeg failed: {}", stderr);

        // Parse summary line "I:         -16.4 LUFS" and "Peak:       -10.3 dBFS" from ebur128.
        let mut ff_i: Option<f32> = None;
        let mut ff_tp: Option<f32> = None;
        let mut in_summary = false;
        for line in stderr.lines() {
            let trimmed = line.trim();
            if trimmed.contains("Summary:") {
                in_summary = true;
                continue;
            }
            if in_summary && trimmed.starts_with("I:") {
                if let Some(val) = trimmed
                    .strip_prefix("I:")
                    .and_then(|s| s.split_whitespace().next())
                    .and_then(|s| s.parse::<f32>().ok())
                {
                    ff_i = Some(val);
                }
            }
            if in_summary && trimmed.starts_with("Peak:") {
                if let Some(val) = trimmed
                    .strip_prefix("Peak:")
                    .and_then(|s| s.split_whitespace().next())
                    .and_then(|s| s.parse::<f32>().ok())
                {
                    ff_tp = Some(val);
                }
            }
        }

        let ff_lufs = ff_i.expect("parsed ffmpeg ebur128 I LUFS");
        assert!(
            (ours.integrated_lufs - ff_lufs).abs() <= 0.5,
            "LUFS mismatch: ours={}, ffmpeg={}",
            ours.integrated_lufs,
            ff_lufs
        );
        if let Some(tp) = ff_tp {
            assert!(
                (ours.true_peak_dbtp - tp).abs() <= 0.5,
                "True peak mismatch: ours={}, ffmpeg={}",
                ours.true_peak_dbtp,
                tp
            );
        }
    }

    #[test]
    fn ffmpeg_decode_44100_wav_and_stderr_tail_bounds() {
        let guard = TempWavGuard::new("decode_44k");
        let sr_in = 44_100u32;
        let samples = sine_stereo(1000.0, 0.2, 0.5, sr_in);
        write_wav_f32(guard.path(), &samples, sr_in).expect("write 44.1k wav");

        // 44.1 kHz must fall through to ffmpeg resampling to 48 kHz stereo.
        let decoded = decode_audio_f32(guard.path()).expect("ffmpeg decode 44.1k");
        let expected_frames = (0.5 * SAMPLE_RATE as f32) as usize;
        assert!(
            (decoded.len() as isize - (expected_frames * CHANNELS) as isize).abs() <= 256,
            "unexpected decoded sample count: {}",
            decoded.len()
        );

        let err = decode_audio_f32(Path::new("nonexistent_audio_file_12345.mp3"))
            .expect_err("missing file must error");
        assert!(err.contains("not found"));

        let many_lines = (0..60)
            .map(|i| format!("error line {}", i))
            .collect::<Vec<_>>()
            .join("\n");
        let tail = format_stderr_tail(many_lines.as_bytes());
        assert_eq!(tail.lines().count(), STDERR_TAIL_MAX_LINES);
        assert!(tail.contains("error line 59"));
        assert!(!tail.contains("error line 0"));
    }

    #[test]
    fn lra_nonzero_on_dynamic_signal() {
        let mut samples = sine_stereo(440.0, 0.05, 4.0, SAMPLE_RATE);
        samples.extend(sine_stereo(440.0, 0.25, 4.0, SAMPLE_RATE));
        let report = measure_loudness(&samples, SAMPLE_RATE);
        assert!(
            report.lra_lu > 5.0 && report.lra_lu < 20.0,
            "expected substantial LRA on stepped signal, got {}",
            report.lra_lu
        );
    }
}
