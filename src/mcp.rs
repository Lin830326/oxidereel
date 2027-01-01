//! Stdio JSON-RPC 2.0 MCP server and shared batch/shard/merge helpers.

use crate::audio::{self, LoudnessReport, TempFileGuard};
use crate::engine::{GpuEngine, VideoEncoder};
use crate::timeline::FilmSpec;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::fs::OpenOptions;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static TEMP_CONCAT_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct MergeSummary {
    pub shard_count: usize,
    pub has_audio: bool,
    pub elapsed_sec: f64,
}

/// Create the parent directories of an output file, if it has a parent.
pub fn ensure_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create directory '{}': {e}", parent.display()))?;
    }
    Ok(())
}

/// Evenly sample `cols * rows` frame indices across `[0, total_frames)`.
pub fn sample_contact_sheet_frames(total_frames: u32, cols: u32, rows: u32) -> Vec<u32> {
    let total = total_frames.max(1);
    let target = cols.saturating_mul(rows).max(1);
    let count = target.min(total);
    if count == 1 {
        return vec![0];
    }
    if total == count {
        return (0..total).collect();
    }
    let last = (total - 1) as u64;
    let denom = (count - 1) as u64;
    (0..count)
        .map(|i| ((i as u64 * last) / denom) as u32)
        .collect()
}

/// Render a list of explicit frames into `out_dir/frame_{:04}.png` using one cached `GpuEngine`.
pub fn pick_frames_to_dir(
    eng: &mut GpuEngine,
    spec: &FilmSpec,
    frames: &[u32],
    out_dir: &Path,
) -> Result<Vec<(u32, PathBuf, f64)>, String> {
    if frames.is_empty() {
        return Err("No frame indices provided for pick".to_string());
    }
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed to create output directory '{}': {e}", out_dir.display()))?;

    let mut results = Vec::with_capacity(frames.len());
    for &frame_idx in frames {
        let out_file = out_dir.join(format!("frame_{:04}.png", frame_idx));
        let ms = eng.save_frame_png(spec, frame_idx, &out_file)?;
        results.push((frame_idx, out_file, ms));
    }
    Ok(results)
}

#[derive(Debug, Clone)]
struct ShardProbeInfo {
    codec: String,
    width: u32,
    height: u32,
    frames: u64,
}

fn probe_shard_video(shard: &Path) -> Result<ShardProbeInfo, String> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,width,height,nb_read_frames",
            "-of",
            "csv=p=0",
        ])
        .arg(shard)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("Failed to spawn ffprobe for shard '{}': {e}", shard.display()))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(format!(
            "Corrupted or unreadable shard '{}': {}",
            shard.display(),
            if stderr.is_empty() {
                format!("ffprobe exited with {}", out.status)
            } else {
                stderr
            }
        ));
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let line = stdout
        .lines()
        .find(|l| !l.trim().is_empty())
        .ok_or_else(|| format!("Shard '{}' contains no readable video stream", shard.display()))?;
    let parts: Vec<&str> = line.trim().split(',').collect();
    if parts.len() < 4 {
        return Err(format!(
            "Unexpected ffprobe output for shard '{}': '{}'",
            shard.display(),
            line.trim()
        ));
    }
    let codec = parts[0].trim().to_string();
    let width = parts[1]
        .trim()
        .parse::<u32>()
        .map_err(|_| format!("Invalid video width in shard '{}'", shard.display()))?;
    let height = parts[2]
        .trim()
        .parse::<u32>()
        .map_err(|_| format!("Invalid video height in shard '{}'", shard.display()))?;
    let frames = parts[3]
        .trim()
        .parse::<u64>()
        .map_err(|_| format!("Invalid frame count in shard '{}'", shard.display()))?;
    if width == 0 || height == 0 || frames == 0 {
        return Err(format!(
            "Shard '{}' has empty video stream ({}x{}, {} frames)",
            shard.display(),
            width,
            height,
            frames
        ));
    }
    Ok(ShardProbeInfo {
        codec,
        width,
        height,
        frames,
    })
}

/// Concatenate pre-rendered video shards via FFmpeg stream copy, optionally muxing master audio once.
pub fn merge_shards(
    shards: &[PathBuf],
    out_path: &Path,
    film_path: Option<&Path>,
    overrides: &[(String, f32)],
) -> Result<MergeSummary, String> {
    if shards.is_empty() {
        return Err("merge requires at least one shard MP4 path".to_string());
    }

    let t0 = Instant::now();
    let cwd = std::env::current_dir()
        .map_err(|e| format!("Failed to resolve current directory: {e}"))?;

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create output directory '{}': {e}", parent.display()))?;
    }

    let out_abs = if out_path.is_absolute() {
        out_path.to_path_buf()
    } else {
        cwd.join(out_path)
    };
    let out_canonical = fs::canonicalize(&out_abs).ok().or_else(|| {
        let parent = out_abs.parent()?;
        let name = out_abs.file_name()?;
        Some(fs::canonicalize(parent).ok()?.join(name))
    });

    let mut concat_body = String::new();
    let mut ref_probe: Option<ShardProbeInfo> = None;
    let mut expected_total_frames: u64 = 0;

    for shard in shards {
        let meta = fs::metadata(shard)
            .map_err(|_| format!("Shard file not found: {}", shard.display()))?;
        if !meta.is_file() {
            return Err(format!("Shard path is not a regular file: {}", shard.display()));
        }
        if meta.len() == 0 {
            return Err(format!("Shard file is empty (0 bytes): {}", shard.display()));
        }

        let abs = if shard.is_absolute() {
            shard.to_path_buf()
        } else {
            cwd.join(shard)
        };
        let normalized = fs::canonicalize(&abs).unwrap_or(abs);
        if let Some(ref out_c) = out_canonical {
            if &normalized == out_c {
                return Err(format!(
                    "Output path '{}' cannot overwrite input shard in place",
                    out_path.display()
                ));
            }
        }

        let raw = normalized.to_string_lossy();
        if raw.contains('\n') || raw.contains('\r') {
            return Err(format!(
                "Shard path contains illegal newline characters: {}",
                shard.display()
            ));
        }

        let probe = probe_shard_video(&normalized)?;
        if let Some(ref first) = ref_probe {
            if probe.codec != first.codec
                || probe.width != first.width
                || probe.height != first.height
            {
                return Err(format!(
                    "Shard '{}' stream mismatch: got {} {}x{}, expected {} {}x{}",
                    shard.display(),
                    probe.codec,
                    probe.width,
                    probe.height,
                    first.codec,
                    first.width,
                    first.height
                ));
            }
        } else {
            ref_probe = Some(probe.clone());
        }
        expected_total_frames = expected_total_frames.saturating_add(probe.frames);

        let stripped = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
        let forward = stripped.replace('\\', "/");
        let escaped = forward.replace('\'', r"'\''");
        concat_body.push_str(&format!("file '{escaped}'\n"));
    }

    let pid = std::process::id();
    let seq = TEMP_CONCAT_COUNTER.fetch_add(1, Ordering::Relaxed);
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let list_path = std::env::temp_dir().join(format!("oxidereel_concat_{pid}_{ts}_{seq}.txt"));
    {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&list_path)
            .map_err(|e| format!("Failed to create FFmpeg concat list '{}': {e}", list_path.display()))?;
        f.write_all(concat_body.as_bytes())
            .map_err(|e| format!("Failed to write FFmpeg concat list '{}': {e}", list_path.display()))?;
    }
    let _list_guard = TempFileGuard::from_path(list_path.clone());

    let mut _temp_wav_guard: Option<TempFileGuard> = None;
    let mut audio_input_path: Option<PathBuf> = None;

    if let Some(fp) = film_path {
        let mut spec = FilmSpec::load(fp)?;
        spec.apply_overrides(overrides);
        if audio::needs_audio_mix(&spec) {
            if let Some((guard, _report)) =
                audio::write_temp_mix_wav(&spec, spec.total_duration())?
            {
                audio_input_path = Some(guard.path().to_path_buf());
                _temp_wav_guard = Some(guard);
            }
        } else if let Some(resolved) = audio::direct_audio_path(&spec) {
            if !resolved.exists() {
                return Err(format!("Audio file not found: {}", resolved.display()));
            }
            audio_input_path = Some(resolved);
        }
    }

    let out_parent = out_abs
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let tmp_out = out_parent.join(format!(".oxidereel_merge_{pid}_{ts}_{seq}.mp4"));
    let _tmp_out_guard = TempFileGuard::from_path(tmp_out.clone());

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-xerror", "-f", "concat", "-safe", "0", "-i"])
        .arg(&list_path);
    if let Some(ref a_path) = audio_input_path {
        cmd.arg("-i").arg(a_path);
        cmd.args([
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
        ]);
    } else {
        cmd.args(["-map", "0:v:0", "-c:v", "copy", "-movflags", "+faststart"]);
    }
    cmd.arg(&tmp_out).stdin(Stdio::null()).stdout(Stdio::null());

    audio::run_ffmpeg_with_stderr_tail(&mut cmd, "merge shards")?;

    let merged_probe = probe_shard_video(&tmp_out)?;
    if audio_input_path.is_none() && merged_probe.frames != expected_total_frames {
        return Err(format!(
            "Merged video frame count mismatch: expected {} frames across {} shards, got {}",
            expected_total_frames,
            shards.len(),
            merged_probe.frames
        ));
    }

    if out_path.exists() {
        let _ = fs::remove_file(out_path);
    }
    fs::rename(&tmp_out, out_path).or_else(|_| {
        fs::copy(&tmp_out, out_path)?;
        let _ = fs::remove_file(&tmp_out);
        Ok::<(), io::Error>(())
    }).map_err(|e| format!("Failed to move merged output to '{}': {e}", out_path.display()))?;

    Ok(MergeSummary {
        shard_count: shards.len(),
        has_audio: audio_input_path.is_some(),
        elapsed_sec: t0.elapsed().as_secs_f64(),
    })
}

/// Measure loudness for either a `.json` film timeline (after applying `--set` overrides)
/// or a direct audio/video media file.
pub fn measure_input_loudness(
    input_path: &Path,
    overrides: &[(String, f32)],
) -> Result<LoudnessReport, String> {
    if input_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("json"))
        .unwrap_or(false)
    {
        let mut spec = FilmSpec::load(input_path)?;
        spec.apply_overrides(overrides);
        let dur = spec.total_duration();
        return match audio::render_film_audio(&spec, dur)? {
            Some((_, report)) => Ok(report),
            None => Ok(LoudnessReport {
                integrated_lufs: -70.0,
                true_peak_dbtp: -120.0,
                lra_lu: 0.0,
                duration_sec: dur,
                sample_rate: audio::SAMPLE_RATE,
            }),
        };
    }

    audio::measure_file_loudness(input_path)
}

// ---------------------------------------------------------------------------
// Stdio JSON-RPC 2.0 MCP Server
// ---------------------------------------------------------------------------

const DEFAULT_MAX_ENGINE_CACHE: usize = 4;
const MAX_MCP_LINE_BYTES: usize = 16 * 1024 * 1024;

/// Bounded LRU cache of `GpuEngine` instances keyed by `(width, height, force_fallback)`.
pub struct EngineCache {
    map: HashMap<(u32, u32, bool), GpuEngine>,
    order: VecDeque<(u32, u32, bool)>,
    max_entries: usize,
}

impl Default for EngineCache {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineCache {
    pub fn new() -> Self {
        let cap = std::env::var("OXIDEREEL_MCP_CACHE_SIZE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(DEFAULT_MAX_ENGINE_CACHE);
        Self::with_capacity(cap)
    }

    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            max_entries: max_entries.max(1),
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    fn touch(&mut self, key: (u32, u32, bool)) {
        if let Some(pos) = self.order.iter().position(|k| k == &key) {
            self.order.remove(pos);
        }
        self.order.push_back(key);
    }

    pub fn get_or_init(
        &mut self,
        width: u32,
        height: u32,
        force_fallback: bool,
    ) -> Result<&mut GpuEngine, String> {
        let key = (width, height, force_fallback);
        if !self.map.contains_key(&key) {
            while self.map.len() >= self.max_entries {
                if let Some(evict) = self.order.pop_front() {
                    self.map.remove(&evict);
                } else {
                    break;
                }
            }
            let eng = GpuEngine::new_with_options(width, height, force_fallback)?;
            self.map.insert(key, eng);
        }
        self.touch(key);
        Ok(self.map.get_mut(&key).expect("engine inserted into cache"))
    }
}

fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> io::Result<Option<Result<String, String>>> {
    let mut buf = Vec::new();
    let mut overflow = false;
    loop {
        let avail = reader.fill_buf()?;
        if avail.is_empty() {
            if buf.is_empty() && !overflow {
                return Ok(None);
            }
            break;
        }
        if let Some(nl) = avail.iter().position(|&b| b == b'\n') {
            if !overflow && buf.len() + nl <= max_bytes {
                buf.extend_from_slice(&avail[..nl]);
            } else {
                overflow = true;
            }
            reader.consume(nl + 1);
            break;
        } else {
            let len = avail.len();
            if !overflow && buf.len() + len <= max_bytes {
                buf.extend_from_slice(avail);
            } else {
                overflow = true;
            }
            reader.consume(len);
        }
    }
    if overflow {
        return Ok(Some(Err(format!(
            "Request line exceeds maximum size ({max_bytes} bytes)"
        ))));
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    match String::from_utf8(buf) {
        Ok(s) => Ok(Some(Ok(s))),
        Err(_) => Ok(Some(Err("Invalid UTF-8 in JSON-RPC request".to_string()))),
    }
}

/// Lightweight stdio JSON-RPC 2.0 MCP server with bounded LRU GPU engine caching.
pub fn run_mcp_stdio() {
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut stdout = io::stdout();
    let mut engine_cache = EngineCache::new();

    while let Ok(Some(line_res)) = read_bounded_line(&mut reader, MAX_MCP_LINE_BYTES) {
        let resp = match line_res {
            Ok(line) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                process_jsonrpc_line(trimmed, &mut engine_cache)
            }
            Err(msg) => Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32700, "message": msg }
            })),
        };
        if let Some(resp) = resp {
            if writeln!(stdout, "{}", resp).is_err() || stdout.flush().is_err() {
                break;
            }
        }
    }
}

pub fn process_jsonrpc_line(trimmed: &str, engine_cache: &mut EngineCache) -> Option<Value> {
    let parsed: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(e) => {
            return Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32700, "message": format!("Parse error: {e}") }
            }));
        }
    };

    if let Some(arr) = parsed.as_array() {
        if arr.is_empty() {
            return Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32600, "message": "Invalid Request: empty batch" }
            }));
        }
        let responses: Vec<Value> = arr
            .iter()
            .filter_map(|item| process_single_jsonrpc(item, engine_cache))
            .collect();
        return if responses.is_empty() {
            None
        } else {
            Some(Value::Array(responses))
        };
    }

    process_single_jsonrpc(&parsed, engine_cache)
}

fn process_single_jsonrpc(req: &Value, engine_cache: &mut EngineCache) -> Option<Value> {
    let obj = match req.as_object() {
        Some(o) => o,
        None => {
            return Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32600, "message": "Invalid Request: expected JSON object" }
            }));
        }
    };

    // Distinguish omitted "id" (JSON-RPC Notification -> never reply) from explicit "id" (including null).
    let has_id = obj.contains_key("id");
    let id_val = obj.get("id").cloned().unwrap_or(Value::Null);

    let method = match obj.get("method").and_then(|m| m.as_str()) {
        Some(m) if !m.is_empty() => m,
        _ => {
            return if has_id {
                Some(json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "error": { "code": -32600, "message": "Invalid Request: missing string 'method'" }
                }))
            } else {
                Some(json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32600, "message": "Invalid Request: missing string 'method'" }
                }))
            };
        }
    };

    if method == "notifications/initialized" || (method.starts_with("notifications/") && !has_id) {
        return None;
    }

    match method {
        "initialize" => {
            if !has_id {
                return None;
            }
            Some(json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": {
                        "name": "oxidereel",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            }))
        }
        "ping" => {
            if !has_id {
                return None;
            }
            Some(json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": {}
            }))
        }
        "tools/list" => {
            if !has_id {
                return None;
            }
            Some(json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": { "tools": tool_definitions() }
            }))
        }
        "tools/call" => {
            let name = req
                .pointer("/params/name")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args = match req.pointer("/params/arguments") {
                Some(v) if !v.is_null() => v.clone(),
                _ => json!({}),
            };

            let res = handle_tool_call(name, &args, engine_cache);
            if !has_id {
                return None;
            }
            match res {
                Ok(out) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "result": {
                        "content": [{ "type": "text", "text": out.to_string() }]
                    }
                })),
                Err(err) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "result": {
                        "isError": true,
                        "content": [{
                            "type": "text",
                            "text": json!({ "ok": false, "error": err }).to_string()
                        }]
                    }
                })),
            }
        }
        other => {
            if !has_id {
                return None;
            }
            Some(json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "error": {
                    "code": -32601,
                    "message": format!("Method not found: {other}")
                }
            }))
        }
    }
}

fn tool_definitions() -> Value {
    let overrides_prop = json!({
        "type": "object",
        "additionalProperties": { "type": "number" },
        "description": "Optional parameter overrides equivalent to CLI --set key=val."
    });
    let fallback_prop = json!({
        "type": "boolean",
        "description": "Use software fallback GPU adapter when true."
    });

    json!([
        {
            "name": "oxidereel_validate",
            "description": "Validate a declarative film.json timeline and report duration, scenes, and frame count.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "film_path": { "type": "string" },
                    "overrides": overrides_prop
                },
                "required": ["film_path"]
            }
        },
        {
            "name": "oxidereel_frame",
            "description": "Render a single preview PNG frame on GPU (~20ms) for visual inspection.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "film_path": { "type": "string" },
                    "frame": { "type": "integer", "minimum": 0 },
                    "out_path": { "type": "string" },
                    "overrides": overrides_prop,
                    "fallback_adapter": fallback_prop
                },
                "required": ["film_path", "frame", "out_path"]
            }
        },
        {
            "name": "oxidereel_render",
            "description": "Render the film.json (or frame range) on GPU and stream directly to FFmpeg MP4 with zero intermediate PNGs.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "film_path": { "type": "string" },
                    "out_path": { "type": "string" },
                    "start_frame": { "type": "integer", "minimum": 0 },
                    "end_frame": { "type": "integer", "minimum": 1 },
                    "encoder": {
                        "type": "string",
                        "enum": ["libx264", "h264_nvenc", "hevc_videotoolbox", "h264_vaapi", "auto"],
                        "description": "Video encoder backend (default: libx264 for deterministic output)."
                    },
                    "overrides": overrides_prop,
                    "fallback_adapter": fallback_prop
                },
                "required": ["film_path", "out_path"]
            }
        },
        {
            "name": "oxidereel_pick",
            "description": "Render an explicit list of frames into frame_XXXX.png files inside out_dir using a cached GPU engine.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "film_path": { "type": "string" },
                    "frames": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 }
                    },
                    "out_dir": { "type": "string" },
                    "overrides": overrides_prop,
                    "fallback_adapter": fallback_prop
                },
                "required": ["film_path", "frames", "out_dir"]
            }
        },
        {
            "name": "oxidereel_contact_sheet",
            "description": "Render a labeled visual contact-sheet grid PNG of sampled or specified frames.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "film_path": { "type": "string" },
                    "out_path": { "type": "string" },
                    "cols": { "type": "integer", "minimum": 1 },
                    "rows": { "type": "integer", "minimum": 1 },
                    "frames": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 }
                    },
                    "thumb_width": { "type": "integer", "minimum": 32 },
                    "overrides": overrides_prop,
                    "fallback_adapter": fallback_prop
                },
                "required": ["film_path", "out_path"]
            }
        },
        {
            "name": "oxidereel_shard",
            "description": "Render a half-open [start_frame, end_frame) video-only MP4 shard for deterministic multi-worker merging.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "film_path": { "type": "string" },
                    "start_frame": { "type": "integer", "minimum": 0 },
                    "end_frame": { "type": "integer", "minimum": 1 },
                    "out_path": { "type": "string" },
                    "encoder": {
                        "type": "string",
                        "enum": ["libx264", "h264_nvenc", "hevc_videotoolbox", "h264_vaapi", "auto"],
                        "description": "Video encoder backend (default: libx264)."
                    },
                    "overrides": overrides_prop,
                    "fallback_adapter": fallback_prop
                },
                "required": ["film_path", "start_frame", "end_frame", "out_path"]
            }
        },
        {
            "name": "oxidereel_merge",
            "description": "Concatenate video MP4 shards via FFmpeg stream copy and optionally mux master audio from film_path.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "shards": {
                        "type": "array",
                        "items": { "type": "string" },
                        "minItems": 1
                    },
                    "out_path": { "type": "string" },
                    "film_path": { "type": "string" },
                    "overrides": overrides_prop
                },
                "required": ["shards", "out_path"]
            }
        },
        {
            "name": "oxidereel_loudness",
            "description": "Measure ITU-R BS.1770-4 integrated LUFS, LRA, and 4x oversampled True Peak dBTP for an audio file or film.json.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input_path": { "type": "string" },
                    "target_lufs": { "type": "number" },
                    "overrides": overrides_prop
                },
                "required": ["input_path"]
            }
        }
    ])
}

fn handle_tool_call(
    name: &str,
    args: &Value,
    engine_cache: &mut EngineCache,
) -> Result<Value, String> {
    if !args.is_object() {
        return Err("Tool arguments must be a JSON object".to_string());
    }

    // Match tool name BEFORE loading film_path so unknown tools fail immediately and clearly.
    match name {
        "oxidereel_validate" => {
            let overrides = parse_overrides_value(args)?;
            let spec = load_spec_with_overrides(args, &overrides)?;
            Ok(json!({
                "ok": true,
                "title": spec.title,
                "resolution": format!("{}x{}", spec.width, spec.height),
                "width": spec.width,
                "height": spec.height,
                "fps": spec.fps,
                "scenes": spec.scenes.len(),
                "duration_sec": spec.total_duration(),
                "total_frames": spec.total_frames(),
                "params": spec.params
            }))
        }
        "oxidereel_frame" => {
            let overrides = parse_overrides_value(args)?;
            let fallback = parse_bool_opt(args, "fallback_adapter")?;
            let frame = parse_u32_req(args, "frame")?;
            let out_path = PathBuf::from(parse_str_req(args, "out_path")?);
            let spec = load_spec_with_overrides(args, &overrides)?;

            ensure_parent_dir(&out_path)?;
            let eng = get_or_init_engine(engine_cache, spec.width, spec.height, fallback)?;
            let gpu = eng.gpu_name().to_string();
            let ms = eng.save_frame_png(&spec, frame, &out_path)?;
            Ok(json!({
                "ok": true,
                "gpu": gpu,
                "frame": frame,
                "elapsed_ms": ms,
                "out_path": out_path
            }))
        }
        "oxidereel_render" => {
            let overrides = parse_overrides_value(args)?;
            let fallback = parse_bool_opt(args, "fallback_adapter")?;
            let out_path = PathBuf::from(parse_str_req(args, "out_path")?);
            let start_opt = parse_u32_opt(args, "start_frame")?;
            let end_opt = parse_u32_opt(args, "end_frame")?;
            let encoder = match args.get("encoder").and_then(|v| v.as_str()) {
                Some(s) => VideoEncoder::parse(s)?,
                None => VideoEncoder::Libx264,
            };
            let spec = load_spec_with_overrides(args, &overrides)?;

            ensure_parent_dir(&out_path)?;
            let eng = get_or_init_engine(engine_cache, spec.width, spec.height, fallback)?;
            let gpu = eng.gpu_name().to_string();
            let (nf, sec) = if start_opt.is_some() || end_opt.is_some() {
                let start = start_opt.unwrap_or(0);
                let end = end_opt.unwrap_or_else(|| spec.total_frames());
                eng.render_mp4_range_with_encoder(&spec, start, end, &out_path, true, encoder)?
            } else {
                eng.render_mp4_with_encoder(&spec, &out_path, encoder)?
            };
            Ok(json!({
                "ok": true,
                "gpu": gpu,
                "encoder": encoder.as_str(),
                "frames": nf,
                "elapsed_sec": sec,
                "fps_achieved": nf as f64 / sec.max(0.001),
                "out_path": out_path
            }))
        }
        "oxidereel_pick" => {
            let overrides = parse_overrides_value(args)?;
            let fallback = parse_bool_opt(args, "fallback_adapter")?;
            let frames = parse_u32_array_req(args, "frames")?;
            let out_dir = PathBuf::from(parse_str_req(args, "out_dir")?);
            let spec = load_spec_with_overrides(args, &overrides)?;

            let eng = get_or_init_engine(engine_cache, spec.width, spec.height, fallback)?;
            let gpu = eng.gpu_name().to_string();
            let t0 = Instant::now();
            let saved = pick_frames_to_dir(eng, &spec, &frames, &out_dir)?;
            let files: Vec<Value> = saved
                .into_iter()
                .map(|(f, path, ms)| {
                    json!({
                        "frame": f,
                        "out_path": path,
                        "elapsed_ms": ms
                    })
                })
                .collect();
            Ok(json!({
                "ok": true,
                "gpu": gpu,
                "out_dir": out_dir,
                "count": files.len(),
                "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                "files": files
            }))
        }
        "oxidereel_contact_sheet" => {
            let overrides = parse_overrides_value(args)?;
            let fallback = parse_bool_opt(args, "fallback_adapter")?;
            let out_path = PathBuf::from(parse_str_req(args, "out_path")?);
            let cols = parse_u32_opt(args, "cols")?.unwrap_or(4);
            let rows = parse_u32_opt(args, "rows")?.unwrap_or(3);
            let thumb_width = parse_u32_opt(args, "thumb_width")?.unwrap_or(480);
            let frames_opt = parse_u32_array_opt(args, "frames")?;
            let spec = load_spec_with_overrides(args, &overrides)?;

            if cols == 0 || rows == 0 {
                return Err("cols and rows must be >= 1".to_string());
            }
            let frames = match frames_opt {
                Some(f) if !f.is_empty() => f,
                Some(_) => return Err("frames array must not be empty".to_string()),
                None => sample_contact_sheet_frames(spec.total_frames(), cols, rows),
            };

            ensure_parent_dir(&out_path)?;
            let eng = get_or_init_engine(engine_cache, spec.width, spec.height, fallback)?;
            let gpu = eng.gpu_name().to_string();
            let ms = eng.render_contact_sheet(&spec, &frames, cols, thumb_width, &out_path)?;
            Ok(json!({
                "ok": true,
                "gpu": gpu,
                "cols": cols,
                "rows": rows,
                "thumb_width": thumb_width,
                "frames": frames,
                "elapsed_ms": ms,
                "out_path": out_path
            }))
        }
        "oxidereel_shard" => {
            let overrides = parse_overrides_value(args)?;
            let fallback = parse_bool_opt(args, "fallback_adapter")?;
            let start_frame = parse_u32_req(args, "start_frame")?;
            let end_frame = parse_u32_req(args, "end_frame")?;
            let out_path = PathBuf::from(parse_str_req(args, "out_path")?);
            let encoder = match args.get("encoder").and_then(|v| v.as_str()) {
                Some(s) => VideoEncoder::parse(s)?,
                None => VideoEncoder::Libx264,
            };
            let spec = load_spec_with_overrides(args, &overrides)?;

            ensure_parent_dir(&out_path)?;
            let eng = get_or_init_engine(engine_cache, spec.width, spec.height, fallback)?;
            let gpu = eng.gpu_name().to_string();
            let (nf, sec) = eng.render_mp4_range_with_encoder(&spec, start_frame, end_frame, &out_path, false, encoder)?;
            Ok(json!({
                "ok": true,
                "gpu": gpu,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "frames": nf,
                "elapsed_sec": sec,
                "out_path": out_path
            }))
        }
        "oxidereel_merge" => {
            let overrides = parse_overrides_value(args)?;
            let shards = parse_str_array_req(args, "shards")?
                .into_iter()
                .map(PathBuf::from)
                .collect::<Vec<_>>();
            let out_path = PathBuf::from(parse_str_req(args, "out_path")?);
            let film_path = parse_str_opt(args, "film_path")?.map(PathBuf::from);
            let summary = merge_shards(&shards, &out_path, film_path.as_deref(), &overrides)?;
            Ok(json!({
                "ok": true,
                "shards": summary.shard_count,
                "has_audio": summary.has_audio,
                "elapsed_sec": summary.elapsed_sec,
                "out_path": out_path
            }))
        }
        "oxidereel_loudness" => {
            let overrides = parse_overrides_value(args)?;
            let input_path = PathBuf::from(parse_str_req(args, "input_path")?);
            let target_lufs = parse_f32_opt(args, "target_lufs")?;
            let report = measure_input_loudness(&input_path, &overrides)?;
            let mut res = json!({
                "ok": true,
                "input_path": input_path,
                "integrated_lufs": report.integrated_lufs,
                "true_peak_dbtp": report.true_peak_dbtp,
                "lra_lu": report.lra_lu,
                "duration_sec": report.duration_sec,
                "sample_rate": report.sample_rate
            });
            if let Some(target) = target_lufs {
                if let Some(obj) = res.as_object_mut() {
                    obj.insert("target_lufs".to_string(), json!(target));
                    obj.insert(
                        "gain_adjustment_db".to_string(),
                        json!(target - report.integrated_lufs),
                    );
                }
            }
            Ok(res)
        }
        _ => Err(format!("unknown tool: {name}")),
    }
}

fn get_or_init_engine(
    cache: &mut EngineCache,
    width: u32,
    height: u32,
    force_fallback: bool,
) -> Result<&mut GpuEngine, String> {
    cache.get_or_init(width, height, force_fallback)
}

fn load_spec_with_overrides(
    args: &Value,
    overrides: &[(String, f32)],
) -> Result<FilmSpec, String> {
    let film_path = PathBuf::from(parse_str_req(args, "film_path")?);
    let mut spec = FilmSpec::load(&film_path)?;
    spec.apply_overrides(overrides);
    Ok(spec)
}

fn parse_str_req<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("missing or invalid string argument '{key}'"))
}

fn parse_str_opt<'a>(args: &'a Value, key: &str) -> Result<Option<&'a str>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_str()
            .map(Some)
            .ok_or_else(|| format!("argument '{key}' must be a string")),
    }
}

fn parse_bool_opt(args: &Value, key: &str) -> Result<bool, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("argument '{key}' must be a boolean")),
    }
}

fn parse_u32_req(args: &Value, key: &str) -> Result<u32, String> {
    match args.get(key) {
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| format!("argument '{key}' must be a non-negative integer")),
        None => Err(format!("missing required integer argument '{key}'")),
    }
}

fn parse_u32_opt(args: &Value, key: &str) -> Result<Option<u32>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| format!("argument '{key}' must be a non-negative integer")),
    }
}

fn parse_f32_opt(args: &Value, key: &str) -> Result<Option<f32>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let num = v
                .as_f64()
                .ok_or_else(|| format!("argument '{key}' must be a finite number"))?
                as f32;
            if !num.is_finite() {
                return Err(format!("argument '{key}' must be finite"));
            }
            Ok(Some(num))
        }
    }
}

fn parse_u32_array_req(args: &Value, key: &str) -> Result<Vec<u32>, String> {
    match args.get(key) {
        Some(Value::Array(arr)) => parse_u32_elements(arr, key),
        _ => Err(format!("missing or invalid integer array '{key}'")),
    }
}

fn parse_u32_array_opt(args: &Value, key: &str) -> Result<Option<Vec<u32>>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) => Ok(Some(parse_u32_elements(arr, key)?)),
        _ => Err(format!("argument '{key}' must be an integer array")),
    }
}

fn parse_u32_elements(arr: &[Value], key: &str) -> Result<Vec<u32>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let val = item
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| format!("elements of '{key}' must be non-negative integers"))?;
        out.push(val);
    }
    Ok(out)
}

fn parse_str_array_req(args: &Value, key: &str) -> Result<Vec<String>, String> {
    let Some(arr) = args.get(key).and_then(|v| v.as_array()) else {
        return Err(format!("missing or invalid string array '{key}'"));
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| format!("elements of '{key}' must be non-empty strings"))?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn parse_overrides_value(args: &Value) -> Result<Vec<(String, f32)>, String> {
    let Some(ov) = args.get("overrides") else {
        return Ok(Vec::new());
    };
    if ov.is_null() {
        return Ok(Vec::new());
    }
    let Some(map) = ov.as_object() else {
        return Err("'overrides' must be a JSON object mapping string keys to numbers".to_string());
    };
    let mut out = Vec::with_capacity(map.len());
    for (k, v) in map {
        let num = v
            .as_f64()
            .ok_or_else(|| format!("override '{k}' must be a finite number"))?
            as f32;
        if !num.is_finite() {
            return Err(format!("override '{k}' must be finite"));
        }
        out.push((k.clone(), num));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jsonrpc_unknown_method_with_id_returns_minus_32601_and_notification_is_silent() {
        let mut cache = EngineCache::new();

        let notif = process_jsonrpc_line(
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            &mut cache,
        );
        assert!(notif.is_none());

        let unknown = process_jsonrpc_line(
            r#"{"jsonrpc":"2.0","id":42,"method":"bogus/method"}"#,
            &mut cache,
        )
        .expect("unknown method with id must reply");
        assert_eq!(unknown["id"], 42);
        assert_eq!(unknown["error"]["code"], -32601);
    }

    #[test]
    fn unknown_tool_and_missing_film_path_set_is_error_true() {
        let mut cache = EngineCache::new();

        let unknown_tool = process_jsonrpc_line(
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"does_not_exist","arguments":{}}}"#,
            &mut cache,
        )
        .expect("tool error response");
        assert_eq!(unknown_tool["result"]["isError"], true);
        let txt = unknown_tool["result"]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert!(txt.contains("unknown tool"));

        let missing_film = process_jsonrpc_line(
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"oxidereel_validate","arguments":{}}}"#,
            &mut cache,
        )
        .expect("missing film_path error response");
        assert_eq!(missing_film["result"]["isError"], true);
    }

    #[test]
    fn contact_sheet_sampling_spans_timeline_evenly() {
        assert_eq!(sample_contact_sheet_frames(100, 1, 1), vec![0]);
        assert_eq!(sample_contact_sheet_frames(5, 4, 3), vec![0, 1, 2, 3, 4]);
        let s = sample_contact_sheet_frames(369, 4, 3);
        assert_eq!(s.len(), 12);
        assert_eq!(s[0], 0);
        assert_eq!(*s.last().unwrap(), 368);
    }

    #[test]
    fn jsonrpc_parse_error_notifications_and_batch_compliance() {
        let mut cache = EngineCache::with_capacity(2);

        // Malformed JSON -> -32700 Parse error
        let bad = process_jsonrpc_line("{not valid json", &mut cache)
            .expect("parse error must return -32700");
        assert_eq!(bad["error"]["code"], -32700);

        // Omitted id on tools/list or initialize is a Notification -> no reply
        assert!(
            process_jsonrpc_line(r#"{"jsonrpc":"2.0","method":"tools/list"}"#, &mut cache)
                .is_none()
        );
        assert!(
            process_jsonrpc_line(r#"{"jsonrpc":"2.0","method":"initialize"}"#, &mut cache)
                .is_none()
        );

        // Batch request returns array of responses only for items with id
        let batch = process_jsonrpc_line(
            r#"[{"jsonrpc":"2.0","id":1,"method":"ping"},{"jsonrpc":"2.0","method":"notifications/initialized"},{"jsonrpc":"2.0","id":2,"method":"bogus"}]"#,
            &mut cache,
        )
        .expect("batch response");
        let arr = batch.as_array().expect("batch array");
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["id"], 1);
        assert_eq!(arr[1]["id"], 2);
        assert_eq!(arr[1]["error"]["code"], -32601);

        // Explicit arguments: null must not crash tool call
        let null_args = process_jsonrpc_line(
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"oxidereel_validate","arguments":null}}"#,
            &mut cache,
        )
        .expect("null arguments response");
        assert_eq!(null_args["result"]["isError"], true);
    }

    #[test]
    fn ensure_parent_dir_accepts_bare_names_and_reports_parent_file() {
        ensure_parent_dir(Path::new("frame.png")).unwrap();
        let seq = TEMP_CONCAT_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("oxidereel_parent_file_{pid}_{seq}"));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        file.write_all(b"original").unwrap();
        drop(file);
        let _guard = TempFileGuard::from_path(path.clone());
        let err = ensure_parent_dir(&path.join("frame.png")).unwrap_err();
        assert!(err.contains("Failed to create directory"));
        assert_eq!(fs::read(&path).unwrap(), b"original");
    }

    #[test]
    fn merge_shards_rejects_corrupted_and_inplace_overwrite() {
        let tmp = std::env::temp_dir().join(format!("oxidereel_merge_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let bad_shard = tmp.join("corrupted.mp4");
        fs::write(&bad_shard, b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00").unwrap();
        let out_mp4 = tmp.join("merged.mp4");

        // Corrupted shard must return Err, never silent exit 0.
        let err = merge_shards(std::slice::from_ref(&bad_shard), &out_mp4, None, &[])
            .expect_err("corrupted shard must fail");
        assert!(err.contains("Corrupted") || err.contains("unreadable") || err.contains("video"));
        assert!(!out_mp4.exists());

        // In-place overwrite must be rejected before probing/truncation.
        let inplace_err = merge_shards(std::slice::from_ref(&bad_shard), &bad_shard, None, &[])
            .expect_err("in-place overwrite must fail");
        assert!(inplace_err.contains("overwrite input shard"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn merge_shards_preserves_single_unmodified_audio_track() {
        let tmp = std::env::temp_dir().join(format!(
            "oxidereel_merge_single_track_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let shard_mp4 = tmp.join("shard_0.mp4");
        let ffmpeg_ok = Command::new("ffmpeg")
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=0x102030:s=64x64:r=30:d=0.2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&shard_mp4)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !ffmpeg_ok {
            let _ = fs::remove_dir_all(&tmp);
            return;
        }

        // Write a 0.25s 440 Hz stereo WAV referenced only via modern `audio_tracks`.
        let wav_path = tmp.join("bgm.wav");
        let frames = (audio::SAMPLE_RATE / 4) as usize;
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f32 / audio::SAMPLE_RATE as f32;
            let v = 0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
            samples.push(v);
            samples.push(v);
        }
        audio::write_wav_f32(&wav_path, &samples, audio::SAMPLE_RATE).unwrap();

        let film_path = tmp.join("film.json");
        fs::write(
            &film_path,
            r#"{
                "title": "Single Track Merge Test",
                "width": 64,
                "height": 64,
                "fps": 30,
                "audio_tracks": [{ "path": "bgm.wav" }],
                "scenes": [{ "id": "s0", "duration": 0.2, "shader": "bg_pulse" }]
            }"#,
        )
        .unwrap();

        let merged_mp4 = tmp.join("merged.mp4");
        let summary = merge_shards(
            std::slice::from_ref(&shard_mp4),
            &merged_mp4,
            Some(&film_path),
            &[],
        )
        .expect("merge_shards must succeed with single audio_track");
        assert!(
            summary.has_audio,
            "single unmodified audio_tracks entry must not be silently dropped during merge"
        );

        let probe = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
            ])
            .arg(&merged_mp4)
            .output()
            .expect("ffprobe audio check");
        assert!(probe.status.success());
        assert_eq!(String::from_utf8_lossy(&probe.stdout).trim(), "audio");

        let _ = fs::remove_dir_all(&tmp);
    }
}
