//! Stdio JSON-RPC 2.0 MCP server and shared batch/shard/merge helpers.

use crate::audio::{self, LoudnessReport, TempFileGuard};
use crate::engine::GpuEngine;
use crate::timeline::FilmSpec;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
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
    for shard in shards {
        if !shard.exists() {
            return Err(format!("Shard file not found: {}", shard.display()));
        }
    }

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create output directory '{}': {e}", parent.display()))?;
    }

    let t0 = Instant::now();
    let cwd = std::env::current_dir()
        .map_err(|e| format!("Failed to resolve current directory: {e}"))?;

    let mut concat_body = String::new();
    for shard in shards {
        let abs = if shard.is_absolute() {
            shard.to_path_buf()
        } else {
            cwd.join(shard)
        };
        let normalized = fs::canonicalize(&abs).unwrap_or(abs);
        let raw = normalized.to_string_lossy();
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
    fs::write(&list_path, concat_body.as_bytes())
        .map_err(|e| format!("Failed to write FFmpeg concat list '{}': {e}", list_path.display()))?;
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
        } else if let Some(ref rel_audio) = spec.audio {
            let resolved = spec.resolve_path(rel_audio);
            if !resolved.exists() {
                return Err(format!("Audio file not found: {}", resolved.display()));
            }
            audio_input_path = Some(resolved);
        }
    }

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-f", "concat", "-safe", "0", "-i"])
        .arg(&list_path);
    if let Some(ref a_path) = audio_input_path {
        cmd.arg("-i").arg(a_path);
        cmd.args([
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
        cmd.args(["-c", "copy", "-movflags", "+faststart"]);
    }
    cmd.arg(out_path).stdin(Stdio::null()).stdout(Stdio::null());

    audio::run_ffmpeg_with_stderr_tail(&mut cmd, "merge shards")?;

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

pub type EngineCache = HashMap<(u32, u32, bool), GpuEngine>;

/// Lightweight stdio JSON-RPC 2.0 MCP server with persistent GPU engine caching.
pub fn run_mcp_stdio() {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut engine_cache: EngineCache = HashMap::new();

    for line in stdin.lock().lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(resp) = process_jsonrpc_line(trimmed, &mut engine_cache) {
            let _ = writeln!(stdout, "{}", resp);
            let _ = stdout.flush();
        }
    }
}

pub fn process_jsonrpc_line(trimmed: &str, engine_cache: &mut EngineCache) -> Option<Value> {
    let req: Value = serde_json::from_str(trimmed).ok()?;
    let id_opt = req.get("id").filter(|v| !v.is_null()).cloned();
    let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");

    match method {
        "initialize" => {
            let id = id_opt.unwrap_or(Value::Null);
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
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
        "ping" => id_opt.map(|id| {
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {}
            })
        }),
        "notifications/initialized" => None,
        m if m.starts_with("notifications/") && id_opt.is_none() => None,
        "tools/list" => {
            let id = id_opt.unwrap_or(Value::Null);
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tool_definitions() }
            }))
        }
        "tools/call" => {
            let id = id_opt.unwrap_or(Value::Null);
            let name = req
                .pointer("/params/name")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args = req
                .pointer("/params/arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));

            match handle_tool_call(name, &args, engine_cache) {
                Ok(out) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{ "type": "text", "text": out.to_string() }]
                    }
                })),
                Err(err) => Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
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
        other => id_opt.map(|id| {
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": {
                    "code": -32601,
                    "message": format!("Method not found: {other}")
                }
            })
        }),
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
            let spec = load_spec_with_overrides(args, &overrides)?;

            let eng = get_or_init_engine(engine_cache, spec.width, spec.height, fallback)?;
            let gpu = eng.gpu_name().to_string();
            let (nf, sec) = if start_opt.is_some() || end_opt.is_some() {
                let start = start_opt.unwrap_or(0);
                let end = end_opt.unwrap_or_else(|| spec.total_frames());
                eng.render_mp4_range(&spec, start, end, &out_path, true)?
            } else {
                eng.render_mp4(&spec, &out_path)?
            };
            Ok(json!({
                "ok": true,
                "gpu": gpu,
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
            let spec = load_spec_with_overrides(args, &overrides)?;

            let eng = get_or_init_engine(engine_cache, spec.width, spec.height, fallback)?;
            let gpu = eng.gpu_name().to_string();
            let (nf, sec) = eng.render_mp4_range(&spec, start_frame, end_frame, &out_path, false)?;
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
    let key = (width, height, force_fallback);
    if let std::collections::hash_map::Entry::Vacant(e) = cache.entry(key) {
        let eng = GpuEngine::new_with_options(width, height, force_fallback)?;
        e.insert(eng);
    }
    Ok(cache.get_mut(&key).expect("engine inserted into cache"))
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
}
