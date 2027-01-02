use oxidereel::{
    engine::{GpuEngine, VideoEncoder},
    mcp,
    preview::{self, PreviewServerConfig},
    timeline::FilmSpec,
};
use serde_json::json;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process;

fn usage_lines() -> &'static [&'static str] {
    &[
        "  oxidereel frame <film.json> <frame_idx> -o <out.png> [--set k=v] [--fallback-adapter]",
        "  oxidereel frame <film.json> --pick 0,45,90 -o <out_dir> [--set k=v] [--fallback-adapter]",
        "  oxidereel pick <film.json> --frames 0,45,90 -o <out_dir> [--set k=v] [--fallback-adapter]",
        "  oxidereel contact-sheet <film.json> -o <sheet.png> [--cols 4] [--rows 3] [--frames 0,30,...] [--thumb-width 480] [--set k=v] [--fallback-adapter]",
        "  oxidereel render <film.json> -o <out.mp4> [--start-frame N] [--end-frame M] [--set k=v] [--fallback-adapter]",
        "  oxidereel shard <film.json> --start-frame N --end-frame M -o <shard.mp4> [--set k=v] [--fallback-adapter]",
        "  oxidereel merge <shard1.mp4> <shard2.mp4> ... -o <final.mp4> [--film <film.json>] [--set k=v]",
        "  oxidereel preview <film.json> [--host 127.0.0.1] [--port 7878] [--fallback-adapter]",
        "  oxidereel loudness <audio_or_film> [--target-lufs -14.0] [--set k=v]",
        "  oxidereel mcp",
    ]
}

fn write_usage(out: &mut dyn Write) {
    let _ = writeln!(
        out,
        "OxideReel v{} - Headless Rust + wgpu GPU Video Engine",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(out, "Usage:");
    for line in usage_lines() {
        let _ = writeln!(out, "{line}");
    }
}

fn print_usage() {
    write_usage(&mut io::stderr());
}

fn write_subcommand_usage(out: &mut dyn Write, subcommand: &str) {
    let prefix = format!("  oxidereel {subcommand}");
    let _ = writeln!(out, "Usage:");
    for line in usage_lines() {
        if line
            .strip_prefix(prefix.as_str())
            .is_some_and(|rest| rest.is_empty() || rest.starts_with(' '))
        {
            let _ = writeln!(out, "{line}");
        }
    }
}

fn next_flag_value<'a>(args: &'a [String], idx: usize, flag: &str) -> Result<&'a str, String> {
    if idx + 1 >= args.len() {
        return Err(format!("Flag '{flag}' requires a value"));
    }
    let val = args[idx + 1].as_str();
    if val.is_empty() {
        return Err(format!("Flag '{flag}' value must not be empty"));
    }
    Ok(val)
}

fn parse_set_kv(raw: &str) -> Result<(String, f32), String> {
    let (k, v) = raw
        .split_once('=')
        .ok_or_else(|| format!("Invalid --set argument '{raw}': expected key=value"))?;
    let key = k.trim();
    if key.is_empty() {
        return Err(format!("Invalid --set argument '{raw}': key is empty"));
    }
    let num: f32 = v
        .trim()
        .parse()
        .map_err(|_| format!("Invalid --set numeric value '{v}' for key '{key}'"))?;
    if !num.is_finite() {
        return Err(format!("Non-finite --set value for key '{key}'"));
    }
    Ok((key.to_string(), num))
}

fn parse_frame_list(raw: &str) -> Result<Vec<u32>, String> {
    let mut frames = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            return Err(format!("Invalid frame list '{raw}': empty frame entry"));
        }
        let f: u32 = trimmed
            .parse()
            .map_err(|_| format!("Invalid frame index '{trimmed}' in frame list"))?;
        frames.push(f);
    }
    if frames.is_empty() {
        return Err("Frame list must contain at least one frame index".to_string());
    }
    Ok(frames)
}

fn parse_u32_flag(val: &str, flag: &str) -> Result<u32, String> {
    val.parse::<u32>()
        .map_err(|_| format!("Invalid integer for '{flag}': '{val}'"))
}

fn parse_f32_flag(val: &str, flag: &str) -> Result<f32, String> {
    let num = val
        .parse::<f32>()
        .map_err(|_| format!("Invalid number for '{flag}': '{val}'"))?;
    if !num.is_finite() {
        return Err(format!("Non-finite number for '{flag}': '{val}'"));
    }
    Ok(num)
}

fn ensure_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create directory '{}': {e}", parent.display()))?;
    }
    Ok(())
}

fn run_cli(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        print_usage();
        return Err("No subcommand provided".to_string());
    }

    match args[1].as_str() {
        "--version" | "-V" => {
            println!("oxidereel {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        "--help" | "-h" | "help" => {
            write_usage(&mut io::stdout());
            return Ok(());
        }
        _ => {}
    }

    let known = matches!(
        args[1].as_str(),
        "mcp"
            | "frame"
            | "pick"
            | "contact-sheet"
            | "render"
            | "shard"
            | "merge"
            | "preview"
            | "loudness"
    );
    if !known {
        print_usage();
        return Err(format!("Unknown subcommand '{}'", args[1]));
    }

    let sub_args = &args[2..];
    if sub_args.iter().any(|arg| arg == "--help" || arg == "-h") {
        write_subcommand_usage(&mut io::stdout(), &args[1]);
        return Ok(());
    }

    match args[1].as_str() {
        "mcp" => {
            if let Some(token) = sub_args.first() {
                if token.starts_with('-') {
                    return Err(format!("Unknown flag '{token}' in 'mcp' command"));
                }
                return Err(format!("Unexpected argument '{token}' in 'mcp' command"));
            }
            mcp::run_mcp_stdio();
            Ok(())
        }
        "frame" => cmd_frame(sub_args),
        "pick" => cmd_pick(sub_args),
        "contact-sheet" => cmd_contact_sheet(sub_args),
        "render" => cmd_render(sub_args),
        "shard" => cmd_shard(sub_args),
        "merge" => cmd_merge(sub_args),
        "preview" => cmd_preview(sub_args),
        "loudness" => cmd_loudness(sub_args),
        _ => unreachable!("known subcommand checked above"),
    }
}

fn cmd_frame(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("Usage: oxidereel frame <film.json> <frame_idx> -o <out.png>".to_string());
    }
    let film_path = PathBuf::from(&args[0]);
    let mut frame_idx_opt: Option<u32> = None;
    let mut pick_frames: Option<Vec<u32>> = None;
    let mut out_path_opt: Option<PathBuf> = None;
    let mut overrides = Vec::new();
    let mut fallback_adapter = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => {
                let val = next_flag_value(args, i, &args[i])?;
                out_path_opt = Some(PathBuf::from(val));
                i += 2;
            }
            "--set" => {
                let val = next_flag_value(args, i, "--set")?;
                overrides.push(parse_set_kv(val)?);
                i += 2;
            }
            "--pick" => {
                let val = next_flag_value(args, i, "--pick")?;
                pick_frames = Some(parse_frame_list(val)?);
                i += 2;
            }
            "--fallback-adapter" => {
                fallback_adapter = true;
                i += 1;
            }
            token if token.starts_with('-') => {
                return Err(format!("Unknown flag '{token}' in 'frame' command"));
            }
            positional => {
                if frame_idx_opt.is_none() && pick_frames.is_none() {
                    let parsed: u32 = positional
                        .parse()
                        .map_err(|_| format!("frame_idx must be a non-negative integer, got '{positional}'"))?;
                    frame_idx_opt = Some(parsed);
                    i += 1;
                } else {
                    return Err(format!("Unexpected positional argument '{positional}'"));
                }
            }
        }
    }

    let mut spec = FilmSpec::load(&film_path)?;
    spec.apply_overrides(&overrides);
    let mut eng = GpuEngine::new_with_options(spec.width, spec.height, fallback_adapter)?;

    if let Some(frames) = pick_frames {
        let out_dir = out_path_opt.unwrap_or_else(|| PathBuf::from("frames"));
        let saved = mcp::pick_frames_to_dir(&mut eng, &spec, &frames, &out_dir)?;
        println!(
            "[OxideReel] GPU: {} | Picked {} frames -> {}",
            eng.gpu_name(),
            saved.len(),
            out_dir.display()
        );
        return Ok(());
    }

    let frame_idx = frame_idx_opt.ok_or_else(|| {
        "Missing frame_idx (provide an integer frame index or --pick 0,45,...)".to_string()
    })?;
    let out_path = out_path_opt.unwrap_or_else(|| PathBuf::from("preview.png"));
    ensure_parent_dir(&out_path)?;

    let ms = eng.save_frame_png(&spec, frame_idx, &out_path)?;
    println!(
        "[OxideReel] GPU: {} | Frame #{} ({}x{}) rendered in {:.2} ms -> {}",
        eng.gpu_name(),
        frame_idx,
        spec.width,
        spec.height,
        ms,
        out_path.display()
    );
    Ok(())
}

fn cmd_pick(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "Usage: oxidereel pick <film.json> --frames 0,45,90 -o <out_dir>".to_string(),
        );
    }
    let film_path = PathBuf::from(&args[0]);
    let mut frames_opt: Option<Vec<u32>> = None;
    let mut out_dir = PathBuf::from("frames");
    let mut overrides = Vec::new();
    let mut fallback_adapter = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" | "--pick" => {
                let val = next_flag_value(args, i, &args[i])?;
                frames_opt = Some(parse_frame_list(val)?);
                i += 2;
            }
            "-o" | "--out" => {
                let val = next_flag_value(args, i, &args[i])?;
                out_dir = PathBuf::from(val);
                i += 2;
            }
            "--set" => {
                let val = next_flag_value(args, i, "--set")?;
                overrides.push(parse_set_kv(val)?);
                i += 2;
            }
            "--fallback-adapter" => {
                fallback_adapter = true;
                i += 1;
            }
            token => {
                return Err(format!("Unexpected argument '{token}' in 'pick' command"));
            }
        }
    }

    let frames = frames_opt
        .ok_or_else(|| "Missing required '--frames' list in 'pick' command".to_string())?;
    let mut spec = FilmSpec::load(&film_path)?;
    spec.apply_overrides(&overrides);
    let mut eng = GpuEngine::new_with_options(spec.width, spec.height, fallback_adapter)?;
    let saved = mcp::pick_frames_to_dir(&mut eng, &spec, &frames, &out_dir)?;
    println!(
        "[OxideReel] GPU: {} | Picked {} frames -> {}",
        eng.gpu_name(),
        saved.len(),
        out_dir.display()
    );
    Ok(())
}

fn cmd_contact_sheet(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("Usage: oxidereel contact-sheet <film.json> -o <sheet.png>".to_string());
    }
    let film_path = PathBuf::from(&args[0]);
    let mut out_path = PathBuf::from("contact_sheet.png");
    let mut cols: u32 = 4;
    let mut rows: u32 = 3;
    let mut thumb_width: u32 = 480;
    let mut explicit_frames: Option<Vec<u32>> = None;
    let mut overrides = Vec::new();
    let mut fallback_adapter = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => {
                let val = next_flag_value(args, i, &args[i])?;
                out_path = PathBuf::from(val);
                i += 2;
            }
            "--cols" => {
                let val = next_flag_value(args, i, "--cols")?;
                cols = parse_u32_flag(val, "--cols")?;
                i += 2;
            }
            "--rows" => {
                let val = next_flag_value(args, i, "--rows")?;
                rows = parse_u32_flag(val, "--rows")?;
                i += 2;
            }
            "--thumb-width" => {
                let val = next_flag_value(args, i, "--thumb-width")?;
                thumb_width = parse_u32_flag(val, "--thumb-width")?;
                i += 2;
            }
            "--frames" => {
                let val = next_flag_value(args, i, "--frames")?;
                explicit_frames = Some(parse_frame_list(val)?);
                i += 2;
            }
            "--set" => {
                let val = next_flag_value(args, i, "--set")?;
                overrides.push(parse_set_kv(val)?);
                i += 2;
            }
            "--fallback-adapter" => {
                fallback_adapter = true;
                i += 1;
            }
            token => {
                return Err(format!(
                    "Unexpected argument '{token}' in 'contact-sheet' command"
                ));
            }
        }
    }

    if cols == 0 || rows == 0 {
        return Err("--cols and --rows must be >= 1".to_string());
    }

    let mut spec = FilmSpec::load(&film_path)?;
    spec.apply_overrides(&overrides);
    let frames = match explicit_frames {
        Some(f) => f,
        None => mcp::sample_contact_sheet_frames(spec.total_frames(), cols, rows),
    };

    ensure_parent_dir(&out_path)?;
    let mut eng = GpuEngine::new_with_options(spec.width, spec.height, fallback_adapter)?;
    let ms = eng.render_contact_sheet(&spec, &frames, cols, thumb_width, &out_path)?;
    println!(
        "[OxideReel] GPU: {} | Contact sheet ({} frames, {} cols) rendered in {:.2} ms -> {}",
        eng.gpu_name(),
        frames.len(),
        cols,
        ms,
        out_path.display()
    );
    Ok(())
}

fn cmd_render(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("Usage: oxidereel render <film.json> -o <out.mp4>".to_string());
    }
    let film_path = PathBuf::from(&args[0]);
    let mut out_path = PathBuf::from("output.mp4");
    let mut start_frame: Option<u32> = None;
    let mut end_frame: Option<u32> = None;
    let mut encoder = VideoEncoder::Libx264;
    let mut overrides = Vec::new();
    let mut fallback_adapter = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => {
                let val = next_flag_value(args, i, &args[i])?;
                out_path = PathBuf::from(val);
                i += 2;
            }
            "--start-frame" => {
                let val = next_flag_value(args, i, "--start-frame")?;
                start_frame = Some(parse_u32_flag(val, "--start-frame")?);
                i += 2;
            }
            "--end-frame" => {
                let val = next_flag_value(args, i, "--end-frame")?;
                end_frame = Some(parse_u32_flag(val, "--end-frame")?);
                i += 2;
            }
            "--encoder" => {
                let val = next_flag_value(args, i, "--encoder")?;
                encoder = VideoEncoder::parse(val)?;
                i += 2;
            }
            "--set" => {
                let val = next_flag_value(args, i, "--set")?;
                overrides.push(parse_set_kv(val)?);
                i += 2;
            }
            "--fallback-adapter" => {
                fallback_adapter = true;
                i += 1;
            }
            token => {
                return Err(format!("Unexpected argument '{token}' in 'render' command"));
            }
        }
    }

    let mut spec = FilmSpec::load(&film_path)?;
    spec.apply_overrides(&overrides);
    ensure_parent_dir(&out_path)?;

    let mut eng = GpuEngine::new_with_options(spec.width, spec.height, fallback_adapter)?;
    println!(
        "[OxideReel] GPU: {} | Rendering '{}' ({}x{} @ {}fps, {} frames, encoder={})...",
        eng.gpu_name(),
        spec.title,
        spec.width,
        spec.height,
        spec.fps,
        spec.total_frames(),
        encoder.as_str()
    );

    let (nf, sec) = if start_frame.is_some() || end_frame.is_some() {
        let start = start_frame.unwrap_or(0);
        let end = end_frame.unwrap_or_else(|| spec.total_frames());
        eng.render_mp4_range_with_encoder(&spec, start, end, &out_path, true, encoder)?
    } else {
        eng.render_mp4_with_encoder(&spec, &out_path, encoder)?
    };
    println!(
        "[DONE] Streamed {} frames to {} in {:.2}s ({:.1} fps, zero intermediate PNGs)",
        nf,
        out_path.display(),
        sec,
        nf as f64 / sec.max(0.001)
    );
    Ok(())
}

fn cmd_shard(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "Usage: oxidereel shard <film.json> --start-frame N --end-frame M -o <shard.mp4>"
                .to_string(),
        );
    }
    let film_path = PathBuf::from(&args[0]);
    let mut start_frame: Option<u32> = None;
    let mut end_frame: Option<u32> = None;
    let mut out_path = PathBuf::from("shard.mp4");
    let mut encoder = VideoEncoder::Libx264;
    let mut overrides = Vec::new();
    let mut fallback_adapter = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--start-frame" => {
                let val = next_flag_value(args, i, "--start-frame")?;
                start_frame = Some(parse_u32_flag(val, "--start-frame")?);
                i += 2;
            }
            "--end-frame" => {
                let val = next_flag_value(args, i, "--end-frame")?;
                end_frame = Some(parse_u32_flag(val, "--end-frame")?);
                i += 2;
            }
            "-o" | "--out" => {
                let val = next_flag_value(args, i, &args[i])?;
                out_path = PathBuf::from(val);
                i += 2;
            }
            "--encoder" => {
                let val = next_flag_value(args, i, "--encoder")?;
                encoder = VideoEncoder::parse(val)?;
                i += 2;
            }
            "--set" => {
                let val = next_flag_value(args, i, "--set")?;
                overrides.push(parse_set_kv(val)?);
                i += 2;
            }
            "--fallback-adapter" => {
                fallback_adapter = true;
                i += 1;
            }
            token => {
                return Err(format!("Unexpected argument '{token}' in 'shard' command"));
            }
        }
    }

    let start = start_frame.ok_or_else(|| "Missing required '--start-frame' in 'shard'".to_string())?;
    let end = end_frame.ok_or_else(|| "Missing required '--end-frame' in 'shard'".to_string())?;

    let mut spec = FilmSpec::load(&film_path)?;
    spec.apply_overrides(&overrides);
    let total_frames = spec.total_frames();
    if start >= end || end > total_frames {
        return Err(format!(
            "Invalid shard frame range [{}..{}) for film with {} total frames",
            start, end, total_frames
        ));
    }

    ensure_parent_dir(&out_path)?;
    let mut eng = GpuEngine::new_with_options(spec.width, spec.height, fallback_adapter)?;
    let (nf, sec) = eng.render_mp4_range_with_encoder(&spec, start, end, &out_path, false, encoder)?;
    println!(
        "[DONE] Shard [{}..{}) streamed {} frames to {} in {:.2}s",
        start,
        end,
        nf,
        out_path.display(),
        sec
    );
    Ok(())
}

fn cmd_merge(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "Usage: oxidereel merge <shard1.mp4> <shard2.mp4> ... -o <final.mp4> [--film <film.json>]"
                .to_string(),
        );
    }

    let mut shards = Vec::new();
    let mut out_path = PathBuf::from("merged.mp4");
    let mut film_path: Option<PathBuf> = None;
    let mut overrides = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => {
                let val = next_flag_value(args, i, &args[i])?;
                out_path = PathBuf::from(val);
                i += 2;
            }
            "--film" => {
                let val = next_flag_value(args, i, "--film")?;
                film_path = Some(PathBuf::from(val));
                i += 2;
            }
            "--set" => {
                let val = next_flag_value(args, i, "--set")?;
                overrides.push(parse_set_kv(val)?);
                i += 2;
            }
            token if token.starts_with('-') => {
                return Err(format!("Unknown flag '{token}' in 'merge' command"));
            }
            shard_arg => {
                shards.push(PathBuf::from(shard_arg));
                i += 1;
            }
        }
    }

    let summary = mcp::merge_shards(&shards, &out_path, film_path.as_deref(), &overrides)?;
    println!(
        "[DONE] Merged {} shards into {} in {:.2}s (audio={})",
        summary.shard_count,
        out_path.display(),
        summary.elapsed_sec,
        summary.has_audio
    );
    Ok(())
}

fn cmd_preview(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "Usage: oxidereel preview <film.json> [--host 127.0.0.1] [--port 7878]".to_string(),
        );
    }

    let film_path = PathBuf::from(&args[0]);
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 7878;
    let mut force_fallback = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => {
                host = next_flag_value(args, i, "--host")?.to_string();
                i += 2;
            }
            "--port" => {
                let val = next_flag_value(args, i, "--port")?;
                port = val
                    .parse::<u16>()
                    .map_err(|_| format!("Invalid port number '{val}'"))?;
                i += 2;
            }
            "--fallback-adapter" => {
                force_fallback = true;
                i += 1;
            }
            token => {
                return Err(format!("Unexpected argument '{token}' in 'preview' command"));
            }
        }
    }

    preview::run_preview_server(PreviewServerConfig {
        host,
        port,
        film_path,
        force_fallback,
    })
}

fn cmd_loudness(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("Usage: oxidereel loudness <audio_or_film> [--target-lufs -14.0]".to_string());
    }
    let input_path = PathBuf::from(&args[0]);
    let mut target_lufs: Option<f32> = None;
    let mut overrides = Vec::new();

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--target-lufs" => {
                let val = next_flag_value(args, i, "--target-lufs")?;
                target_lufs = Some(parse_f32_flag(val, "--target-lufs")?);
                i += 2;
            }
            "--set" => {
                let val = next_flag_value(args, i, "--set")?;
                overrides.push(parse_set_kv(val)?);
                i += 2;
            }
            token => {
                return Err(format!("Unexpected argument '{token}' in 'loudness' command"));
            }
        }
    }

    let report = mcp::measure_input_loudness(&input_path, &overrides)?;
    let mut payload = json!({
        "ok": true,
        "input_path": input_path,
        "integrated_lufs": report.integrated_lufs,
        "true_peak_dbtp": report.true_peak_dbtp,
        "lra_lu": report.lra_lu,
        "duration_sec": report.duration_sec,
        "sample_rate": report.sample_rate
    });
    if let Some(target) = target_lufs {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("target_lufs".to_string(), json!(target));
            obj.insert(
                "gain_adjustment_db".to_string(),
                json!(target - report.integrated_lufs),
            );
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string())
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Err(err) = run_cli(&args) {
        eprintln!("[ERROR] {err}");
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parsers_reject_malformed_and_dangling_args() {
        assert!(parse_set_kv("speed=1.5").is_ok());
        assert!(parse_set_kv("missing_equals").is_err());
        assert!(parse_set_kv("=1.0").is_err());
        assert!(parse_set_kv("speed=abc").is_err());
        assert!(parse_set_kv("speed=NaN").is_err());

        let dangling_out = vec![
            "oxidereel".to_string(),
            "frame".to_string(),
            "film.json".to_string(),
            "0".to_string(),
            "-o".to_string(),
        ];
        assert!(run_cli(&dangling_out).is_err());

        let bad_frame = vec![
            "oxidereel".to_string(),
            "frame".to_string(),
            "film.json".to_string(),
            "not_an_int".to_string(),
        ];
        assert!(run_cli(&bad_frame).is_err());

        let dangling_set = vec![
            "oxidereel".to_string(),
            "render".to_string(),
            "film.json".to_string(),
            "--set".to_string(),
        ];
        assert!(run_cli(&dangling_set).is_err());
    }
}
