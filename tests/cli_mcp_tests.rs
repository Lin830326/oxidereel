use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn process_lock() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn new(test_name: &str, ext: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("oxidereel_{test_name}_{pid}_{seq}.{ext}"));
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write_str(&self, content: &str) -> &Path {
        fs::write(&self.path, content).expect("failed to write temp file");
        &self.path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_oxidereel")
}

fn demo_film_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/demo_film.json")
}

fn short_synthetic_film_json() -> &'static str {
    r#"{
        "title": "CLI MCP Short Test",
        "width": 320,
        "height": 180,
        "fps": 15,
        "crt_strength": 0.4,
        "scenes": [
            {
                "id": "s1",
                "duration": 1.0,
                "shader": "speed_beam",
                "overlays": [
                    { "text": "CLI TEST", "x": 0.5, "y": 0.5, "size": 32, "start": 0.0, "end": 1.0 }
                ]
            }
        ]
    }"#
}

fn should_skip_no_gpu(text: &str) -> bool {
    let allow_no_gpu = std::env::var("OXIDEREEL_ALLOW_NO_GPU").ok().as_deref() == Some("1");
    allow_no_gpu && text.contains("No suitable GPU adapter found")
}

fn verify_mp4_with_ffprobe(
    mp4_path: &Path,
    expected_w: u64,
    expected_h: u64,
    expected_frames: &str,
) {
    match Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,nb_frames,pix_fmt",
            "-of",
            "json",
        ])
        .arg(mp4_path)
        .output()
    {
        Ok(out) => {
            assert!(
                out.status.success(),
                "ffprobe failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let parsed: Value = serde_json::from_slice(&out.stdout).expect("valid ffprobe JSON");
            let stream = &parsed["streams"][0];
            assert_eq!(stream["codec_name"], "h264");
            assert_eq!(stream["width"], expected_w);
            assert_eq!(stream["height"], expected_h);
            assert_eq!(stream["nb_frames"], expected_frames);
            assert_eq!(stream["pix_fmt"], "yuv420p");
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {
            eprintln!("[WARN] ffprobe not found; skipping MP4 container check");
        }
        Err(e) => panic!("failed to run ffprobe: {e}"),
    }
}

fn decode_png_rgba(path: &Path) -> Vec<u8> {
    let decoder = png::Decoder::new(File::open(path).expect("open PNG"));
    let mut reader = decoder.read_info().expect("read PNG info");
    let mut buf = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).expect("decode PNG frame");
    buf.truncate(info.buffer_size());
    buf
}

#[test]
fn cli_01a_frame_command_renders_png_with_override() {
    let _guard = process_lock();
    let film_guard = TempFileGuard::new("cli_frame_film", "json");
    film_guard.write_str(short_synthetic_film_json());
    let png_guard = TempFileGuard::new("cli_frame_out", "png");

    let out = Command::new(bin_path())
        .arg("frame")
        .arg(film_guard.path())
        .arg("0")
        .arg("-o")
        .arg(png_guard.path())
        .args(["--set", "crt_strength=0.2"])
        .output()
        .expect("spawn oxidereel frame");

    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() && should_skip_no_gpu(&stderr) {
        eprintln!("[SKIP] {stderr}");
        return;
    }
    assert!(out.status.success(), "frame failed: {stderr}");

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("[OxideReel] GPU:"), "stdout: {stdout}");

    let decoder = png::Decoder::new(File::open(png_guard.path()).expect("open CLI PNG"));
    let reader = decoder.read_info().expect("decode CLI PNG");
    assert_eq!(reader.info().width, 320);
    assert_eq!(reader.info().height, 180);
}

#[test]
fn cli_01b_render_command_streams_mp4() {
    let _guard = process_lock();
    let film_guard = TempFileGuard::new("cli_render_film", "json");
    film_guard.write_str(short_synthetic_film_json());
    let mp4_guard = TempFileGuard::new("cli_render_out", "mp4");

    let out = Command::new(bin_path())
        .arg("render")
        .arg(film_guard.path())
        .arg("-o")
        .arg(mp4_guard.path())
        .output()
        .expect("spawn oxidereel render");

    let stderr = String::from_utf8_lossy(&out.stderr);
    if !out.status.success() && should_skip_no_gpu(&stderr) {
        eprintln!("[SKIP] {stderr}");
        return;
    }
    assert!(out.status.success(), "render failed: {stderr}");

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("[DONE] Streamed 15 frames"),
        "stdout: {stdout}"
    );
    assert!(mp4_guard.path().exists());
    verify_mp4_with_ffprobe(mp4_guard.path(), 320, 180, "15");
}

#[test]
fn cli_01c_error_boundaries_return_nonzero() {
    let valid_film = TempFileGuard::new("cli_err_valid", "json");
    valid_film.write_str(short_synthetic_film_json());
    let bad_json = TempFileGuard::new("cli_err_bad", "json");
    bad_json.write_str("{not valid json");
    let out_png = TempFileGuard::new("cli_err_out", "png");
    let missing_film = std::env::temp_dir().join(format!(
        "oxidereel_missing_{}_{}.json",
        std::process::id(),
        TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));

    let cases: Vec<Vec<String>> = vec![
        vec![],
        vec!["unknown_subcommand".into()],
        vec![
            "frame".into(),
            missing_film.to_string_lossy().into_owned(),
            "0".into(),
            "-o".into(),
            out_png.path().to_string_lossy().into_owned(),
        ],
        vec![
            "frame".into(),
            bad_json.path().to_string_lossy().into_owned(),
            "0".into(),
            "-o".into(),
            out_png.path().to_string_lossy().into_owned(),
        ],
        vec![
            "frame".into(),
            valid_film.path().to_string_lossy().into_owned(),
        ],
        vec!["render".into()],
    ];

    for args in cases {
        let out = Command::new(bin_path())
            .args(&args)
            .output()
            .expect("spawn oxidereel error case");
        assert!(
            !out.status.success(),
            "expected non-zero exit code for args {:?}, got success",
            args
        );
    }
}

#[test]
fn cli_02_p0_bad_frame_idx_set_and_dangling_flags_exit_code_1() {
    let valid_film = TempFileGuard::new("cli_p0_valid", "json");
    valid_film.write_str(short_synthetic_film_json());
    let film_arg = valid_film.path().to_string_lossy().into_owned();

    let cases: Vec<Vec<String>> = vec![
        vec!["frame".into(), film_arg.clone(), "not_an_int".into()],
        vec!["frame".into(), film_arg.clone(), "-1".into()],
        vec!["frame".into(), film_arg.clone(), "0".into(), "-o".into()],
        vec![
            "frame".into(),
            film_arg.clone(),
            "0".into(),
            "--set".into(),
        ],
        vec![
            "frame".into(),
            film_arg.clone(),
            "0".into(),
            "--set".into(),
            "malformed_no_equals".into(),
        ],
        vec![
            "frame".into(),
            film_arg.clone(),
            "0".into(),
            "--set".into(),
            "=1.0".into(),
        ],
        vec![
            "frame".into(),
            film_arg.clone(),
            "0".into(),
            "--set".into(),
            "speed=NaN".into(),
        ],
        vec!["render".into(), film_arg.clone(), "--out".into()],
        vec![
            "shard".into(),
            film_arg.clone(),
            "--start-frame".into(),
            "10".into(),
            "--end-frame".into(),
            "5".into(),
        ],
    ];

    for args in cases {
        let out = Command::new(bin_path())
            .args(&args)
            .output()
            .expect("spawn oxidereel P0 error case");
        assert_eq!(
            out.status.code(),
            Some(1),
            "expected exit code 1 for args {:?}, got {:?}",
            args,
            out.status.code()
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("[ERROR]"),
            "expected [ERROR] prefix on stderr for args {:?}, got: {stderr}",
            args
        );
    }
}

fn run_with_open_stdin(args: &[&str]) -> std::process::Output {
    let mut child = Command::new(bin_path())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn oxidereel");
    let mut stdin_keep_open = child.stdin.take();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        match child.try_wait().expect("try_wait oxidereel") {
            Some(_) => {
                drop(stdin_keep_open.take());
                return child.wait_with_output().expect("collect oxidereel output");
            }
            None if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            None => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("oxidereel {:?} did not exit while stdin stayed open", args);
            }
        }
    }
}

#[test]
fn cli_03_help_and_version_flags_exit_zero_on_stdout() {
    for flag in ["--version", "-V"] {
        let out = run_with_open_stdin(&[flag]);
        assert_eq!(out.status.code(), Some(0), "{flag} should exit 0");
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            format!("oxidereel {}\n", env!("CARGO_PKG_VERSION")),
            "{flag} stdout mismatch"
        );
        assert!(
            out.stderr.is_empty(),
            "{flag} should not write to stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    for arg in ["--help", "-h", "help"] {
        let out = run_with_open_stdin(&[arg]);
        assert_eq!(out.status.code(), Some(0), "{arg} should exit 0");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("Usage:"),
            "{arg} stdout missing usage: {stdout}"
        );
        assert!(
            stdout.contains("oxidereel frame"),
            "{arg} stdout missing commands"
        );
        assert!(
            stdout.contains("oxidereel mcp"),
            "{arg} stdout missing mcp command"
        );
        assert!(out.stderr.is_empty(), "{arg} should not write to stderr");
    }
}

#[test]
fn cli_04_subcommand_help_exits_zero_without_touching_files() {
    let work_dir = std::env::temp_dir().join(format!(
        "oxidereel_help_cwd_{}_{}",
        std::process::id(),
        TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&work_dir).expect("create help test dir");

    for sub in [
        "frame",
        "pick",
        "contact-sheet",
        "render",
        "shard",
        "merge",
        "preview",
        "loudness",
        "mcp",
    ] {
        for help_flag in ["--help", "-h"] {
            let out = Command::new(bin_path())
                .args([sub, help_flag])
                .current_dir(&work_dir)
                .stdin(Stdio::null())
                .output()
                .expect("spawn subcommand help");
            assert_eq!(
                out.status.code(),
                Some(0),
                "{sub} {help_flag} should exit 0: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                stdout.contains("Usage:"),
                "{sub} {help_flag} missing Usage: {stdout}"
            );
            assert!(
                stdout.contains(&format!("oxidereel {sub}")),
                "{sub} {help_flag} missing subcommand usage: {stdout}"
            );
            assert!(
                out.stderr.is_empty(),
                "{sub} {help_flag} wrote to stderr: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    let entries: Vec<_> = fs::read_dir(&work_dir)
        .expect("read help test dir")
        .collect();
    fs::remove_dir_all(&work_dir).expect("remove help test dir");
    assert!(entries.is_empty(), "help flags created files: {entries:?}");
}

#[test]
fn cli_05_mcp_and_option_like_inputs_reject_unknown_flags() {
    for args in [
        vec!["mcp", "--unknown"],
        vec!["mcp", "-x"],
        vec!["mcp", "--\u{672A}\u{77E5}"],
        vec!["mcp", "extra_arg"],
    ] {
        let out = run_with_open_stdin(&args);
        assert_eq!(
            out.status.code(),
            Some(1),
            "expected exit 1 for {args:?}, got {:?}",
            out.status.code()
        );
        assert!(out.stdout.is_empty(), "expected empty stdout for {args:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("[ERROR]") && stderr.contains(args[1]),
            "expected clear [ERROR] mentioning flag for {args:?}, got: {stderr}"
        );
    }

    let out = run_with_open_stdin(&["--unknown"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(
        out.stdout.is_empty(),
        "unknown top-level flag must not print to stdout"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("[ERROR] Unknown subcommand '--unknown'"),
        "stderr: {stderr}"
    );
}

#[test]
fn mcp_01_stdio_full_lifecycle_and_error_resilience() {
    let _guard = process_lock();
    let short_film = TempFileGuard::new("mcp_short_film", "json");
    short_film.write_str(short_synthetic_film_json());
    let mcp_png = TempFileGuard::new("mcp_frame_out", "png");
    let mcp_mp4 = TempFileGuard::new("mcp_render_out", "mp4");

    let requests = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}).to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "oxidereel_validate",
                "arguments": { "film_path": demo_film_path().to_string_lossy() }
            }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "oxidereel_frame",
                "arguments": {
                    "film_path": short_film.path().to_string_lossy(),
                    "frame": 5,
                    "out_path": mcp_png.path().to_string_lossy()
                }
            }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "oxidereel_render",
                "arguments": {
                    "film_path": short_film.path().to_string_lossy(),
                    "out_path": mcp_mp4.path().to_string_lossy()
                }
            }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "oxidereel_validate",
                "arguments": {}
            }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "nonexistent_tool",
                "arguments": { "film_path": short_film.path().to_string_lossy() }
            }
        })
        .to_string(),
        "{this is malformed json".to_string(),
        json!({"jsonrpc": "2.0", "id": 99, "method": "initialize", "params": {}}).to_string(),
    ];

    let mut child = Command::new(bin_path())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn oxidereel mcp");

    {
        let mut stdin = child.stdin.take().expect("take mcp stdin");
        for line in &requests {
            writeln!(stdin, "{line}").expect("write mcp stdin");
        }
        stdin.flush().expect("flush mcp stdin");
    }

    let output = child.wait_with_output().expect("wait for mcp process");
    assert!(
        output.status.success(),
        "mcp exited non-zero: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut by_id: HashMap<i64, Value> = HashMap::new();
    for line in stdout.lines().filter(|l| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(line)
            .unwrap_or_else(|e| panic!("invalid JSON response line '{line}': {e}"));
        if let Some(id) = v.get("id").and_then(|x| x.as_i64()) {
            by_id.insert(id, v);
        }
    }

    // 1. initialize
    let r1 = by_id.get(&1).expect("missing id=1 response");
    assert_eq!(r1["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(r1["result"]["serverInfo"]["name"], "oxidereel");

    // 2. tools/list
    let r2 = by_id.get(&2).expect("missing id=2 response");
    let tool_names: Vec<&str> = r2["result"]["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(tool_names.contains(&"oxidereel_validate"));
    assert!(tool_names.contains(&"oxidereel_frame"));
    assert!(tool_names.contains(&"oxidereel_render"));

    // 3. oxidereel_validate
    let r3 = by_id.get(&3).expect("missing id=3 response");
    let t3: Value = serde_json::from_str(
        r3["result"]["content"][0]["text"]
            .as_str()
            .expect("id=3 text"),
    )
    .expect("id=3 inner json");
    assert_eq!(t3["ok"], true);
    assert_eq!(t3["total_frames"], 369);
    assert_eq!(t3["resolution"], "1920x1080");
    assert_eq!(t3["scenes"], 5);
    assert_eq!(t3["fps"], 30);

    // 4. oxidereel_frame
    let r4 = by_id.get(&4).expect("missing id=4 response");
    let t4_raw = r4["result"]["content"][0]["text"]
        .as_str()
        .expect("id=4 text");
    let t4: Value = serde_json::from_str(t4_raw).expect("id=4 inner json");
    if t4["ok"] == false && should_skip_no_gpu(t4_raw) {
        eprintln!("[SKIP] MCP GPU frame skipped: {t4_raw}");
    } else {
        assert_eq!(t4["ok"], true, "oxidereel_frame failed: {t4_raw}");
        assert_eq!(t4["frame"], 5);
        assert!(mcp_png.path().exists());
        let decoder = png::Decoder::new(File::open(mcp_png.path()).expect("open MCP PNG"));
        let reader = decoder.read_info().expect("decode MCP PNG");
        assert_eq!(reader.info().width, 320);
        assert_eq!(reader.info().height, 180);
    }

    // 5. oxidereel_render
    let r5 = by_id.get(&5).expect("missing id=5 response");
    let t5_raw = r5["result"]["content"][0]["text"]
        .as_str()
        .expect("id=5 text");
    let t5: Value = serde_json::from_str(t5_raw).expect("id=5 inner json");
    if t5["ok"] == false && should_skip_no_gpu(t5_raw) {
        eprintln!("[SKIP] MCP GPU render skipped: {t5_raw}");
    } else {
        assert_eq!(t5["ok"], true, "oxidereel_render failed: {t5_raw}");
        assert_eq!(t5["frames"], 15);
        assert!(mcp_mp4.path().exists());
        verify_mp4_with_ffprobe(mcp_mp4.path(), 320, 180, "15");
    }

    // 6. missing film_path
    let r6 = by_id.get(&6).expect("missing id=6 response");
    assert_eq!(r6["result"]["isError"], true);
    let t6: Value = serde_json::from_str(
        r6["result"]["content"][0]["text"]
            .as_str()
            .expect("id=6 text"),
    )
    .expect("id=6 inner json");
    assert_eq!(t6["ok"], false);
    assert!(
        t6["error"]
            .as_str()
            .unwrap_or("")
            .contains("film_path"),
        "unexpected error for id=6: {t6}"
    );

    // 7. unknown tool
    let r7 = by_id.get(&7).expect("missing id=7 response");
    assert_eq!(r7["result"]["isError"], true);
    let t7: Value = serde_json::from_str(
        r7["result"]["content"][0]["text"]
            .as_str()
            .expect("id=7 text"),
    )
    .expect("id=7 inner json");
    assert_eq!(t7["ok"], false);
    assert!(
        t7["error"]
            .as_str()
            .unwrap_or("")
            .contains("unknown tool: nonexistent_tool"),
        "unexpected error for id=7: {t7}"
    );

    // 8/9. resilience after malformed JSON
    let r99 = by_id
        .get(&99)
        .expect("server must survive malformed JSON and answer id=99");
    assert_eq!(r99["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(r99["result"]["serverInfo"]["name"], "oxidereel");
}

#[test]
fn mcp_02_p0_engine_cache_overrides_32601_and_is_error() {
    let _guard = process_lock();
    let short_film = TempFileGuard::new("mcp_p0_film", "json");
    short_film.write_str(short_synthetic_film_json());
    let png_base = TempFileGuard::new("mcp_p0_base", "png");
    let png_override = TempFileGuard::new("mcp_p0_override", "png");

    let requests = [
        // Unknown method with id -> must return -32601
        json!({"jsonrpc": "2.0", "id": 10, "method": "unknown/method", "params": {}}).to_string(),
        // Notification without id -> must produce NO response line
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}).to_string(),
        json!({"jsonrpc": "2.0", "method": "unknown/notification"}).to_string(),
        // Unknown tool WITHOUT film_path -> must check tool name first and set isError: true
        json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": { "name": "does_not_exist", "arguments": {} }
        })
        .to_string(),
        // Missing required args -> must set isError: true
        json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": { "name": "oxidereel_frame", "arguments": {} }
        })
        .to_string(),
        // Validate with overrides
        json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "oxidereel_validate",
                "arguments": {
                    "film_path": short_film.path().to_string_lossy(),
                    "overrides": { "speed": 2.5, "custom_key": 3.0 }
                }
            }
        })
        .to_string(),
        // Render frame 5 baseline + with overrides (tests persistent GpuEngine reuse too)
        json!({
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "oxidereel_frame",
                "arguments": {
                    "film_path": short_film.path().to_string_lossy(),
                    "frame": 5,
                    "out_path": png_base.path().to_string_lossy()
                }
            }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 15,
            "method": "tools/call",
            "params": {
                "name": "oxidereel_frame",
                "arguments": {
                    "film_path": short_film.path().to_string_lossy(),
                    "frame": 5,
                    "out_path": png_override.path().to_string_lossy(),
                    "overrides": { "speed": 3.5, "hue_shift": 1.8 }
                }
            }
        })
        .to_string(),
    ];

    let mut child = Command::new(bin_path())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn oxidereel mcp");

    {
        let mut stdin = child.stdin.take().expect("take mcp stdin");
        for line in &requests {
            writeln!(stdin, "{line}").expect("write mcp stdin");
        }
        stdin.flush().expect("flush mcp stdin");
    }

    let output = child.wait_with_output().expect("wait for mcp");
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    // Exactly 6 responses (ids 10, 11, 12, 13, 14, 15); the 2 notifications stay silent
    assert_eq!(
        lines.len(),
        6,
        "expected 6 JSON-RPC responses (silent notifications), got: {stdout}"
    );

    let mut by_id: HashMap<i64, Value> = HashMap::new();
    for line in lines {
        let v: Value = serde_json::from_str(line).expect("valid JSON line");
        let id = v["id"].as_i64().expect("non-null id");
        by_id.insert(id, v);
    }

    // -32601 on unknown method with id
    assert_eq!(by_id[&10]["error"]["code"], -32601);

    // isError: true on unknown tool without film_path
    assert_eq!(by_id[&11]["result"]["isError"], true);
    assert!(by_id[&11]["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or("")
        .contains("unknown tool: does_not_exist"));

    // isError: true on missing args
    assert_eq!(by_id[&12]["result"]["isError"], true);

    // overrides on oxidereel_validate
    let v13: Value =
        serde_json::from_str(by_id[&13]["result"]["content"][0]["text"].as_str().unwrap())
            .unwrap();
    assert_eq!(v13["ok"], true);
    assert_eq!(v13["params"]["speed"], 2.5);
    assert_eq!(v13["params"]["custom_key"], 3.0);

    // overrides pixel difference on oxidereel_frame
    let t14_raw = by_id[&14]["result"]["content"][0]["text"].as_str().unwrap();
    let t15_raw = by_id[&15]["result"]["content"][0]["text"].as_str().unwrap();
    let v14: Value = serde_json::from_str(t14_raw).unwrap();
    let v15: Value = serde_json::from_str(t15_raw).unwrap();
    if v14["ok"] == false && should_skip_no_gpu(t14_raw) {
        eprintln!("[SKIP] MCP P0 frame skipped: {t14_raw}");
        return;
    }
    assert_eq!(v14["ok"], true, "id=14 failed: {t14_raw}");
    assert_eq!(v15["ok"], true, "id=15 failed: {t15_raw}");

    let px_base = decode_png_rgba(png_base.path());
    let px_override = decode_png_rgba(png_override.path());
    assert_ne!(
        px_base, px_override,
        "MCP overrides must measurably change rendered frame pixels"
    );
}
