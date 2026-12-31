use oxidereel::audio;
use oxidereel::engine::GpuEngine;
use oxidereel::timeline::{FilmSpec, SceneSpec, TextAlign, TextOverlay};
use std::f32::consts::PI;
use std::fs::{self, File};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn gpu_lock() -> MutexGuard<'static, ()> {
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
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(test_name: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("oxidereel_dir_{test_name}_{pid}_{seq}"));
        fs::create_dir_all(&path).expect("failed to create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Strictly fail on GPU errors by default; only skip when OXIDEREEL_ALLOW_NO_GPU=1
/// AND the error specifically indicates no GPU adapter was found.
fn create_engine_or_skip(width: u32, height: u32) -> Option<GpuEngine> {
    create_engine_with_options_or_skip(width, height, false)
}

fn create_engine_with_options_or_skip(
    width: u32,
    height: u32,
    force_fallback: bool,
) -> Option<GpuEngine> {
    match GpuEngine::new_with_options(width, height, force_fallback) {
        Ok(eng) => Some(eng),
        Err(err) => {
            let allow_no_gpu =
                std::env::var("OXIDEREEL_ALLOW_NO_GPU").ok().as_deref() == Some("1");
            if allow_no_gpu && err.contains("No suitable GPU adapter found") {
                eprintln!("[SKIP] OXIDEREEL_ALLOW_NO_GPU=1 and no GPU adapter: {err}");
                None
            } else {
                panic!("GpuEngine::new_with_options({width}, {height}, {force_fallback}) failed: {err}");
            }
        }
    }
}

fn make_single_scene_spec(
    width: u32,
    height: u32,
    fps: u32,
    duration: f32,
    shader: &str,
    crt_strength: f32,
    overlays: Vec<TextOverlay>,
) -> FilmSpec {
    FilmSpec {
        title: format!("test-{shader}"),
        width,
        height,
        fps,
        crt_strength,
        scenes: vec![SceneSpec {
            id: "s0".to_string(),
            duration,
            shader: shader.to_string(),
            accent: [0.18, 0.92, 0.88],
            overlays,
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn l1_diff(a: &[u8], b: &[u8]) -> u64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x.abs_diff(y) as u64)
        .sum()
}

#[test]
fn eng_01_frame_rgba_buffer_invariants() {
    let _guard = gpu_lock();
    let Some(mut eng) = create_engine_or_skip(320, 180) else {
        return;
    };
    assert!(!eng.gpu_name().is_empty());

    let spec = make_single_scene_spec(320, 180, 30, 1.0, "crystal_field", 0.65, vec![]);
    let rgba = eng.render_frame_rgba(&spec, 10);

    assert_eq!(rgba.len(), 320 * 180 * 4);
    assert!(
        rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255),
        "all rendered pixels must have alpha == 255"
    );
    assert!(
        rgba.as_chunks::<4>()
            .0
            .iter()
            .any(|px| px[0] > 0 || px[1] > 0 || px[2] > 0),
        "rendered frame must not be completely black"
    );
}

#[test]
fn eng_02_render_determinism_byte_for_byte() {
    let _guard = gpu_lock();
    let Some(mut eng) = create_engine_or_skip(320, 180) else {
        return;
    };

    let overlay = TextOverlay {
        text: "DETERMINISM".to_string(),
        x: 0.5,
        y: 0.5,
        size: 36.0,
        color: [242, 252, 255],
        start: 0.0,
        end: Some(2.0),
        fade: 0.2,
        tracking: 4.0,
        ..Default::default()
    };
    let spec = make_single_scene_spec(320, 180, 30, 2.0, "shield_block", 0.5, vec![overlay]);

    let first = eng.render_frame_rgba(&spec, 20);
    let second = eng.render_frame_rgba(&spec, 20);
    assert_eq!(first, second, "same spec and frame_idx must be byte-identical");
}

#[test]
fn eng_03_all_six_shaders_and_crt_strength_distinct() {
    let _guard = gpu_lock();
    let Some(mut eng) = create_engine_or_skip(320, 180) else {
        return;
    };

    let shaders = [
        "crystal_field",
        "shield_block",
        "crt_metric",
        "speed_beam",
        "prism_split",
        "crt_poweroff",
    ];
    let mut rendered: Vec<(&str, Vec<u8>)> = Vec::with_capacity(shaders.len());
    for shader in shaders {
        let spec = make_single_scene_spec(320, 180, 30, 1.0, shader, 0.4, vec![]);
        let rgba = eng.render_frame_rgba(&spec, 15);
        rendered.push((shader, rgba));
    }

    for i in 0..rendered.len() {
        for j in (i + 1)..rendered.len() {
            let diff = l1_diff(&rendered[i].1, &rendered[j].1);
            assert!(
                diff > 0,
                "shaders '{}' and '{}' produced identical pixels",
                rendered[i].0,
                rendered[j].0
            );
        }
    }

    let spec_crt_off = make_single_scene_spec(320, 180, 30, 1.0, "crystal_field", 0.0, vec![]);
    let spec_crt_on = make_single_scene_spec(320, 180, 30, 1.0, "crystal_field", 1.0, vec![]);
    let buf_off = eng.render_frame_rgba(&spec_crt_off, 12);
    let buf_on = eng.render_frame_rgba(&spec_crt_on, 12);
    assert!(
        l1_diff(&buf_off, &buf_on) > 0,
        "crt_strength=0.0 vs 1.0 must produce measurable pixel differences"
    );
}

#[test]
fn eng_04_text_overlay_visible_inside_window_and_absent_outside() {
    let _guard = gpu_lock();
    let Some(mut eng) = create_engine_or_skip(320, 180) else {
        return;
    };

    let overlay = TextOverlay {
        text: "OXIDEREEL".to_string(),
        x: 0.5,
        y: 0.5,
        size: 44.0,
        color: [255, 255, 255],
        start: 0.5,
        end: Some(1.5),
        fade: 0.1,
        tracking: 4.0,
        ..Default::default()
    };

    let spec_plain = make_single_scene_spec(320, 180, 10, 2.0, "crt_metric", 0.0, vec![]);
    let spec_text = make_single_scene_spec(320, 180, 10, 2.0, "crt_metric", 0.0, vec![overlay]);

    // Inside [0.5, 1.5] at t = 1.0s (frame 10)
    let plain_in = eng.render_frame_rgba(&spec_plain, 10);
    let text_in = eng.render_frame_rgba(&spec_text, 10);
    assert!(
        l1_diff(&plain_in, &text_in) > 0,
        "text overlay must visibly alter pixels inside [start, end]"
    );

    // Outside [0.5, 1.5] at t = 0.1s (frame 1)
    let plain_out = eng.render_frame_rgba(&spec_plain, 1);
    let text_out = eng.render_frame_rgba(&spec_text, 1);
    assert_eq!(
        plain_out, text_out,
        "text overlay outside [start, end] must not alter pixels"
    );
}

#[test]
fn eng_05_save_png_and_render_mp4_valid_containers() {
    let _guard = gpu_lock();
    let Some(mut eng) = create_engine_or_skip(320, 180) else {
        return;
    };

    let spec = make_single_scene_spec(320, 180, 15, 2.0, "prism_split", 0.3, vec![]);

    // PNG verification
    let png_guard = TempFileGuard::new("eng_05_png", "png");
    let ms = eng
        .save_frame_png(&spec, 5, png_guard.path())
        .expect("save_frame_png should succeed");
    assert!(ms >= 0.0);

    let png_bytes = fs::read(png_guard.path()).expect("read generated PNG");
    assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    let decoder = png::Decoder::new(File::open(png_guard.path()).expect("open PNG"));
    let reader = decoder.read_info().expect("decode PNG header");
    let info = reader.info();
    assert_eq!(info.width, 320);
    assert_eq!(info.height, 180);
    assert_eq!(info.color_type, png::ColorType::Rgba);

    // MP4 streaming verification (30 frames)
    let mp4_guard = TempFileGuard::new("eng_05_mp4", "mp4");
    let (nf, sec) = eng
        .render_mp4(&spec, mp4_guard.path())
        .expect("render_mp4 should succeed");
    assert_eq!(nf, 30);
    assert!(sec >= 0.0);

    let mp4_bytes = fs::read(mp4_guard.path()).expect("read generated MP4");
    assert!(mp4_bytes.len() > 1000, "MP4 output should be non-trivial");
    assert!(
        mp4_bytes[4..12].windows(4).any(|w| w == b"ftyp"),
        "MP4 header should contain 'ftyp' box"
    );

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
        .arg(mp4_guard.path())
        .output()
    {
        Ok(out) => {
            assert!(
                out.status.success(),
                "ffprobe failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let parsed: serde_json::Value =
                serde_json::from_slice(&out.stdout).expect("valid ffprobe json");
            let stream = &parsed["streams"][0];
            assert_eq!(stream["codec_name"], "h264");
            assert_eq!(stream["width"], 320);
            assert_eq!(stream["height"], 180);
            assert_eq!(stream["nb_frames"], "30");
            assert_eq!(stream["pix_fmt"], "yuv420p");
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {
            eprintln!("[WARN] ffprobe not found on PATH; skipped container stream inspection");
        }
        Err(e) => panic!("failed to invoke ffprobe: {e}"),
    }
}

#[test]
fn eng_06_params_and_custom_override_shader_pixel_diff() {
    let _guard = gpu_lock();
    let Some(mut eng) = create_engine_or_skip(320, 180) else {
        return;
    };

    let base_spec = make_single_scene_spec(320, 180, 30, 2.0, "crystal_field", 0.35, vec![]);
    let base_pixels = eng.render_frame_rgba(&base_spec, 15);

    let mut builtin_spec = base_spec.clone();
    builtin_spec.apply_overrides(&[
        ("speed".to_string(), 2.8),
        ("exposure".to_string(), 1.65),
        ("hue_shift".to_string(), 1.2),
    ]);
    let builtin_pixels = eng.render_frame_rgba(&builtin_spec, 15);
    assert!(
        l1_diff(&base_pixels, &builtin_pixels) > 0,
        "built-in params overrides must visibly alter shader pixels"
    );

    let mut custom_spec = base_spec;
    custom_spec.apply_overrides(&[("custom_wave_mod".to_string(), 2.4)]);
    let custom_pixels = eng.render_frame_rgba(&custom_spec, 15);
    assert!(
        l1_diff(&base_pixels, &custom_pixels) > 0,
        "custom params key override must visibly alter shader pixels"
    );
}

#[test]
fn eng_07_multiline_cjk_wrapping_alignment_and_porter_duff_over() {
    let _guard = gpu_lock();
    let Some(mut eng) = create_engine_or_skip(480, 270) else {
        return;
    };

    // Pure-ASCII Unicode escapes for CJK multiline + wrap test string
    let cjk_text = "Line1\n\u{4E2D}\u{6587}\u{6E2C}\u{8A66}\u{5B57}\u{4E32}\u{81EA}\u{52D5}\u{6298}\u{884C}";

    let render_aligned = |eng: &mut GpuEngine, align: TextAlign, max_width: Option<f32>| {
        let ov = TextOverlay {
            text: cjk_text.to_string(),
            x: 0.5,
            y: 0.45,
            size: 32.0,
            color: [240, 248, 255],
            start: 0.0,
            end: None,
            fade: 0.0,
            tracking: 1.0,
            align,
            max_width,
            line_height: Some(1.3),
            font_path: None,
        };
        let spec = make_single_scene_spec(480, 270, 30, 1.0, "crt_metric", 0.0, vec![ov]);
        eng.render_frame_rgba(&spec, 5)
    };

    let left_px = render_aligned(&mut eng, TextAlign::Left, Some(0.35));
    let center_px = render_aligned(&mut eng, TextAlign::Center, Some(0.35));
    let right_px = render_aligned(&mut eng, TextAlign::Right, Some(0.35));
    let unwrapped_px = render_aligned(&mut eng, TextAlign::Center, None);

    assert!(l1_diff(&left_px, &center_px) > 0, "Left vs Center alignment must differ");
    assert!(l1_diff(&center_px, &right_px) > 0, "Center vs Right alignment must differ");
    assert!(l1_diff(&left_px, &right_px) > 0, "Left vs Right alignment must differ");
    assert!(
        l1_diff(&center_px, &unwrapped_px) > 0,
        "max_width wrapping must produce different layout than unwrapped text"
    );

    // Verify Porter-Duff over blending with semi-transparent fade never produces alpha != 255
    let fade_ov = TextOverlay {
        text: "ALPHA OVER".to_string(),
        x: 0.5,
        y: 0.5,
        size: 40.0,
        color: [255, 180, 90],
        start: 0.0,
        end: Some(1.0),
        fade: 0.5,
        ..Default::default()
    };
    let fade_spec = make_single_scene_spec(480, 270, 10, 1.0, "crystal_field", 0.0, vec![fade_ov]);
    let fade_px = eng.render_frame_rgba(&fade_spec, 1);
    assert!(fade_px.as_chunks::<4>().0.iter().all(|px| px[3] == 255));
}

#[test]
fn eng_08_overlay_cache_invalidation_on_style_and_position_change() {
    let _guard = gpu_lock();
    let Some(mut eng) = create_engine_or_skip(320, 180) else {
        return;
    };

    let base_ov = TextOverlay {
        text: "CACHE TEST".to_string(),
        x: 0.5,
        y: 0.5,
        size: 32.0,
        color: [255, 255, 255],
        start: 0.0,
        end: None,
        fade: 0.0,
        tracking: 0.0,
        align: TextAlign::Center,
        ..Default::default()
    };
    let spec1 = make_single_scene_spec(320, 180, 30, 1.0, "crystal_field", 0.0, vec![base_ov.clone()]);
    let px1 = eng.render_frame_rgba(&spec1, 5);

    // Change position only
    let mut moved_ov = base_ov.clone();
    moved_ov.x = 0.35;
    moved_ov.y = 0.3;
    let spec2 = make_single_scene_spec(320, 180, 30, 1.0, "crystal_field", 0.0, vec![moved_ov]);
    let px2 = eng.render_frame_rgba(&spec2, 5);
    assert!(l1_diff(&px1, &px2) > 0, "moving overlay must invalidate overlay cache");

    // Change color and tracking only
    let mut styled_ov = base_ov;
    styled_ov.color = [255, 40, 40];
    styled_ov.tracking = 8.0;
    let spec3 = make_single_scene_spec(320, 180, 30, 1.0, "crystal_field", 0.0, vec![styled_ov]);
    let px3 = eng.render_frame_rgba(&spec3, 5);
    assert!(l1_diff(&px1, &px3) > 0, "recoloring/tracking overlay must invalidate overlay cache");
}

#[test]
fn eng_09_explicit_invalid_font_path_returns_error() {
    let _guard = gpu_lock();
    let Some(mut eng) = create_engine_or_skip(320, 180) else {
        return;
    };

    let bad_font = TempFileGuard::new("eng_09_bad_font", "ttf");
    fs::write(bad_font.path(), b"not a valid font file").expect("write corrupt font");

    let mut spec = make_single_scene_spec(320, 180, 30, 1.0, "crystal_field", 0.0, vec![]);
    spec.font_path = Some(bad_font.path().to_string_lossy().into_owned());
    let err1 = eng
        .render_frame_rgba_checked(&spec, 0)
        .expect_err("corrupt FilmSpec::font_path must return Err");
    assert!(!err1.is_empty());

    let missing_ov = TextOverlay {
        text: "BAD FONT".to_string(),
        font_path: Some("nonexistent_font_12345.ttf".to_string()),
        ..Default::default()
    };
    let spec2 = make_single_scene_spec(320, 180, 30, 1.0, "crystal_field", 0.0, vec![missing_ov]);
    let err2 = eng
        .render_frame_rgba_checked(&spec2, 0)
        .expect_err("missing TextOverlay::font_path must return Err");
    assert!(!err2.is_empty());
}

#[test]
fn eng_10_gpu_limits_precheck_4k_and_fallback_adapter() {
    let _guard = gpu_lock();

    // Oversized canvas must fail cleanly during pre-check without panicking
    let oversized = GpuEngine::new(100_000, 100_000);
    assert!(oversized.is_err(), "100000x100000 canvas must fail limits pre-check");

    // Fallback adapter path
    if let Some(mut fb_eng) = create_engine_with_options_or_skip(320, 180, true) {
        let spec = make_single_scene_spec(320, 180, 30, 1.0, "crystal_field", 0.25, vec![]);
        let rgba = fb_eng.render_frame_rgba(&spec, 0);
        assert_eq!(rgba.len(), 320 * 180 * 4);
    }

    // 4K (3840x2160) render check (must succeed if hardware GPU is available and supports >=33MB buffer)
    match GpuEngine::new(3840, 2160) {
        Ok(mut eng_4k) => {
            let spec_4k = make_single_scene_spec(3840, 2160, 30, 1.0, "crystal_field", 0.2, vec![]);
            let rgba_4k = eng_4k.render_frame_rgba(&spec_4k, 0);
            assert_eq!(rgba_4k.len(), 3840 * 2160 * 4);
        }
        Err(err) => {
            let allow_no_gpu =
                std::env::var("OXIDEREEL_ALLOW_NO_GPU").ok().as_deref() == Some("1");
            if !(allow_no_gpu && err.contains("No suitable GPU adapter found"))
                && !err.contains("exceeding GPU max_")
            {
                panic!("unexpected 4K GpuEngine::new error: {err}");
            }
        }
    }
}

#[test]
fn eng_11_relative_audio_path_and_ffmpeg_stderr_diagnostics() {
    let _guard = gpu_lock();
    let Some(mut eng) = create_engine_or_skip(320, 180) else {
        return;
    };

    let dir = TempDirGuard::new("eng_11_rel_audio");
    let wav_path = dir.path().join("tone.wav");
    let frames = 48_000usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let s = (2.0 * PI * 440.0 * (i as f32 / 48_000.0)).sin() * 0.2;
        samples.push(s);
        samples.push(s);
    }
    audio::write_wav_i16(&wav_path, &samples, 48_000).expect("write test wav");

    let film_path = dir.path().join("film.json");
    let film_json = r#"{
        "title": "Relative Audio Film",
        "width": 320,
        "height": 180,
        "fps": 10,
        "audio": "tone.wav",
        "scenes": [{ "id": "s1", "duration": 1.0, "shader": "crystal_field" }]
    }"#;
    fs::write(&film_path, film_json).expect("write film.json");

    let spec = FilmSpec::load(&film_path).expect("load relative audio film");
    let out_mp4 = dir.path().join("out_with_audio.mp4");
    let (nf, _) = eng
        .render_mp4(&spec, &out_mp4)
        .expect("render_mp4 with relative audio should succeed");
    assert_eq!(nf, 10);

    if let Ok(probe) = Command::new("ffprobe")
        .args(["-v", "error", "-show_streams", "-of", "json"])
        .arg(&out_mp4)
        .output()
    {
        assert!(probe.status.success());
        let parsed: serde_json::Value =
            serde_json::from_slice(&probe.stdout).expect("ffprobe json");
        let streams = parsed["streams"].as_array().expect("streams array");
        assert!(
            streams.iter().any(|s| s["codec_type"] == "audio"),
            "expected audio stream muxed from relative spec.audio"
        );
    }

    // Corrupt audio triggers ffmpeg failure with captured stderr diagnostics
    let bad_wav = dir.path().join("corrupt.wav");
    fs::write(&bad_wav, b"NOT_A_WAV_CORRUPT_HEADER_DATA").expect("write corrupt wav");
    let bad_film_path = dir.path().join("bad_audio_film.json");
    let bad_film_json = r#"{
        "title": "Bad Audio",
        "width": 320,
        "height": 180,
        "fps": 10,
        "audio": "corrupt.wav",
        "scenes": [{ "id": "s1", "duration": 1.0, "shader": "crystal_field" }]
    }"#;
    fs::write(&bad_film_path, bad_film_json).expect("write bad audio film");
    let bad_spec = FilmSpec::load(&bad_film_path).expect("bad audio film json loads");
    let bad_out = dir.path().join("bad_out.mp4");
    let err = eng
        .render_mp4(&bad_spec, &bad_out)
        .expect_err("corrupt audio must fail render_mp4");
    assert!(
        err.contains("FFmpeg") || err.contains("ffmpeg"),
        "expected FFmpeg stderr diagnostic, got: {err}"
    );
}
