use oxidereel::audio;
use oxidereel::engine::GpuEngine;
use oxidereel::gltf_scene;
use oxidereel::preview::{self, PreviewServerConfig};
use oxidereel::timeline::FilmSpec;
use serde_json::{json, Value};
use std::f32::consts::PI;
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Duration;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn heavy_lock() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(test_name: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("oxidereel_p12_{test_name}_{pid}_{seq}"));
        fs::create_dir_all(&path).expect("failed to create temp test directory");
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

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_oxidereel")
}

fn create_engine_or_skip(width: u32, height: u32) -> Option<GpuEngine> {
    match GpuEngine::new(width, height) {
        Ok(eng) => Some(eng),
        Err(err) => {
            let allow_no_gpu =
                std::env::var("OXIDEREEL_ALLOW_NO_GPU").ok().as_deref() == Some("1");
            if allow_no_gpu && err.contains("No suitable GPU adapter found") {
                eprintln!("[SKIP] OXIDEREEL_ALLOW_NO_GPU=1 and no GPU adapter: {err}");
                None
            } else {
                panic!("GpuEngine::new({width}, {height}) failed: {err}");
            }
        }
    }
}

fn should_skip_no_gpu(text: &str) -> bool {
    let allow_no_gpu = std::env::var("OXIDEREEL_ALLOW_NO_GPU").ok().as_deref() == Some("1");
    allow_no_gpu && text.contains("No suitable GPU adapter found")
}

fn l1_diff(a: &[u8], b: &[u8]) -> u64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| x.abs_diff(y) as u64)
        .sum()
}

fn write_rgba_png(path: &Path, width: u32, height: u32, rgba: &[u8]) {
    let file = File::create(path).expect("create PNG");
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().expect("write PNG header");
    writer.write_image_data(rgba).expect("write PNG data");
}

fn decode_png_rgba(path: &Path) -> (u32, u32, Vec<u8>) {
    let decoder = png::Decoder::new(File::open(path).expect("open PNG"));
    let mut reader = decoder.read_info().expect("read PNG info");
    let mut buf = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).expect("decode PNG frame");
    buf.truncate(info.buffer_size());
    (info.width, info.height, buf)
}

fn make_checker_rgba(width: u32, height: u32, fg: [u8; 4], bg: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let px = if ((x / 8) + (y / 8)) % 2 == 0 { fg } else { bg };
            out.extend_from_slice(&px);
        }
    }
    out
}

fn write_sine_wav(path: &Path, duration_sec: f32, freq_hz: f32, amp: f32) {
    let sr = 48_000u32;
    let frames = (duration_sec * sr as f32).round() as usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let s = (2.0 * PI * freq_hz * (i as f32 / sr as f32)).sin() * amp;
        samples.push(s);
        samples.push(s);
    }
    audio::write_wav_f32(path, &samples, sr).expect("write sine WAV");
}

/// Build a minimal valid binary `.glb` containing a single triangle.
fn write_minimal_triangle_glb(path: &Path) {
    let positions: [f32; 9] = [0.0, 0.9, 0.0, -0.9, -0.6, 0.0, 0.9, -0.6, 0.0];
    let normals: [f32; 9] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let indices: [u16; 3] = [0, 1, 2];

    let mut bin = Vec::new();
    for v in positions {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    for v in normals {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    for idx in indices {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let gltf_json = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.95, 0.45, 0.2, 1.0],
                "metallicFactor": 0.2,
                "roughnessFactor": 0.35
            }
        }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1 },
                "indices": 2,
                "material": 0
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 36, "byteLength": 36 },
            { "buffer": 0, "byteOffset": 72, "byteLength": 6 }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [-0.9, -0.6, 0.0],
                "max": [0.9, 0.9, 0.0]
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3"
            },
            {
                "bufferView": 2,
                "componentType": 5123,
                "count": 3,
                "type": "SCALAR"
            }
        ]
    });
    let mut json_bytes = serde_json::to_vec(&gltf_json).expect("serialize gltf json");
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // "glTF"
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
    glb.extend_from_slice(&bin);

    fs::write(path, glb).expect("write .glb");
}

fn ssim_rgba(a: &[u8], b: &[u8], width: usize, height: usize) -> f64 {
    assert_eq!(a.len(), width * height * 4);
    assert_eq!(b.len(), width * height * 4);
    let luma = |buf: &[u8], x: usize, y: usize| -> f64 {
        let idx = (y * width + x) * 4;
        0.2126 * buf[idx] as f64 + 0.7152 * buf[idx + 1] as f64 + 0.0722 * buf[idx + 2] as f64
    };
    let c1 = (0.01 * 255.0_f64).powi(2);
    let c2 = (0.03 * 255.0_f64).powi(2);

    let mut total_ssim = 0.0;
    let mut blocks = 0usize;
    let step = 8usize;
    for by in (0..height).step_by(step) {
        for bx in (0..width).step_by(step) {
            let bw = (width - bx).min(step);
            let bh = (height - by).min(step);
            let n = (bw * bh) as f64;
            if n < 4.0 {
                continue;
            }
            let mut sum_a = 0.0;
            let mut sum_b = 0.0;
            for dy in 0..bh {
                for dx in 0..bw {
                    sum_a += luma(a, bx + dx, by + dy);
                    sum_b += luma(b, bx + dx, by + dy);
                }
            }
            let mu_a = sum_a / n;
            let mu_b = sum_b / n;

            let mut var_a = 0.0;
            let mut var_b = 0.0;
            let mut cov = 0.0;
            for dy in 0..bh {
                for dx in 0..bw {
                    let da = luma(a, bx + dx, by + dy) - mu_a;
                    let db = luma(b, bx + dx, by + dy) - mu_b;
                    var_a += da * da;
                    var_b += db * db;
                    cov += da * db;
                }
            }
            var_a /= n - 1.0;
            var_b /= n - 1.0;
            cov /= n - 1.0;

            let num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2);
            let den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2);
            total_ssim += num / den;
            blocks += 1;
        }
    }
    total_ssim / (blocks.max(1) as f64)
}

fn decode_base64_str(input: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\r' | b'\n' | b' ' => continue,
            other => panic!("unexpected base64 byte: {other}"),
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    out
}

fn send_ws_masked_frame(stream: &mut TcpStream, opcode: u8, payload: &[u8]) {
    let mask = [0x12u8, 0x34, 0x56, 0x78];
    let mut frame = Vec::with_capacity(14 + payload.len());
    frame.push(0x80 | (opcode & 0x0F));
    let len = payload.len();
    if len <= 125 {
        frame.push(0x80 | (len as u8));
    } else if len <= u16::MAX as usize {
        frame.push(0x80 | 126);
        frame.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        frame.push(0x80 | 127);
        frame.extend_from_slice(&(len as u64).to_be_bytes());
    }
    frame.extend_from_slice(&mask);
    for (i, &b) in payload.iter().enumerate() {
        frame.push(b ^ mask[i & 3]);
    }
    stream.write_all(&frame).expect("write masked WS frame");
    stream.flush().expect("flush masked WS frame");
}

fn read_ws_server_frame(stream: &mut TcpStream) -> (u8, Vec<u8>) {
    let mut hdr = [0u8; 2];
    stream.read_exact(&mut hdr).expect("read WS header");
    let opcode = hdr[0] & 0x0F;
    let len_code = hdr[1] & 0x7F;
    let payload_len = match len_code {
        0..=125 => len_code as usize,
        126 => {
            let mut ext = [0u8; 2];
            stream.read_exact(&mut ext).expect("read WS 16-bit len");
            u16::from_be_bytes(ext) as usize
        }
        127 => {
            let mut ext = [0u8; 8];
            stream.read_exact(&mut ext).expect("read WS 64-bit len");
            u64::from_be_bytes(ext) as usize
        }
        _ => unreachable!(),
    };
    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        stream.read_exact(&mut payload).expect("read WS payload");
    }
    (opcode, payload)
}

#[test]
fn p1_01_media_images_video_and_blender_sequence_ken_burns() {
    let _guard = heavy_lock();
    let Some(mut eng) = create_engine_or_skip(320, 180) else {
        return;
    };

    let dir = TempDirGuard::new("media_io");
    let png_path = dir.path().join("badge.png");
    let rgba = make_checker_rgba(64, 64, [0, 220, 255, 255], [20, 40, 80, 255]);
    write_rgba_png(&png_path, 64, 64, &rgba);

    // Convert PNG to JPEG and WebP via ffmpeg
    let jpg_path = dir.path().join("badge.jpg");
    let webp_path = dir.path().join("badge.webp");
    let st_jpg = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i"])
        .arg(&png_path)
        .arg(&jpg_path)
        .status()
        .expect("run ffmpeg jpg");
    assert!(st_jpg.success());

    let st_webp = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i"])
        .arg(&png_path)
        .arg(&webp_path)
        .status()
        .expect("run ffmpeg webp");
    assert!(st_webp.success());

    // Generate short 1.0s 15fps MP4 video clip
    let clip_mp4 = dir.path().join("clip.mp4");
    let st_vid = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=128x72:rate=15:duration=1.0",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&clip_mp4)
        .status()
        .expect("generate test mp4");
    assert!(st_vid.success());

    // Generate Blender-style PNG sequence shot_0000.png..shot_0005.png
    let seq_dir = dir.path().join("frames");
    fs::create_dir_all(&seq_dir).expect("create sequence dir");
    for i in 0..6u32 {
        let mut frame_rgba = vec![0u8; 64 * 64 * 4];
        for y in 0..64u32 {
            for x in 0..64u32 {
                let idx = ((y * 64 + x) * 4) as usize;
                let active = x >= i * 8 && x < i * 8 + 16;
                if active {
                    frame_rgba[idx..idx + 4].copy_from_slice(&[255, 160, 40, 255]);
                } else {
                    frame_rgba[idx..idx + 4].copy_from_slice(&[15, 25, 45, 220]);
                }
            }
        }
        write_rgba_png(&seq_dir.join(format!("shot_{i:04}.png")), 64, 64, &frame_rgba);
    }

    let film_path = dir.path().join("media_film.json");
    let film_json = json!({
        "title": "Media Layers",
        "width": 320,
        "height": 180,
        "fps": 10,
        "scenes": [{
            "id": "m1",
            "duration": 1.0,
            "shader": "crystal_field",
            "layers": [
                {
                    "id": "img_png",
                    "x": 0.2, "y": 0.3, "width": 0.2, "height": 0.2,
                    "border_radius": 8.0,
                    "kind": { "type": "image", "source": "badge.png", "fit": "cover" }
                },
                {
                    "id": "img_jpg",
                    "x": 0.5, "y": 0.3, "width": 0.2, "height": 0.2,
                    "kind": { "type": "image", "source": "badge.jpg", "fit": "contain" }
                },
                {
                    "id": "img_webp",
                    "x": 0.8, "y": 0.3, "width": 0.2, "height": 0.2,
                    "kind": { "type": "image", "source": "badge.webp", "fit": "stretch" }
                },
                {
                    "id": "vid_clip",
                    "x": 0.3, "y": 0.72, "width": 0.35, "height": 0.35,
                    "chroma_key": { "color": [0, 255, 0], "similarity": 0.15, "smoothness": 0.05, "spill": 0.1 },
                    "filters": { "brightness": 1.1, "contrast": 1.1, "saturation": 1.05 },
                    "kind": {
                        "type": "video",
                        "source": "clip.mp4",
                        "trim_start": 0.1,
                        "playback_rate": 1.0,
                        "crop": [0.1, 0.1, 0.8, 0.8]
                    }
                },
                {
                    "id": "blender_seq",
                    "x": 0.72, "y": 0.72, "width": 0.3, "height": 0.3,
                    "blend_mode": "screen",
                    "kind": {
                        "type": "image_sequence",
                        "pattern": "frames/shot_{:04}.png",
                        "sequence_fps": 6.0,
                        "start_index": 0,
                        "end_index": 5,
                        "loop_sequence": true,
                        "zoom_start": 1.0,
                        "zoom_end": 1.35,
                        "pan_start": [0.0, 0.0],
                        "pan_end": [0.1, -0.05]
                    }
                }
            ]
        }]
    });
    fs::write(&film_path, film_json.to_string()).expect("write media_film.json");

    let spec = FilmSpec::load(&film_path).expect("load media_film.json");
    let f0 = eng.render_frame_rgba(&spec, 0);
    let f6 = eng.render_frame_rgba(&spec, 6);
    assert_eq!(f0.len(), 320 * 180 * 4);
    assert!(
        l1_diff(&f0, &f6) > 0,
        "animated video + Blender sequence with Ken Burns must differ between frame 0 and 6"
    );
}

#[test]
fn p1_02_code_card_syntax_highlighting_focus_lines_and_badges() {
    let _guard = heavy_lock();
    let Some(mut eng) = create_engine_or_skip(480, 270) else {
        return;
    };

    let dir = TempDirGuard::new("code_card");
    let sample_code = "fn main() {\n    let speed = 42;\n    // comment\n    println!(\"ox\");\n}\n";

    let plain_path = dir.path().join("plain_code.json");
    let plain_json = json!({
        "title": "CodeCard Plain",
        "width": 480,
        "height": 270,
        "fps": 10,
        "scenes": [{
            "id": "c1",
            "duration": 1.0,
            "shader": "crystal_field",
            "layers": [{
                "id": "card",
                "x": 0.5, "y": 0.5, "width": 0.85, "height": 0.8,
                "kind": {
                    "type": "code_card",
                    "code": sample_code,
                    "language": "rust",
                    "title": "main.rs",
                    "theme": "tokyo_night",
                    "font_size": 18.0,
                    "line_numbers": true
                }
            }]
        }]
    });
    fs::write(&plain_path, plain_json.to_string()).expect("write plain_code.json");

    let focus_path = dir.path().join("focus_code.json");
    let focus_json = json!({
        "title": "CodeCard Focus",
        "width": 480,
        "height": 270,
        "fps": 10,
        "scenes": [{
            "id": "c1",
            "duration": 1.0,
            "shader": "crystal_field",
            "layers": [{
                "id": "card",
                "x": 0.5, "y": 0.5, "width": 0.85, "height": 0.8,
                "kind": {
                    "type": "code_card",
                    "code": sample_code,
                    "language": "rust",
                    "title": "main.rs",
                    "theme": "tokyo_night",
                    "font_size": 18.0,
                    "line_numbers": true,
                    "focus_lines": [2, [4, 5]],
                    "dim_opacity": 0.3,
                    "badges": [
                        { "line": 2, "text": "HOT", "color": [255, 90, 90] },
                        { "line": 4, "text": "IO" }
                    ]
                }
            }]
        }]
    });
    fs::write(&focus_path, focus_json.to_string()).expect("write focus_code.json");

    let plain_spec = FilmSpec::load(&plain_path).expect("load plain_code");
    let focus_spec = FilmSpec::load(&focus_path).expect("load focus_code");
    let px_plain = eng.render_frame_rgba(&plain_spec, 0);
    let px_focus = eng.render_frame_rgba(&focus_spec, 0);

    assert!(
        l1_diff(&px_plain, &px_focus) > 0,
        "CodeCard focus_lines and badges must visibly alter rendered card pixels"
    );
}

#[test]
fn p1_03_hierarchical_layer_tree_masks_visibility_and_blend_modes() {
    let _guard = heavy_lock();
    let Some(mut eng) = create_engine_or_skip(320, 180) else {
        return;
    };

    let dir = TempDirGuard::new("layer_tree");
    let fg_png = dir.path().join("fg.png");
    let mask_png = dir.path().join("mask.png");
    write_rgba_png(&fg_png, 64, 64, &[255, 80, 120, 255].repeat(64 * 64));

    // Half-transparent / half-opaque circular alpha mask
    let mut mask_rgba = vec![0u8; 64 * 64 * 4];
    for y in 0..64 {
        for x in 0..64 {
            let dx = x as f32 - 32.0;
            let dy = y as f32 - 32.0;
            let a = if dx * dx + dy * dy <= 20.0 * 20.0 { 255 } else { 0 };
            let i = (y * 64 + x) * 4;
            mask_rgba[i..i + 4].copy_from_slice(&[a, a, a, a]);
        }
    }
    write_rgba_png(&mask_png, 64, 64, &mask_rgba);

    // 1) visible: false and mask_only: true must not draw directly
    let hidden_path = dir.path().join("hidden_layers.json");
    let hidden_json = json!({
        "title": "Hidden Check",
        "width": 320, "height": 180, "fps": 10,
        "scenes": [{
            "id": "s1", "duration": 1.0, "shader": "crt_metric",
            "layers": [
                {
                    "id": "h1", "visible": false, "x": 0.5, "y": 0.5, "width": 0.5, "height": 0.5,
                    "kind": { "type": "image", "source": "fg.png" }
                },
                {
                    "id": "h2", "mask_only": true, "x": 0.5, "y": 0.5, "width": 0.5, "height": 0.5,
                    "kind": { "type": "image", "source": "mask.png" }
                }
            ]
        }]
    });
    fs::write(&hidden_path, hidden_json.to_string()).expect("write hidden_layers.json");
    let empty_path = dir.path().join("empty_layers.json");
    fs::write(
        &empty_path,
        json!({
            "title": "Empty", "width": 320, "height": 180, "fps": 10,
            "scenes": [{ "id": "s1", "duration": 1.0, "shader": "crt_metric" }]
        })
        .to_string(),
    )
    .expect("write empty_layers.json");

    let px_hidden = eng.render_frame_rgba(&FilmSpec::load(&hidden_path).unwrap(), 2);
    let px_empty = eng.render_frame_rgba(&FilmSpec::load(&empty_path).unwrap(), 2);
    assert_eq!(
        px_hidden, px_empty,
        "visible=false and mask_only=true layers must not render directly"
    );

    // 2) Parent-child transform inheritance + mask_layer + distinct BlendModes
    let make_tree = |parent_x: f32, blend_mode: &str, masked: bool| {
        let p = dir.path().join(format!("tree_{blend_mode}_{masked}_{parent_x}.json"));
        let mut layers = vec![
            json!({
                "id": "parent_node",
                "visible": false,
                "x": parent_x, "y": 0.5, "width": 0.4, "height": 0.4,
                "rotation": 25.0, "scale_x": 1.1, "scale_y": 1.1,
                "kind": { "type": "vector", "paths": [] }
            }),
            json!({
                "id": "alpha_mask",
                "mask_only": true,
                "x": 0.5, "y": 0.5, "width": 0.45, "height": 0.45,
                "kind": { "type": "image", "source": "mask.png" }
            }),
        ];
        let mut child = json!({
            "id": "child_node",
            "parent": "parent_node",
            "z_index": 5,
            "x": 0.5, "y": 0.5, "width": 0.45, "height": 0.45,
            "blend_mode": blend_mode,
            "kind": { "type": "image", "source": "fg.png" }
        });
        if masked {
            child["mask_layer"] = json!("alpha_mask");
            child["mask_mode"] = json!("alpha");
        }
        layers.push(child);

        fs::write(
            &p,
            json!({
                "title": "Tree", "width": 320, "height": 180, "fps": 10,
                "scenes": [{ "id": "s1", "duration": 1.0, "shader": "crystal_field", "layers": layers }]
            })
            .to_string(),
        )
        .unwrap();
        FilmSpec::load(&p).unwrap()
    };

    let px_left = eng.render_frame_rgba(&make_tree(0.25, "normal", false), 2);
    let px_right = eng.render_frame_rgba(&make_tree(0.75, "normal", false), 2);
    assert!(
        l1_diff(&px_left, &px_right) > 0,
        "parent transform must move child layer"
    );

    let px_masked = eng.render_frame_rgba(&make_tree(0.5, "normal", true), 2);
    let px_unmasked = eng.render_frame_rgba(&make_tree(0.5, "normal", false), 2);
    assert!(
        l1_diff(&px_masked, &px_unmasked) > 0,
        "mask_layer must mask child layer output"
    );

    let modes = ["normal", "multiply", "screen", "overlay", "add"];
    let mut mode_pixels = Vec::new();
    for m in modes {
        mode_pixels.push((m, eng.render_frame_rgba(&make_tree(0.5, m, false), 2)));
    }
    for i in 0..mode_pixels.len() {
        for j in (i + 1)..mode_pixels.len() {
            assert!(
                l1_diff(&mode_pixels[i].1, &mode_pixels[j].1) > 0,
                "blend modes '{}' and '{}' produced identical pixels",
                mode_pixels[i].0,
                mode_pixels[j].0
            );
        }
    }
}

#[test]
fn p1_04_keyframes_spring_transitions_vector_and_subtitles() {
    let _guard = heavy_lock();
    let Some(mut eng) = create_engine_or_skip(320, 180) else {
        return;
    };

    let dir = TempDirGuard::new("anim_tr_vec_sub");
    let svg_star = "M 10 10 L 90 10 L 90 90 L 10 90 Z M 30 30 L 70 30 L 70 70 L 30 70 Z";
    let srt_content = "1\n00:00:00,000 --> 00:00:01,500\nAlpha Beta Gamma\n";

    let make_vec_spec = |fill_rule: &str, transition_kind: &str| {
        let p = dir
            .path()
            .join(format!("vec_{fill_rule}_{transition_kind}.json"));
        let j = json!({
            "title": "P1 Combined",
            "width": 320, "height": 180, "fps": 10,
            "subtitles": [{
                "content": srt_content,
                "format": "srt",
                "y": 0.85,
                "font_size": 24.0,
                "color": [255, 255, 255],
                "highlight_color": [255, 60, 60],
                "word_highlight": true
            }],
            "scenes": [
                {
                    "id": "s1",
                    "duration": 1.0,
                    "shader": "crystal_field",
                    "transition": { "kind": transition_kind, "duration": 0.4 },
                    "layers": [{
                        "id": "vec1",
                        "x": { "keyframes": [
                            { "time": 0.0, "value": 0.25, "easing": "easeInOut" },
                            { "time": 1.0, "value": 0.75, "easing": "linear" }
                        ]},
                        "y": { "spring": { "from": 0.3, "to": 0.6, "stiffness": 150.0, "damping": 12.0 } },
                        "width": 0.35, "height": 0.35,
                        "kind": {
                            "type": "vector",
                            "paths": [{
                                "d": svg_star,
                                "fill": [255, 200, 40, 255],
                                "stroke": [20, 20, 20, 255],
                                "stroke_width": 2.0,
                                "fill_rule": fill_rule,
                                "viewbox": [0.0, 0.0, 100.0, 100.0]
                            }]
                        }
                    }]
                },
                {
                    "id": "s2",
                    "duration": 1.0,
                    "shader": "speed_beam"
                }
            ]
        });
        fs::write(&p, j.to_string()).unwrap();
        FilmSpec::load(&p).unwrap()
    };

    let spec_even_odd = make_vec_spec("even_odd", "crossfade");
    let spec_non_zero = make_vec_spec("non_zero", "wipe");
    assert!((spec_even_odd.total_duration() - 1.6).abs() < 1e-4);

    // Keyframe + spring + subtitle highlight moves pixels between frame 0 and frame 4
    let f0 = eng.render_frame_rgba(&spec_even_odd, 0);
    let f4 = eng.render_frame_rgba(&spec_even_odd, 4);
    assert!(l1_diff(&f0, &f4) > 0, "animated vector + karaoke subtitle must change over frames");

    // EvenOdd (hollow center) vs NonZero (filled center) must differ
    let f0_nz = eng.render_frame_rgba(&spec_non_zero, 0);
    assert!(
        l1_diff(&f0, &f0_nz) > 0,
        "EvenOdd vs NonZero SVG fill_rule must produce distinct pixels"
    );

    // Midpoint transition frame 8 (t=0.8s inside [0.6, 1.0)) differs across Crossfade vs Wipe
    let tr_cf = eng.render_frame_rgba(&spec_even_odd, 8);
    let tr_wipe = eng.render_frame_rgba(&spec_non_zero, 8);
    assert!(
        l1_diff(&tr_cf, &tr_wipe) > 0,
        "transition midpoint must reflect transition kind"
    );
}

#[test]
fn p1_05_multitrack_audio_mix_sidechain_ducking_and_mp4_mux() {
    let _guard = heavy_lock();
    let Some(mut eng) = create_engine_or_skip(320, 180) else {
        return;
    };

    let dir = TempDirGuard::new("audio_duck");
    let music_wav = dir.path().join("music.wav");
    let voice_wav = dir.path().join("voice.wav");

    // Music: continuous 2.0s 220Hz sine
    write_sine_wav(&music_wav, 2.0, 220.0, 0.25);

    // Voice: silent in [0.0, 0.5), active 1kHz tone in [0.5, 1.5), silent in [1.5, 2.0)
    let sr = 48_000usize;
    let mut voice_samples = vec![0.0f32; sr * 2 * 2];
    for f in (sr / 2)..(sr * 3 / 2) {
        let s = (2.0 * PI * 1000.0 * (f as f32 / sr as f32)).sin() * 0.45;
        voice_samples[f * 2] = s;
        voice_samples[f * 2 + 1] = s;
    }
    audio::write_wav_f32(&voice_wav, &voice_samples, sr as u32).expect("write voice.wav");

    let build_spec = |duck_db: f32, file_name: &str| {
        let p = dir.path().join(file_name);
        let j = json!({
            "title": "Ducking Test",
            "width": 320, "height": 180, "fps": 10,
            "audio_tracks": [
                {
                    "id": "voice",
                    "path": "voice.wav",
                    "start": 0.0,
                    "volume": 1.0
                },
                {
                    "id": "music",
                    "path": "music.wav",
                    "start": 0.0,
                    "volume": 1.0,
                    "fade_in": 0.05,
                    "fade_out": 0.05,
                    "duck_under": "voice",
                    "duck_db": duck_db,
                    "duck_attack": 0.02,
                    "duck_release": 0.05
                }
            ],
            "scenes": [{ "id": "s1", "duration": 2.0, "shader": "crystal_field" }]
        });
        fs::write(&p, j.to_string()).unwrap();
        FilmSpec::load(&p).unwrap()
    };

    let spec_ducked = build_spec(-24.0, "ducked.json");
    let spec_unducked = build_spec(0.0, "unducked.json");

    let (buf_ducked, _) = audio::render_film_audio(&spec_ducked, 2.0)
        .unwrap()
        .expect("ducked mix");
    let (buf_unducked, _) = audio::render_film_audio(&spec_unducked, 2.0)
        .unwrap()
        .expect("unducked mix");

    let rms_window = |buf: &[f32], start_s: f32, end_s: f32| -> f64 {
        let s0 = (start_s * 48_000.0) as usize * 2;
        let s1 = ((end_s * 48_000.0) as usize * 2).min(buf.len());
        let slice = &buf[s0..s1];
        let sum_sq: f64 = slice.iter().map(|&x| (x as f64) * (x as f64)).sum();
        (sum_sq / slice.len() as f64).sqrt()
    };

    // Before voice starts [0.1, 0.4]: ducked and unducked should match closely
    let pre_ducked = rms_window(&buf_ducked, 0.1, 0.4);
    let pre_unducked = rms_window(&buf_unducked, 0.1, 0.4);
    assert!((pre_ducked - pre_unducked).abs() < 1e-3);

    // During voice [0.7, 1.3]: ducked mix has significantly lower RMS than unducked
    let mid_ducked = rms_window(&buf_ducked, 0.7, 1.3);
    let mid_unducked = rms_window(&buf_unducked, 0.7, 1.3);
    assert!(
        mid_ducked < mid_unducked * 0.9,
        "expected sidechain ducking to reduce energy: mid_ducked={mid_ducked}, mid_unducked={mid_unducked}"
    );

    // Render MP4 and verify muxed audio stream with ffprobe
    let out_mp4 = dir.path().join("ducked_mix.mp4");
    let (nf, _) = eng.render_mp4(&spec_ducked, &out_mp4).expect("render ducked mp4");
    assert_eq!(nf, 20);
    let probe = Command::new("ffprobe")
        .args(["-v", "error", "-show_streams", "-of", "json"])
        .arg(&out_mp4)
        .output()
        .expect("ffprobe");
    assert!(probe.status.success());
    let parsed: Value = serde_json::from_slice(&probe.stdout).unwrap();
    let streams = parsed["streams"].as_array().unwrap();
    assert!(streams.iter().any(|s| s["codec_type"] == "audio"));
}

#[test]
fn p2_01_3d_gltf_glb_pbr_sparse_sdf_and_orbit_camera() {
    let _guard = heavy_lock();
    let Some(mut eng) = create_engine_or_skip(320, 180) else {
        return;
    };

    let dir = TempDirGuard::new("scene3d_glb");
    let glb_path = dir.path().join("tri.glb");
    write_minimal_triangle_glb(&glb_path);

    let parsed_meshes = gltf_scene::load_gltf(&glb_path).expect("load_gltf(.glb)");
    assert_eq!(parsed_meshes.len(), 1);
    assert_eq!(parsed_meshes[0].vertices.len(), 3);
    assert_eq!(parsed_meshes[0].indices, vec![0, 1, 2]);

    let film_path = dir.path().join("scene3d.json");
    let film_json = json!({
        "title": "Scene3D Hybrid",
        "width": 320, "height": 180, "fps": 10,
        "scenes": [{
            "id": "s3d",
            "duration": 1.0,
            "shader": "crystal_field",
            "layers": [{
                "id": "view3d",
                "x": 0.5, "y": 0.5, "width": 0.9, "height": 0.9,
                "kind": {
                    "type": "scene3d",
                    "background": [0.04, 0.06, 0.1, 0.85],
                    "camera": {
                        "orbit": {
                            "center": [0.0, 0.0, 0.0],
                            "radius": 3.5,
                            "azimuth_deg": { "keyframes": [
                                { "time": 0.0, "value": 0.0 },
                                { "time": 1.0, "value": 75.0 }
                            ]},
                            "elevation_deg": 18.0
                        }
                    },
                    "meshes": [
                        {
                            "gltf_path": "tri.glb",
                            "position": [-0.8, 0.0, 0.0],
                            "material": { "base_color": [0.95, 0.4, 0.2, 1.0], "metallic": 0.3, "roughness": 0.35 }
                        },
                        {
                            "primitive": "box",
                            "position": [0.9, 0.0, 0.0],
                            "scale": [0.7, 0.7, 0.7],
                            "material": { "base_color": [0.2, 0.8, 0.95, 1.0], "metallic": 0.6, "roughness": 0.25 }
                        }
                    ],
                    "sdf_nodes": [
                        {
                            "shape": "sphere",
                            "op": "union",
                            "position": [0.0, 0.2, 0.2],
                            "size": [0.55, 0.55, 0.55],
                            "material": { "base_color": [0.95, 0.85, 0.2, 1.0], "metallic": 0.1, "roughness": 0.2 }
                        },
                        {
                            "shape": "box",
                            "op": "smooth_union",
                            "smooth_k": 0.2,
                            "position": [0.0, -0.35, 0.2],
                            "size": [0.45, 0.35, 0.45],
                            "material": { "base_color": [0.4, 0.95, 0.5, 1.0], "metallic": 0.2, "roughness": 0.3 }
                        }
                    ],
                    "lights": [{
                        "direction": [-0.5, -1.0, -0.6],
                        "color": [1.0, 0.98, 0.95],
                        "intensity": 2.4
                    }]
                }
            }]
        }]
    });
    fs::write(&film_path, film_json.to_string()).expect("write scene3d.json");
    let spec = FilmSpec::load(&film_path).expect("load scene3d.json");

    let px0 = eng.render_frame_rgba(&spec, 0);
    let px8 = eng.render_frame_rgba(&spec, 8);
    assert!(
        l1_diff(&px0, &px8) > 0,
        "orbiting 3D camera over glTF + PBR + sparse SDF must produce distinct frames"
    );
}

#[test]
fn p2_02_bs1770_4_loudness_matches_ffmpeg_ebur128_and_beat_grid() {
    let _guard = heavy_lock();
    let dir = TempDirGuard::new("loudness_beat");
    let wav_path = dir.path().join("tone_3s.wav");
    write_sine_wav(&wav_path, 3.0, 1000.0, 0.125); // ~ -18 dBFS peak

    let report = audio::measure_file_loudness(&wav_path).expect("measure_file_loudness");

    // Measure same file with `ffmpeg -af ebur128=framelog=verbose -f null -`
    let ff_out = Command::new("ffmpeg")
        .args(["-nostats", "-i"])
        .arg(&wav_path)
        .args(["-af", "ebur128=framelog=verbose", "-f", "null", "-"])
        .output()
        .expect("run ffmpeg ebur128");
    assert!(ff_out.status.success());
    let stderr = String::from_utf8_lossy(&ff_out.stderr);
    let ff_lufs = parse_ffmpeg_ebur128_integrated(&stderr)
        .unwrap_or_else(|| panic!("could not parse ffmpeg ebur128 Integrated LUFS from:\n{stderr}"));

    let delta = (report.integrated_lufs - ff_lufs).abs();
    assert!(
        delta <= 0.5,
        "BS.1770-4 integrated LUFS ({}) must be within +-0.5 LU of ffmpeg ebur128 ({ff_lufs}), delta={delta}",
        report.integrated_lufs
    );

    // Verify CLI `oxidereel loudness`
    let cli_out = Command::new(bin_path())
        .arg("loudness")
        .arg(&wav_path)
        .args(["--target-lufs", "-14.0"])
        .output()
        .expect("run oxidereel loudness");
    assert!(
        cli_out.status.success(),
        "oxidereel loudness failed: {}",
        String::from_utf8_lossy(&cli_out.stderr)
    );
    let cli_json: Value = serde_json::from_slice(&cli_out.stdout).expect("valid loudness JSON");
    assert_eq!(cli_json["ok"], true);
    let cli_lufs = cli_json["integrated_lufs"].as_f64().unwrap() as f32;
    assert!((cli_lufs - report.integrated_lufs).abs() < 0.01);

    // Normalize via target_lufs = -14.0 and verify via ffmpeg ebur128
    let norm_film = dir.path().join("norm.json");
    fs::write(
        &norm_film,
        json!({
            "title": "Normalize Audio",
            "width": 320, "height": 180, "fps": 10,
            "audio": "tone_3s.wav",
            "target_lufs": -14.0,
            "target_true_peak": -1.0,
            "scenes": [{ "id": "s1", "duration": 3.0, "shader": "crystal_field" }]
        })
        .to_string(),
    )
    .unwrap();
    let norm_spec = FilmSpec::load(&norm_film).unwrap();
    let (norm_samples, norm_rep) = audio::render_film_audio(&norm_spec, 3.0).unwrap().unwrap();
    let norm_wav = dir.path().join("norm_out.wav");
    audio::write_wav_f32(&norm_wav, &norm_samples, 48_000).unwrap();

    let ff_norm = Command::new("ffmpeg")
        .args(["-nostats", "-i"])
        .arg(&norm_wav)
        .args(["-af", "ebur128=framelog=verbose", "-f", "null", "-"])
        .output()
        .expect("run ffmpeg ebur128 on normalized");
    let ff_norm_lufs =
        parse_ffmpeg_ebur128_integrated(&String::from_utf8_lossy(&ff_norm.stderr)).unwrap();
    assert!(
        (ff_norm_lufs - (-14.0)).abs() <= 0.5,
        "normalized WAV ffmpeg ebur128={ff_norm_lufs} (oxidereel={}), expected -14.0 +- 0.5",
        norm_rep.integrated_lufs
    );

    // Verify BeatGrid + BeatReactive layer modulation on GPU
    if let Some(mut eng) = create_engine_or_skip(320, 180) {
        let beat_film = dir.path().join("beat.json");
        fs::write(
            &beat_film,
            json!({
                "title": "Beat Reactive",
                "width": 320, "height": 180, "fps": 20,
                "beat_grid": { "bpm": 120.0, "offset": 0.0, "beats_per_bar": 4 },
                "scenes": [{
                    "id": "b1", "duration": 1.0, "shader": "crystal_field",
                    "layers": [{
                        "id": "pulse_box",
                        "x": 0.5, "y": 0.5,
                        "width": { "beat": { "base": 0.25, "amplitude": 0.25, "decay": 1.0 } },
                        "height": { "beat": { "base": 0.25, "amplitude": 0.25, "decay": 1.0 } },
                        "kind": {
                            "type": "vector",
                            "paths": [{
                                "d": "M 0 0 L 100 0 L 100 100 L 0 100 Z",
                                "fill": [255, 100, 50, 255],
                                "viewbox": [0.0, 0.0, 100.0, 100.0]
                            }]
                        }
                    }]
                }]
            })
            .to_string(),
        )
        .unwrap();
        let beat_spec = FilmSpec::load(&beat_film).unwrap();
        let on_beat = eng.render_frame_rgba(&beat_spec, 0); // t=0.0s, beat_pulse=1.0
        let off_beat = eng.render_frame_rgba(&beat_spec, 5); // t=0.25s, half beat
        assert!(
            l1_diff(&on_beat, &off_beat) > 0,
            "BeatGrid must modulate BeatReactive layer pixels between on-beat and off-beat"
        );
    }
}

fn parse_ffmpeg_ebur128_integrated(stderr: &str) -> Option<f32> {
    // Summary block contains "    I:         -18.3 LUFS"
    let mut last_i: Option<f32> = None;
    for line in stderr.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("I:") {
            let num_part = rest.split_whitespace().next()?;
            if let Ok(val) = num_part.parse::<f32>() {
                last_i = Some(val);
            }
        }
    }
    last_i
}

#[test]
fn p2_03_input_props_template_renders_identically_to_concrete_scene() {
    let _guard = heavy_lock();
    let Some(mut eng) = create_engine_or_skip(320, 180) else {
        return;
    };

    let dir = TempDirGuard::new("tpl_render");
    let tpl_path = dir.path().join("tpl.json");
    let concrete_path = dir.path().join("concrete.json");

    fs::write(
        &tpl_path,
        json!({
            "title": "Template Render",
            "width": 320, "height": 180, "fps": 10,
            "templates": {
                "hero": {
                    "params": { "shade": "prism_split", "dur": 1.0 },
                    "scenes": [{
                        "id": "{{id}}",
                        "duration": { "$prop": "dur" },
                        "shader": "{{shade}}",
                        "overlays": [{ "text": "{{title}}", "x": 0.5, "y": 0.5, "size": 30.0 }]
                    }]
                }
            },
            "scenes": [{
                "id": "s1",
                "template": "hero",
                "inputProps": { "title": "REUSABLE", "shade": "shield_block", "dur": 1.5 }
            }]
        })
        .to_string(),
    )
    .unwrap();

    fs::write(
        &concrete_path,
        json!({
            "title": "Template Render",
            "width": 320, "height": 180, "fps": 10,
            "scenes": [{
                "id": "s1",
                "duration": 1.5,
                "shader": "shield_block",
                "overlays": [{ "text": "REUSABLE", "x": 0.5, "y": 0.5, "size": 30.0 }]
            }]
        })
        .to_string(),
    )
    .unwrap();

    let tpl_spec = FilmSpec::load(&tpl_path).unwrap();
    let con_spec = FilmSpec::load(&concrete_path).unwrap();
    assert_eq!(
        eng.render_frame_rgba(&tpl_spec, 5),
        eng.render_frame_rgba(&con_spec, 5),
        "template with inputProps must render identically to concrete expanded spec"
    );
}

#[test]
fn p2_04_sharded_render_and_merge_equivalence_ssim_over_0999() {
    let _guard = heavy_lock();
    let dir = TempDirGuard::new("shard_merge");
    let wav_path = dir.path().join("bed.wav");
    write_sine_wav(&wav_path, 2.0, 330.0, 0.2);

    let film_path = dir.path().join("film.json");
    fs::write(
        &film_path,
        json!({
            "title": "Sharded Parity",
            "width": 640, "height": 360, "fps": 10,
            "crt_strength": 0.0,
            "params": { "grain": 0.0 },
            "audio": "bed.wav",
            "scenes": [
                { "id": "s1", "duration": 1.0, "shader": "crystal_field", "accent": [0.1, 0.2, 0.9] },
                { "id": "s2", "duration": 1.0, "shader": "crt_poweroff", "accent": [0.95, 0.85, 0.2] }
            ]
        })
        .to_string(),
    )
    .unwrap();

    let full_mp4 = dir.path().join("full.mp4");
    let shard0_mp4 = dir.path().join("shard0.mp4");
    let shard1_mp4 = dir.path().join("shard1.mp4");
    let merged_mp4 = dir.path().join("merged.mp4");

    let r_full = Command::new(bin_path())
        .arg("render")
        .arg(&film_path)
        .arg("-o")
        .arg(&full_mp4)
        .output()
        .expect("render full");
    let r_full_err = String::from_utf8_lossy(&r_full.stderr);
    if !r_full.status.success() && should_skip_no_gpu(&r_full_err) {
        eprintln!("[SKIP] {r_full_err}");
        return;
    }
    assert!(r_full.status.success(), "full render failed: {r_full_err}");

    let r_s0 = Command::new(bin_path())
        .arg("shard")
        .arg(&film_path)
        .args(["--start-frame", "0", "--end-frame", "10", "-o"])
        .arg(&shard0_mp4)
        .output()
        .expect("render shard0");
    assert!(
        r_s0.status.success(),
        "shard0 failed: {}",
        String::from_utf8_lossy(&r_s0.stderr)
    );

    let r_s1 = Command::new(bin_path())
        .arg("shard")
        .arg(&film_path)
        .args(["--start-frame", "10", "--end-frame", "20", "-o"])
        .arg(&shard1_mp4)
        .output()
        .expect("render shard1");
    assert!(
        r_s1.status.success(),
        "shard1 failed: {}",
        String::from_utf8_lossy(&r_s1.stderr)
    );

    let r_merge = Command::new(bin_path())
        .arg("merge")
        .arg(&shard0_mp4)
        .arg(&shard1_mp4)
        .arg("-o")
        .arg(&merged_mp4)
        .arg("--film")
        .arg(&film_path)
        .output()
        .expect("merge shards");
    assert!(
        r_merge.status.success(),
        "merge failed: {}",
        String::from_utf8_lossy(&r_merge.stderr)
    );

    // ffprobe checks on both full.mp4 and merged.mp4
    for (label, path) in [("full", &full_mp4), ("merged", &merged_mp4)] {
        let probe = Command::new("ffprobe")
            .args(["-v", "error", "-show_streams", "-of", "json"])
            .arg(path)
            .output()
            .expect("ffprobe");
        assert!(probe.status.success());
        let parsed: Value = serde_json::from_slice(&probe.stdout).unwrap();
        let streams = parsed["streams"].as_array().unwrap();
        let v = streams
            .iter()
            .find(|s| s["codec_type"] == "video")
            .expect("video stream");
        assert_eq!(v["codec_name"], "h264", "{label}");
        assert_eq!(v["width"], 640, "{label}");
        assert_eq!(v["height"], 360, "{label}");
        assert_eq!(v["nb_frames"], "20", "{label}");
        assert!(
            streams.iter().any(|s| s["codec_type"] == "audio"),
            "{label} missing muxed audio stream"
        );
    }

    // Decode all 20 frames from both MP4s via ffmpeg and check per-frame SSIM > 0.999
    let decode_raw = |mp4: &Path| -> Vec<u8> {
        let out = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(mp4)
            .args(["-f", "rawvideo", "-pix_fmt", "rgba", "-"])
            .output()
            .expect("decode mp4 to raw rgba");
        assert!(out.status.success());
        out.stdout
    };

    let raw_full = decode_raw(&full_mp4);
    let raw_merged = decode_raw(&merged_mp4);
    let frame_bytes = 640 * 360 * 4;
    assert_eq!(raw_full.len(), 20 * frame_bytes);
    assert_eq!(raw_merged.len(), 20 * frame_bytes);

    let mut ssim_sum = 0.0;
    for f in 0..20 {
        let a = &raw_full[f * frame_bytes..(f + 1) * frame_bytes];
        let b = &raw_merged[f * frame_bytes..(f + 1) * frame_bytes];
        let ssim = ssim_rgba(a, b, 640, 360);
        assert!(
            ssim > 0.995,
            "frame {f} sharded/merged SSIM ({ssim}) must be > 0.995"
        );
        ssim_sum += ssim;
    }
    let mean_ssim = ssim_sum / 20.0;
    assert!(
        mean_ssim > 0.999,
        "mean sharded/merged SSIM ({mean_ssim}) must be > 0.999"
    );

    // Also verify FFmpeg's own -lavfi ssim reports All > 0.999
    let ff_ssim = Command::new("ffmpeg")
        .args(["-i"])
        .arg(&full_mp4)
        .args(["-i"])
        .arg(&merged_mp4)
        .args(["-lavfi", "ssim", "-f", "null", "-"])
        .output()
        .expect("ffmpeg ssim");
    assert!(ff_ssim.status.success());
    let ssim_err = String::from_utf8_lossy(&ff_ssim.stderr);
    let all_ssim = ssim_err
        .lines()
        .rev()
        .find_map(|l| l.split("All:").nth(1))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|num| num.parse::<f64>().ok())
        .unwrap_or_else(|| panic!("failed to parse ffmpeg ssim All: from:\n{ssim_err}"));
    assert!(
        all_ssim > 0.999,
        "ffmpeg -lavfi ssim All ({all_ssim}) must be > 0.999"
    );
}

#[test]
fn p2_05_live_preview_http_and_websocket_port_0_roundtrip() {
    let _guard = heavy_lock();
    let dir = TempDirGuard::new("preview_srv");
    let film_path = dir.path().join("preview.json");
    fs::write(
        &film_path,
        json!({
            "title": "Preview Server Film",
            "width": 160, "height": 90, "fps": 10,
            "crt_strength": 0.4,
            "scenes": [{ "id": "p1", "duration": 1.0, "shader": "crystal_field" }]
        })
        .to_string(),
    )
    .unwrap();

    let handle = match preview::start_preview_server(PreviewServerConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        film_path: film_path.clone(),
        force_fallback: false,
    }) {
        Ok(h) => h,
        Err(e) if should_skip_no_gpu(&e) => {
            eprintln!("[SKIP] {e}");
            return;
        }
        Err(e) => panic!("start_preview_server failed: {e}"),
    };
    let addr = handle.addr();
    assert_ne!(addr.port(), 0);

    let http_get = |req_path: &str| -> (String, Vec<u8>) {
        let mut stream = TcpStream::connect(addr).expect("connect http");
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let req = format!(
            "GET {req_path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
            addr.port()
        );
        stream.write_all(req.as_bytes()).unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header separator");
        let headers = String::from_utf8_lossy(&raw[..split]).to_string();
        let body = raw[split + 4..].to_vec();
        (headers, body)
    };

    let (hdr_root, body_root) = http_get("/");
    assert!(hdr_root.starts_with("HTTP/1.1 200 OK"));
    let html = String::from_utf8_lossy(&body_root);
    assert!(html.contains("<canvas"), "expected HTML5 canvas preview UI");

    let (hdr_spec, body_spec) = http_get("/api/spec");
    assert!(hdr_spec.starts_with("HTTP/1.1 200 OK"));
    let spec_json: Value = serde_json::from_slice(&body_spec).unwrap();
    assert_eq!(spec_json["width"], 160);
    assert_eq!(spec_json["height"], 90);
    assert_eq!(spec_json["total_frames"], 10);

    let (hdr_png, body_png) = http_get("/api/frame/0?crt_strength=0.1");
    assert!(hdr_png.starts_with("HTTP/1.1 200 OK"));
    assert!(body_png.starts_with(b"\x89PNG\r\n\x1a\n"));

    // RFC 6455 WebSocket round-trip
    let mut ws = TcpStream::connect(addr).expect("connect ws");
    let _ = ws.set_read_timeout(Some(Duration::from_secs(5)));
    let ws_key = "dGhlIHNhbXBsZSBub25jZQ==";
    let handshake = format!(
        "GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n\r\n",
        addr.port()
    );
    ws.write_all(handshake.as_bytes()).unwrap();

    let mut reader = BufReader::new(ws.try_clone().unwrap());
    let mut resp_headers = String::new();
    loop {
        let mut line = String::new();
        use std::io::BufRead;
        let n = reader.read_line(&mut line).unwrap();
        if n == 0 || line == "\r\n" {
            break;
        }
        resp_headers.push_str(&line);
    }
    assert!(resp_headers.contains("101 Switching Protocols"));
    let expected_accept = preview::compute_ws_accept(ws_key);
    assert!(resp_headers.contains(&expected_accept));

    // Masked Ping -> Pong
    send_ws_masked_frame(&mut ws, 0x9, b"ox-ping");
    let (op_pong, pl_pong) = read_ws_server_frame(&mut ws);
    assert_eq!(op_pong, 0xA);
    assert_eq!(pl_pong, b"ox-ping");

    // Masked render command -> PNG base64 frame
    let cmd = json!({
        "type": "render",
        "frame": 3,
        "overrides": { "speed": 2.0 }
    })
    .to_string();
    send_ws_masked_frame(&mut ws, 0x1, cmd.as_bytes());
    let (op_txt, pl_txt) = read_ws_server_frame(&mut ws);
    assert_eq!(op_txt, 0x1);
    let reply: Value = serde_json::from_slice(&pl_txt).unwrap();
    assert_eq!(reply["type"], "frame");
    assert_eq!(reply["frame"], 3);
    let png_b64 = reply["png_base64"].as_str().unwrap();
    let decoded_png = decode_base64_str(png_b64);
    assert!(decoded_png.starts_with(b"\x89PNG\r\n\x1a\n"));

    // Clean close
    send_ws_masked_frame(&mut ws, 0x8, &1000u16.to_be_bytes());
    drop(ws);
    handle.shutdown();
    handle.join();
}

#[test]
fn p2_06_pick_and_contact_sheet_cli_and_mcp() {
    let _guard = heavy_lock();
    let dir = TempDirGuard::new("pick_sheet");
    let film_path = dir.path().join("film.json");
    fs::write(
        &film_path,
        json!({
            "title": "Pick & Sheet",
            "width": 320, "height": 180, "fps": 10,
            "scenes": [
                { "id": "s1", "duration": 0.6, "shader": "crystal_field" },
                { "id": "s2", "duration": 0.6, "shader": "speed_beam" }
            ]
        })
        .to_string(),
    )
    .unwrap();

    // 1. CLI `frame --pick`
    let pick_dir1 = dir.path().join("pick1");
    let out1 = Command::new(bin_path())
        .arg("frame")
        .arg(&film_path)
        .args(["--pick", "0,5,10", "-o"])
        .arg(&pick_dir1)
        .output()
        .expect("run frame --pick");
    let err1 = String::from_utf8_lossy(&out1.stderr);
    if !out1.status.success() && should_skip_no_gpu(&err1) {
        eprintln!("[SKIP] {err1}");
        return;
    }
    assert!(out1.status.success(), "frame --pick failed: {err1}");
    for f in [0, 5, 10] {
        let p = pick_dir1.join(format!("frame_{f:04}.png"));
        let (w, h, _) = decode_png_rgba(&p);
        assert_eq!((w, h), (320, 180));
    }

    // 2. CLI `pick`
    let pick_dir2 = dir.path().join("pick2");
    let out2 = Command::new(bin_path())
        .arg("pick")
        .arg(&film_path)
        .args(["--frames", "1,7", "-o"])
        .arg(&pick_dir2)
        .output()
        .expect("run pick");
    assert!(out2.status.success());
    assert!(pick_dir2.join("frame_0001.png").exists());
    assert!(pick_dir2.join("frame_0007.png").exists());

    // 3. CLI `contact-sheet`
    let sheet_png = dir.path().join("sheet.png");
    let out3 = Command::new(bin_path())
        .arg("contact-sheet")
        .arg(&film_path)
        .arg("-o")
        .arg(&sheet_png)
        .args(["--cols", "3", "--rows", "1", "--thumb-width", "160"])
        .output()
        .expect("run contact-sheet");
    assert!(
        out3.status.success(),
        "contact-sheet failed: {}",
        String::from_utf8_lossy(&out3.stderr)
    );
    let (sw, sh, s_rgba) = decode_png_rgba(&sheet_png);
    assert_eq!(sw, 3 * 160 + 4 * 12);
    assert!(sh > 90);
    assert!(s_rgba.as_chunks::<4>().0.iter().any(|px| px[0] > 30 || px[2] > 30));

    // 4. MCP `oxidereel_pick` & `oxidereel_contact_sheet`
    let mcp_pick_dir = dir.path().join("mcp_pick");
    let mcp_sheet = dir.path().join("mcp_sheet.png");
    let reqs = [
        json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {
                "name": "oxidereel_pick",
                "arguments": {
                    "film_path": film_path.to_string_lossy(),
                    "frames": [0, 8],
                    "out_dir": mcp_pick_dir.to_string_lossy()
                }
            }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {
                "name": "oxidereel_contact_sheet",
                "arguments": {
                    "film_path": film_path.to_string_lossy(),
                    "out_path": mcp_sheet.to_string_lossy(),
                    "cols": 2, "rows": 2, "thumb_width": 160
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
        .expect("spawn mcp");
    {
        let mut stdin = child.stdin.take().unwrap();
        for l in &reqs {
            writeln!(stdin, "{l}").unwrap();
        }
        stdin.flush().unwrap();
    }
    let mcp_out = child.wait_with_output().unwrap();
    assert!(mcp_out.status.success());
    let stdout = String::from_utf8_lossy(&mcp_out.stdout);
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 2);
    assert!(mcp_pick_dir.join("frame_0000.png").exists());
    assert!(mcp_pick_dir.join("frame_0008.png").exists());
    assert!(mcp_sheet.exists());
}
