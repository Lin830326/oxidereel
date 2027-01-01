use oxidereel::animation::{AnimatableF32, BeatExprSpec, EasingSpec, Keyframe, SpringSpec};
use oxidereel::subtitle::{
    active_cues, compute_word_highlights, detect_format, parse_subtitles, SubtitleFormat,
};
use oxidereel::timeline::{shader_name_to_id, BeatGridSpec, FilmSpec, TextAlign};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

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

    fn write_str(&self, content: &str) -> &Path {
        fs::write(&self.path, content).expect("failed to write temp test json");
        &self.path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn demo_film_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/demo_film.json")
}

#[test]
fn tl_01_load_demo_film_spec() {
    let spec = FilmSpec::load(&demo_film_path()).expect("demo_film.json should load");
    assert_eq!(spec.title, "OxideReel 1080p GPU Demo");
    assert_eq!(spec.width, 1920);
    assert_eq!(spec.height, 1080);
    assert_eq!(spec.fps, 30);
    assert_eq!(spec.scenes.len(), 5);
    assert!((spec.total_duration() - 12.3).abs() < 1e-4);
    assert_eq!(spec.total_frames(), 369);
    assert!((spec.crt_strength - 0.65).abs() < 1e-6);
    assert_eq!(spec.scenes[4].crt_strength, Some(0.0));
}

#[test]
fn tl_02_defaults_for_minimal_film_and_overlay() {
    let guard = TempFileGuard::new("tl_02_defaults", "json");
    let json = r#"{
        "title": "Minimal Film",
        "scenes": [
            {
                "id": "s1",
                "duration": 2.0,
                "shader": "crystal_field",
                "overlays": [
                    { "text": "HELLO", "x": 0.5, "y": 0.5 }
                ]
            }
        ]
    }"#;
    let spec = FilmSpec::load(guard.write_str(json)).expect("minimal film should load");
    assert_eq!(spec.width, 1920);
    assert_eq!(spec.height, 1080);
    assert_eq!(spec.fps, 30);
    assert_eq!(spec.crt_strength, 0.0);
    assert!(spec.audio.is_none());
    assert!(spec.params.is_empty());

    let scene = &spec.scenes[0];
    assert_eq!(scene.accent, [0.18, 0.92, 0.88]);
    assert_eq!(scene.crt_strength, None);
    assert_eq!(scene.overlays.len(), 1);

    let ov = &scene.overlays[0];
    assert_eq!(ov.size, 56.0);
    assert_eq!(ov.color, [242, 250, 252]);
    assert_eq!(ov.start, 0.0);
    assert!(ov.end.is_none());
    assert_eq!(ov.effective_end(scene.duration), scene.duration);
    assert_eq!(ov.fade, 0.25);
    assert_eq!(ov.tracking, 0.0);
    assert_eq!(ov.align, TextAlign::Center);
    assert!(ov.max_width.is_none());
    assert!(ov.line_height.is_none());
    assert!(ov.font_path.is_none());
}

#[test]
fn tl_03_apply_overrides_updates_crt_and_params() {
    let mut spec = FilmSpec::load(&demo_film_path()).expect("demo_film.json should load");
    spec.apply_overrides(&[
        ("crt_strength".to_string(), 0.25),
        ("custom_param".to_string(), 1.5),
    ]);
    assert!((spec.crt_strength - 0.25).abs() < 1e-6);
    assert_eq!(spec.params.get("custom_param"), Some(&1.5));
    assert!(!spec.params.contains_key("crt_strength"));
}

#[test]
fn tl_04_resolve_frame_boundaries_and_shader_ids() {
    let spec = FilmSpec::load(&demo_film_path()).expect("demo_film.json should load");

    let (idx0, t0, s0) = spec.resolve_frame(0);
    assert_eq!(idx0, 0);
    assert_eq!(t0, 0.0);
    assert_eq!(s0.id, "intro");

    let (idx89, t89, s89) = spec.resolve_frame(89);
    assert_eq!(idx89, 0);
    assert!((t89 - (89.0 / 30.0)).abs() < 1e-5);
    assert_eq!(s89.id, "intro");

    let (idx90, t90, s90) = spec.resolve_frame(90);
    assert_eq!(idx90, 1);
    assert!(t90.abs() < 1e-6);
    assert_eq!(s90.id, "shield");

    let (idx_clamped, t_clamped, s_clamped) = spec.resolve_frame(99_999);
    assert_eq!(idx_clamped, 4);
    assert_eq!(s_clamped.id, "poweroff");
    assert!(t_clamped <= s_clamped.duration);
    assert!((t_clamped - s_clamped.duration).abs() < 1e-6);

    let shader_cases = [
        ("crystal_field", 1),
        ("shield_block", 2),
        ("crt_metric", 3),
        ("speed_beam", 4),
        ("prism_split", 5),
        ("crt_poweroff", 6),
        ("unknown_shader", 1),
        ("", 1),
    ];
    for (name, expected_id) in shader_cases {
        assert_eq!(shader_name_to_id(name), expected_id, "shader: {name}");
    }
}

#[test]
fn tl_05_error_boundaries() {
    let missing_path = std::env::temp_dir().join(format!(
        "oxidereel_nonexistent_{}_{}.json",
        std::process::id(),
        TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    assert!(FilmSpec::load(&missing_path).is_err());

    let invalid_cases = [
        ("bad_json", "{not valid json"),
        ("empty_scenes", r#"{"title":"Empty","scenes":[]}"#),
        (
            "zero_width",
            r#"{"title":"W0","width":0,"scenes":[{"id":"a","duration":1.0,"shader":"crystal_field"}]}"#,
        ),
        (
            "zero_height",
            r#"{"title":"H0","height":0,"scenes":[{"id":"a","duration":1.0,"shader":"crystal_field"}]}"#,
        ),
        (
            "zero_fps",
            r#"{"title":"F0","fps":0,"scenes":[{"id":"a","duration":1.0,"shader":"crystal_field"}]}"#,
        ),
        (
            "zero_duration",
            r#"{"title":"D0","scenes":[{"id":"a","duration":0.0,"shader":"crystal_field"}]}"#,
        ),
        (
            "negative_duration",
            r#"{"title":"Dneg","scenes":[{"id":"a","duration":-1.5,"shader":"crystal_field"}]}"#,
        ),
    ];

    for (label, payload) in invalid_cases {
        let guard = TempFileGuard::new(&format!("tl_05_{label}"), "json");
        let res = FilmSpec::load(guard.write_str(payload));
        assert!(res.is_err(), "expected Err for case {label}, got Ok");
    }
}

#[test]
fn tl_06_overlay_end_and_relative_base_dir_resolution() {
    let guard = TempFileGuard::new("tl_06_rel", "json");
    let json = r#"{
        "title": "Relative Path Film",
        "audio": "assets/theme.wav",
        "font_path": "fonts/custom.ttf",
        "scenes": [
            {
                "id": "long",
                "duration": 1500.0,
                "shader": "crystal_field",
                "overlays": [
                    { "text": "UNBOUNDED", "start": 1000.0 },
                    { "text": "BOUNDED", "start": 1.0, "end": 4.5, "align": "right", "max_width": 0.6, "line_height": 1.4 }
                ]
            }
        ]
    }"#;
    let spec = FilmSpec::load(guard.write_str(json)).expect("film should load");
    let parent = guard.path.parent().expect("temp parent");
    assert_eq!(spec.base_dir.as_deref(), Some(parent));
    assert_eq!(
        spec.resolve_path(spec.audio.as_deref().unwrap()),
        parent.join("assets/theme.wav")
    );
    assert_eq!(
        spec.resolve_path(spec.font_path.as_deref().unwrap()),
        parent.join("fonts/custom.ttf")
    );

    let scene = &spec.scenes[0];
    assert_eq!(scene.overlays[0].end, None);
    assert_eq!(scene.overlays[0].effective_end(scene.duration), 1500.0);
    assert_eq!(scene.overlays[1].end, Some(4.5));
    assert_eq!(scene.overlays[1].effective_end(scene.duration), 4.5);
    assert_eq!(scene.overlays[1].align, TextAlign::Right);
    assert_eq!(scene.overlays[1].max_width, Some(0.6));
    assert_eq!(scene.overlays[1].line_height, Some(1.4));
}

#[test]
fn tl_07_layer_tree_cycle_and_unknown_ref_validation() {
    let invalid_layer_cases = [
        (
            "unknown_parent",
            r#"{"title":"L1","scenes":[{"id":"s","duration":1.0,"layers":[{"id":"a","parent":"missing","kind":{"type":"vector","paths":[]}}]}]}"#,
        ),
        (
            "unknown_mask",
            r#"{"title":"L2","scenes":[{"id":"s","duration":1.0,"layers":[{"id":"a","mask_layer":"missing","kind":{"type":"vector","paths":[]}}]}]}"#,
        ),
        (
            "parent_cycle",
            r#"{"title":"L3","scenes":[{"id":"s","duration":1.0,"layers":[{"id":"a","parent":"b","kind":{"type":"vector","paths":[]}},{"id":"b","parent":"a","kind":{"type":"vector","paths":[]}}]}]}"#,
        ),
        (
            "mask_cycle",
            r#"{"title":"L4","scenes":[{"id":"s","duration":1.0,"layers":[{"id":"a","mask_layer":"b","kind":{"type":"vector","paths":[]}},{"id":"b","mask_layer":"a","kind":{"type":"vector","paths":[]}}]}]}"#,
        ),
        (
            "mixed_parent_mask_cycle",
            r#"{"title":"L5","scenes":[{"id":"s","duration":1.0,"layers":[{"id":"a","parent":"b","kind":{"type":"vector","paths":[]}},{"id":"b","mask_layer":"a","kind":{"type":"vector","paths":[]}}]}]}"#,
        ),
        (
            "duplicate_id",
            r#"{"title":"L6","scenes":[{"id":"s","duration":1.0,"layers":[{"id":"dup","kind":{"type":"vector","paths":[]}},{"id":"dup","kind":{"type":"vector","paths":[]}}]}]}"#,
        ),
    ];

    for (label, payload) in invalid_layer_cases {
        let guard = TempFileGuard::new(&format!("tl_07_{label}"), "json");
        let res = FilmSpec::load(guard.write_str(payload));
        assert!(res.is_err(), "expected validation Err for {label}");
    }
}

#[test]
fn tl_08_overlapping_scene_transitions_and_beat_grid() {
    let guard = TempFileGuard::new("tl_08_transitions", "json");
    let json = r#"{
        "title": "Transitions",
        "fps": 10,
        "beat_grid": { "bpm": 120.0, "offset": 0.0, "beats_per_bar": 4 },
        "scenes": [
            {
                "id": "s1",
                "duration": 2.0,
                "shader": "crystal_field",
                "transition": { "kind": "crossfade", "duration": 0.5 }
            },
            {
                "id": "s2",
                "duration": 2.0,
                "shader": "speed_beam",
                "transition": { "kind": "wipe", "duration": 1.0 }
            }
        ]
    }"#;
    let spec = FilmSpec::load(guard.write_str(json)).expect("transition film should load");
    // 2.0 + 2.0 - 0.5 overlap (trailing scene transition is no-op) = 3.5s -> 35 frames
    assert!((spec.total_duration() - 3.5).abs() < 1e-5);
    assert_eq!(spec.total_frames(), 35);

    // At t = 1.7s (frame 17), inside [1.5, 2.0) overlap window: progress = (1.7 - 1.5)/0.5 = 0.4
    let res = spec.resolve_frame_with_transition(17);
    let tr = res.transition.expect("frame 17 should be inside transition");
    assert_eq!(tr.outgoing_idx, 0);
    assert_eq!(tr.incoming_idx, 1);
    assert!((tr.progress - 0.4).abs() < 1e-4);
    assert!((tr.outgoing_local_t - 1.7).abs() < 1e-4);
    assert!((tr.incoming_local_t - 0.2).abs() < 1e-4);

    // BeatGrid at 120 BPM (2 beats/sec): at t = 0.5s, beat_index = 1, phase = 0.0, pulse = 1.0
    let grid = BeatGridSpec {
        bpm: 120.0,
        offset: 0.0,
        beats_per_bar: 4,
    };
    let (b_idx, b_phase, b_pulse) = grid.evaluate(0.5);
    assert_eq!(b_idx, 1);
    assert!(b_phase.abs() < 1e-5);
    assert!((b_pulse - 1.0).abs() < 1e-5);
}

#[test]
fn tl_09_animation_keyframes_spring_and_beat_reactive() {
    let kf_anim = AnimatableF32::Keyframes {
        keyframes: vec![
            Keyframe {
                time: 0.0,
                value: 0.0,
                easing: EasingSpec::EaseInOutCubic,
            },
            Keyframe {
                time: 1.0,
                value: 100.0,
                easing: EasingSpec::Linear,
            },
        ],
    };
    assert!((kf_anim.evaluate(-0.5, 0.0) - 0.0).abs() < 1e-5);
    assert!((kf_anim.evaluate(0.5, 0.0) - 50.0).abs() < 1e-4);
    assert!((kf_anim.evaluate(1.5, 0.0) - 100.0).abs() < 1e-5);

    let bez = EasingSpec::CubicBezier(0.25, 0.1, 0.25, 1.0);
    let mid = bez.apply(0.5);
    assert!(mid > 0.5 && mid < 1.0, "ease cubic bezier mid={mid}");

    let spring = AnimatableF32::Spring {
        spring: SpringSpec {
            from: 0.0,
            to: 1.0,
            stiffness: 180.0,
            damping: 18.0,
            mass: 1.0,
            start: 0.2,
            initial_velocity: 0.0,
        },
    };
    assert_eq!(spring.evaluate(0.1, 0.0), 0.0);
    let s_mid = spring.evaluate(0.4, 0.0);
    let s_settled = spring.evaluate(3.0, 0.0);
    assert!(s_mid > 0.0 && s_mid < 1.5);
    assert!((s_settled - 1.0).abs() < 0.02, "settled={s_settled}");

    let beat = AnimatableF32::BeatReactive {
        beat: BeatExprSpec {
            base: 1.0,
            amplitude: 0.5,
            decay: 1.0,
            subdivision: 1.0,
        },
    };
    assert!((beat.evaluate(0.0, 1.0) - 1.5).abs() < 1e-5);
    assert!((beat.evaluate(0.0, 0.0) - 1.0).abs() < 1e-5);
}

#[test]
fn tl_10_templates_input_props_and_cycle_rejection() {
    let guard = TempFileGuard::new("tl_10_tpl", "json");
    let json = r#"{
        "title": "Template Expansion",
        "templates": {
            "card_scene": {
                "params": { "bg_shader": "crystal_field", "dur": 2.0 },
                "scenes": [
                    {
                        "id": "{{id}}",
                        "duration": { "$prop": "dur" },
                        "shader": "{{bg_shader}}",
                        "overlays": [
                            { "text": "Title: {{headline}}", "x": 0.5, "y": 0.5 }
                        ]
                    }
                ]
            }
        },
        "scenes": [
            {
                "id": "intro_card",
                "template": "card_scene",
                "inputProps": { "headline": "OxideReel v0.2", "bg_shader": "prism_split", "dur": 3.5 }
            }
        ]
    }"#;
    let spec = FilmSpec::load(guard.write_str(json)).expect("template film should load");
    assert_eq!(spec.scenes.len(), 1);
    assert_eq!(spec.scenes[0].id, "intro_card");
    assert!((spec.scenes[0].duration - 3.5).abs() < 1e-5);
    assert_eq!(spec.scenes[0].shader, "prism_split");
    assert_eq!(spec.scenes[0].overlays[0].text, "Title: OxideReel v0.2");

    let cyc_guard = TempFileGuard::new("tl_10_tpl_cycle", "json");
    let cycle_json = r#"{
        "title": "Template Cycle",
        "templates": {
            "a": { "scenes": [{ "template": "b" }] },
            "b": { "scenes": [{ "template": "a" }] }
        },
        "scenes": [{ "template": "a" }]
    }"#;
    assert!(FilmSpec::load(cyc_guard.write_str(cycle_json)).is_err());
}

#[test]
fn tl_11_subtitles_srt_vtt_ass_and_karaoke_highlights() {
    let srt = "1\n00:00:00,000 --> 00:00:02,000\nHello OxideReel World\n\n2\n00:00:02,500 --> 00:00:04,000\nSecond line\n";
    assert_eq!(detect_format(srt, None), SubtitleFormat::Srt);
    let srt_cues = parse_subtitles(srt, None, None).expect("parse SRT");
    assert_eq!(srt_cues.len(), 2);
    assert_eq!(active_cues(&srt_cues, 1.0).len(), 1);
    let hw = compute_word_highlights(&srt_cues[0], 0.8);
    assert_eq!(hw.len(), 3);
    assert!(hw.iter().any(|w| w.active));

    let vtt = "WEBVTT\n\n00:00.500 --> 00:02.500\nFast GPU Video\n";
    assert_eq!(detect_format(vtt, None), SubtitleFormat::Vtt);
    let vtt_cues = parse_subtitles(vtt, None, None).expect("parse VTT");
    assert_eq!(vtt_cues.len(), 1);
    assert!((vtt_cues[0].start - 0.5).abs() < 1e-4);

    let ass = "[Script Info]\nTitle: Demo\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\\k50}Rust {\\k150}Rules\n";
    assert_eq!(detect_format(ass, None), SubtitleFormat::Ass);
    let ass_cues = parse_subtitles(ass, None, None).expect("parse ASS");
    assert_eq!(ass_cues.len(), 1);
    assert_eq!(ass_cues[0].words.len(), 2);
    let h_early = compute_word_highlights(&ass_cues[0], 1.2);
    assert!(h_early[0].active);
    assert!(!h_early[1].active);
    let h_late = compute_word_highlights(&ass_cues[0], 2.0);
    assert!(h_late[1].active);
}

#[test]
fn tl_12_beat_grid_f64_exact_beats_and_scene_override_precedence() {
    // 1.8s @ 100 BPM = exact beat 3 (f32 previously rounded to 2.9999998 -> beat 2).
    let grid = BeatGridSpec {
        bpm: 100.0,
        offset: 0.0,
        beats_per_bar: 4,
    };
    let (idx, phase, pulse) = grid.evaluate(1.8);
    assert_eq!(idx, 3);
    assert!(phase.abs() < 1e-5, "expected phase ~0.0, got {phase}");
    assert!((pulse - 1.0).abs() < 1e-5, "expected pulse ~1.0, got {pulse}");

    // Non-finite offset must return zeros safely.
    let bad_grid = BeatGridSpec {
        bpm: 120.0,
        offset: f32::NAN,
        beats_per_bar: 4,
    };
    assert_eq!(bad_grid.evaluate(1.0), (0, 0.0, 0.0));

    // apply_overrides must also override scene-level crt_strength & scene.params.
    let mut spec = FilmSpec {
        crt_strength: 0.5,
        scenes: vec![oxidereel::timeline::SceneSpec {
            id: "s0".to_string(),
            duration: 2.0,
            crt_strength: Some(0.8),
            params: [("exposure".to_string(), 1.0)].into_iter().collect(),
            ..Default::default()
        }],
        ..Default::default()
    };
    spec.apply_overrides(&[
        ("crt_strength".to_string(), 0.0),
        ("exposure".to_string(), 2.5),
    ]);
    assert_eq!(spec.crt_strength, 0.0);
    assert_eq!(spec.scenes[0].crt_strength, Some(0.0));
    assert_eq!(spec.scenes[0].params.get("exposure"), Some(&2.5));
}
