use crate::animation::AnimatableF32;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilmSpec {
    #[serde(default = "default_title")]
    pub title: String,
    #[serde(default = "default_width")]
    pub width: u32,
    #[serde(default = "default_height")]
    pub height: u32,
    #[serde(default = "default_fps")]
    pub fps: u32,
    #[serde(default)]
    pub crt_strength: f32,
    #[serde(default)]
    pub audio: Option<String>,
    #[serde(default)]
    pub font_path: Option<String>,
    #[serde(default)]
    pub params: HashMap<String, f32>,
    #[serde(default)]
    pub scenes: Vec<SceneSpec>,
    #[serde(default)]
    pub audio_tracks: Vec<AudioTrackSpec>,
    #[serde(default)]
    pub subtitles: Vec<SubtitleTrackSpec>,
    #[serde(default)]
    pub beat_grid: Option<BeatGridSpec>,
    #[serde(default)]
    pub templates: HashMap<String, TemplateSpec>,
    #[serde(default)]
    pub target_lufs: Option<f32>,
    #[serde(default)]
    pub target_true_peak: Option<f32>,
    #[serde(skip)]
    pub base_dir: Option<PathBuf>,
}

impl Default for FilmSpec {
    fn default() -> Self {
        Self {
            title: default_title(),
            width: default_width(),
            height: default_height(),
            fps: default_fps(),
            crt_strength: 0.0,
            audio: None,
            font_path: None,
            params: HashMap::new(),
            scenes: Vec::new(),
            audio_tracks: Vec::new(),
            subtitles: Vec::new(),
            beat_grid: None,
            templates: HashMap::new(),
            target_lufs: None,
            target_true_peak: None,
            base_dir: None,
        }
    }
}

fn default_title() -> String {
    "OxideReel Film".to_string()
}
fn default_width() -> u32 {
    1920
}
fn default_height() -> u32 {
    1080
}
fn default_fps() -> u32 {
    30
}
fn default_shader() -> String {
    "crystal_field".to_string()
}
fn default_accent() -> [f32; 3] {
    [0.18, 0.92, 0.88]
}
fn default_size() -> f32 {
    56.0
}
fn default_text_color() -> [u8; 3] {
    [242, 250, 252]
}
fn default_fade() -> f32 {
    0.25
}
fn default_half() -> f32 {
    0.5
}
fn default_true() -> bool {
    true
}
fn default_one_f32() -> f32 {
    1.0
}
fn default_one_u32() -> u32 {
    1
}
fn default_anim_half() -> AnimatableF32 {
    AnimatableF32::Scalar(0.5)
}
fn default_anim_one() -> AnimatableF32 {
    AnimatableF32::Scalar(1.0)
}
fn default_anchor() -> [f32; 2] {
    [0.5, 0.5]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneSpec {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub duration: f32,
    /// Built-in GPU shader preset:
    /// "crystal_field" | "shield_block" | "crt_metric" | "speed_beam" | "prism_split" | "crt_poweroff"
    #[serde(default = "default_shader")]
    pub shader: String,
    #[serde(default = "default_accent")]
    pub accent: [f32; 3],
    #[serde(default)]
    pub crt_strength: Option<f32>,
    #[serde(default)]
    pub overlays: Vec<TextOverlay>,
    #[serde(default)]
    pub params: HashMap<String, f32>,
    #[serde(default)]
    pub layers: Vec<LayerSpec>,
    #[serde(default)]
    pub transition: Option<TransitionSpec>,
    #[serde(default)]
    pub subtitles: Vec<SubtitleTrackSpec>,
    #[serde(default, alias = "template")]
    pub template: Option<String>,
    #[serde(default, alias = "inputProps")]
    pub input_props: HashMap<String, serde_json::Value>,
}

impl Default for SceneSpec {
    fn default() -> Self {
        Self {
            id: String::new(),
            duration: 0.0,
            shader: default_shader(),
            accent: default_accent(),
            crt_strength: None,
            overlays: Vec::new(),
            params: HashMap::new(),
            layers: Vec::new(),
            transition: None,
            subtitles: Vec::new(),
            template: None,
            input_props: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum TextAlign {
    #[serde(alias = "Left")]
    Left,
    #[default]
    #[serde(alias = "Center")]
    Center,
    #[serde(alias = "Right")]
    Right,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextOverlay {
    #[serde(default)]
    pub text: String,
    /// Normalized screen anchor coordinates (0.0..1.0)
    #[serde(default = "default_half")]
    pub x: f32,
    #[serde(default = "default_half")]
    pub y: f32,
    #[serde(default = "default_size")]
    pub size: f32,
    #[serde(default = "default_text_color")]
    pub color: [u8; 3],
    #[serde(default)]
    pub start: f32,
    #[serde(default)]
    pub end: Option<f32>,
    #[serde(default = "default_fade")]
    pub fade: f32,
    #[serde(default)]
    pub tracking: f32,
    #[serde(default)]
    pub align: TextAlign,
    #[serde(default)]
    pub max_width: Option<f32>,
    #[serde(default)]
    pub line_height: Option<f32>,
    #[serde(default)]
    pub font_path: Option<String>,
}

impl Default for TextOverlay {
    fn default() -> Self {
        Self {
            text: String::new(),
            x: 0.5,
            y: 0.5,
            size: default_size(),
            color: default_text_color(),
            start: 0.0,
            end: None,
            fade: default_fade(),
            tracking: 0.0,
            align: TextAlign::Center,
            max_width: None,
            line_height: None,
            font_path: None,
        }
    }
}

impl TextOverlay {
    pub fn effective_end(&self, scene_duration: f32) -> f32 {
        self.end.unwrap_or(scene_duration)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FitMode {
    #[default]
    #[serde(alias = "Contain")]
    Contain,
    #[serde(alias = "Cover")]
    Cover,
    #[serde(alias = "Stretch")]
    Stretch,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    #[default]
    #[serde(alias = "Normal")]
    Normal,
    #[serde(alias = "Multiply")]
    Multiply,
    #[serde(alias = "Screen")]
    Screen,
    #[serde(alias = "Overlay")]
    Overlay,
    #[serde(alias = "Add")]
    Add,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MaskMode {
    #[default]
    #[serde(alias = "Alpha")]
    Alpha,
    #[serde(alias = "Luma")]
    Luma,
    #[serde(alias = "InvertedAlpha")]
    InvertedAlpha,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChromaKeySpec {
    #[serde(default = "default_chroma_color")]
    pub color: [u8; 3],
    #[serde(default = "default_chroma_similarity")]
    pub similarity: f32,
    #[serde(default = "default_chroma_smoothness")]
    pub smoothness: f32,
    #[serde(default = "default_chroma_spill")]
    pub spill: f32,
}

fn default_chroma_color() -> [u8; 3] {
    [0, 255, 0]
}
fn default_chroma_similarity() -> f32 {
    0.25
}
fn default_chroma_smoothness() -> f32 {
    0.08
}
fn default_chroma_spill() -> f32 {
    0.15
}

impl Default for ChromaKeySpec {
    fn default() -> Self {
        Self {
            color: default_chroma_color(),
            similarity: default_chroma_similarity(),
            smoothness: default_chroma_smoothness(),
            spill: default_chroma_spill(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterSpec {
    #[serde(default = "default_one_f32")]
    pub brightness: f32,
    #[serde(default = "default_one_f32")]
    pub contrast: f32,
    #[serde(default = "default_one_f32")]
    pub saturation: f32,
    #[serde(default)]
    pub blur: f32,
    #[serde(default)]
    pub grayscale: f32,
    #[serde(default)]
    pub sepia: f32,
    #[serde(default)]
    pub vignette: f32,
}

impl Default for FilterSpec {
    fn default() -> Self {
        Self {
            brightness: 1.0,
            contrast: 1.0,
            saturation: 1.0,
            blur: 0.0,
            grayscale: 0.0,
            sepia: 0.0,
            vignette: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerSpec {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default)]
    pub z_index: i32,
    #[serde(default = "default_true")]
    pub visible: bool,
    #[serde(default)]
    pub mask_only: bool,
    #[serde(default)]
    pub start: f32,
    #[serde(default)]
    pub end: Option<f32>,
    #[serde(default)]
    pub fade: f32,
    #[serde(default = "default_anim_half")]
    pub x: AnimatableF32,
    #[serde(default = "default_anim_half")]
    pub y: AnimatableF32,
    #[serde(default = "default_anim_one")]
    pub width: AnimatableF32,
    #[serde(default = "default_anim_one")]
    pub height: AnimatableF32,
    #[serde(default = "default_anchor")]
    pub anchor: [f32; 2],
    #[serde(default)]
    pub rotation: AnimatableF32,
    #[serde(default = "default_anim_one")]
    pub scale_x: AnimatableF32,
    #[serde(default = "default_anim_one")]
    pub scale_y: AnimatableF32,
    #[serde(default = "default_anim_one")]
    pub opacity: AnimatableF32,
    #[serde(default)]
    pub blend_mode: BlendMode,
    #[serde(default)]
    pub mask_layer: Option<String>,
    #[serde(default)]
    pub mask_mode: MaskMode,
    #[serde(default)]
    pub border_radius: f32,
    #[serde(default)]
    pub chroma_key: Option<ChromaKeySpec>,
    #[serde(default)]
    pub filters: Option<FilterSpec>,
    #[serde(default, alias = "template")]
    pub template: Option<String>,
    #[serde(default, alias = "inputProps")]
    pub input_props: HashMap<String, serde_json::Value>,
    #[serde(default)]
    pub kind: LayerKind,
}

impl Default for LayerSpec {
    fn default() -> Self {
        Self {
            id: None,
            parent: None,
            z_index: 0,
            visible: true,
            mask_only: false,
            start: 0.0,
            end: None,
            fade: 0.0,
            x: default_anim_half(),
            y: default_anim_half(),
            width: default_anim_one(),
            height: default_anim_one(),
            anchor: default_anchor(),
            rotation: AnimatableF32::Scalar(0.0),
            scale_x: default_anim_one(),
            scale_y: default_anim_one(),
            opacity: default_anim_one(),
            blend_mode: BlendMode::Normal,
            mask_layer: None,
            mask_mode: MaskMode::Alpha,
            border_radius: 0.0,
            chroma_key: None,
            filters: None,
            template: None,
            input_props: HashMap::new(),
            kind: LayerKind::default(),
        }
    }
}

impl LayerSpec {
    pub fn effective_end(&self, scene_duration: f32) -> f32 {
        self.end.unwrap_or(scene_duration)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LayerKind {
    #[serde(alias = "Image")]
    Image {
        source: String,
        #[serde(default)]
        fit: FitMode,
        #[serde(default)]
        crop: Option<[f32; 4]>,
        #[serde(default = "default_one_f32")]
        zoom_start: f32,
        #[serde(default = "default_one_f32")]
        zoom_end: f32,
        #[serde(default)]
        pan_start: [f32; 2],
        #[serde(default)]
        pan_end: [f32; 2],
    },
    #[serde(alias = "ImageSequence")]
    ImageSequence {
        pattern: String,
        #[serde(default)]
        sequence_fps: Option<f32>,
        #[serde(default)]
        start_index: u32,
        #[serde(default)]
        end_index: Option<u32>,
        #[serde(default)]
        loop_sequence: bool,
        #[serde(default)]
        fit: FitMode,
        #[serde(default)]
        crop: Option<[f32; 4]>,
        #[serde(default = "default_one_f32")]
        zoom_start: f32,
        #[serde(default = "default_one_f32")]
        zoom_end: f32,
        #[serde(default)]
        pan_start: [f32; 2],
        #[serde(default)]
        pan_end: [f32; 2],
    },
    #[serde(alias = "Video")]
    Video {
        source: String,
        #[serde(default)]
        trim_start: f32,
        #[serde(default)]
        trim_end: Option<f32>,
        #[serde(default)]
        loop_video: bool,
        #[serde(default = "default_one_f32")]
        playback_rate: f32,
        #[serde(default)]
        fit: FitMode,
        #[serde(default)]
        crop: Option<[f32; 4]>,
        #[serde(default = "default_one_f32")]
        zoom_start: f32,
        #[serde(default = "default_one_f32")]
        zoom_end: f32,
        #[serde(default)]
        pan_start: [f32; 2],
        #[serde(default)]
        pan_end: [f32; 2],
    },
    #[serde(alias = "CodeCard")]
    CodeCard {
        #[serde(default)]
        code: Option<String>,
        #[serde(default)]
        code_path: Option<String>,
        #[serde(default = "default_code_lang")]
        language: String,
        #[serde(default)]
        title: Option<String>,
        #[serde(default)]
        theme: Option<String>,
        #[serde(default)]
        font_path: Option<String>,
        #[serde(default = "default_code_font_size")]
        font_size: f32,
        #[serde(default = "default_true")]
        line_numbers: bool,
        #[serde(default = "default_one_u32")]
        start_line: u32,
        #[serde(default)]
        focus_lines: Vec<LineRange>,
        #[serde(default = "default_dim_opacity")]
        dim_opacity: f32,
        #[serde(default)]
        badges: Vec<CodeBadge>,
        #[serde(default = "default_code_radius")]
        border_radius: f32,
        #[serde(default = "default_code_padding")]
        padding: f32,
        #[serde(default)]
        scroll_y: AnimatableF32,
    },
    #[serde(alias = "Vector")]
    Vector {
        #[serde(default)]
        paths: Vec<VectorPathSpec>,
    },
    #[serde(rename = "scene3d", alias = "scene_3d", alias = "Scene3D")]
    Scene3D {
        #[serde(default)]
        camera: CameraSpec,
        #[serde(default)]
        meshes: Vec<MeshObjectSpec>,
        #[serde(default)]
        sdf_nodes: Vec<SdfNodeSpec>,
        #[serde(default)]
        lights: Vec<LightSpec>,
        #[serde(default)]
        background: Option<[f32; 4]>,
    },
}

impl Default for LayerKind {
    fn default() -> Self {
        Self::Vector { paths: Vec::new() }
    }
}

fn default_code_lang() -> String {
    "generic".to_string()
}
fn default_code_font_size() -> f32 {
    22.0
}
fn default_dim_opacity() -> f32 {
    0.35
}
fn default_code_radius() -> f32 {
    16.0
}
fn default_code_padding() -> f32 {
    24.0
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LineRange {
    Single(u32),
    Range([u32; 2]),
}

impl LineRange {
    pub fn contains(&self, line: u32) -> bool {
        match *self {
            Self::Single(n) => line == n,
            Self::Range([a, b]) => {
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                line >= lo && line <= hi
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeBadge {
    pub line: u32,
    pub text: String,
    #[serde(default)]
    pub color: Option<[u8; 3]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FillRule {
    #[default]
    #[serde(alias = "NonZero", alias = "nonzero")]
    NonZero,
    #[serde(alias = "EvenOdd", alias = "evenodd")]
    EvenOdd,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct VectorPathSpec {
    pub d: String,
    #[serde(default)]
    pub fill: Option<[u8; 4]>,
    #[serde(default)]
    pub stroke: Option<[u8; 4]>,
    #[serde(default = "default_stroke_width")]
    pub stroke_width: f32,
    #[serde(default)]
    pub fill_rule: FillRule,
    #[serde(default)]
    pub viewbox: Option<[f32; 4]>,
}

pub type VectorPath = VectorPathSpec;

fn default_stroke_width() -> f32 {
    2.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrbitCameraSpec {
    #[serde(default)]
    pub center: [f32; 3],
    #[serde(default = "default_orbit_radius")]
    pub radius: AnimatableF32,
    #[serde(default)]
    pub azimuth_deg: AnimatableF32,
    #[serde(default = "default_orbit_elev")]
    pub elevation_deg: AnimatableF32,
}

fn default_orbit_radius() -> AnimatableF32 {
    AnimatableF32::Scalar(4.0)
}
fn default_orbit_elev() -> AnimatableF32 {
    AnimatableF32::Scalar(20.0)
}

impl Default for OrbitCameraSpec {
    fn default() -> Self {
        Self {
            center: [0.0, 0.0, 0.0],
            radius: default_orbit_radius(),
            azimuth_deg: AnimatableF32::Scalar(0.0),
            elevation_deg: default_orbit_elev(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraSpec {
    #[serde(default = "default_cam_pos")]
    pub position: [AnimatableF32; 3],
    #[serde(default = "default_cam_target")]
    pub target: [AnimatableF32; 3],
    #[serde(default = "default_cam_fov")]
    pub fov_deg: AnimatableF32,
    #[serde(default)]
    pub orbit: Option<OrbitCameraSpec>,
}

fn default_cam_pos() -> [AnimatableF32; 3] {
    [
        AnimatableF32::Scalar(0.0),
        AnimatableF32::Scalar(1.5),
        AnimatableF32::Scalar(4.0),
    ]
}
fn default_cam_target() -> [AnimatableF32; 3] {
    [
        AnimatableF32::Scalar(0.0),
        AnimatableF32::Scalar(0.0),
        AnimatableF32::Scalar(0.0),
    ]
}
fn default_cam_fov() -> AnimatableF32 {
    AnimatableF32::Scalar(45.0)
}

impl Default for CameraSpec {
    fn default() -> Self {
        Self {
            position: default_cam_pos(),
            target: default_cam_target(),
            fov_deg: default_cam_fov(),
            orbit: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PrimitiveKind {
    #[default]
    #[serde(alias = "Box")]
    Box,
    #[serde(alias = "Sphere")]
    Sphere,
    #[serde(alias = "Plane")]
    Plane,
    #[serde(alias = "Cylinder")]
    Cylinder,
    #[serde(alias = "Torus")]
    Torus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AlphaMode {
    #[default]
    #[serde(alias = "OPAQUE", alias = "opaque")]
    Opaque,
    #[serde(alias = "MASK", alias = "mask")]
    Mask,
    #[serde(alias = "BLEND", alias = "blend")]
    Blend,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PbrMaterialSpec {
    #[serde(default = "default_base_color")]
    pub base_color: [f32; 4],
    #[serde(default)]
    pub metallic: f32,
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    #[serde(default)]
    pub emissive: [f32; 3],
    #[serde(default)]
    pub alpha_mode: AlphaMode,
    #[serde(default = "default_alpha_cutoff")]
    pub alpha_cutoff: f32,
    #[serde(default)]
    pub double_sided: bool,
}

fn default_base_color() -> [f32; 4] {
    [0.8, 0.85, 0.9, 1.0]
}
fn default_roughness() -> f32 {
    0.45
}
fn default_alpha_cutoff() -> f32 {
    0.5
}

impl Default for PbrMaterialSpec {
    fn default() -> Self {
        Self {
            base_color: default_base_color(),
            metallic: 0.0,
            roughness: default_roughness(),
            emissive: [0.0, 0.0, 0.0],
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: default_alpha_cutoff(),
            double_sided: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshObjectSpec {
    #[serde(default)]
    pub primitive: Option<PrimitiveKind>,
    #[serde(default)]
    pub gltf_path: Option<String>,
    #[serde(default = "default_vec3_zero")]
    pub position: [AnimatableF32; 3],
    #[serde(default = "default_vec3_zero")]
    pub rotation: [AnimatableF32; 3],
    #[serde(default = "default_vec3_one")]
    pub scale: [AnimatableF32; 3],
    #[serde(default)]
    pub material: PbrMaterialSpec,
}

fn default_vec3_zero() -> [AnimatableF32; 3] {
    [
        AnimatableF32::Scalar(0.0),
        AnimatableF32::Scalar(0.0),
        AnimatableF32::Scalar(0.0),
    ]
}
fn default_vec3_one() -> [AnimatableF32; 3] {
    [
        AnimatableF32::Scalar(1.0),
        AnimatableF32::Scalar(1.0),
        AnimatableF32::Scalar(1.0),
    ]
}

impl Default for MeshObjectSpec {
    fn default() -> Self {
        Self {
            primitive: Some(PrimitiveKind::Box),
            gltf_path: None,
            position: default_vec3_zero(),
            rotation: default_vec3_zero(),
            scale: default_vec3_one(),
            material: PbrMaterialSpec::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SdfShape {
    #[default]
    #[serde(alias = "Sphere")]
    Sphere,
    #[serde(alias = "Box")]
    Box,
    #[serde(alias = "Torus")]
    Torus,
    #[serde(alias = "Capsule")]
    Capsule,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SdfOp {
    #[default]
    #[serde(alias = "Union")]
    Union,
    #[serde(alias = "SmoothUnion")]
    SmoothUnion,
    #[serde(alias = "Subtract")]
    Subtract,
    #[serde(alias = "Intersect")]
    Intersect,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SdfNodeSpec {
    #[serde(default)]
    pub shape: SdfShape,
    #[serde(default)]
    pub op: SdfOp,
    #[serde(default = "default_smooth_k")]
    pub smooth_k: f32,
    #[serde(default = "default_vec3_zero")]
    pub position: [AnimatableF32; 3],
    #[serde(default = "default_sdf_size")]
    pub size: [AnimatableF32; 3],
    #[serde(default)]
    pub material: PbrMaterialSpec,
}

fn default_smooth_k() -> f32 {
    0.25
}
fn default_sdf_size() -> [AnimatableF32; 3] {
    [
        AnimatableF32::Scalar(0.5),
        AnimatableF32::Scalar(0.5),
        AnimatableF32::Scalar(0.5),
    ]
}

impl Default for SdfNodeSpec {
    fn default() -> Self {
        Self {
            shape: SdfShape::Sphere,
            op: SdfOp::Union,
            smooth_k: default_smooth_k(),
            position: default_vec3_zero(),
            size: default_sdf_size(),
            material: PbrMaterialSpec::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LightSpec {
    #[serde(default)]
    pub direction: Option<[f32; 3]>,
    #[serde(default)]
    pub position: Option<[f32; 3]>,
    #[serde(default = "default_light_color")]
    pub color: [f32; 3],
    #[serde(default = "default_one_f32")]
    pub intensity: f32,
}

fn default_light_color() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

impl Default for LightSpec {
    fn default() -> Self {
        Self {
            direction: Some([-0.5, -1.0, -0.4]),
            position: None,
            color: default_light_color(),
            intensity: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TransitionKind {
    #[default]
    #[serde(alias = "Crossfade")]
    Crossfade,
    #[serde(alias = "Slide")]
    Slide,
    #[serde(alias = "Wipe")]
    Wipe,
    #[serde(alias = "Glitch")]
    Glitch,
    #[serde(alias = "Dissolve")]
    Dissolve,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransitionSpec {
    #[serde(default)]
    pub kind: TransitionKind,
    #[serde(default = "default_transition_duration")]
    pub duration: f32,
    #[serde(default)]
    pub direction: Option<String>,
}

fn default_transition_duration() -> f32 {
    0.5
}

impl Default for TransitionSpec {
    fn default() -> Self {
        Self {
            kind: TransitionKind::Crossfade,
            duration: default_transition_duration(),
            direction: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioTrackSpec {
    #[serde(default)]
    pub id: Option<String>,
    pub path: String,
    #[serde(default)]
    pub start: f32,
    #[serde(default)]
    pub trim_start: f32,
    #[serde(default)]
    pub trim_end: Option<f32>,
    #[serde(default = "default_one_f32")]
    pub volume: f32,
    #[serde(default)]
    pub fade_in: f32,
    #[serde(default)]
    pub fade_out: f32,
    #[serde(default)]
    pub duck_under: Option<String>,
    #[serde(default = "default_duck_db")]
    pub duck_db: f32,
    #[serde(default = "default_duck_attack")]
    pub duck_attack: f32,
    #[serde(default = "default_duck_release")]
    pub duck_release: f32,
}

fn default_duck_db() -> f32 {
    -12.0
}
fn default_duck_attack() -> f32 {
    0.08
}
fn default_duck_release() -> f32 {
    0.35
}

impl Default for AudioTrackSpec {
    fn default() -> Self {
        Self {
            id: None,
            path: String::new(),
            start: 0.0,
            trim_start: 0.0,
            trim_end: None,
            volume: 1.0,
            fade_in: 0.0,
            fade_out: 0.0,
            duck_under: None,
            duck_db: default_duck_db(),
            duck_attack: default_duck_attack(),
            duck_release: default_duck_release(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubtitleTrackSpec {
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub format: Option<String>,
    #[serde(default = "default_sub_y")]
    pub y: f32,
    #[serde(default = "default_sub_font_size")]
    pub font_size: f32,
    #[serde(default)]
    pub max_width: Option<f32>,
    #[serde(default = "default_sub_color")]
    pub color: [u8; 3],
    #[serde(default = "default_sub_highlight")]
    pub highlight_color: [u8; 3],
    #[serde(default)]
    pub bg_color: Option<[u8; 4]>,
    #[serde(default)]
    pub word_highlight: bool,
}

fn default_sub_y() -> f32 {
    0.88
}
fn default_sub_font_size() -> f32 {
    36.0
}
fn default_sub_color() -> [u8; 3] {
    [255, 255, 255]
}
fn default_sub_highlight() -> [u8; 3] {
    [94, 234, 212]
}

impl Default for SubtitleTrackSpec {
    fn default() -> Self {
        Self {
            path: None,
            content: None,
            format: None,
            y: default_sub_y(),
            font_size: default_sub_font_size(),
            max_width: None,
            color: default_sub_color(),
            highlight_color: default_sub_highlight(),
            bg_color: None,
            word_highlight: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeatGridSpec {
    #[serde(default = "default_bpm")]
    pub bpm: f32,
    #[serde(default)]
    pub offset: f32,
    #[serde(default = "default_beats_per_bar")]
    pub beats_per_bar: u32,
}

fn default_bpm() -> f32 {
    120.0
}
fn default_beats_per_bar() -> u32 {
    4
}

impl Default for BeatGridSpec {
    fn default() -> Self {
        Self {
            bpm: default_bpm(),
            offset: 0.0,
            beats_per_bar: default_beats_per_bar(),
        }
    }
}

impl BeatGridSpec {
    /// Evaluate `(beat_index, beat_phase, beat_pulse)` at `global_time` (seconds) in `f64` precision.
    pub fn evaluate(&self, global_time: f32) -> (u32, f32, f32) {
        if !self.bpm.is_finite()
            || self.bpm <= 0.0
            || !self.offset.is_finite()
            || !global_time.is_finite()
        {
            return (0, 0.0, 0.0);
        }
        let rel = (global_time as f64) - (self.offset as f64);
        if rel < -1e-9 {
            return (0, 0.0, 0.0);
        }
        let mut beat_pos = rel.max(0.0) * ((self.bpm as f64) / 60.0);
        let nearest = beat_pos.round();
        if (beat_pos - nearest).abs() < 1e-6 {
            beat_pos = nearest;
        }
        let beat_index = beat_pos.floor().max(0.0) as u32;
        let beat_phase = (beat_pos - beat_pos.floor()).clamp(0.0, 1.0) as f32;
        let beat_pulse = (-beat_phase * 4.0).exp();
        (beat_index, beat_phase, beat_pulse)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TemplateSpec {
    #[serde(default)]
    pub params: HashMap<String, serde_json::Value>,
    #[serde(default)]
    pub duration: Option<f32>,
    #[serde(default)]
    pub scenes: Vec<serde_json::Value>,
    #[serde(default)]
    pub layers: Vec<serde_json::Value>,
}

#[derive(Debug, Clone)]
pub struct TransitionState<'a> {
    pub outgoing_idx: usize,
    pub outgoing_local_t: f32,
    pub outgoing_scene: &'a SceneSpec,
    pub incoming_idx: usize,
    pub incoming_local_t: f32,
    pub incoming_scene: &'a SceneSpec,
    pub transition: &'a TransitionSpec,
    pub progress: f32,
}

#[derive(Debug, Clone)]
pub struct FrameResolution<'a> {
    pub scene_idx: usize,
    pub local_t: f32,
    pub scene: &'a SceneSpec,
    pub global_time: f32,
    pub transition: Option<TransitionState<'a>>,
}

impl FilmSpec {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
        let mut spec: FilmSpec =
            serde_json::from_str(&raw).map_err(|e| format!("Invalid film JSON: {}", e))?;
        spec.base_dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.to_path_buf());

        crate::template::expand_templates(&mut spec)?;
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.scenes.is_empty() {
            return Err("Film must contain at least one scene".into());
        }
        if self.width == 0 || self.height == 0 || self.fps == 0 {
            return Err("width, height, and fps must be > 0".into());
        }

        for scene in &self.scenes {
            if !scene.duration.is_finite() || scene.duration <= 0.0 {
                return Err(format!("Scene '{}' duration must be > 0", scene.id));
            }
            validate_scene_layers(scene)?;
        }

        Ok(())
    }

    pub fn resolve_path(&self, rel: &str) -> PathBuf {
        let p = Path::new(rel);
        if p.is_absolute() {
            p.to_path_buf()
        } else if let Some(ref base) = self.base_dir {
            base.join(p)
        } else {
            p.to_path_buf()
        }
    }

    pub fn apply_overrides(&mut self, overrides: &[(String, f32)]) {
        for (k, v) in overrides {
            if k == "crt_strength" {
                self.crt_strength = *v;
                for scene in &mut self.scenes {
                    if scene.crt_strength.is_some() {
                        scene.crt_strength = Some(*v);
                    }
                }
            } else {
                self.params.insert(k.clone(), *v);
                for scene in &mut self.scenes {
                    if scene.params.contains_key(k) {
                        scene.params.insert(k.clone(), *v);
                    }
                }
            }
        }
    }

    /// Compute `(start_time, duration, overlap_to_next)` for each scene.
    /// Trailing scene transition is treated as a no-op (`overlap == 0.0`).
    fn scene_timings(&self) -> Vec<(f32, f32, f32)> {
        let n = self.scenes.len();
        if n == 0 {
            return Vec::new();
        }
        let mut timings = Vec::with_capacity(n);
        let mut prev_overlap = 0.0f32;
        let mut cursor = 0.0f32;

        for (i, s) in self.scenes.iter().enumerate() {
            let d = if s.duration.is_finite() && s.duration > 0.0 {
                s.duration
            } else {
                0.0
            };
            let overlap = if i + 1 < n {
                if let Some(ref tr) = s.transition {
                    let next_raw = self.scenes[i + 1].duration;
                    let next_d = if next_raw.is_finite() && next_raw > 0.0 {
                        next_raw
                    } else {
                        0.0
                    };
                    let max_cur = (d - prev_overlap).max(0.0) * 0.99;
                    let max_next = next_d * 0.99;
                    let tr_d = if tr.duration.is_finite() && tr.duration > 0.0 {
                        tr.duration
                    } else {
                        0.0
                    };
                    tr_d.min(max_cur).min(max_next)
                } else {
                    0.0
                }
            } else {
                0.0
            };

            timings.push((cursor, d, overlap));
            cursor += d - overlap;
            prev_overlap = overlap;
        }

        timings
    }

    pub fn total_duration(&self) -> f32 {
        let timings = self.scene_timings();
        if let Some(&(start, dur, _)) = timings.last() {
            start + dur
        } else {
            0.0
        }
    }

    pub fn total_frames(&self) -> u32 {
        (self.total_duration() * self.fps.max(1) as f32).round().max(1.0) as u32
    }

    pub fn evaluate_beat(&self, global_time: f32) -> (u32, f32, f32) {
        match &self.beat_grid {
            Some(grid) => grid.evaluate(global_time),
            None => (0, 0.0, 0.0),
        }
    }

    /// Map a global frame index to `(scene_index, local_time_sec, scene_ref)`.
    pub fn resolve_frame(&self, frame_idx: u32) -> (usize, f32, &SceneSpec) {
        let res = self.resolve_frame_with_transition(frame_idx);
        (res.scene_idx, res.local_t, res.scene)
    }

    /// Map a global frame index to primary scene timing plus optional overlapping transition state.
    pub fn resolve_frame_with_transition(&self, frame_idx: u32) -> FrameResolution<'_> {
        assert!(
            !self.scenes.is_empty(),
            "FilmSpec::resolve_frame_with_transition requires at least one scene (call validate())"
        );
        let safe_fps = self.fps.max(1) as f32;
        let global_t = frame_idx as f32 / safe_fps;
        let timings = self.scene_timings();
        let has_overlap = timings.iter().any(|&(_, _, ov)| ov > 1e-6);

        if !has_overlap {
            let mut rem = global_t;
            for (idx, s) in self.scenes.iter().enumerate() {
                let dur = if s.duration.is_finite() && s.duration > 0.0 {
                    s.duration
                } else {
                    0.0
                };
                if rem < dur || idx == self.scenes.len() - 1 {
                    return FrameResolution {
                        scene_idx: idx,
                        local_t: rem.clamp(0.0, dur),
                        scene: s,
                        global_time: global_t,
                        transition: None,
                    };
                }
                rem -= dur;
            }
            let last = self.scenes.len() - 1;
            let last_dur = if self.scenes[last].duration.is_finite() && self.scenes[last].duration > 0.0 {
                self.scenes[last].duration
            } else {
                0.0
            };
            return FrameResolution {
                scene_idx: last,
                local_t: last_dur,
                scene: &self.scenes[last],
                global_time: global_t,
                transition: None,
            };
        }

        // Check if `global_t` falls inside an overlapping transition window.
        for i in 0..timings.len().saturating_sub(1) {
            let (s_start, s_dur, overlap) = timings[i];
            if overlap <= 1e-6 {
                continue;
            }
            let next_start = timings[i + 1].0;
            let next_dur = timings[i + 1].1;
            let ov_end = s_start + s_dur;
            if global_t >= next_start && global_t < ov_end {
                let outgoing_local_t = (global_t - s_start).clamp(0.0, s_dur);
                let incoming_local_t = (global_t - next_start).clamp(0.0, next_dur);
                let progress = ((global_t - next_start) / overlap).clamp(0.0, 1.0);
                let transition = self.scenes[i].transition.as_ref().expect("overlap > 0");
                let (scene_idx, local_t, scene) = if progress >= 0.5 {
                    (i + 1, incoming_local_t, &self.scenes[i + 1])
                } else {
                    (i, outgoing_local_t, &self.scenes[i])
                };
                return FrameResolution {
                    scene_idx,
                    local_t,
                    scene,
                    global_time: global_t,
                    transition: Some(TransitionState {
                        outgoing_idx: i,
                        outgoing_local_t,
                        outgoing_scene: &self.scenes[i],
                        incoming_idx: i + 1,
                        incoming_local_t,
                        incoming_scene: &self.scenes[i + 1],
                        transition,
                        progress,
                    }),
                };
            }
        }

        for (idx, &(start, dur, _)) in timings.iter().enumerate() {
            if global_t < start + dur || idx == timings.len() - 1 {
                return FrameResolution {
                    scene_idx: idx,
                    local_t: (global_t - start).clamp(0.0, dur),
                    scene: &self.scenes[idx],
                    global_time: global_t,
                    transition: None,
                };
            }
        }

        let last = self.scenes.len() - 1;
        FrameResolution {
            scene_idx: last,
            local_t: self.scenes[last].duration,
            scene: &self.scenes[last],
            global_time: global_t,
            transition: None,
        }
    }
}

fn validate_scene_layers(scene: &SceneSpec) -> Result<(), String> {
    let mut id_to_idx: HashMap<&str, usize> = HashMap::new();
    for (idx, layer) in scene.layers.iter().enumerate() {
        if let Some(ref id) = layer.id {
            if id.trim().is_empty() {
                return Err(format!("Scene '{}' contains a layer with an empty id", scene.id));
            }
            if id_to_idx.insert(id.as_str(), idx).is_some() {
                return Err(format!(
                    "Scene '{}' contains duplicate layer id '{}'",
                    scene.id, id
                ));
            }
        }
    }

    for (idx, layer) in scene.layers.iter().enumerate() {
        if let Some(ref parent_id) = layer.parent {
            if !id_to_idx.contains_key(parent_id.as_str()) {
                return Err(format!(
                    "Scene '{}' layer '{}' references unknown parent '{}'",
                    scene.id,
                    layer.id.as_deref().unwrap_or("<unnamed>"),
                    parent_id
                ));
            }
            check_chain_cycle(scene, &id_to_idx, idx, |l| l.parent.as_deref(), "parent")?;
        }
        if let Some(ref mask_id) = layer.mask_layer {
            if !id_to_idx.contains_key(mask_id.as_str()) {
                return Err(format!(
                    "Scene '{}' layer '{}' references unknown mask_layer '{}'",
                    scene.id,
                    layer.id.as_deref().unwrap_or("<unnamed>"),
                    mask_id
                ));
            }
            check_chain_cycle(
                scene,
                &id_to_idx,
                idx,
                |l| l.mask_layer.as_deref(),
                "mask_layer",
            )?;
        }
    }

    // Also reject mixed parent + mask_layer cycles (e.g., A.parent = B, B.mask_layer = A).
    let mut visiting = HashSet::new();
    let mut visited = HashSet::new();
    for idx in 0..scene.layers.len() {
        check_combined_cycle(scene, &id_to_idx, idx, &mut visiting, &mut visited)?;
    }

    Ok(())
}

fn check_chain_cycle<'a>(
    scene: &'a SceneSpec,
    id_to_idx: &HashMap<&'a str, usize>,
    start_idx: usize,
    next_fn: impl Fn(&'a LayerSpec) -> Option<&'a str>,
    kind: &str,
) -> Result<(), String> {
    let mut seen = HashSet::new();
    let mut cur = Some(start_idx);
    while let Some(idx) = cur {
        if !seen.insert(idx) {
            return Err(format!(
                "Cycle detected in {kind} chain for scene '{}'",
                scene.id
            ));
        }
        cur = next_fn(&scene.layers[idx]).and_then(|id| id_to_idx.get(id).copied());
    }
    Ok(())
}

fn check_combined_cycle(
    scene: &SceneSpec,
    id_to_idx: &HashMap<&str, usize>,
    idx: usize,
    visiting: &mut HashSet<usize>,
    visited: &mut HashSet<usize>,
) -> Result<(), String> {
    if visited.contains(&idx) {
        return Ok(());
    }
    if !visiting.insert(idx) {
        return Err(format!(
            "Dependency cycle detected between parent/mask_layer in scene '{}'",
            scene.id
        ));
    }

    let layer = &scene.layers[idx];
    if let Some(p_idx) = layer.parent.as_deref().and_then(|id| id_to_idx.get(id).copied()) {
        check_combined_cycle(scene, id_to_idx, p_idx, visiting, visited)?;
    }
    if let Some(m_idx) = layer
        .mask_layer
        .as_deref()
        .and_then(|id| id_to_idx.get(id).copied())
    {
        check_combined_cycle(scene, id_to_idx, m_idx, visiting, visited)?;
    }

    visiting.remove(&idx);
    visited.insert(idx);
    Ok(())
}

pub fn shader_name_to_id(name: &str) -> u32 {
    match name {
        "crystal_field" => 1,
        "shield_block" => 2,
        "crt_metric" => 3,
        "speed_beam" => 4,
        "prism_split" => 5,
        "crt_poweroff" => 6,
        _ => 1,
    }
}
