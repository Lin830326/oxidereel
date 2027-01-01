//! GPU-accelerated 4-stage compositor, text/subtitle rasterizer, hierarchical layer evaluator,
//! hybrid 3D mesh + sparse SDF renderer, and streaming FFmpeg video encoder.

use crate::audio::{self, TempWavGuard};
use crate::code_card::{self, CodeCardSpec, MonospaceFontSet, PreRenderedCodeCard};
use crate::gltf_scene::{self, Mat4, Vertex3D};
use crate::media::{self, MediaCache, RgbaBuffer};
use crate::subtitle::{self, SubtitleCue, SubtitleFormat};
use crate::timeline::{
    shader_name_to_id, BlendMode, CameraSpec, FilmSpec, LayerKind, LayerSpec, LightSpec, MaskMode,
    MeshObjectSpec, PbrMaterialSpec, PrimitiveKind, SceneSpec, SdfNodeSpec, SdfOp, SdfShape,
    SubtitleTrackSpec, TextAlign, TextOverlay, TransitionKind, TransitionState,
};
use crate::vector;
use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use bytemuck::{Pod, Zeroable};
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, OnceLock};
use std::time::Instant;
use wgpu::util::DeviceExt;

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

// ---------------------------------------------------------------------------
// GPU Uniforms & Data Layouts
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Uniforms {
    pub width: u32,
    pub height: u32,
    pub time: f32,
    pub duration: f32,
    pub scene_id: u32,
    pub crt_strength: f32,
    pub accent_r: f32,
    pub accent_g: f32,
    pub accent_b: f32,
    pub progress: f32,
    pub global_time: f32,
    pub total_duration: f32,
    pub beat_phase: f32,
    pub beat_pulse: f32,
    pub beat_index: u32,
    pub _u_pad: u32,
    pub params: [[f32; 4]; 4],
}

const _: () = assert!(std::mem::size_of::<Uniforms>() == 128);

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct TransitionUniforms {
    is_active: u32,
    kind: u32,
    progress: f32,
    dir_code: u32,
    mode_flags: u32,
    b_scene_id: u32,
    b_time: f32,
    b_duration: f32,
    b_crt_strength: f32,
    b_accent_r: f32,
    b_accent_g: f32,
    b_accent_b: f32,
    b_progress: f32,
    b_beat_phase: f32,
    b_beat_pulse: f32,
    _pad0: u32,
    b_params: [[f32; 4]; 4],
}

const _: () = assert!(std::mem::size_of::<TransitionUniforms>() == 128);

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Scene3DUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    bg_color: [f32; 4],
    viewport: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<Scene3DUniforms>() == 176);

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PbrMaterialGpu {
    base_color: [f32; 4],
    params: [f32; 4],
    emissive: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LightGpu {
    pos_or_dir: [f32; 4],
    color_intensity: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct SdfNodeGpu {
    pos_shape: [f32; 4],
    size_op: [f32; 4],
    extra: [f32; 4],
    base_color: [f32; 4],
    pbr_params: [f32; 4],
    emissive: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct InstanceGpu {
    model: [[f32; 4]; 4],
    normal_mat: [[f32; 4]; 4],
    mat_idx: u32,
    _pad: [u32; 3],
}

const _: () = assert!(std::mem::size_of::<InstanceGpu>() == 144);

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct StageBUniforms {
    canvas_w: u32,
    canvas_h: u32,
    src_w: u32,
    src_h: u32,

    roi_x0: u32,
    roi_y0: u32,
    roi_w: u32,
    roi_h: u32,

    layer_w: f32,
    layer_h: f32,
    opacity: f32,
    border_radius: f32,

    inv0: [f32; 4],
    inv1: [f32; 4],

    src_uv: [f32; 4],
    dst_rect: [f32; 4],

    ck_params: [f32; 4],
    ck_extra: [f32; 4],

    flt_params0: [f32; 4],
    flt_params1: [f32; 4],

    flags: u32,
    blend_mode: u32,
    mask_mode: u32,
    _pad: u32,
}

const _: () = assert!(std::mem::size_of::<StageBUniforms>() == 192);

const STAGE_B_FLAG_PIXEL_ALIGNED: u32 = 1;
const STAGE_B_FLAG_SOURCE_IDENTITY: u32 = 2;
const STAGE_B_FLAG_CHROMA_KEY: u32 = 4;
const STAGE_B_FLAG_FILTERS: u32 = 8;
const STAGE_B_FLAG_DST_RGBE: u32 = 16;

const MAX_STAGE_B_STATIC_ENTRIES: usize = 8;
const MAX_STAGE_B_STATIC_BYTES: usize = 64 * 1024 * 1024;

struct StaticGpuSrcEntry {
    buf: wgpu::Buffer,
    byte_len: usize,
}

struct StageBGpuState {
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    u_buf: wgpu::Buffer,
    dummy_mask_buf: wgpu::Buffer,
    mask_buf: Option<wgpu::Buffer>,
    dynamic_src_buf: wgpu::Buffer,
    dynamic_src_cap: u64,
    static_cache: HashMap<u64, StaticGpuSrcEntry>,
    static_order: VecDeque<u64>,
    static_bytes: usize,
}

impl StageBGpuState {
    fn ensure_dynamic_src(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[u8]) {
        let need = (data.len() as u64).max(4);
        if need > self.dynamic_src_cap {
            let new_cap = need.next_power_of_two();
            self.dynamic_src_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("stage-b-dyn-src"),
                size: new_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.dynamic_src_cap = new_cap;
        }
        if !data.is_empty() {
            queue.write_buffer(&self.dynamic_src_buf, 0, data);
        }
    }

    fn touch_static(&mut self, key: u64) {
        if let Some(pos) = self.static_order.iter().position(|&k| k == key) {
            self.static_order.remove(pos);
            self.static_order.push_back(key);
        }
    }

    fn ensure_static_src(&mut self, device: &wgpu::Device, key: u64, data: &[u8]) {
        if self.static_cache.contains_key(&key) {
            if let Some(pos) = self.static_order.iter().position(|&k| k == key) {
                self.static_order.remove(pos);
                self.static_order.push_back(key);
            }
            return;
        }
        let byte_len = data.len();
        while (self.static_cache.len() >= MAX_STAGE_B_STATIC_ENTRIES
            || self.static_bytes + byte_len > MAX_STAGE_B_STATIC_BYTES)
            && !self.static_order.is_empty()
        {
            if let Some(old_k) = self.static_order.pop_front() {
                if let Some(removed) = self.static_cache.remove(&old_k) {
                    self.static_bytes = self.static_bytes.saturating_sub(removed.byte_len);
                }
            }
        }
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stage-b-static-src"),
            contents: if data.is_empty() { &[0u8; 4] } else { data },
            usage: wgpu::BufferUsages::STORAGE,
        });
        self.static_bytes += byte_len;
        self.static_cache
            .insert(key, StaticGpuSrcEntry { buf, byte_len });
        self.static_order.push_back(key);
    }

    fn ensure_mask_buf(&mut self, device: &wgpu::Device, byte_len: u64) {
        if self.mask_buf.is_none() {
            self.mask_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("stage-b-mask"),
                size: byte_len.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
    }
}

#[derive(Clone, Copy)]
enum StageBSrcRef {
    Dynamic,
    Static(u64),
    Scene3d,
}

#[derive(Clone, Copy)]
enum StageBDstTarget {
    LayerA,
    LayerB,
    Mask,
}

// ---------------------------------------------------------------------------
// Engine State & Overlay Cache Signature
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OverlaySig {
    Uninitialized,
    Empty,
    Hash(u64),
}

struct GpuPrimitiveMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
    default_material: PbrMaterialSpec,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Scene3dAssetKey {
    Gltf(PathBuf, u64, u128),
    Primitive(u8),
}

fn primitive_key(kind: PrimitiveKind) -> u8 {
    match kind {
        PrimitiveKind::Box => 0,
        PrimitiveKind::Sphere => 1,
        PrimitiveKind::Plane => 2,
        PrimitiveKind::Cylinder => 3,
        PrimitiveKind::Torus => 4,
    }
}

struct Scene3dTargets {
    width: u32,
    height: u32,
    _color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    out_buf: wgpu::Buffer,
    rb_buf: wgpu::Buffer,
    u_buf: wgpu::Buffer,
    mats_buf: wgpu::Buffer,
    mats_cap: usize,
    lights_buf: wgpu::Buffer,
    lights_cap: usize,
    inst_buf: wgpu::Buffer,
    inst_cap: usize,
    sdf_buf: wgpu::Buffer,
    sdf_cap: usize,
    mesh_bg: wgpu::BindGroup,
    sdf_bg: wgpu::BindGroup,
}

const MAX_SCENE3D_MESH_CACHE: usize = 128;

struct Scene3dGpuState {
    mesh_pipeline: wgpu::RenderPipeline,
    mesh_bgl: wgpu::BindGroupLayout,
    sdf_pipeline: wgpu::ComputePipeline,
    sdf_bgl: wgpu::BindGroupLayout,
    mesh_cache: HashMap<Scene3dAssetKey, Vec<GpuPrimitiveMesh>>,
    rt_cache: Option<Scene3dTargets>,
}

const MAX_RASTER_CACHE_ENTRIES: usize = 32;
const MAX_RASTER_CACHE_BYTES: usize = 64 * 1024 * 1024;
const MAX_FONT_CACHE_ENTRIES: usize = 16;
const MAX_SUBTITLE_CACHE_ENTRIES: usize = 32;

struct BoundedRasterCache {
    map: HashMap<u64, RgbaBuffer>,
    order: VecDeque<u64>,
    max_entries: usize,
    max_bytes: usize,
    current_bytes: usize,
}

impl BoundedRasterCache {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1024 * 1024),
            current_bytes: 0,
        }
    }

    fn get(&mut self, key: u64) -> Option<&RgbaBuffer> {
        if self.map.contains_key(&key) {
            if let Some(pos) = self.order.iter().position(|&k| k == key) {
                self.order.remove(pos);
                self.order.push_back(key);
            }
            self.map.get(&key)
        } else {
            None
        }
    }

    fn insert(&mut self, key: u64, buf: RgbaBuffer) {
        if let Some(old) = self.map.remove(&key) {
            self.current_bytes = self.current_bytes.saturating_sub(old.byte_len());
            if let Some(pos) = self.order.iter().position(|&k| k == key) {
                self.order.remove(pos);
            }
        }
        let bytes = buf.byte_len();
        while self.map.len() >= self.max_entries
            || (self.current_bytes + bytes > self.max_bytes && !self.map.is_empty())
        {
            if let Some(oldest) = self.order.pop_front() {
                if let Some(removed) = self.map.remove(&oldest) {
                    self.current_bytes = self.current_bytes.saturating_sub(removed.byte_len());
                }
            } else {
                break;
            }
        }
        self.current_bytes += bytes;
        self.map.insert(key, buf);
        self.order.push_back(key);
    }
}

pub struct GpuEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_limits: wgpu::Limits,
    pipeline: wgpu::ComputePipeline,
    stage_a_pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    tr_uniform_buf: wgpu::Buffer,
    overlay_buf: wgpu::Buffer,
    layer_a_buf: wgpu::Buffer,
    layer_b_buf: wgpu::Buffer,
    layer_b_capacity: u64,
    storage_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    scene3d_gpu: Scene3dGpuState,
    stage_b_gpu: StageBGpuState,
    width: u32,
    height: u32,
    gpu_name: String,
    default_font_bytes: Vec<u8>,
    font_cache: HashMap<PathBuf, ((u64, u128), Vec<u8>)>,
    font_cache_order: VecDeque<PathBuf>,
    cjk_fallback_fonts: Option<Arc<Vec<Vec<u8>>>>,
    code_font_cache: HashMap<Option<PathBuf>, ((u64, u128), MonospaceFontSet)>,
    code_font_order: VecDeque<Option<PathBuf>>,
    media_cache: MediaCache,
    subtitle_cache: HashMap<u64, Vec<SubtitleCue>>,
    subtitle_cache_order: VecDeque<u64>,
    layer_raster_cache: BoundedRasterCache,
    code_card_strip_cache: HashMap<u64, Option<PreRenderedCodeCard>>,
    overlay_cpu: Vec<u8>,
    last_overlay_sig: OverlaySig,
}

fn env_force_fallback() -> bool {
    std::env::var("OXIDEREEL_FORCE_FALLBACK_ADAPTER")
        .map(|v| {
            let trimmed = v.trim();
            trimmed == "1" || trimmed.eq_ignore_ascii_case("true") || trimmed.eq_ignore_ascii_case("yes")
        })
        .unwrap_or(false)
}

impl GpuEngine {
    pub fn new(width: u32, height: u32) -> Result<Self, String> {
        Self::new_with_options(width, height, env_force_fallback())
    }

    pub fn new_with_options(
        width: u32,
        height: u32,
        force_fallback: bool,
    ) -> Result<Self, String> {
        let use_fallback = force_fallback || env_force_fallback();
        // Serialize GPU device & shader pipeline initialization across threads to avoid
        // Mesa Lavapipe LLVM-JIT SIGSEGV races under parallel `cargo test`.
        static GPU_INIT_LOCK: OnceLock<std::sync::Mutex<()>> = OnceLock::new();
        let _guard = GPU_INIT_LOCK
            .get_or_init(|| std::sync::Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        pollster::block_on(Self::new_async(width, height, use_fallback))
    }

    async fn new_async(width: u32, height: u32, force_fallback: bool) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("Canvas width and height must be > 0".to_string());
        }

        let byte_len = (width as u64)
            .checked_mul(height as u64)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| {
                format!(
                    "Canvas dimensions {}x{} overflow RGBA buffer byte size",
                    width, height
                )
            })?;

        let backends = if force_fallback {
            wgpu::Backends::all()
        } else {
            wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL
        };

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: if force_fallback {
                    wgpu::PowerPreference::LowPower
                } else {
                    wgpu::PowerPreference::HighPerformance
                },
                compatible_surface: None,
                force_fallback_adapter: force_fallback,
            })
            .await
            .ok_or_else(|| "No suitable GPU adapter found".to_string())?;

        let info = adapter.get_info();
        let gpu_name = format!("{} ({:?})", info.name, info.backend);

        let adapter_limits = adapter.limits();
        if byte_len > adapter_limits.max_buffer_size {
            return Err(format!(
                "Canvas {}x{} requires {} bytes per buffer, exceeding GPU max_buffer_size ({} bytes)",
                width, height, byte_len, adapter_limits.max_buffer_size
            ));
        }
        if byte_len > adapter_limits.max_storage_buffer_binding_size as u64 {
            return Err(format!(
                "Canvas {}x{} requires {} bytes storage binding, exceeding GPU max_storage_buffer_binding_size ({} bytes)",
                width, height, byte_len, adapter_limits.max_storage_buffer_binding_size
            ));
        }

        let mut required_limits = wgpu::Limits::default();
        required_limits.max_buffer_size = byte_len
            .max(required_limits.max_buffer_size)
            .min(adapter_limits.max_buffer_size);
        let req_storage = (byte_len.min(u32::MAX as u64) as u32)
            .max(required_limits.max_storage_buffer_binding_size)
            .min(adapter_limits.max_storage_buffer_binding_size);
        required_limits.max_storage_buffer_binding_size = req_storage;
        required_limits.max_storage_buffers_per_shader_stage = required_limits
            .max_storage_buffers_per_shader_stage
            .max(4)
            .min(adapter_limits.max_storage_buffers_per_shader_stage);

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("oxidereel-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| format!("GPU device creation failed: {e}"))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("oxidereel-compositor"),
            source: wgpu::ShaderSource::Wgsl(include_str!("compositor.wgsl").into()),
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tr_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("transition-uniforms"),
            size: std::mem::size_of::<TransitionUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let overlay_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layer_a_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("layer-a"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let initial_b_cap = 64u64;
        let layer_b_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("layer-b"),
            size: initial_b_cap,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let storage_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("output"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compositor-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let bind_group = create_compositor_bind_group(
            &device,
            &bgl,
            &uniform_buf,
            &overlay_buf,
            &storage_buf,
            &layer_a_buf,
            &tr_uniform_buf,
            &layer_b_buf,
        );

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("compositor-pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("oxidereel-pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let stage_a_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("oxidereel-stage-a-rgbe"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("stage_a_rgbe"),
            compilation_options: Default::default(),
            cache: None,
        });

        let scene3d_gpu = create_scene3d_pipelines(&device);
        let stage_b_gpu = create_stage_b_pipeline(&device, byte_len);

        let default_font_bytes = load_system_font()?;

        let overlay_cpu = vec![0u8; byte_len as usize];
        queue.write_buffer(&overlay_buf, 0, &overlay_cpu);

        Ok(Self {
            device,
            queue,
            adapter_limits,
            pipeline,
            stage_a_pipeline,
            bgl,
            uniform_buf,
            tr_uniform_buf,
            overlay_buf,
            layer_a_buf,
            layer_b_buf,
            layer_b_capacity: initial_b_cap,
            storage_buf,
            readback_buf,
            bind_group,
            scene3d_gpu,
            stage_b_gpu,
            width,
            height,
            gpu_name,
            default_font_bytes,
            font_cache: HashMap::new(),
            font_cache_order: VecDeque::new(),
            cjk_fallback_fonts: None,
            code_font_cache: HashMap::new(),
            code_font_order: VecDeque::new(),
            media_cache: MediaCache::default(),
            subtitle_cache: HashMap::new(),
            subtitle_cache_order: VecDeque::new(),
            layer_raster_cache: BoundedRasterCache::new(
                MAX_RASTER_CACHE_ENTRIES,
                MAX_RASTER_CACHE_BYTES,
            ),
            code_card_strip_cache: HashMap::new(),
            overlay_cpu,
            last_overlay_sig: OverlaySig::Uninitialized,
        })
    }

    pub fn gpu_name(&self) -> &str {
        &self.gpu_name
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    fn ensure_layer_b_buf(&mut self, byte_len: u64) {
        if self.layer_b_capacity >= byte_len {
            return;
        }
        self.layer_b_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("layer-b"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.layer_b_capacity = byte_len;
        self.bind_group = create_compositor_bind_group(
            &self.device,
            &self.bgl,
            &self.uniform_buf,
            &self.overlay_buf,
            &self.storage_buf,
            &self.layer_a_buf,
            &self.tr_uniform_buf,
            &self.layer_b_buf,
        );
    }

    fn ensure_font_cached(&mut self, path: &Path) -> Result<(), String> {
        let key = path.to_path_buf();
        let stamp = media::file_stamp(path);
        let hit = self
            .font_cache
            .get(&key)
            .map(|(s, _)| *s == stamp && stamp != (0, 0))
            .unwrap_or(false);
        if hit {
            if let Some(pos) = self.font_cache_order.iter().position(|k| k == &key) {
                let item = self.font_cache_order.remove(pos).expect("valid index");
                self.font_cache_order.push_back(item);
            }
            return Ok(());
        }
        let bytes = std::fs::read(path)
            .map_err(|e| format!("Failed to read font '{}': {e}", path.display()))?;
        FontRef::try_from_slice_and_index(&bytes, 0)
            .map_err(|e| format!("Invalid font file '{}': {e}", path.display()))?;
        if self.font_cache.remove(&key).is_some() {
            self.font_cache_order.retain(|k| k != &key);
        }
        while self.font_cache.len() >= MAX_FONT_CACHE_ENTRIES {
            if let Some(oldest) = self.font_cache_order.pop_front() {
                self.font_cache.remove(&oldest);
            } else {
                break;
            }
        }
        self.font_cache.insert(key.clone(), (stamp, bytes));
        self.font_cache_order.push_back(key);
        Ok(())
    }

    fn ensure_code_font_cached(&mut self, resolved_font: &Option<PathBuf>) -> Result<(), String> {
        let stamp = resolved_font
            .as_deref()
            .map(media::file_stamp)
            .unwrap_or((1, 1));
        let hit = self
            .code_font_cache
            .get(resolved_font)
            .map(|(s, _)| *s == stamp && stamp != (0, 0))
            .unwrap_or(false);
        if hit {
            if let Some(pos) = self.code_font_order.iter().position(|k| k == resolved_font) {
                let item = self.code_font_order.remove(pos).expect("valid index");
                self.code_font_order.push_back(item);
            }
            return Ok(());
        }
        let loaded = MonospaceFontSet::load(resolved_font.as_deref())?;
        if self.code_font_cache.remove(resolved_font).is_some() {
            self.code_font_order.retain(|k| k != resolved_font);
        }
        while self.code_font_cache.len() >= MAX_FONT_CACHE_ENTRIES {
            if let Some(oldest) = self.code_font_order.pop_front() {
                self.code_font_cache.remove(&oldest);
            } else {
                break;
            }
        }
        self.code_font_cache
            .insert(resolved_font.clone(), (stamp, loaded));
        self.code_font_order.push_back(resolved_font.clone());
        Ok(())
    }

    fn preload_scene_fonts(&mut self, spec: &FilmSpec, scene: &SceneSpec) -> Result<(), String> {
        if let Some(ref fp) = spec.font_path {
            let resolved = spec.resolve_path(fp);
            self.ensure_font_cached(&resolved)?;
        }
        for ov in &scene.overlays {
            if let Some(ref fp) = ov.font_path {
                let resolved = spec.resolve_path(fp);
                self.ensure_font_cached(&resolved)?;
            }
        }
        Ok(())
    }

    fn get_or_parse_subtitles(
        &mut self,
        spec: &FilmSpec,
        tracks: &[SubtitleTrackSpec],
    ) -> Result<Vec<(usize, Vec<SubtitleCue>)>, String> {
        let mut parsed = Vec::with_capacity(tracks.len());
        for (idx, tr) in tracks.iter().enumerate() {
            let resolved_file = if tr.content.is_none() {
                tr.path.as_deref().map(|rel| spec.resolve_path(rel))
            } else {
                None
            };
            let stamp = resolved_file.as_deref().map(media::file_stamp);

            let mut h = DefaultHasher::new();
            tr.path.hash(&mut h);
            tr.content.hash(&mut h);
            tr.format.hash(&mut h);
            spec.base_dir.hash(&mut h);
            stamp.hash(&mut h);
            let key = h.finish();

            if !self.subtitle_cache.contains_key(&key) {
                let fmt = tr.format.as_deref().and_then(|s| match s.to_ascii_lowercase().as_str() {
                    "srt" => Some(SubtitleFormat::Srt),
                    "vtt" | "webvtt" => Some(SubtitleFormat::Vtt),
                    "ass" | "ssa" => Some(SubtitleFormat::Ass),
                    _ => None,
                });

                let (content, hint): (String, Option<String>) = if let Some(ref c) = tr.content {
                    (c.clone(), tr.path.clone())
                } else if let Some(ref resolved) = resolved_file {
                    let raw = std::fs::read_to_string(resolved).map_err(|e| {
                        format!("Failed to read subtitle file '{}': {e}", resolved.display())
                    })?;
                    (raw, Some(resolved.to_string_lossy().into_owned()))
                } else {
                    (String::new(), None)
                };

                let cues = if content.trim().is_empty() {
                    Vec::new()
                } else {
                    subtitle::parse_subtitles(&content, fmt, hint.as_deref())?
                };
                while self.subtitle_cache.len() >= MAX_SUBTITLE_CACHE_ENTRIES {
                    if let Some(oldest) = self.subtitle_cache_order.pop_front() {
                        self.subtitle_cache.remove(&oldest);
                    } else {
                        break;
                    }
                }
                self.subtitle_cache.insert(key, cues);
                self.subtitle_cache_order.push_back(key);
            } else if let Some(pos) = self.subtitle_cache_order.iter().position(|&k| k == key) {
                let item = self.subtitle_cache_order.remove(pos).expect("valid index");
                self.subtitle_cache_order.push_back(item);
            }

            let cues = self.subtitle_cache.get(&key).cloned().unwrap_or_default();
            parsed.push((idx, cues));
        }
        Ok(parsed)
    }

    fn update_overlay_if_needed(
        &mut self,
        spec: &FilmSpec,
        overlays: &[TextOverlay],
        local_t: f32,
        scene_duration: f32,
        global_t: f32,
        scene_subtitles: &[SubtitleTrackSpec],
    ) -> Result<(), String> {
        self.preload_scene_fonts(
            spec,
            &SceneSpec {
                overlays: overlays.to_vec(),
                ..Default::default()
            },
        )?;

        let film_subs = self.get_or_parse_subtitles(spec, &spec.subtitles)?;
        let scene_subs = self.get_or_parse_subtitles(spec, scene_subtitles)?;

        let mut h = DefaultHasher::new();
        scene_duration.to_bits().hash(&mut h);
        spec.font_path.hash(&mut h);
        if let Some(ref fp) = spec.font_path {
            let p = spec.resolve_path(fp);
            self.font_cache.get(&p).map(|(s, _)| *s).hash(&mut h);
        }

        let mut active_overlays: Vec<(&TextOverlay, f32)> = Vec::new();
        for ov in overlays {
            let ov_end = ov.effective_end(scene_duration);
            if local_t >= ov.start && local_t <= ov_end {
                let a_in = ((local_t - ov.start) / ov.fade.max(0.01)).min(1.0);
                let a_out = ((ov_end - local_t) / ov.fade.max(0.01)).min(1.0);
                let a = (a_in.min(a_out) * 25.0).round() / 25.0;
                if a > 0.01 {
                    ov.text.hash(&mut h);
                    ((a * 100.0) as u32).hash(&mut h);
                    ov.x.to_bits().hash(&mut h);
                    ov.y.to_bits().hash(&mut h);
                    ov.size.to_bits().hash(&mut h);
                    ov.color.hash(&mut h);
                    ov.tracking.to_bits().hash(&mut h);
                    ov.align.hash(&mut h);
                    ov.max_width.map(f32::to_bits).hash(&mut h);
                    ov.line_height.map(f32::to_bits).hash(&mut h);
                    ov.font_path.hash(&mut h);
                    if let Some(ref fp) = ov.font_path {
                        let p = spec.resolve_path(fp);
                        self.font_cache.get(&p).map(|(s, _)| *s).hash(&mut h);
                    }
                    ov.start.to_bits().hash(&mut h);
                    ov.end.map(f32::to_bits).hash(&mut h);
                    ov.fade.to_bits().hash(&mut h);
                    active_overlays.push((ov, a));
                }
            }
        }
        active_overlays.len().hash(&mut h);

        struct ActiveCueRender<'a> {
            track: &'a SubtitleTrackSpec,
            cue: SubtitleCue,
            time: f32,
        }
        let mut active_cues: Vec<ActiveCueRender<'_>> = Vec::new();

        for (t_idx, cues) in &film_subs {
            let track = &spec.subtitles[*t_idx];
            for cue in subtitle::active_cues(cues, global_t) {
                hash_subtitle_cue(&mut h, track, cue, global_t);
                active_cues.push(ActiveCueRender {
                    track,
                    cue: cue.clone(),
                    time: global_t,
                });
            }
        }
        for (t_idx, cues) in &scene_subs {
            let track = &scene_subtitles[*t_idx];
            for cue in subtitle::active_cues(cues, local_t) {
                hash_subtitle_cue(&mut h, track, cue, local_t);
                active_cues.push(ActiveCueRender {
                    track,
                    cue: cue.clone(),
                    time: local_t,
                });
            }
        }
        active_cues.len().hash(&mut h);

        let sig = if active_overlays.is_empty() && active_cues.is_empty() {
            OverlaySig::Empty
        } else {
            OverlaySig::Hash(h.finish())
        };

        if sig == self.last_overlay_sig {
            return Ok(());
        }
        self.last_overlay_sig = sig;
        self.overlay_cpu.fill(0);

        if matches!(sig, OverlaySig::Empty) {
            self.queue.write_buffer(&self.overlay_buf, 0, &self.overlay_cpu);
            return Ok(());
        }

        let needs_cjk = active_overlays
            .iter()
            .any(|(ov, _)| !ov.text.is_ascii())
            || active_cues
                .iter()
                .any(|ac| !ac.cue.text.is_ascii());
        if needs_cjk && self.cjk_fallback_fonts.is_none() {
            self.cjk_fallback_fonts = Some(Arc::new(load_cjk_fallback_fonts()));
        }

        let default_font = FontRef::try_from_slice_and_index(&self.default_font_bytes, 0)
            .map_err(|e| format!("Default font parse failed: {e}"))?;
        let fallback_refs: Vec<FontRef<'_>> = self
            .cjk_fallback_fonts
            .as_deref()
            .map(|fonts| {
                fonts
                    .iter()
                    .filter_map(|b| FontRef::try_from_slice_and_index(b, 0).ok())
                    .collect()
            })
            .unwrap_or_default();

        let film_font_ref: Option<FontRef<'_>> = match spec.font_path {
            Some(ref fp) => {
                let p = spec.resolve_path(fp);
                let bytes = &self
                    .font_cache
                    .get(&p)
                    .ok_or_else(|| format!("Font '{}' missing from font cache", p.display()))?
                    .1;
                Some(FontRef::try_from_slice_and_index(bytes, 0).map_err(|e| {
                    format!("Invalid cached font '{}': {e}", p.display())
                })?)
            }
            None => None,
        };

        for (ov, alpha) in active_overlays {
            let ov_font_ref: Option<FontRef<'_>> = match ov.font_path {
                Some(ref fp) => {
                    let p = spec.resolve_path(fp);
                    let bytes = &self
                        .font_cache
                        .get(&p)
                        .ok_or_else(|| format!("Font '{}' missing from font cache", p.display()))?
                        .1;
                    Some(FontRef::try_from_slice_and_index(bytes, 0).map_err(|e| {
                        format!("Invalid cached font '{}': {e}", p.display())
                    })?)
                }
                None => None,
            };
            let primary = ov_font_ref
                .as_ref()
                .or(film_font_ref.as_ref())
                .unwrap_or(&default_font);

            rasterize_text(
                &mut self.overlay_cpu,
                self.width,
                self.height,
                primary,
                &fallback_refs,
                ov,
                alpha,
            );
        }

        let sub_primary = film_font_ref.as_ref().unwrap_or(&default_font);
        for item in active_cues {
            rasterize_subtitle_cue(
                &mut self.overlay_cpu,
                self.width,
                self.height,
                sub_primary,
                &fallback_refs,
                item.track,
                &item.cue,
                item.time,
            );
        }

        self.queue.write_buffer(&self.overlay_buf, 0, &self.overlay_cpu);
        Ok(())
    }

    pub fn render_frame_rgba_checked(
        &mut self,
        spec: &FilmSpec,
        frame_idx: u32,
    ) -> Result<Vec<u8>, String> {
        let total_dur = spec.total_duration();
        let res = spec.resolve_frame_with_transition(frame_idx);
        let global_t = res.global_time;
        let (beat_index, beat_phase, beat_pulse) = spec.evaluate_beat(global_t);

        self.preload_scene_fonts(spec, res.scene)?;
        self.update_overlay_if_needed(
            spec,
            &res.scene.overlays,
            res.local_t,
            res.scene.duration,
            global_t,
            &res.scene.subtitles,
        )?;

        // Reap any idle video decoders not referenced by the current frame's scene(s)
        // so long multi-scene renders never leave background ffmpeg decoders lingering.
        if self.media_cache.streaming_mode() {
            let mut active_vids: Vec<PathBuf> = Vec::new();
            let collect = |sc: &SceneSpec, out: &mut Vec<PathBuf>| {
                for l in &sc.layers {
                    if let LayerKind::Video { ref source, .. } = l.kind {
                        out.push(spec.resolve_path(source));
                    }
                }
            };
            if let Some(ref tr) = res.transition {
                collect(tr.outgoing_scene, &mut active_vids);
                collect(tr.incoming_scene, &mut active_vids);
            } else {
                collect(res.scene, &mut active_vids);
            }
            self.media_cache.retain_video_streams(&active_vids);
        }

        let byte_len = (self.width as u64)
            .checked_mul(self.height as u64)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "Frame buffer size overflow".to_string())?;

        if let Some(ref tr) = res.transition {
            self.ensure_layer_b_buf(byte_len);

            let out_u = build_uniforms(
                self.width,
                self.height,
                spec,
                tr.outgoing_scene,
                tr.outgoing_local_t,
                global_t,
                total_dur,
                beat_index,
                beat_phase,
                beat_pulse,
            );
            let in_u = build_uniforms(
                self.width,
                self.height,
                spec,
                tr.incoming_scene,
                tr.incoming_local_t,
                global_t,
                total_dur,
                beat_index,
                beat_phase,
                beat_pulse,
            );

            let overlay_flag = if matches!(self.last_overlay_sig, OverlaySig::Empty) {
                0u32
            } else {
                32u32
            };
            let mut mode_flags = overlay_flag;
            let (a_has_layers, a_needs_rgbe) =
                inspect_scene_layers(tr.outgoing_scene, tr.outgoing_local_t);
            let (b_has_layers, b_needs_rgbe) =
                inspect_scene_layers(tr.incoming_scene, tr.incoming_local_t);

            if a_has_layers {
                if !a_needs_rgbe
                    && self.try_submit_direct_scene3d(
                        spec,
                        tr.outgoing_scene,
                        tr.outgoing_local_t,
                        beat_pulse,
                        false,
                    )?
                {
                    mode_flags |= 4;
                } else {
                    self.composite_scene_layers_gpu(
                        spec,
                        tr.outgoing_scene,
                        &out_u,
                        tr.outgoing_local_t,
                        beat_pulse,
                        a_needs_rgbe,
                        false,
                    )?;
                    mode_flags |= if a_needs_rgbe { 1 | 4 } else { 4 };
                }
            }

            if b_has_layers {
                if !b_needs_rgbe
                    && self.try_submit_direct_scene3d(
                        spec,
                        tr.incoming_scene,
                        tr.incoming_local_t,
                        beat_pulse,
                        true,
                    )?
                {
                    mode_flags |= 8;
                } else {
                    self.composite_scene_layers_gpu(
                        spec,
                        tr.incoming_scene,
                        &in_u,
                        tr.incoming_local_t,
                        beat_pulse,
                        b_needs_rgbe,
                        true,
                    )?;
                    mode_flags |= if b_needs_rgbe { 2 | 8 } else { 8 };
                }
            }

            let tr_u = build_transition_uniforms(tr, &in_u, mode_flags);
            self.queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&out_u));
            self.queue.write_buffer(&self.tr_uniform_buf, 0, bytemuck::bytes_of(&tr_u));
        } else {
            let u = build_uniforms(
                self.width,
                self.height,
                spec,
                res.scene,
                res.local_t,
                global_t,
                total_dur,
                beat_index,
                beat_phase,
                beat_pulse,
            );

            let overlay_flag = if matches!(self.last_overlay_sig, OverlaySig::Empty) {
                0u32
            } else {
                32u32
            };
            let (has_layers, needs_rgbe) = inspect_scene_layers(res.scene, res.local_t);
            let mut mode_flags = overlay_flag;

            if has_layers {
                if !needs_rgbe
                    && self.try_submit_direct_scene3d(
                        spec,
                        res.scene,
                        res.local_t,
                        beat_pulse,
                        false,
                    )?
                {
                    mode_flags |= 4;
                } else {
                    self.composite_scene_layers_gpu(
                        spec,
                        res.scene,
                        &u,
                        res.local_t,
                        beat_pulse,
                        needs_rgbe,
                        false,
                    )?;
                    mode_flags |= if needs_rgbe { 1 | 4 } else { 4 };
                }
            }

            let mut tr_u = zero_tr_uniforms();
            tr_u.mode_flags = mode_flags;
            self.queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
            self.queue.write_buffer(&self.tr_uniform_buf, 0, bytemuck::bytes_of(&tr_u));
        }

        self.dispatch_and_readback(&self.pipeline, byte_len)
    }

    pub fn render_frame_rgba(&mut self, spec: &FilmSpec, frame_idx: u32) -> Vec<u8> {
        self.render_frame_rgba_checked(spec, frame_idx)
            .unwrap_or_else(|err| panic!("render_frame_rgba failed at frame {frame_idx}: {err}"))
    }

    fn dispatch_and_readback(
        &self,
        pipeline: &wgpu::ComputePipeline,
        byte_len: u64,
    ) -> Result<Vec<u8>, String> {
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("oxidereel-pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(pipeline);
            cp.set_bind_group(0, &self.bind_group, &[]);
            cp.dispatch_workgroups(self.width.div_ceil(16), self.height.div_ceil(16), 1);
        }
        enc.copy_buffer_to_buffer(&self.storage_buf, 0, &self.readback_buf, 0, byte_len);
        self.queue.submit(Some(enc.finish()));

        let slice = self.readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("GPU readback channel error: {e}"))?
            .map_err(|e| format!("GPU readback map failed: {e}"))?;
        let data = slice.get_mapped_range().to_vec();
        self.readback_buf.unmap();
        Ok(data)
    }

    // -----------------------------------------------------------------------
    // Stage B: GPU-Accelerated Hierarchical Layer Tree Compositor (src/stage_b.wgsl)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn composite_scene_layers_gpu(
        &mut self,
        spec: &FilmSpec,
        scene: &SceneSpec,
        stage_a_u: &Uniforms,
        local_t: f32,
        beat_pulse: f32,
        needs_rgbe: bool,
        to_layer_b: bool,
    ) -> Result<(), String> {
        let byte_len = (self.width as u64) * (self.height as u64) * 4;
        let evaluated = self.prepare_layer_hierarchy(scene, local_t, beat_pulse);
        let draw_order = sorted_drawable_indices(scene, &evaluated);
        let active: Vec<usize> = draw_order
            .into_iter()
            .filter(|&i| evaluated[i].world_opacity > 1e-4)
            .collect();

        // Ultra-fast 1:1 full-frame opaque raster upload shortcut (skips Stage B compute pass!)
        if !needs_rgbe && active.len() == 1 {
            let idx = active[0];
            let layer = &scene.layers[idx];
            let ev = &evaluated[idx];
            if layer.mask_layer.is_none()
                && layer.chroma_key.is_none()
                && layer.filters.is_none()
                && layer.border_radius <= 0.0
                && ev.world_opacity >= 0.999
                && ev.layer_w.round() as u32 == self.width
                && ev.layer_h.round() as u32 == self.height
                && is_identity_affine(&ev.world_mat)
                && self.try_direct_upload_1to1_layer(spec, scene, layer, local_t, to_layer_b)?
            {
                return Ok(());
            }
        }

        let dst_target = if to_layer_b {
            StageBDstTarget::LayerB
        } else {
            StageBDstTarget::LayerA
        };

        // Initialize destination canvas on GPU (zero CPU readback / Maintain::Wait!)
        if needs_rgbe {
            let tr_u = zero_tr_uniforms();
            self.queue
                .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(stage_a_u));
            self.queue
                .write_buffer(&self.tr_uniform_buf, 0, bytemuck::bytes_of(&tr_u));
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("stage-a-rgbe-gpu"),
                });
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("stage-a-rgbe-pass"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&self.stage_a_pipeline);
                cp.set_bind_group(0, &self.bind_group, &[]);
                cp.dispatch_workgroups(self.width.div_ceil(16), self.height.div_ceil(16), 1);
            }
            let dst_buf = if to_layer_b {
                &self.layer_b_buf
            } else {
                &self.layer_a_buf
            };
            enc.copy_buffer_to_buffer(&self.storage_buf, 0, dst_buf, 0, byte_len);
            self.queue.submit(Some(enc.finish()));
        } else {
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("stage-b-clear"),
                });
            let dst_buf = if to_layer_b {
                &self.layer_b_buf
            } else {
                &self.layer_a_buf
            };
            enc.clear_buffer(dst_buf, 0, None);
            self.queue.submit(Some(enc.finish()));
        }

        if active.is_empty() {
            return Ok(());
        }

        let id_to_idx = build_layer_id_map(scene);
        let mut rendered_mask_idx: Option<usize> = None;

        for idx in active {
            let layer = &scene.layers[idx];
            let ev = &evaluated[idx];

            let mask_mode_opt = if let Some(ref mask_id) = layer.mask_layer {
                let mask_idx = *id_to_idx
                    .get(mask_id.as_str())
                    .ok_or_else(|| format!("Unknown mask_layer '{mask_id}'"))?;
                if rendered_mask_idx != Some(mask_idx) {
                    self.stage_b_gpu.ensure_mask_buf(&self.device, byte_len);
                    let mut clear_enc =
                        self.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("stage-b-mask-clear"),
                            });
                    if let Some(ref mb) = self.stage_b_gpu.mask_buf {
                        clear_enc.clear_buffer(mb, 0, None);
                    }
                    self.queue.submit(Some(clear_enc.finish()));

                    let mask_layer = &scene.layers[mask_idx];
                    let mask_ev = &evaluated[mask_idx];
                    if mask_ev.world_opacity > 1e-4 {
                        self.dispatch_stage_b_layer(
                            spec,
                            scene,
                            mask_layer,
                            mask_ev,
                            local_t,
                            beat_pulse,
                            StageBDstTarget::Mask,
                            false,
                            BlendMode::Normal,
                            None,
                        )?;
                    }
                    rendered_mask_idx = Some(mask_idx);
                }
                Some(layer.mask_mode)
            } else {
                None
            };

            self.dispatch_stage_b_layer(
                spec,
                scene,
                layer,
                ev,
                local_t,
                beat_pulse,
                dst_target,
                needs_rgbe,
                layer.blend_mode,
                mask_mode_opt,
            )?;
        }

        Ok(())
    }

    fn try_direct_upload_1to1_layer(
        &mut self,
        spec: &FilmSpec,
        scene: &SceneSpec,
        layer: &LayerSpec,
        local_t: f32,
        to_layer_b: bool,
    ) -> Result<bool, String> {
        let eff_end = layer.effective_end(scene.duration);
        let layer_dur = (eff_end - layer.start).max(1e-4);
        let layer_t = (local_t - layer.start).max(0.0);
        let layer_prog = (layer_t / layer_dur).clamp(0.0, 1.0);
        let dst_buf = if to_layer_b {
            &self.layer_b_buf
        } else {
            &self.layer_a_buf
        };

        let check_and_upload = |src: &RgbaBuffer,
                                fit,
                                crop,
                                zoom_start,
                                zoom_end,
                                pan_start,
                                pan_end|
         -> bool {
            let tf = media::compute_source_transform(
                src.width,
                src.height,
                self.width,
                self.height,
                fit,
                crop,
                zoom_start,
                zoom_end,
                pan_start,
                pan_end,
                layer_prog,
            );
            if is_source_identity(src.width, src.height, self.width, self.height, &tf) {
                self.queue.write_buffer(dst_buf, 0, &src.data);
                true
            } else {
                false
            }
        };

        match &layer.kind {
            LayerKind::Image {
                source,
                fit,
                crop,
                zoom_start,
                zoom_end,
                pan_start,
                pan_end,
            } => {
                let path = spec.resolve_path(source);
                let src = self.media_cache.load_static_image(&path)?;
                Ok(check_and_upload(
                    src,
                    *fit,
                    *crop,
                    *zoom_start,
                    *zoom_end,
                    *pan_start,
                    *pan_end,
                ))
            }
            LayerKind::ImageSequence {
                pattern,
                sequence_fps,
                start_index,
                end_index,
                loop_sequence,
                fit,
                crop,
                zoom_start,
                zoom_end,
                pan_start,
                pan_end,
            } => {
                let seq_fps = sequence_fps.unwrap_or(spec.fps as f32);
                let src = self.media_cache.load_sequence_frame(
                    pattern,
                    |rel| spec.resolve_path(rel),
                    layer_t,
                    seq_fps,
                    *start_index,
                    *end_index,
                    *loop_sequence,
                )?;
                Ok(check_and_upload(
                    src,
                    *fit,
                    *crop,
                    *zoom_start,
                    *zoom_end,
                    *pan_start,
                    *pan_end,
                ))
            }
            LayerKind::Video {
                source,
                trim_start,
                trim_end,
                loop_video,
                playback_rate,
                fit,
                crop,
                zoom_start,
                zoom_end,
                pan_start,
                pan_end,
            } => {
                let path = spec.resolve_path(source);
                let src = self.media_cache.load_video_frame(
                    &path,
                    layer_t,
                    *trim_start,
                    *trim_end,
                    *playback_rate,
                    *loop_video,
                )?;
                Ok(check_and_upload(
                    src,
                    *fit,
                    *crop,
                    *zoom_start,
                    *zoom_end,
                    *pan_start,
                    *pan_end,
                ))
            }
            _ => Ok(false),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_stage_b_layer(
        &mut self,
        spec: &FilmSpec,
        scene: &SceneSpec,
        layer: &LayerSpec,
        ev: &EvaluatedLayer,
        local_t: f32,
        beat_pulse: f32,
        dst_target: StageBDstTarget,
        dst_is_rgbe: bool,
        blend_mode: BlendMode,
        mask_mode: Option<MaskMode>,
    ) -> Result<(), String> {
        let Some(inv) = ev.world_mat.invert() else {
            return Ok(());
        };
        if ev.world_opacity <= 1e-4 {
            return Ok(());
        }

        let lw = ev.layer_w.round().max(1.0) as u32;
        let lh = ev.layer_h.round().max(1.0) as u32;
        let sw = lw as f32;
        let sh = lh as f32;

        // Compute screen ROI bounding box
        let pixel_aligned = is_pixel_aligned_affine(&ev.world_mat);
        let (x0, y0, x1, y1) = if pixel_aligned {
            let ox = ev.world_mat.tx.round() as i32;
            let oy = ev.world_mat.ty.round() as i32;
            let dx0 = ox.max(0).min(self.width as i32) as u32;
            let dy0 = oy.max(0).min(self.height as i32) as u32;
            let dx1 = (ox + lw as i32).max(0).min(self.width as i32) as u32;
            let dy1 = (oy + lh as i32).max(0).min(self.height as i32) as u32;
            (dx0, dy0, dx1, dy1)
        } else {
            let corners = [
                ev.world_mat.transform_pt(0.0, 0.0),
                ev.world_mat.transform_pt(sw, 0.0),
                ev.world_mat.transform_pt(sw, sh),
                ev.world_mat.transform_pt(0.0, sh),
            ];
            let min_x = corners.iter().map(|c| c.0).fold(f32::INFINITY, f32::min);
            let max_x = corners.iter().map(|c| c.0).fold(f32::NEG_INFINITY, f32::max);
            let min_y = corners.iter().map(|c| c.1).fold(f32::INFINITY, f32::min);
            let max_y = corners.iter().map(|c| c.1).fold(f32::NEG_INFINITY, f32::max);
            let dx0 = min_x.floor().max(0.0).min(self.width as f32) as u32;
            let dy0 = min_y.floor().max(0.0).min(self.height as f32) as u32;
            let dx1 = max_x.ceil().max(0.0).min(self.width as f32) as u32;
            let dy1 = max_y.ceil().max(0.0).min(self.height as f32) as u32;
            (dx0, dy0, dx1, dy1)
        };

        if x0 >= x1 || y0 >= y1 {
            return Ok(());
        }
        let roi_w = x1 - x0;
        let roi_h = y1 - y0;

        let eff_end = layer.effective_end(scene.duration);
        let layer_dur = (eff_end - layer.start).max(1e-4);
        let layer_t = (local_t - layer.start).max(0.0);
        let layer_prog = (layer_t / layer_dur).clamp(0.0, 1.0);
        let blur_rad = layer
            .filters
            .as_ref()
            .filter(|f| f.blur > 0.5)
            .map(|f| (f.blur.round() as i32).clamp(1, 32));
        let max_src_bytes = self
            .adapter_limits
            .max_buffer_size
            .min(self.adapter_limits.max_storage_buffer_binding_size as u64);

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("stage-b-layer-enc"),
            });

        // Phase 1 (&mut self): prepare/upload source RGBA buffer on GPU
        let (src_ref, src_w, src_h, src_uv, dst_rect, source_identity) = match &layer.kind {
            LayerKind::Image {
                source,
                fit,
                crop,
                zoom_start,
                zoom_end,
                pan_start,
                pan_end,
            } => {
                let path = spec.resolve_path(source);
                let img_stamp = media::file_stamp(&path);
                let src = self.media_cache.load_static_image(&path)?;
                if src.width == 0 || src.height == 0 {
                    return Ok(());
                }
                let tf = media::compute_source_transform(
                    src.width,
                    src.height,
                    lw,
                    lh,
                    *fit,
                    *crop,
                    *zoom_start,
                    *zoom_end,
                    *pan_start,
                    *pan_end,
                    layer_prog,
                );
                if blur_rad.is_some() || (src.data.len() as u64) > max_src_bytes {
                    let mut bh = DefaultHasher::new();
                    "stage_b_img_blur".hash(&mut bh);
                    path.hash(&mut bh);
                    img_stamp.hash(&mut bh);
                    lw.hash(&mut bh);
                    lh.hash(&mut bh);
                    for v in tf.src_uv {
                        v.to_bits().hash(&mut bh);
                    }
                    for v in tf.dst_rect {
                        v.to_bits().hash(&mut bh);
                    }
                    blur_rad.hash(&mut bh);
                    let blur_key = bh.finish();
                    if self.stage_b_gpu.static_cache.contains_key(&blur_key) {
                        self.stage_b_gpu.touch_static(blur_key);
                        (
                            StageBSrcRef::Static(blur_key),
                            lw,
                            lh,
                            [0.0, 0.0, 1.0, 1.0],
                            [0.0, 0.0, 1.0, 1.0],
                            true,
                        )
                    } else {
                        let mut buf = media::sample_transformed(
                            src,
                            lw,
                            lh,
                            *fit,
                            *crop,
                            *zoom_start,
                            *zoom_end,
                            *pan_start,
                            *pan_end,
                            layer_prog,
                        );
                        if let Some(rad) = blur_rad {
                            box_blur_rgba(&mut buf, rad);
                        }
                        if (buf.data.len() as u64) <= max_src_bytes {
                            self.stage_b_gpu
                                .ensure_static_src(&self.device, blur_key, &buf.data);
                            (
                                StageBSrcRef::Static(blur_key),
                                buf.width,
                                buf.height,
                                [0.0, 0.0, 1.0, 1.0],
                                [0.0, 0.0, 1.0, 1.0],
                                true,
                            )
                        } else {
                            self.stage_b_gpu
                                .ensure_dynamic_src(&self.device, &self.queue, &buf.data);
                            (
                                StageBSrcRef::Dynamic,
                                buf.width,
                                buf.height,
                                [0.0, 0.0, 1.0, 1.0],
                                [0.0, 0.0, 1.0, 1.0],
                                true,
                            )
                        }
                    }
                } else {
                    let mut h = DefaultHasher::new();
                    "stage_b_img".hash(&mut h);
                    path.hash(&mut h);
                    img_stamp.hash(&mut h);
                    src.width.hash(&mut h);
                    src.height.hash(&mut h);
                    let key = h.finish();
                    let w = src.width;
                    let h_px = src.height;
                    let id_flag = is_source_identity(w, h_px, lw, lh, &tf);
                    self.stage_b_gpu.ensure_static_src(&self.device, key, &src.data);
                    (StageBSrcRef::Static(key), w, h_px, tf.src_uv, tf.dst_rect, id_flag)
                }
            }
            LayerKind::ImageSequence {
                pattern,
                sequence_fps,
                start_index,
                end_index,
                loop_sequence,
                fit,
                crop,
                zoom_start,
                zoom_end,
                pan_start,
                pan_end,
            } => {
                let seq_fps = sequence_fps.unwrap_or(spec.fps as f32);
                let src = self.media_cache.load_sequence_frame(
                    pattern,
                    |rel| spec.resolve_path(rel),
                    layer_t,
                    seq_fps,
                    *start_index,
                    *end_index,
                    *loop_sequence,
                )?;
                if src.width == 0 || src.height == 0 {
                    return Ok(());
                }
                let tf = media::compute_source_transform(
                    src.width,
                    src.height,
                    lw,
                    lh,
                    *fit,
                    *crop,
                    *zoom_start,
                    *zoom_end,
                    *pan_start,
                    *pan_end,
                    layer_prog,
                );
                if blur_rad.is_some() || (src.data.len() as u64) > max_src_bytes {
                    let mut buf = media::sample_transformed(
                        src,
                        lw,
                        lh,
                        *fit,
                        *crop,
                        *zoom_start,
                        *zoom_end,
                        *pan_start,
                        *pan_end,
                        layer_prog,
                    );
                    if let Some(rad) = blur_rad {
                        box_blur_rgba(&mut buf, rad);
                    }
                    self.stage_b_gpu
                        .ensure_dynamic_src(&self.device, &self.queue, &buf.data);
                    (
                        StageBSrcRef::Dynamic,
                        buf.width,
                        buf.height,
                        [0.0, 0.0, 1.0, 1.0],
                        [0.0, 0.0, 1.0, 1.0],
                        true,
                    )
                } else {
                    let w = src.width;
                    let h_px = src.height;
                    let id_flag = is_source_identity(w, h_px, lw, lh, &tf);
                    self.stage_b_gpu
                        .ensure_dynamic_src(&self.device, &self.queue, &src.data);
                    (StageBSrcRef::Dynamic, w, h_px, tf.src_uv, tf.dst_rect, id_flag)
                }
            }
            LayerKind::Video {
                source,
                trim_start,
                trim_end,
                loop_video,
                playback_rate,
                fit,
                crop,
                zoom_start,
                zoom_end,
                pan_start,
                pan_end,
            } => {
                let path = spec.resolve_path(source);
                let src = self.media_cache.load_video_frame(
                    &path,
                    layer_t,
                    *trim_start,
                    *trim_end,
                    *playback_rate,
                    *loop_video,
                )?;
                if src.width == 0 || src.height == 0 {
                    return Ok(());
                }
                let tf = media::compute_source_transform(
                    src.width,
                    src.height,
                    lw,
                    lh,
                    *fit,
                    *crop,
                    *zoom_start,
                    *zoom_end,
                    *pan_start,
                    *pan_end,
                    layer_prog,
                );
                if blur_rad.is_some() || (src.data.len() as u64) > max_src_bytes {
                    let mut buf = media::sample_transformed(
                        src,
                        lw,
                        lh,
                        *fit,
                        *crop,
                        *zoom_start,
                        *zoom_end,
                        *pan_start,
                        *pan_end,
                        layer_prog,
                    );
                    if let Some(rad) = blur_rad {
                        box_blur_rgba(&mut buf, rad);
                    }
                    self.stage_b_gpu
                        .ensure_dynamic_src(&self.device, &self.queue, &buf.data);
                    (
                        StageBSrcRef::Dynamic,
                        buf.width,
                        buf.height,
                        [0.0, 0.0, 1.0, 1.0],
                        [0.0, 0.0, 1.0, 1.0],
                        true,
                    )
                } else {
                    let w = src.width;
                    let h_px = src.height;
                    let id_flag = is_source_identity(w, h_px, lw, lh, &tf);
                    self.stage_b_gpu
                        .ensure_dynamic_src(&self.device, &self.queue, &src.data);
                    (StageBSrcRef::Dynamic, w, h_px, tf.src_uv, tf.dst_rect, id_flag)
                }
            }
            LayerKind::CodeCard {
                code,
                code_path,
                language,
                title,
                theme,
                font_path,
                font_size,
                line_numbers,
                start_line,
                focus_lines,
                dim_opacity,
                badges,
                border_radius,
                padding,
                scroll_y,
            } => {
                let source_text = if let Some(ref text) = code {
                    text.clone()
                } else if let Some(ref rel) = code_path {
                    let path = spec.resolve_path(rel);
                    std::fs::read_to_string(&path).map_err(|e| {
                        format!("Failed to read code_card source '{}': {e}", path.display())
                    })?
                } else {
                    String::new()
                };
                let resolved_font = font_path.as_deref().map(|fp| spec.resolve_path(fp));
                self.ensure_code_font_cached(&resolved_font)?;
                let code_font_stamp = self
                    .code_font_cache
                    .get(&resolved_font)
                    .map(|(s, _)| *s)
                    .unwrap_or((0, 0));
                let scroll = scroll_y.evaluate(local_t, beat_pulse);
                let mut base_hasher = DefaultHasher::new();
                "code_card_base".hash(&mut base_hasher);
                lw.hash(&mut base_hasher);
                lh.hash(&mut base_hasher);
                source_text.hash(&mut base_hasher);
                language.hash(&mut base_hasher);
                title.hash(&mut base_hasher);
                theme.hash(&mut base_hasher);
                resolved_font.hash(&mut base_hasher);
                code_font_stamp.hash(&mut base_hasher);
                font_size.to_bits().hash(&mut base_hasher);
                line_numbers.hash(&mut base_hasher);
                start_line.hash(&mut base_hasher);
                format!("{focus_lines:?}").hash(&mut base_hasher);
                dim_opacity.to_bits().hash(&mut base_hasher);
                format!("{badges:?}").hash(&mut base_hasher);
                border_radius.to_bits().hash(&mut base_hasher);
                padding.to_bits().hash(&mut base_hasher);
                let base_key = base_hasher.finish();

                if !scroll_y.is_scalar() {
                    // Animated scrolling CodeCard: pre-render full code strip once, then fast row-memcpy!
                    if !self.code_card_strip_cache.contains_key(&base_key) {
                        if self.code_card_strip_cache.len() >= 8 {
                            self.code_card_strip_cache.clear();
                        }
                        let fonts = &self
                            .code_font_cache
                            .get(&resolved_font)
                            .expect("inserted font set")
                            .1;
                        let card_spec = CodeCardSpec {
                            code: &source_text,
                            language,
                            title: title.as_deref(),
                            theme: theme.as_deref(),
                            font_path: resolved_font.as_deref(),
                            font_size: *font_size,
                            line_numbers: *line_numbers,
                            start_line: *start_line,
                            focus_lines,
                            dim_opacity: *dim_opacity,
                            badges,
                            border_radius: *border_radius,
                            padding: *padding,
                            scroll_y: 0.0,
                        };
                        let strip = PreRenderedCodeCard::build(&card_spec, lw, lh, fonts)?;
                        self.code_card_strip_cache.insert(base_key, strip);
                    }
                    let mut buf = if let Some(Some(strip)) = self.code_card_strip_cache.get(&base_key) {
                        strip.compose_at_scroll(scroll)
                    } else {
                        let fonts = &self
                            .code_font_cache
                            .get(&resolved_font)
                            .expect("inserted font set")
                            .1;
                        let card_spec = CodeCardSpec {
                            code: &source_text,
                            language,
                            title: title.as_deref(),
                            theme: theme.as_deref(),
                            font_path: resolved_font.as_deref(),
                            font_size: *font_size,
                            line_numbers: *line_numbers,
                            start_line: *start_line,
                            focus_lines,
                            dim_opacity: *dim_opacity,
                            badges,
                            border_radius: *border_radius,
                            padding: *padding,
                            scroll_y: scroll,
                        };
                        code_card::render_code_card_with_fonts(&card_spec, lw, lh, fonts)?
                    };
                    if let Some(rad) = blur_rad {
                        box_blur_rgba(&mut buf, rad);
                    }
                    self.stage_b_gpu
                        .ensure_dynamic_src(&self.device, &self.queue, &buf.data);
                    (
                        StageBSrcRef::Dynamic,
                        buf.width,
                        buf.height,
                        [0.0, 0.0, 1.0, 1.0],
                        [0.0, 0.0, 1.0, 1.0],
                        true,
                    )
                } else {
                    let mut hasher = DefaultHasher::new();
                    base_key.hash(&mut hasher);
                    ((scroll * 2.0).round() as i32).hash(&mut hasher);
                    blur_rad.hash(&mut hasher);
                    let cache_key = hasher.finish();
                    if self.stage_b_gpu.static_cache.contains_key(&cache_key) {
                        self.stage_b_gpu.touch_static(cache_key);
                        (
                            StageBSrcRef::Static(cache_key),
                            lw,
                            lh,
                            [0.0, 0.0, 1.0, 1.0],
                            [0.0, 0.0, 1.0, 1.0],
                            true,
                        )
                    } else {
                        if self.layer_raster_cache.get(cache_key).is_none() {
                            let fonts = &self
                                .code_font_cache
                                .get(&resolved_font)
                                .expect("inserted font set")
                                .1;
                            let card_spec = CodeCardSpec {
                                code: &source_text,
                                language,
                                title: title.as_deref(),
                                theme: theme.as_deref(),
                                font_path: resolved_font.as_deref(),
                                font_size: *font_size,
                                line_numbers: *line_numbers,
                                start_line: *start_line,
                                focus_lines,
                                dim_opacity: *dim_opacity,
                                badges,
                                border_radius: *border_radius,
                                padding: *padding,
                                scroll_y: scroll,
                            };
                            let mut rendered =
                                code_card::render_code_card_with_fonts(&card_spec, lw, lh, fonts)?;
                            if let Some(rad) = blur_rad {
                                box_blur_rgba(&mut rendered, rad);
                            }
                            self.layer_raster_cache.insert(cache_key, rendered);
                        }
                        let hit = self
                            .layer_raster_cache
                            .get(cache_key)
                            .expect("code_card cached");
                        let w = hit.width;
                        let h_px = hit.height;
                        self.stage_b_gpu
                            .ensure_static_src(&self.device, cache_key, &hit.data);
                        (
                            StageBSrcRef::Static(cache_key),
                            w,
                            h_px,
                            [0.0, 0.0, 1.0, 1.0],
                            [0.0, 0.0, 1.0, 1.0],
                            true,
                        )
                    }
                }
            }
            LayerKind::Vector { paths } => {
                let mut hasher = DefaultHasher::new();
                "vector".hash(&mut hasher);
                lw.hash(&mut hasher);
                lh.hash(&mut hasher);
                blur_rad.hash(&mut hasher);
                if let Ok(s) = serde_json::to_string(paths) {
                    s.hash(&mut hasher);
                }
                let cache_key = hasher.finish();
                if self.stage_b_gpu.static_cache.contains_key(&cache_key) {
                    self.stage_b_gpu.touch_static(cache_key);
                    (
                        StageBSrcRef::Static(cache_key),
                        lw,
                        lh,
                        [0.0, 0.0, 1.0, 1.0],
                        [0.0, 0.0, 1.0, 1.0],
                        true,
                    )
                } else {
                    if self.layer_raster_cache.get(cache_key).is_none() {
                        let mut rendered = vector::render_vector_paths(paths, lw, lh)?;
                        if let Some(rad) = blur_rad {
                            box_blur_rgba(&mut rendered, rad);
                        }
                        self.layer_raster_cache.insert(cache_key, rendered);
                    }
                    let hit = self
                        .layer_raster_cache
                        .get(cache_key)
                        .expect("vector cached");
                    let w = hit.width;
                    let h_px = hit.height;
                    self.stage_b_gpu
                        .ensure_static_src(&self.device, cache_key, &hit.data);
                    (
                        StageBSrcRef::Static(cache_key),
                        w,
                        h_px,
                        [0.0, 0.0, 1.0, 1.0],
                        [0.0, 0.0, 1.0, 1.0],
                        true,
                    )
                }
            }
            LayerKind::Scene3D {
                camera,
                meshes,
                sdf_nodes,
                lights,
                background,
            } => {
                if let Some(rad) = blur_rad {
                    let mut buf = self.render_scene3d_layer(
                        spec,
                        lw,
                        lh,
                        camera,
                        meshes,
                        sdf_nodes,
                        lights,
                        *background,
                        local_t,
                        beat_pulse,
                    )?;
                    box_blur_rgba(&mut buf, rad);
                    self.stage_b_gpu
                        .ensure_dynamic_src(&self.device, &self.queue, &buf.data);
                    (
                        StageBSrcRef::Dynamic,
                        buf.width,
                        buf.height,
                        [0.0, 0.0, 1.0, 1.0],
                        [0.0, 0.0, 1.0, 1.0],
                        true,
                    )
                } else {
                    self.encode_scene3d_passes(
                        &mut enc,
                        spec,
                        lw,
                        lh,
                        camera,
                        meshes,
                        sdf_nodes,
                        lights,
                        *background,
                        local_t,
                        beat_pulse,
                    )?;
                    (
                        StageBSrcRef::Scene3d,
                        lw,
                        lh,
                        [0.0, 0.0, 1.0, 1.0],
                        [0.0, 0.0, 1.0, 1.0],
                        true,
                    )
                }
            }
        };

        // Phase 2 (&self): build uniforms, bind buffers, dispatch Stage B compute pass
        let mut flags = 0u32;
        if pixel_aligned {
            flags |= STAGE_B_FLAG_PIXEL_ALIGNED;
        }
        if source_identity {
            flags |= STAGE_B_FLAG_SOURCE_IDENTITY;
        }
        let (ck_params, ck_extra) = if let Some(ref ck) = layer.chroma_key {
            flags |= STAGE_B_FLAG_CHROMA_KEY;
            let kr = ck.color[0] as f32 / 255.0;
            let kg = ck.color[1] as f32 / 255.0;
            let kb = ck.color[2] as f32 / 255.0;
            let key_cb = -0.168736 * kr - 0.331264 * kg + 0.5 * kb;
            let key_cr = 0.5 * kr - 0.418688 * kg - 0.081312 * kb;
            let green_dom = if ck.color[1] >= ck.color[0] && ck.color[1] >= ck.color[2] {
                1.0
            } else {
                0.0
            };
            (
                [key_cb, key_cr, ck.similarity.max(0.0), ck.smoothness.max(1e-4)],
                [ck.spill.clamp(0.0, 1.0), green_dom, 0.0, 0.0],
            )
        } else {
            ([0.0; 4], [0.0; 4])
        };

        let (flt_params0, flt_params1) = if let Some(ref flt) = layer.filters {
            let has_color = (flt.brightness - 1.0).abs() > 1e-4
                || (flt.contrast - 1.0).abs() > 1e-4
                || (flt.saturation - 1.0).abs() > 1e-4
                || flt.grayscale > 1e-4
                || flt.sepia > 1e-4
                || flt.vignette > 1e-4;
            if has_color {
                flags |= STAGE_B_FLAG_FILTERS;
            }
            (
                [
                    flt.brightness.max(0.0),
                    flt.contrast,
                    flt.saturation,
                    flt.grayscale.clamp(0.0, 1.0),
                ],
                [flt.sepia.clamp(0.0, 1.0), flt.vignette.max(0.0), 0.0, 0.0],
            )
        } else {
            ([1.0, 1.0, 1.0, 0.0], [0.0; 4])
        };

        if dst_is_rgbe {
            flags |= STAGE_B_FLAG_DST_RGBE;
        }

        let blend_code = match blend_mode {
            BlendMode::Normal => 0,
            BlendMode::Multiply => 1,
            BlendMode::Screen => 2,
            BlendMode::Overlay => 3,
            BlendMode::Add => 4,
        };
        let mask_code = match mask_mode {
            None => 0,
            Some(MaskMode::Alpha) => 1,
            Some(MaskMode::InvertedAlpha) => 2,
            Some(MaskMode::Luma) => 3,
        };

        let sb_u = StageBUniforms {
            canvas_w: self.width,
            canvas_h: self.height,
            src_w,
            src_h,
            roi_x0: x0,
            roi_y0: y0,
            roi_w,
            roi_h,
            layer_w: sw,
            layer_h: sh,
            opacity: ev.world_opacity,
            border_radius: layer.border_radius.max(0.0),
            inv0: [inv.a, inv.c, inv.tx, 0.0],
            inv1: [inv.b, inv.d, inv.ty, 0.0],
            src_uv,
            dst_rect,
            ck_params,
            ck_extra,
            flt_params0,
            flt_params1,
            flags,
            blend_mode: blend_code,
            mask_mode: mask_code,
            _pad: 0,
        };
        self.queue
            .write_buffer(&self.stage_b_gpu.u_buf, 0, bytemuck::bytes_of(&sb_u));

        let src_buf: &wgpu::Buffer = match src_ref {
            StageBSrcRef::Dynamic => &self.stage_b_gpu.dynamic_src_buf,
            StageBSrcRef::Static(k) => &self.stage_b_gpu.static_cache[&k].buf,
            StageBSrcRef::Scene3d => {
                &self
                    .scene3d_gpu
                    .rt_cache
                    .as_ref()
                    .expect("scene3d rt_cache initialized")
                    .out_buf
            }
        };
        let mask_buf: &wgpu::Buffer = if mask_code != 0 {
            self.stage_b_gpu
                .mask_buf
                .as_ref()
                .expect("mask_buf allocated")
        } else {
            &self.stage_b_gpu.dummy_mask_buf
        };
        let dst_buf: &wgpu::Buffer = match dst_target {
            StageBDstTarget::LayerA => &self.layer_a_buf,
            StageBDstTarget::LayerB => &self.layer_b_buf,
            StageBDstTarget::Mask => self
                .stage_b_gpu
                .mask_buf
                .as_ref()
                .expect("mask_buf allocated"),
        };

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("stage-b-bg"),
            layout: &self.stage_b_gpu.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.stage_b_gpu.u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: mask_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: dst_buf.as_entire_binding(),
                },
            ],
        });

        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("stage-b-pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.stage_b_gpu.pipeline);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups(roi_w.div_ceil(16), roi_h.div_ceil(16), 1);
        }
        self.queue.submit(Some(enc.finish()));
        Ok(())
    }

    fn prepare_layer_hierarchy(
        &self,
        scene: &SceneSpec,
        local_t: f32,
        beat_pulse: f32,
    ) -> Vec<EvaluatedLayer> {
        let n = scene.layers.len();
        let id_to_idx = build_layer_id_map(scene);
        let mut cache: Vec<Option<EvaluatedLayer>> = vec![None; n];
        for i in 0..n {
            resolve_layer_recursive(
                i,
                scene,
                &id_to_idx,
                local_t,
                beat_pulse,
                self.width as f32,
                self.height as f32,
                &mut cache,
            );
        }
        cache
            .into_iter()
            .map(|opt| opt.unwrap_or_else(EvaluatedLayer::empty))
            .collect()
    }

    // -----------------------------------------------------------------------
    // Hybrid 3D Mesh + Sparse SDF GPU Renderer (src/scene3d.wgsl)
    // -----------------------------------------------------------------------

    /// Fast GPU-to-GPU path for a single full-frame, unfiltered, identity-transformed `Scene3D`
    /// layer: renders directly on GPU and copies `out_buf -> layer_a/b_buf` in VRAM with zero
    /// intermediate CPU readback or `Maintain::Wait` stall.
    fn try_submit_direct_scene3d(
        &mut self,
        spec: &FilmSpec,
        scene: &SceneSpec,
        local_t: f32,
        beat_pulse: f32,
        to_layer_b: bool,
    ) -> Result<bool, String> {
        let evaluated = self.prepare_layer_hierarchy(scene, local_t, beat_pulse);
        let draw_order = sorted_drawable_indices(scene, &evaluated);
        let active: Vec<usize> = draw_order
            .into_iter()
            .filter(|&i| evaluated[i].world_opacity > 1e-4)
            .collect();
        if active.len() != 1 {
            return Ok(false);
        }
        let idx = active[0];
        let layer = &scene.layers[idx];
        let ev = &evaluated[idx];
        if layer.blend_mode != BlendMode::Normal
            || layer.mask_layer.is_some()
            || layer.chroma_key.is_some()
            || layer.filters.is_some()
            || layer.border_radius > 0.0
            || ev.world_opacity < 0.999
        {
            return Ok(false);
        }
        let lw = ev.layer_w.round().max(1.0) as u32;
        let lh = ev.layer_h.round().max(1.0) as u32;
        if lw != self.width || lh != self.height {
            return Ok(false);
        }
        let m = &ev.world_mat;
        let is_identity = (m.a - 1.0).abs() < 1e-4
            && (m.d - 1.0).abs() < 1e-4
            && m.b.abs() < 1e-4
            && m.c.abs() < 1e-4
            && m.tx.abs() < 0.05
            && m.ty.abs() < 0.05;
        if !is_identity {
            return Ok(false);
        }
        let LayerKind::Scene3D {
            camera,
            meshes,
            sdf_nodes,
            lights,
            background,
        } = &layer.kind
        else {
            return Ok(false);
        };

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("scene3d-direct-enc"),
            });
        let out_bytes = self.encode_scene3d_passes(
            &mut enc,
            spec,
            lw,
            lh,
            camera,
            meshes,
            sdf_nodes,
            lights,
            *background,
            local_t,
            beat_pulse,
        )?;
        let rt = self
            .scene3d_gpu
            .rt_cache
            .as_ref()
            .expect("scene3d rt_cache initialized");
        let dst_buf = if to_layer_b {
            &self.layer_b_buf
        } else {
            &self.layer_a_buf
        };
        enc.copy_buffer_to_buffer(&rt.out_buf, 0, dst_buf, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));
        Ok(true)
    }

    fn ensure_scene3d_asset(
        &mut self,
        key: &Scene3dAssetKey,
        prim_kind: Option<PrimitiveKind>,
    ) -> Result<(), String> {
        if self.scene3d_gpu.mesh_cache.contains_key(key) {
            return Ok(());
        }
        if self.scene3d_gpu.mesh_cache.len() >= MAX_SCENE3D_MESH_CACHE {
            self.scene3d_gpu.mesh_cache.clear();
        }
        let meshes = match key {
            Scene3dAssetKey::Gltf(path, _, _) => gltf_scene::load_gltf_cached(path)?,
            Scene3dAssetKey::Primitive(_) => {
                let kind = prim_kind.unwrap_or(PrimitiveKind::Box);
                vec![gltf_scene::generate_primitive(
                    kind,
                    PbrMaterialSpec::default(),
                )]
            }
        };
        let mut gpu_prims = Vec::with_capacity(meshes.len());
        for m in meshes {
            if m.vertices.is_empty() || m.indices.is_empty() {
                continue;
            }
            let vb = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("scene3d-cached-vb"),
                    contents: bytemuck::cast_slice(&m.vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
            let ib = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("scene3d-cached-ib"),
                    contents: bytemuck::cast_slice(&m.indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
            gpu_prims.push(GpuPrimitiveMesh {
                vb,
                ib,
                index_count: m.indices.len() as u32,
                default_material: m.material,
            });
        }
        self.scene3d_gpu.mesh_cache.insert(key.clone(), gpu_prims);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_scene3d_targets(
        &mut self,
        width: u32,
        height: u32,
        out_bytes: u64,
        need_mats: usize,
        need_lights: usize,
        need_insts: usize,
        need_sdfs: usize,
    ) {
        let recreate_rt = self
            .scene3d_gpu
            .rt_cache
            .as_ref()
            .is_none_or(|rt| rt.width != width || rt.height != height);

        if recreate_rt {
            let color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scene3d-mesh-color"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scene3d-mesh-depth"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-out"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let rb_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-readback"),
                size: out_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let u_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-u"),
                size: std::mem::size_of::<Scene3DUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let mats_cap = need_mats.max(64).next_power_of_two();
            let lights_cap = need_lights.max(16).next_power_of_two();
            let inst_cap = need_insts.max(64).next_power_of_two();
            let sdf_cap = need_sdfs.max(32).next_power_of_two();

            let mats_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-mats"),
                size: (mats_cap * std::mem::size_of::<PbrMaterialGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let lights_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-lights"),
                size: (lights_cap * std::mem::size_of::<LightGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let inst_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-insts"),
                size: (inst_cap * std::mem::size_of::<InstanceGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let sdf_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-sdfs"),
                size: (sdf_cap * std::mem::size_of::<SdfNodeGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let mesh_bg = create_scene3d_mesh_bg(
                &self.device,
                &self.scene3d_gpu.mesh_bgl,
                &u_buf,
                &mats_buf,
                &lights_buf,
                &inst_buf,
            );
            let sdf_bg = create_scene3d_sdf_bg(
                &self.device,
                &self.scene3d_gpu.sdf_bgl,
                &u_buf,
                &color_view,
                &depth_view,
                &sdf_buf,
                &lights_buf,
                &out_buf,
            );

            self.scene3d_gpu.rt_cache = Some(Scene3dTargets {
                width,
                height,
                _color_tex: color_tex,
                color_view,
                _depth_tex: depth_tex,
                depth_view,
                out_buf,
                rb_buf,
                u_buf,
                mats_buf,
                mats_cap,
                lights_buf,
                lights_cap,
                inst_buf,
                inst_cap,
                sdf_buf,
                sdf_cap,
                mesh_bg,
                sdf_bg,
            });
            return;
        }

        let rt = self
            .scene3d_gpu
            .rt_cache
            .as_mut()
            .expect("rt_cache present");
        let mut rebuild_mesh_bg = false;
        let mut rebuild_sdf_bg = false;

        if need_mats > rt.mats_cap {
            rt.mats_cap = need_mats.next_power_of_two();
            rt.mats_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-mats"),
                size: (rt.mats_cap * std::mem::size_of::<PbrMaterialGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            rebuild_mesh_bg = true;
        }
        if need_lights > rt.lights_cap {
            rt.lights_cap = need_lights.next_power_of_two();
            rt.lights_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-lights"),
                size: (rt.lights_cap * std::mem::size_of::<LightGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            rebuild_mesh_bg = true;
            rebuild_sdf_bg = true;
        }
        if need_insts > rt.inst_cap {
            rt.inst_cap = need_insts.next_power_of_two();
            rt.inst_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-insts"),
                size: (rt.inst_cap * std::mem::size_of::<InstanceGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            rebuild_mesh_bg = true;
        }
        if need_sdfs > rt.sdf_cap {
            rt.sdf_cap = need_sdfs.next_power_of_two();
            rt.sdf_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-sdfs"),
                size: (rt.sdf_cap * std::mem::size_of::<SdfNodeGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            rebuild_sdf_bg = true;
        }

        if rebuild_mesh_bg {
            rt.mesh_bg = create_scene3d_mesh_bg(
                &self.device,
                &self.scene3d_gpu.mesh_bgl,
                &rt.u_buf,
                &rt.mats_buf,
                &rt.lights_buf,
                &rt.inst_buf,
            );
        }
        if rebuild_sdf_bg {
            rt.sdf_bg = create_scene3d_sdf_bg(
                &self.device,
                &self.scene3d_gpu.sdf_bgl,
                &rt.u_buf,
                &rt.color_view,
                &rt.depth_view,
                &rt.sdf_buf,
                &rt.lights_buf,
                &rt.out_buf,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_scene3d_passes(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        spec: &FilmSpec,
        width: u32,
        height: u32,
        camera: &CameraSpec,
        meshes: &[MeshObjectSpec],
        sdf_nodes: &[SdfNodeSpec],
        lights: &[LightSpec],
        background: Option<[f32; 4]>,
        local_t: f32,
        beat_pulse: f32,
    ) -> Result<u64, String> {
        let max_dim = self.adapter_limits.max_texture_dimension_2d;
        if width > max_dim || height > max_dim {
            return Err(format!(
                "Scene3D layer {}x{} exceeds GPU max_texture_dimension_2d ({})",
                width, height, max_dim
            ));
        }
        let out_bytes = (width as u64)
            .checked_mul(height as u64)
            .and_then(|p| p.checked_mul(4))
            .ok_or_else(|| "Scene3D buffer overflow".to_string())?;
        if out_bytes > self.adapter_limits.max_buffer_size
            || out_bytes > self.adapter_limits.max_storage_buffer_binding_size as u64
        {
            return Err(format!(
                "Scene3D layer {}x{} exceeds GPU storage buffer limits",
                width, height
            ));
        }

        // Upload each static glTF/primitive asset to GPU once, then transform per-frame on GPU!
        let mut draw_items: Vec<(Scene3dAssetKey, usize, u32)> = Vec::new();
        let mut gpu_instances: Vec<InstanceGpu> = Vec::new();
        let mut gpu_mats: Vec<PbrMaterialGpu> = Vec::new();
        let def_mat = PbrMaterialSpec::default();

        for obj in meshes {
            let pos = [
                obj.position[0].evaluate(local_t, beat_pulse),
                obj.position[1].evaluate(local_t, beat_pulse),
                obj.position[2].evaluate(local_t, beat_pulse),
            ];
            let rot = [
                obj.rotation[0].evaluate(local_t, beat_pulse),
                obj.rotation[1].evaluate(local_t, beat_pulse),
                obj.rotation[2].evaluate(local_t, beat_pulse),
            ];
            let scl = [
                obj.scale[0].evaluate(local_t, beat_pulse),
                obj.scale[1].evaluate(local_t, beat_pulse),
                obj.scale[2].evaluate(local_t, beat_pulse),
            ];
            let obj_mat = gltf_scene::euler_trs_to_mat4(pos, rot, scl);
            let (nmat, _det) = gltf_scene::inverse_transpose_3x3(&obj_mat);
            let normal_mat = [
                [nmat[0][0], nmat[0][1], nmat[0][2], 0.0],
                [nmat[1][0], nmat[1][1], nmat[1][2], 0.0],
                [nmat[2][0], nmat[2][1], nmat[2][2], 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ];

            let (key, prim_kind, is_gltf) = if let Some(ref gltf_rel) = obj.gltf_path {
                let resolved = spec.resolve_path(gltf_rel);
                let (sz, mt) = media::file_stamp(&resolved);
                (Scene3dAssetKey::Gltf(resolved, sz, mt), None, true)
            } else {
                let kind = obj.primitive.unwrap_or(PrimitiveKind::Box);
                (
                    Scene3dAssetKey::Primitive(primitive_key(kind)),
                    Some(kind),
                    false,
                )
            };

            self.ensure_scene3d_asset(&key, prim_kind)?;

            let has_override = !is_gltf
                || obj.material.base_color != def_mat.base_color
                || (obj.material.metallic - def_mat.metallic).abs() > 1e-5
                || (obj.material.roughness - def_mat.roughness).abs() > 1e-5
                || obj.material.emissive != def_mat.emissive;

            if let Some(prims) = self.scene3d_gpu.mesh_cache.get(&key) {
                for (prim_idx, pm) in prims.iter().enumerate() {
                    let mat = if has_override {
                        &obj.material
                    } else {
                        &pm.default_material
                    };
                    let mat_idx = gpu_mats.len() as u32;
                    gpu_mats.push(PbrMaterialGpu {
                        base_color: mat.base_color,
                        params: [mat.metallic, mat.roughness, 0.0, 0.0],
                        emissive: [mat.emissive[0], mat.emissive[1], mat.emissive[2], 0.0],
                    });
                    let inst_idx = gpu_instances.len() as u32;
                    gpu_instances.push(InstanceGpu {
                        model: obj_mat,
                        normal_mat,
                        mat_idx,
                        _pad: [0; 3],
                    });
                    draw_items.push((key.clone(), prim_idx, inst_idx));
                }
            }
        }

        if gpu_mats.is_empty() {
            gpu_mats.push(PbrMaterialGpu {
                base_color: [1.0; 4],
                params: [0.0, 0.5, 0.0, 0.0],
                emissive: [0.0; 4],
            });
        }
        if gpu_instances.is_empty() {
            gpu_instances.push(InstanceGpu::zeroed());
        }

        let (eye, target, fov_deg) = gltf_scene::evaluate_camera(camera, local_t, beat_pulse);
        let view = gltf_scene::look_at_rh(eye, target, [0.0, 1.0, 0.0]);
        let proj = gltf_scene::perspective_rh(
            fov_deg.to_radians(),
            (width as f32) / (height.max(1) as f32),
            0.05,
            250.0,
        );
        let view_proj = gltf_scene::mat4_mul(proj, view);
        let inv_view_proj = invert_mat4(view_proj);

        let gpu_lights: Vec<LightGpu> = if lights.is_empty() {
            vec![LightGpu {
                pos_or_dir: [-0.5, -1.0, -0.4, 0.0],
                color_intensity: [1.0, 1.0, 1.0, 2.2],
            }]
        } else {
            lights
                .iter()
                .map(|l| {
                    if let Some(pos) = l.position {
                        LightGpu {
                            pos_or_dir: [pos[0], pos[1], pos[2], 1.0],
                            color_intensity: [l.color[0], l.color[1], l.color[2], l.intensity],
                        }
                    } else {
                        let d = l.direction.unwrap_or([-0.5, -1.0, -0.4]);
                        LightGpu {
                            pos_or_dir: [d[0], d[1], d[2], 0.0],
                            color_intensity: [l.color[0], l.color[1], l.color[2], l.intensity],
                        }
                    }
                })
                .collect()
        };

        let gpu_sdfs: Vec<SdfNodeGpu> = sdf_nodes
            .iter()
            .map(|n| {
                let pos = [
                    n.position[0].evaluate(local_t, beat_pulse),
                    n.position[1].evaluate(local_t, beat_pulse),
                    n.position[2].evaluate(local_t, beat_pulse),
                ];
                let sz = [
                    n.size[0].evaluate(local_t, beat_pulse),
                    n.size[1].evaluate(local_t, beat_pulse),
                    n.size[2].evaluate(local_t, beat_pulse),
                ];
                let shape_code = match n.shape {
                    SdfShape::Sphere => 0.0,
                    SdfShape::Box => 1.0,
                    SdfShape::Torus => 2.0,
                    SdfShape::Capsule => 3.0,
                };
                let op_code = match n.op {
                    SdfOp::Union => 0.0,
                    SdfOp::SmoothUnion => 1.0,
                    SdfOp::Subtract => 2.0,
                    SdfOp::Intersect => 3.0,
                };
                SdfNodeGpu {
                    pos_shape: [pos[0], pos[1], pos[2], shape_code],
                    size_op: [sz[0], sz[1], sz[2], op_code],
                    extra: [n.smooth_k, 0.0, 0.0, 0.0],
                    base_color: n.material.base_color,
                    pbr_params: [n.material.metallic, n.material.roughness, 0.0, 0.0],
                    emissive: [
                        n.material.emissive[0],
                        n.material.emissive[1],
                        n.material.emissive[2],
                        0.0,
                    ],
                }
            })
            .collect();

        let scene_u = Scene3DUniforms {
            view_proj,
            inv_view_proj,
            cam_pos: [eye[0], eye[1], eye[2], fov_deg.to_radians()],
            bg_color: background.unwrap_or([0.0, 0.0, 0.0, 0.0]),
            viewport: [
                width as f32,
                height as f32,
                sdf_nodes.len() as f32,
                gpu_lights.len() as f32,
            ],
        };

        let dummy_sdf = [SdfNodeGpu::zeroed()];
        let sdf_slice = if gpu_sdfs.is_empty() {
            &dummy_sdf[..]
        } else {
            &gpu_sdfs[..]
        };

        self.ensure_scene3d_targets(
            width,
            height,
            out_bytes,
            gpu_mats.len(),
            gpu_lights.len(),
            gpu_instances.len(),
            sdf_slice.len(),
        );

        let rt = self
            .scene3d_gpu
            .rt_cache
            .as_ref()
            .expect("rt_cache initialized");

        self.queue
            .write_buffer(&rt.u_buf, 0, bytemuck::bytes_of(&scene_u));
        self.queue
            .write_buffer(&rt.mats_buf, 0, bytemuck::cast_slice(&gpu_mats));
        self.queue
            .write_buffer(&rt.lights_buf, 0, bytemuck::cast_slice(&gpu_lights));
        self.queue
            .write_buffer(&rt.inst_buf, 0, bytemuck::cast_slice(&gpu_instances));
        self.queue
            .write_buffer(&rt.sdf_buf, 0, bytemuck::cast_slice(sdf_slice));

        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene3d-mesh-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &rt.color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &rt.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            if !draw_items.is_empty() {
                rp.set_pipeline(&self.scene3d_gpu.mesh_pipeline);
                rp.set_bind_group(0, &rt.mesh_bg, &[]);
                for (key, prim_idx, inst_idx) in &draw_items {
                    let pm = &self.scene3d_gpu.mesh_cache[key][*prim_idx];
                    rp.set_vertex_buffer(0, pm.vb.slice(..));
                    rp.set_index_buffer(pm.ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..pm.index_count, 0, *inst_idx..(*inst_idx + 1));
                }
            }
        }

        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scene3d-sdf-pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.scene3d_gpu.sdf_pipeline);
            cp.set_bind_group(0, &rt.sdf_bg, &[]);
            cp.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
        }

        Ok(out_bytes)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_scene3d_layer(
        &mut self,
        spec: &FilmSpec,
        width: u32,
        height: u32,
        camera: &CameraSpec,
        meshes: &[MeshObjectSpec],
        sdf_nodes: &[SdfNodeSpec],
        lights: &[LightSpec],
        background: Option<[f32; 4]>,
        local_t: f32,
        beat_pulse: f32,
    ) -> Result<RgbaBuffer, String> {
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("scene3d-enc"),
            });
        let out_bytes = self.encode_scene3d_passes(
            &mut enc,
            spec,
            width,
            height,
            camera,
            meshes,
            sdf_nodes,
            lights,
            background,
            local_t,
            beat_pulse,
        )?;
        let rt = self
            .scene3d_gpu
            .rt_cache
            .as_ref()
            .expect("rt_cache initialized");
        enc.copy_buffer_to_buffer(&rt.out_buf, 0, &rt.rb_buf, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));

        let slice = rt.rb_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("Scene3D readback channel error: {e}"))?
            .map_err(|e| format!("Scene3D readback map failed: {e}"))?;
        let data = slice.get_mapped_range().to_vec();
        rt.rb_buf.unmap();
        RgbaBuffer::from_raw(width, height, data)
    }

    // -----------------------------------------------------------------------
    // Encoding, Contact Sheet & Sharded Streaming MP4 Export
    // -----------------------------------------------------------------------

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

    pub fn save_frame_png(
        &mut self,
        spec: &FilmSpec,
        frame_idx: u32,
        out_path: &Path,
    ) -> Result<f64, String> {
        let t0 = Instant::now();
        let rgba = self.render_frame_rgba_checked(spec, frame_idx)?;
        let png_bytes = Self::encode_rgba_to_png_bytes(&rgba, self.width, self.height)?;
        let file = File::create(out_path).map_err(|e| format!("Create PNG failed: {e}"))?;
        let mut writer = BufWriter::new(file);
        writer
            .write_all(&png_bytes)
            .map_err(|e| format!("PNG file write failed: {e}"))?;
        writer.flush().map_err(|e| format!("PNG flush failed: {e}"))?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Zero-disk-write GPU streaming render directly into FFmpeg!
    pub fn render_mp4(&mut self, spec: &FilmSpec, out_mp4: &Path) -> Result<(u32, f64), String> {
        let total_frames = spec.total_frames();
        self.render_mp4_range(spec, 0, total_frames, out_mp4, true)
    }

    pub fn render_mp4_with_encoder(
        &mut self,
        spec: &FilmSpec,
        out_mp4: &Path,
        encoder: VideoEncoder,
    ) -> Result<(u32, f64), String> {
        let total_frames = spec.total_frames();
        self.render_mp4_range_with_encoder(spec, 0, total_frames, out_mp4, true, encoder)
    }

    pub fn render_mp4_range(
        &mut self,
        spec: &FilmSpec,
        start_frame: u32,
        end_frame: u32,
        out_mp4: &Path,
        include_audio: bool,
    ) -> Result<(u32, f64), String> {
        self.render_mp4_range_with_encoder(
            spec,
            start_frame,
            end_frame,
            out_mp4,
            include_audio,
            VideoEncoder::Libx264,
        )
    }

    pub fn render_mp4_range_with_encoder(
        &mut self,
        spec: &FilmSpec,
        start_frame: u32,
        end_frame: u32,
        out_mp4: &Path,
        include_audio: bool,
        encoder: VideoEncoder,
    ) -> Result<(u32, f64), String> {
        if self.width % 2 != 0 || self.height % 2 != 0 {
            return Err(format!(
                "MP4 encoding with yuv420p requires even width and height, got {}x{}",
                self.width, self.height
            ));
        }
        let total_frames = spec.total_frames();
        if start_frame >= end_frame || end_frame > total_frames {
            return Err(format!(
                "Invalid frame range [{}..{}) for film with {} total frames",
                start_frame, end_frame, total_frames
            ));
        }

        let resolved = encoder.resolve();
        let prev_streaming = self.media_cache.streaming_mode();
        self.media_cache.set_streaming_mode(true);
        let mut result = self.render_mp4_range_inner(
            spec,
            start_frame,
            end_frame,
            out_mp4,
            include_audio,
            resolved,
        );
        // Graceful fallback to libx264 when `auto` hardware encoding fails (e.g. NVENC session cap).
        if result.is_err() && encoder == VideoEncoder::Auto && resolved != VideoEncoder::Libx264 {
            result = self.render_mp4_range_inner(
                spec,
                start_frame,
                end_frame,
                out_mp4,
                include_audio,
                VideoEncoder::Libx264,
            );
        }
        self.media_cache.set_streaming_mode(prev_streaming);
        if !prev_streaming {
            self.media_cache.close_video_streams();
        }
        result
    }

    fn render_mp4_range_inner(
        &mut self,
        spec: &FilmSpec,
        start_frame: u32,
        end_frame: u32,
        out_mp4: &Path,
        include_audio: bool,
        encoder: VideoEncoder,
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
            &format!("{}x{}", self.width, self.height),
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

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn ffmpeg (is ffmpeg on PATH?): {e}"))?;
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
            match self.render_frame_rgba_checked(spec, f) {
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

    pub fn render_contact_sheet(
        &mut self,
        spec: &FilmSpec,
        frame_indices: &[u32],
        cols: u32,
        thumb_width: u32,
        out_path: &Path,
    ) -> Result<f64, String> {
        if frame_indices.is_empty() {
            return Err("Contact sheet requires at least one frame index".to_string());
        }
        if cols == 0 || thumb_width == 0 {
            return Err("Contact sheet cols and thumb_width must be > 0".to_string());
        }

        let t0 = Instant::now();
        let thumb_height = ((thumb_width as f32 * self.height as f32) / self.width as f32)
            .round()
            .max(1.0) as u32;
        let rows = (frame_indices.len() as u32).div_ceil(cols);
        let pad = 12u32;
        let label_h = 26u32;

        let sheet_w = cols * thumb_width + (cols + 1) * pad;
        let sheet_h = rows * (thumb_height + label_h) + (rows + 1) * pad;
        let mut sheet = RgbaBuffer::filled(sheet_w, sheet_h, [14, 18, 26, 255]);

        let font_bytes = self.default_font_bytes.clone();
        let font = FontRef::try_from_slice_and_index(&font_bytes, 0)
            .map_err(|e| format!("Contact sheet font error: {e}"))?;
        let fallback_arc = self.cjk_fallback_fonts.as_ref().map(Arc::clone);
        let fallback_refs: Vec<FontRef<'_>> = fallback_arc
            .as_deref()
            .map(|fonts| {
                fonts
                    .iter()
                    .filter_map(|b| FontRef::try_from_slice_and_index(b, 0).ok())
                    .collect()
            })
            .unwrap_or_default();

        for (i, &f_idx) in frame_indices.iter().enumerate() {
            let rgba = self.render_frame_rgba_checked(spec, f_idx)?;
            let src = RgbaBuffer::from_raw(self.width, self.height, rgba)?;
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

        let png_bytes = Self::encode_rgba_to_png_bytes(&sheet.data, sheet_w, sheet_h)?;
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
}

// ---------------------------------------------------------------------------
// Bind Group & Scene3D Pipeline Creation
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn create_compositor_bind_group(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    overlay_buf: &wgpu::Buffer,
    storage_buf: &wgpu::Buffer,
    layer_a_buf: &wgpu::Buffer,
    tr_uniform_buf: &wgpu::Buffer,
    layer_b_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("compositor-bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: overlay_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: storage_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: layer_a_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: tr_uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: layer_b_buf.as_entire_binding(),
            },
        ],
    })
}

fn create_scene3d_pipelines(device: &wgpu::Device) -> Scene3dGpuState {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("oxidereel-scene3d"),
        source: wgpu::ShaderSource::Wgsl(include_str!("scene3d.wgsl").into()),
    });

    let mesh_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("scene3d-mesh-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let mesh_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("scene3d-mesh-pl"),
        bind_group_layouts: &[&mesh_bgl],
        push_constant_ranges: &[],
    });

    let mesh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("scene3d-mesh-pipeline"),
        layout: Some(&mesh_pl),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_mesh"),
            compilation_options: Default::default(),
            buffers: &[wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Vertex3D>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 12,
                        shader_location: 1,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x2,
                        offset: 24,
                        shader_location: 2,
                    },
                ],
            }],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_mesh"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    let sdf_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("scene3d-sdf-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let sdf_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("scene3d-sdf-pl"),
        bind_group_layouts: &[&sdf_bgl],
        push_constant_ranges: &[],
    });

    let sdf_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("scene3d-sdf-pipeline"),
        layout: Some(&sdf_pl),
        module: &shader,
        entry_point: Some("cs_sdf_merge"),
        compilation_options: Default::default(),
        cache: None,
    });

    Scene3dGpuState {
        mesh_pipeline,
        mesh_bgl,
        sdf_pipeline,
        sdf_bgl,
        mesh_cache: HashMap::new(),
        rt_cache: None,
    }
}

fn create_scene3d_mesh_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    u_buf: &wgpu::Buffer,
    mats_buf: &wgpu::Buffer,
    lights_buf: &wgpu::Buffer,
    inst_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("scene3d-mesh-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: u_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: mats_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: lights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: inst_buf.as_entire_binding(),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn create_scene3d_sdf_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    u_buf: &wgpu::Buffer,
    color_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    sdf_buf: &wgpu::Buffer,
    lights_buf: &wgpu::Buffer,
    out_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("scene3d-sdf-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: u_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(color_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: sdf_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: lights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: out_buf.as_entire_binding(),
            },
        ],
    })
}

fn create_stage_b_pipeline(device: &wgpu::Device, initial_src_cap: u64) -> StageBGpuState {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("oxidereel-stage-b"),
        source: wgpu::ShaderSource::Wgsl(include_str!("stage_b.wgsl").into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("stage-b-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("stage-b-pl"),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("stage-b-pipeline"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let u_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stage-b-u"),
        size: std::mem::size_of::<StageBUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let dummy_mask_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stage-b-dummy-mask"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });

    let dynamic_src_cap = initial_src_cap.max(64);
    let dynamic_src_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stage-b-dyn-src"),
        size: dynamic_src_cap,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    StageBGpuState {
        pipeline,
        bgl,
        u_buf,
        dummy_mask_buf,
        mask_buf: None,
        dynamic_src_buf,
        dynamic_src_cap,
        static_cache: HashMap::new(),
        static_order: VecDeque::new(),
        static_bytes: 0,
    }
}

#[inline]
fn is_pixel_aligned_affine(m: &Mat3) -> bool {
    (m.a - 1.0).abs() < 1e-4
        && (m.d - 1.0).abs() < 1e-4
        && m.b.abs() < 1e-4
        && m.c.abs() < 1e-4
        && (m.tx - m.tx.round()).abs() < 0.05
        && (m.ty - m.ty.round()).abs() < 0.05
}

#[inline]
fn is_identity_affine(m: &Mat3) -> bool {
    is_pixel_aligned_affine(m) && m.tx.abs() < 0.05 && m.ty.abs() < 0.05
}

#[inline]
fn is_source_identity(
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    tf: &media::SourceTransform,
) -> bool {
    let [u0, v0, u1, v1] = tf.src_uv;
    let [dx0, dy0, dx1, dy1] = tf.dst_rect;
    src_w == dst_w
        && src_h == dst_h
        && u0.abs() < 1e-5
        && v0.abs() < 1e-5
        && (u1 - 1.0).abs() < 1e-5
        && (v1 - 1.0).abs() < 1e-5
        && dx0.abs() < 1e-5
        && dy0.abs() < 1e-5
        && (dx1 - 1.0).abs() < 1e-5
        && (dy1 - 1.0).abs() < 1e-5
}

// ---------------------------------------------------------------------------
// Uniform & Params Mapping Helpers (§3.1)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn build_uniforms(
    width: u32,
    height: u32,
    spec: &FilmSpec,
    scene: &SceneSpec,
    local_t: f32,
    global_time: f32,
    total_duration: f32,
    beat_index: u32,
    beat_phase: f32,
    beat_pulse: f32,
) -> Uniforms {
    let params = map_params_slots(&spec.params, &scene.params);
    let duration = scene.duration.max(1e-5);
    let progress = (local_t / duration).clamp(0.0, 1.0);
    Uniforms {
        width,
        height,
        time: local_t,
        duration: scene.duration,
        scene_id: shader_name_to_id(&scene.shader),
        crt_strength: scene.crt_strength.unwrap_or(spec.crt_strength),
        accent_r: scene.accent[0],
        accent_g: scene.accent[1],
        accent_b: scene.accent[2],
        progress,
        global_time,
        total_duration,
        beat_phase,
        beat_pulse,
        beat_index,
        _u_pad: {
            let tm = scene
                .params
                .get("tonemap")
                .or_else(|| spec.params.get("tonemap"))
                .copied()
                .unwrap_or(1.0);
            if tm < 0.5 { 1 } else { 0 }
        },
        params,
    }
}

fn zero_tr_uniforms() -> TransitionUniforms {
    TransitionUniforms::zeroed()
}

fn build_transition_uniforms(
    tr: &TransitionState<'_>,
    in_u: &Uniforms,
    mode_flags: u32,
) -> TransitionUniforms {
    let kind = match tr.transition.kind {
        TransitionKind::Crossfade => 0,
        TransitionKind::Slide => 1,
        TransitionKind::Wipe => 2,
        TransitionKind::Glitch => 3,
        TransitionKind::Dissolve => 4,
    };
    let dir_code = match tr
        .transition
        .direction
        .as_deref()
        .unwrap_or("left")
        .to_ascii_lowercase()
        .as_str()
    {
        "right" => 1,
        "up" | "top" => 2,
        "down" | "bottom" => 3,
        _ => 0,
    };

    TransitionUniforms {
        is_active: 1,
        kind,
        progress: tr.progress,
        dir_code,
        mode_flags,
        b_scene_id: in_u.scene_id,
        b_time: in_u.time,
        b_duration: in_u.duration,
        b_crt_strength: in_u.crt_strength,
        b_accent_r: in_u.accent_r,
        b_accent_g: in_u.accent_g,
        b_accent_b: in_u.accent_b,
        b_progress: in_u.progress,
        b_beat_phase: in_u.beat_phase,
        b_beat_pulse: in_u.beat_pulse,
        _pad0: 0,
        b_params: in_u.params,
    }
}

/// Deterministically map `FilmSpec::params` overlaid with `SceneSpec::params`
/// into the 16 `f32` uniform slots (`[[f32; 4]; 4]`).
pub fn map_params_slots(
    film_params: &HashMap<String, f32>,
    scene_params: &HashMap<String, f32>,
) -> [[f32; 4]; 4] {
    let mut merged: BTreeMap<String, f32> = BTreeMap::new();
    for (k, &v) in film_params {
        merged.insert(k.clone(), v);
    }
    for (k, &v) in scene_params {
        merged.insert(k.clone(), v);
    }

    let mut slots = [0.0f32; 16];
    slots[0] = 1.0; // speed
    slots[1] = 1.0; // intensity / glow
    slots[2] = 1.0; // scale / zoom
    slots[3] = 1.0; // frequency / density
    slots[4] = 1.0; // exposure
    slots[5] = 1.0; // grain
    slots[6] = 1.0; // vignette
    slots[7] = 0.0; // hue_shift / color_shift

    if let Some(&v) = merged.get("speed") {
        slots[0] = v;
    }
    if let Some(&v) = merged.get("intensity").or_else(|| merged.get("glow")) {
        slots[1] = v;
    }
    if let Some(&v) = merged.get("scale").or_else(|| merged.get("zoom")) {
        slots[2] = v;
    }
    if let Some(&v) = merged.get("frequency").or_else(|| merged.get("density")) {
        slots[3] = v;
    }
    if let Some(&v) = merged.get("exposure") {
        slots[4] = v;
    }
    if let Some(&v) = merged.get("grain") {
        slots[5] = v;
    }
    if let Some(&v) = merged.get("vignette") {
        slots[6] = v;
    }
    if let Some(&v) = merged.get("hue_shift").or_else(|| merged.get("color_shift")) {
        slots[7] = v;
    }

    let mut used = [false; 8];
    for i in 0..8 {
        let short = format!("p{i}");
        let long = format!("param_{i}");
        if let Some(&v) = merged.get(&short).or_else(|| merged.get(&long)) {
            slots[8 + i] = v;
            used[i] = true;
        }
    }

    let mut extra_keys: Vec<(&String, f32)> = Vec::new();
    for (k, &v) in &merged {
        if is_reserved_param_key(k) {
            continue;
        }
        extra_keys.push((k, v));
    }
    // `merged` is a BTreeMap so `extra_keys` is already sorted lexicographically.
    let mut overflow_idx = 0usize;
    for (_k, v) in extra_keys {
        if let Some(pos) = used.iter().position(|&u| !u) {
            slots[8 + pos] = v;
            used[pos] = true;
        } else {
            slots[8 + (overflow_idx % 8)] += v;
            overflow_idx += 1;
        }
    }

    [
        [slots[0], slots[1], slots[2], slots[3]],
        [slots[4], slots[5], slots[6], slots[7]],
        [slots[8], slots[9], slots[10], slots[11]],
        [slots[12], slots[13], slots[14], slots[15]],
    ]
}

fn is_reserved_param_key(k: &str) -> bool {
    if matches!(
        k,
        "speed"
            | "intensity"
            | "glow"
            | "scale"
            | "zoom"
            | "frequency"
            | "density"
            | "exposure"
            | "grain"
            | "vignette"
            | "hue_shift"
            | "color_shift"
            | "crt_strength"
            | "tonemap"
    ) {
        return true;
    }
    if let Some(rest) = k.strip_prefix('p') {
        if rest.len() == 1 && matches!(rest.as_bytes()[0], b'0'..=b'7') {
            return true;
        }
    }
    if let Some(rest) = k.strip_prefix("param_") {
        if rest.len() == 1 && matches!(rest.as_bytes()[0], b'0'..=b'7') {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Font Loading & Text / Subtitle Rasterizer
// ---------------------------------------------------------------------------

fn load_system_font() -> Result<Vec<u8>, String> {
    let candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ];
    for p in candidates {
        if let Ok(bytes) = std::fs::read(p) {
            if FontRef::try_from_slice_and_index(&bytes, 0).is_ok() {
                return Ok(bytes);
            }
        }
    }
    Err("No system TTF font found for text overlays".into())
}

fn load_cjk_fallback_fonts() -> Vec<Vec<u8>> {
    let candidates = [
        // Windows
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\mingliu.ttc",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\meiryo.ttc",
        r"C:\Windows\Fonts\malgun.ttf",
        // macOS
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        // Linux
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ];
    let mut out = Vec::new();
    for p in candidates {
        if let Ok(bytes) = std::fs::read(p) {
            if FontRef::try_from_slice_and_index(&bytes, 0).is_ok() {
                out.push(bytes);
            }
        }
    }
    out
}

fn is_cjk_breakable(ch: char) -> bool {
    let cp = ch as u32;
    (0x3000..=0x30FF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x4E00..=0x9FFF).contains(&cp)
        || (0xAC00..=0xD7AF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0xFF00..=0xFFEF).contains(&cp)
}

fn pick_font<'a>(
    ch: char,
    primary: &'a FontRef<'a>,
    fallbacks: &'a [FontRef<'a>],
) -> &'a FontRef<'a> {
    if primary.glyph_id(ch).0 != 0 {
        return primary;
    }
    for fb in fallbacks {
        if fb.glyph_id(ch).0 != 0 {
            return fb;
        }
    }
    primary
}

fn measure_line_width(
    text: &str,
    primary: &FontRef<'_>,
    fallbacks: &[FontRef<'_>],
    scale: PxScale,
    tracking: f32,
) -> f32 {
    if text.is_empty() {
        return 0.0;
    }
    let mut total = 0.0f32;
    let mut count = 0usize;
    for ch in text.chars() {
        let font = pick_font(ch, primary, fallbacks);
        let gid = font.glyph_id(ch);
        total += font.as_scaled(scale).h_advance(gid) + tracking;
        count += 1;
    }
    if count > 0 {
        (total - tracking).max(0.0)
    } else {
        0.0
    }
}

/// Wrap text into visual lines splitting on `\n` and wrapping greedily within `max_width_px`.
pub fn wrap_text_lines(
    text: &str,
    primary: &FontRef<'_>,
    fallbacks: &[FontRef<'_>],
    scale: PxScale,
    tracking: f32,
    max_width_px: Option<f32>,
) -> Vec<String> {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = Vec::new();

    for paragraph in normalized.split('\n') {
        let Some(limit) = max_width_px.filter(|&w| w > 0.0) else {
            out.push(paragraph.to_string());
            continue;
        };

        if paragraph.is_empty() {
            out.push(String::new());
            continue;
        }

        let para_start_len = out.len();
        let tokens = tokenize_wrap_units(paragraph);
        let mut current = String::new();

        for tok in tokens {
            let is_space = tok.chars().all(|c| c.is_whitespace());
            if current.is_empty() && is_space {
                continue;
            }

            let candidate = if current.is_empty() {
                tok.clone()
            } else {
                format!("{current}{tok}")
            };
            let cand_w = measure_line_width(&candidate, primary, fallbacks, scale, tracking);

            if cand_w <= limit {
                current = candidate;
                continue;
            }

            if !current.is_empty() {
                let trimmed = current.trim_end().to_string();
                out.push(trimmed);
                current.clear();
                if is_space {
                    continue;
                }
            }

            // Single token still exceeds limit -> fall back to char-level breaking
            if measure_line_width(&tok, primary, fallbacks, scale, tracking) <= limit {
                current = tok;
            } else {
                for ch in tok.chars() {
                    let mut next = current.clone();
                    next.push(ch);
                    if !current.is_empty()
                        && measure_line_width(&next, primary, fallbacks, scale, tracking) > limit
                    {
                        out.push(current.trim_end().to_string());
                        current.clear();
                    }
                    current.push(ch);
                }
            }
        }

        if !current.is_empty() || out.len() == para_start_len {
            out.push(current.trim_end().to_string());
        }
    }

    if out.is_empty() {
        out.push(String::new());
    }
    out
}

fn tokenize_wrap_units(paragraph: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut buf = String::new();
    let mut buf_ws: Option<bool> = None;

    for ch in paragraph.chars() {
        if is_cjk_breakable(ch) {
            if !buf.is_empty() {
                tokens.push(std::mem::take(&mut buf));
                buf_ws = None;
            }
            tokens.push(ch.to_string());
            continue;
        }

        let ws = ch.is_whitespace();
        match buf_ws {
            Some(prev) if prev == ws => buf.push(ch),
            Some(_) => {
                tokens.push(std::mem::take(&mut buf));
                buf.push(ch);
                buf_ws = Some(ws);
            }
            None => {
                buf.push(ch);
                buf_ws = Some(ws);
            }
        }
    }
    if !buf.is_empty() {
        tokens.push(buf);
    }
    tokens
}

#[inline]
fn blend_porter_duff_over(buf: &mut [u8], idx: usize, rgb: [u8; 3], cov: f32, alpha: f32) {
    let src_a = (cov * alpha).clamp(0.0, 1.0);
    if src_a <= 0.0 {
        return;
    }
    let dst_a = buf[idx + 3] as f32 / 255.0;
    let out_a = src_a + dst_a * (1.0 - src_a);
    if out_a > 0.0 {
        let sr = rgb[0] as f32 / 255.0;
        let sg = rgb[1] as f32 / 255.0;
        let sb = rgb[2] as f32 / 255.0;
        let dr = buf[idx] as f32 / 255.0;
        let dg = buf[idx + 1] as f32 / 255.0;
        let db = buf[idx + 2] as f32 / 255.0;
        let inv_sa = 1.0 - src_a;
        let out_r = (sr * src_a + dr * dst_a * inv_sa) / out_a;
        let out_g = (sg * src_a + dg * dst_a * inv_sa) / out_a;
        let out_b = (sb * src_a + db * dst_a * inv_sa) / out_a;
        buf[idx] = (out_r * 255.0).round().clamp(0.0, 255.0) as u8;
        buf[idx + 1] = (out_g * 255.0).round().clamp(0.0, 255.0) as u8;
        buf[idx + 2] = (out_b * 255.0).round().clamp(0.0, 255.0) as u8;
        buf[idx + 3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
    }
}

fn rasterize_text(
    buf: &mut [u8],
    width: u32,
    height: u32,
    primary: &FontRef<'_>,
    fallbacks: &[FontRef<'_>],
    ov: &TextOverlay,
    alpha: f32,
) {
    let scale = PxScale::from(ov.size.max(1.0));
    let scaled_primary = primary.as_scaled(scale);
    let line_height = ov.line_height.unwrap_or(1.25).max(0.5);
    let max_width_px = ov
        .max_width
        .map(|w| if w <= 1.0 { w * width as f32 } else { w });
    let lines = wrap_text_lines(&ov.text, primary, fallbacks, scale, ov.tracking, max_width_px);

    let line_step = ov.size * line_height;
    let total_h = (lines.len().saturating_sub(1) as f32) * line_step;
    let first_baseline_y =
        ov.y * height as f32 - total_h * 0.5 + scaled_primary.ascent() * 0.35;
    let anchor_x = ov.x * width as f32;

    for (line_idx, line) in lines.iter().enumerate() {
        let line_w = measure_line_width(line, primary, fallbacks, scale, ov.tracking);
        let mut cursor_x = match ov.align {
            TextAlign::Center => anchor_x - line_w * 0.5,
            TextAlign::Left => anchor_x,
            TextAlign::Right => anchor_x - line_w,
        };
        let baseline_y = first_baseline_y + (line_idx as f32) * line_step;

        for ch in line.chars() {
            let font = pick_font(ch, primary, fallbacks);
            let gid = font.glyph_id(ch);
            let glyph = gid.with_scale_and_position(scale, ab_glyph::point(cursor_x, baseline_y));
            if let Some(outlined) = font.outline_glyph(glyph) {
                let bounds = outlined.px_bounds();
                outlined.draw(|gx, gy, cov| {
                    let px = bounds.min.x as i32 + gx as i32;
                    let py = bounds.min.y as i32 + gy as i32;
                    if px >= 0 && px < width as i32 && py >= 0 && py < height as i32 {
                        let idx = ((py as u32 * width + px as u32) * 4) as usize;
                        blend_porter_duff_over(buf, idx, ov.color, cov, alpha);
                    }
                });
            }
            cursor_x += font.as_scaled(scale).h_advance(gid) + ov.tracking;
        }
    }
}

fn hash_subtitle_cue(
    h: &mut impl Hasher,
    track: &SubtitleTrackSpec,
    cue: &SubtitleCue,
    t: f32,
) {
    track.y.to_bits().hash(h);
    track.font_size.to_bits().hash(h);
    track.max_width.map(f32::to_bits).hash(h);
    track.color.hash(h);
    track.highlight_color.hash(h);
    track.bg_color.hash(h);
    track.word_highlight.hash(h);
    cue.text.hash(h);
    cue.start.to_bits().hash(h);
    cue.end.to_bits().hash(h);
    if track.word_highlight {
        let words = subtitle::compute_word_highlights(cue, t);
        for w in words {
            w.text.hash(h);
            w.active.hash(h);
            w.spoken.hash(h);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_subtitle_cue(
    buf: &mut [u8],
    width: u32,
    height: u32,
    primary: &FontRef<'_>,
    fallbacks: &[FontRef<'_>],
    track: &SubtitleTrackSpec,
    cue: &SubtitleCue,
    t: f32,
) {
    let scale = PxScale::from(track.font_size.max(8.0));
    let max_width_px = track
        .max_width
        .map(|w| if w <= 1.0 { w * width as f32 } else { w });

    if !track.word_highlight {
        let lines = wrap_text_lines(&cue.text, primary, fallbacks, scale, 0.0, max_width_px);
        if let Some(bg) = track.bg_color {
            draw_subtitle_bg_box(buf, width, height, primary, fallbacks, scale, &lines, track.y, bg);
        }
        let ov = TextOverlay {
            text: cue.text.clone(),
            x: 0.5,
            y: track.y,
            size: track.font_size,
            color: track.color,
            align: TextAlign::Center,
            max_width: track.max_width,
            ..Default::default()
        };
        rasterize_text(buf, width, height, primary, fallbacks, &ov, 1.0);
        return;
    }

    let word_states = subtitle::compute_word_highlights(cue, t);
    if word_states.is_empty() {
        return;
    }

    let space_w = {
        let f = pick_font(' ', primary, fallbacks);
        f.as_scaled(scale).h_advance(f.glyph_id(' '))
    };
    let limit = max_width_px.unwrap_or(width as f32 * 0.9);

    // Group words into wrapped lines
    let mut lines: Vec<Vec<(String, bool)>> = Vec::new();
    let mut cur_line: Vec<(String, bool)> = Vec::new();
    let mut cur_w = 0.0f32;

    for w in &word_states {
        let w_px = measure_line_width(&w.text, primary, fallbacks, scale, 0.0);
        let gap = if cur_line.is_empty() { 0.0 } else { space_w };
        if !cur_line.is_empty() && cur_w + gap + w_px > limit {
            lines.push(std::mem::take(&mut cur_line));
            cur_w = 0.0;
        }
        let gap_now = if cur_line.is_empty() { 0.0 } else { space_w };
        cur_w += gap_now + w_px;
        cur_line.push((w.text.clone(), w.active || w.spoken));
    }
    if !cur_line.is_empty() {
        lines.push(cur_line);
    }

    let plain_lines: Vec<String> = lines
        .iter()
        .map(|l| {
            l.iter()
                .map(|(txt, _)| txt.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();

    if let Some(bg) = track.bg_color {
        draw_subtitle_bg_box(
            buf,
            width,
            height,
            primary,
            fallbacks,
            scale,
            &plain_lines,
            track.y,
            bg,
        );
    }

    let scaled_primary = primary.as_scaled(scale);
    let line_step = track.font_size * 1.25;
    let total_h = (lines.len().saturating_sub(1) as f32) * line_step;
    let first_baseline = track.y * height as f32 - total_h * 0.5 + scaled_primary.ascent() * 0.35;

    for (line_idx, words) in lines.iter().enumerate() {
        let line_str = &plain_lines[line_idx];
        let line_w = measure_line_width(line_str, primary, fallbacks, scale, 0.0);
        let mut cursor_x = (width as f32) * 0.5 - line_w * 0.5;
        let baseline_y = first_baseline + (line_idx as f32) * line_step;

        for (w_idx, (word_txt, highlighted)) in words.iter().enumerate() {
            if w_idx > 0 {
                cursor_x += space_w;
            }
            let color = if *highlighted {
                track.highlight_color
            } else {
                track.color
            };
            for ch in word_txt.chars() {
                let font = pick_font(ch, primary, fallbacks);
                let gid = font.glyph_id(ch);
                let glyph = gid.with_scale_and_position(scale, ab_glyph::point(cursor_x, baseline_y));
                if let Some(outlined) = font.outline_glyph(glyph) {
                    let bounds = outlined.px_bounds();
                    outlined.draw(|gx, gy, cov| {
                        let px = bounds.min.x as i32 + gx as i32;
                        let py = bounds.min.y as i32 + gy as i32;
                        if px >= 0 && px < width as i32 && py >= 0 && py < height as i32 {
                            let idx = ((py as u32 * width + px as u32) * 4) as usize;
                            blend_porter_duff_over(buf, idx, color, cov, 1.0);
                        }
                    });
                }
                cursor_x += font.as_scaled(scale).h_advance(gid);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_subtitle_bg_box(
    buf: &mut [u8],
    width: u32,
    height: u32,
    primary: &FontRef<'_>,
    fallbacks: &[FontRef<'_>],
    scale: PxScale,
    lines: &[String],
    norm_y: f32,
    bg_rgba: [u8; 4],
) {
    if bg_rgba[3] == 0 || lines.is_empty() {
        return;
    }
    let max_w = lines
        .iter()
        .map(|l| measure_line_width(l, primary, fallbacks, scale, 0.0))
        .fold(0.0f32, f32::max);
    let line_step = scale.y * 1.25;
    let total_h = (lines.len() as f32) * line_step;
    let pad_x = 18.0;
    let pad_y = 10.0;
    let cx = width as f32 * 0.5;
    let cy = norm_y * height as f32;

    let x0 = ((cx - max_w * 0.5 - pad_x).floor() as i32).max(0) as u32;
    let x1 = ((cx + max_w * 0.5 + pad_x).ceil() as i32).min(width as i32) as u32;
    let y0 = ((cy - total_h * 0.5 - pad_y).floor() as i32).max(0) as u32;
    let y1 = ((cy + total_h * 0.5 + pad_y).ceil() as i32).min(height as i32) as u32;
    let bg_a = bg_rgba[3] as f32 / 255.0;

    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y * width + x) * 4) as usize;
            blend_porter_duff_over(buf, idx, [bg_rgba[0], bg_rgba[1], bg_rgba[2]], 1.0, bg_a);
        }
    }
}

// ---------------------------------------------------------------------------
// Stage B: 2D Affine Hierarchy, Filters, Chroma Key, Masks & Blending
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Mat3 {
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    tx: f32,
    ty: f32,
}

impl Mat3 {
    fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx: 0.0,
            ty: 0.0,
        }
    }

    fn mul(self, rhs: Self) -> Self {
        Self {
            a: self.a * rhs.a + self.c * rhs.b,
            b: self.b * rhs.a + self.d * rhs.b,
            c: self.a * rhs.c + self.c * rhs.d,
            d: self.b * rhs.c + self.d * rhs.d,
            tx: self.a * rhs.tx + self.c * rhs.ty + self.tx,
            ty: self.b * rhs.tx + self.d * rhs.ty + self.ty,
        }
    }

    fn local(
        pos_x: f32,
        pos_y: f32,
        rot_deg: f32,
        sx: f32,
        sy: f32,
        anchor_px_x: f32,
        anchor_px_y: f32,
    ) -> Self {
        let (sin_r, cos_r) = rot_deg.to_radians().sin_cos();
        let a = cos_r * sx;
        let b = sin_r * sx;
        let c = -sin_r * sy;
        let d = cos_r * sy;
        let tx = pos_x - (a * anchor_px_x + c * anchor_px_y);
        let ty = pos_y - (b * anchor_px_x + d * anchor_px_y);
        Self { a, b, c, d, tx, ty }
    }

    #[inline]
    fn transform_pt(self, x: f32, y: f32) -> (f32, f32) {
        (self.a * x + self.c * y + self.tx, self.b * x + self.d * y + self.ty)
    }

    fn invert(self) -> Option<Self> {
        let det = self.a * self.d - self.b * self.c;
        if det.abs() < 1e-8 {
            return None;
        }
        let inv = 1.0 / det;
        let ia = self.d * inv;
        let ib = -self.b * inv;
        let ic = -self.c * inv;
        let id = self.a * inv;
        let itx = -(ia * self.tx + ic * self.ty);
        let ity = -(ib * self.tx + id * self.ty);
        Some(Self {
            a: ia,
            b: ib,
            c: ic,
            d: id,
            tx: itx,
            ty: ity,
        })
    }
}

#[derive(Debug, Clone)]
struct EvaluatedLayer {
    active_in_time: bool,
    world_mat: Mat3,
    world_opacity: f32,
    layer_w: f32,
    layer_h: f32,
}

impl EvaluatedLayer {
    fn empty() -> Self {
        Self {
            active_in_time: false,
            world_mat: Mat3::identity(),
            world_opacity: 0.0,
            layer_w: 1.0,
            layer_h: 1.0,
        }
    }
}

fn inspect_scene_layers(scene: &SceneSpec, local_t: f32) -> (bool, bool) {
    let mut any_drawable = false;
    let mut any_non_normal = false;
    for l in &scene.layers {
        let eff_end = l.effective_end(scene.duration);
        if l.visible && !l.mask_only && local_t >= l.start && local_t <= eff_end {
            any_drawable = true;
            if l.blend_mode != BlendMode::Normal {
                any_non_normal = true;
            }
        }
    }
    (any_drawable, any_non_normal)
}

fn build_layer_id_map(scene: &SceneSpec) -> HashMap<&str, usize> {
    let mut map = HashMap::new();
    for (idx, layer) in scene.layers.iter().enumerate() {
        if let Some(ref id) = layer.id {
            map.insert(id.as_str(), idx);
        }
    }
    map
}

fn sorted_drawable_indices(scene: &SceneSpec, evaluated: &[EvaluatedLayer]) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..scene.layers.len())
        .filter(|&i| {
            let l = &scene.layers[i];
            l.visible && !l.mask_only && evaluated[i].active_in_time
        })
        .collect();
    indices.sort_by_key(|&i| scene.layers[i].z_index);
    indices
}

#[allow(clippy::too_many_arguments)]
fn resolve_layer_recursive(
    idx: usize,
    scene: &SceneSpec,
    id_to_idx: &HashMap<&str, usize>,
    local_t: f32,
    beat_pulse: f32,
    canvas_w: f32,
    canvas_h: f32,
    cache: &mut [Option<EvaluatedLayer>],
) -> EvaluatedLayer {
    if let Some(ref cached) = cache[idx] {
        return cached.clone();
    }

    let layer = &scene.layers[idx];
    let eff_end = layer.effective_end(scene.duration);
    let in_time = local_t >= layer.start && local_t <= eff_end;
    let time_fade = if !in_time {
        0.0
    } else if layer.fade > 0.0 {
        ((local_t - layer.start) / layer.fade)
            .clamp(0.0, 1.0)
            .min(((eff_end - local_t) / layer.fade).clamp(0.0, 1.0))
    } else {
        1.0
    };

    let local_opacity = layer.opacity.evaluate(local_t, beat_pulse).clamp(0.0, 1.0) * time_fade;
    let raw_w = layer.width.evaluate(local_t, beat_pulse);
    let raw_h = layer.height.evaluate(local_t, beat_pulse);
    let lw = if raw_w <= 2.0 {
        (raw_w * canvas_w).max(1.0)
    } else {
        raw_w.max(1.0)
    };
    let lh = if raw_h <= 2.0 {
        (raw_h * canvas_h).max(1.0)
    } else {
        raw_h.max(1.0)
    };

    let (parent_mat, parent_op, ref_w, ref_h) = if let Some(ref p_id) = layer.parent {
        if let Some(&p_idx) = id_to_idx.get(p_id.as_str()) {
            let p_ev = resolve_layer_recursive(
                p_idx, scene, id_to_idx, local_t, beat_pulse, canvas_w, canvas_h, cache,
            );
            (p_ev.world_mat, p_ev.world_opacity, p_ev.layer_w, p_ev.layer_h)
        } else {
            (Mat3::identity(), 1.0, canvas_w, canvas_h)
        }
    } else {
        (Mat3::identity(), 1.0, canvas_w, canvas_h)
    };

    let raw_x = layer.x.evaluate(local_t, beat_pulse);
    let raw_y = layer.y.evaluate(local_t, beat_pulse);
    let px = if raw_x.abs() <= 2.0 {
        raw_x * ref_w
    } else {
        raw_x
    };
    let py = if raw_y.abs() <= 2.0 {
        raw_y * ref_h
    } else {
        raw_y
    };

    let rot = layer.rotation.evaluate(local_t, beat_pulse);
    let sx = layer.scale_x.evaluate(local_t, beat_pulse);
    let sy = layer.scale_y.evaluate(local_t, beat_pulse);
    let ax = layer.anchor[0] * lw;
    let ay = layer.anchor[1] * lh;

    let local_mat = Mat3::local(px, py, rot, sx, sy, ax, ay);
    let ev = EvaluatedLayer {
        active_in_time: in_time,
        world_mat: parent_mat.mul(local_mat),
        world_opacity: (parent_op * local_opacity).clamp(0.0, 1.0),
        layer_w: lw,
        layer_h: lh,
    };
    cache[idx] = Some(ev.clone());
    ev
}

/// Separable O(1)-per-pixel sliding-window premultiplied RGBA box blur.
fn box_blur_rgba(buf: &mut RgbaBuffer, rad: i32) {
    let w = buf.width as usize;
    let h = buf.height as usize;
    let r = rad.max(0) as usize;
    if w == 0 || h == 0 || r == 0 {
        return;
    }
    let mut temp = vec![0u8; buf.data.len()];

    // Horizontal O(1) sliding-window pass
    for y in 0..h {
        let row_off = y * w * 4;
        let mut acc = [0.0f64; 4];
        let init_end = r.min(w - 1);
        let mut cnt = (init_end + 1) as f64;
        for sx in 0..=init_end {
            let idx = row_off + sx * 4;
            let a = buf.data[idx + 3] as f64 / 255.0;
            acc[0] += buf.data[idx] as f64 * a;
            acc[1] += buf.data[idx + 1] as f64 * a;
            acc[2] += buf.data[idx + 2] as f64 * a;
            acc[3] += buf.data[idx + 3] as f64;
        }
        for x in 0..w {
            let out_idx = row_off + x * 4;
            let avg_a = acc[3] / cnt;
            if avg_a > 1e-3 {
                let inv_a = 255.0 / (avg_a * cnt);
                temp[out_idx] = (acc[0] * inv_a).round().clamp(0.0, 255.0) as u8;
                temp[out_idx + 1] = (acc[1] * inv_a).round().clamp(0.0, 255.0) as u8;
                temp[out_idx + 2] = (acc[2] * inv_a).round().clamp(0.0, 255.0) as u8;
                temp[out_idx + 3] = avg_a.round().clamp(0.0, 255.0) as u8;
            }
            let add_x = x + 1 + r;
            if add_x < w {
                let idx = row_off + add_x * 4;
                let a = buf.data[idx + 3] as f64 / 255.0;
                acc[0] += buf.data[idx] as f64 * a;
                acc[1] += buf.data[idx + 1] as f64 * a;
                acc[2] += buf.data[idx + 2] as f64 * a;
                acc[3] += buf.data[idx + 3] as f64;
                cnt += 1.0;
            }
            if x >= r {
                let idx = row_off + (x - r) * 4;
                let a = buf.data[idx + 3] as f64 / 255.0;
                acc[0] -= buf.data[idx] as f64 * a;
                acc[1] -= buf.data[idx + 1] as f64 * a;
                acc[2] -= buf.data[idx + 2] as f64 * a;
                acc[3] -= buf.data[idx + 3] as f64;
                cnt -= 1.0;
            }
        }
    }

    // Vertical row-major O(1) sliding-window pass (cache-friendly!)
    let mut col_acc = vec![[0.0f64; 4]; w];
    let init_end_y = r.min(h - 1);
    let mut cnt = (init_end_y + 1) as f64;
    for sy in 0..=init_end_y {
        let row_off = sy * w * 4;
        for (x, acc) in col_acc.iter_mut().enumerate() {
            let idx = row_off + x * 4;
            let a = temp[idx + 3] as f64 / 255.0;
            acc[0] += temp[idx] as f64 * a;
            acc[1] += temp[idx + 1] as f64 * a;
            acc[2] += temp[idx + 2] as f64 * a;
            acc[3] += temp[idx + 3] as f64;
        }
    }
    for y in 0..h {
        let out_row = y * w * 4;
        for (x, acc) in col_acc.iter_mut().enumerate() {
            let out_idx = out_row + x * 4;
            let avg_a = acc[3] / cnt;
            if avg_a > 1e-3 {
                let inv_a = 255.0 / (avg_a * cnt);
                buf.data[out_idx] = (acc[0] * inv_a).round().clamp(0.0, 255.0) as u8;
                buf.data[out_idx + 1] = (acc[1] * inv_a).round().clamp(0.0, 255.0) as u8;
                buf.data[out_idx + 2] = (acc[2] * inv_a).round().clamp(0.0, 255.0) as u8;
                buf.data[out_idx + 3] = avg_a.round().clamp(0.0, 255.0) as u8;
            } else {
                buf.data[out_idx..out_idx + 4].fill(0);
            }
        }
        let add_y = y + 1 + r;
        if add_y < h {
            let row_off = add_y * w * 4;
            for (x, acc) in col_acc.iter_mut().enumerate() {
                let idx = row_off + x * 4;
                let a = temp[idx + 3] as f64 / 255.0;
                acc[0] += temp[idx] as f64 * a;
                acc[1] += temp[idx + 1] as f64 * a;
                acc[2] += temp[idx + 2] as f64 * a;
                acc[3] += temp[idx + 3] as f64;
            }
            cnt += 1.0;
        }
        if y >= r {
            let row_off = (y - r) * w * 4;
            for (x, acc) in col_acc.iter_mut().enumerate() {
                let idx = row_off + x * 4;
                let a = temp[idx + 3] as f64 / 255.0;
                acc[0] -= temp[idx] as f64 * a;
                acc[1] -= temp[idx + 1] as f64 * a;
                acc[2] -= temp[idx + 2] as f64 * a;
                acc[3] -= temp[idx + 3] as f64;
            }
            cnt -= 1.0;
        }
    }
}

#[cfg(test)]
#[inline]
fn unpack_rgbe_cpu(p: [u8; 4]) -> [f32; 3] {
    if p[3] == 0 && p[0] == 0 && p[1] == 0 && p[2] == 0 {
        return [0.0, 0.0, 0.0];
    }
    let scale = (p[3] as i32 - 128) as f32;
    let factor = scale.exp2();
    [
        (p[0] as f32 / 255.0) * factor,
        (p[1] as f32 / 255.0) * factor,
        (p[2] as f32 / 255.0) * factor,
    ]
}

#[cfg(test)]
#[inline]
fn pack_rgbe_cpu(col: [f32; 3]) -> [u8; 4] {
    let r = col[0].max(0.0);
    let g = col[1].max(0.0);
    let b = col[2].max(0.0);
    let v = r.max(g).max(b);
    if v < 1e-32 {
        return [0, 0, 0, 0];
    }
    let exp_i = (v.log2().ceil() as i32 + 128).clamp(0, 255);
    let scale = ((exp_i - 128) as f32).exp2();
    [
        ((r / scale) * 255.0).round().clamp(0.0, 255.0) as u8,
        ((g / scale) * 255.0).round().clamp(0.0, 255.0) as u8,
        ((b / scale) * 255.0).round().clamp(0.0, 255.0) as u8,
        exp_i as u8,
    ]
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

fn invert_mat4(m: Mat4) -> Mat4 {
    // Flatten column-major 4x4 into linear array a[col*4 + row]
    let a = [
        m[0][0], m[0][1], m[0][2], m[0][3],
        m[1][0], m[1][1], m[1][2], m[1][3],
        m[2][0], m[2][1], m[2][2], m[2][3],
        m[3][0], m[3][1], m[3][2], m[3][3],
    ];
    let mut inv = [0.0f32; 16];

    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15]
        + a[9] * a[7] * a[14]
        + a[13] * a[6] * a[11]
        - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15]
        - a[8] * a[7] * a[14]
        - a[12] * a[6] * a[11]
        + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15]
        + a[8] * a[7] * a[13]
        + a[12] * a[5] * a[11]
        - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14]
        - a[8] * a[6] * a[13]
        - a[12] * a[5] * a[10]
        + a[12] * a[6] * a[9];

    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15]
        - a[9] * a[3] * a[14]
        - a[13] * a[2] * a[11]
        + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15]
        + a[8] * a[3] * a[14]
        + a[12] * a[2] * a[11]
        - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15]
        - a[8] * a[3] * a[13]
        - a[12] * a[1] * a[11]
        + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14]
        + a[8] * a[2] * a[13]
        + a[12] * a[1] * a[10]
        - a[12] * a[2] * a[9];

    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15]
        + a[5] * a[3] * a[14]
        + a[13] * a[2] * a[7]
        - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15]
        - a[4] * a[3] * a[14]
        - a[12] * a[2] * a[7]
        + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15]
        + a[4] * a[3] * a[13]
        + a[12] * a[1] * a[7]
        - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14]
        - a[4] * a[2] * a[13]
        - a[12] * a[1] * a[6]
        + a[12] * a[2] * a[5];

    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11]
        - a[5] * a[3] * a[10]
        - a[9] * a[2] * a[7]
        + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11]
        + a[4] * a[3] * a[10]
        + a[8] * a[2] * a[7]
        - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11]
        - a[4] * a[3] * a[9]
        - a[8] * a[1] * a[7]
        + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10]
        + a[4] * a[2] * a[9]
        + a[8] * a[1] * a[6]
        - a[8] * a[2] * a[5];

    let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if det.abs() < 1e-10 {
        return gltf_scene::mat4_identity();
    }
    let inv_det = 1.0 / det;
    for v in &mut inv {
        *v *= inv_det;
    }
    [
        [inv[0], inv[1], inv[2], inv[3]],
        [inv[4], inv[5], inv[6], inv[7]],
        [inv[8], inv[9], inv[10], inv[11]],
        [inv[12], inv[13], inv[14], inv[15]],
    ]
}

// ---------------------------------------------------------------------------
// Unit Tests (100% Pure English; Unicode Escapes for CJK)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniforms_is_exact_128_bytes() {
        assert_eq!(std::mem::size_of::<Uniforms>(), 128);
        assert_eq!(std::mem::size_of::<TransitionUniforms>(), 128);
    }

    #[test]
    fn params_slot_mapping_is_deterministic_and_overlays_scene() {
        let mut film = HashMap::new();
        film.insert("speed".to_string(), 2.0);
        film.insert("zebra_custom".to_string(), 3.5);
        film.insert("alpha_custom".to_string(), 1.25);

        let mut scene = HashMap::new();
        scene.insert("speed".to_string(), 4.0);
        scene.insert("p0".to_string(), 7.0);

        let mapped = map_params_slots(&film, &scene);
        assert!((mapped[0][0] - 4.0).abs() < 1e-5);
        assert!((mapped[2][0] - 7.0).abs() < 1e-5); // p0 occupies slot 8
        assert!((mapped[2][1] - 1.25).abs() < 1e-5); // alpha_custom sorted first into slot 9
        assert!((mapped[2][2] - 3.5).abs() < 1e-5); // zebra_custom into slot 10
    }

    #[test]
    fn porter_duff_over_handles_zero_alpha_and_blending() {
        let mut buf = vec![0u8; 4];
        blend_porter_duff_over(&mut buf, 0, [200, 100, 50], 0.0, 1.0);
        assert_eq!(buf, [0, 0, 0, 0]);

        blend_porter_duff_over(&mut buf, 0, [200, 100, 50], 1.0, 0.5);
        assert_eq!(buf[0], 200);
        assert_eq!(buf[1], 100);
        assert_eq!(buf[2], 50);
        assert!(buf[3] >= 127 && buf[3] <= 128);
    }

    #[test]
    fn text_wrapping_breaks_cjk_and_latin_words() {
        if let Ok(font_bytes) = load_system_font() {
            let primary = FontRef::try_from_slice_and_index(&font_bytes, 0).unwrap();
            let scale = PxScale::from(24.0);
            let lines = wrap_text_lines(
                "Hello world\n\u{4E2D}\u{6587}\u{6E2C}\u{8A66}\u{5B57}\u{4E32}",
                &primary,
                &[],
                scale,
                0.0,
                Some(70.0),
            );
            assert!(lines.len() >= 3);
        }
    }

    #[test]
    fn rgbe_roundtrip_preserves_hdr_range() {
        for hdr in [
            [0.0f32, 0.0, 0.0],
            [0.25, 0.5, 1.0],
            [5.8, 1.2, 0.05],
            [12.0, 0.0, 3.5],
        ] {
            let packed = pack_rgbe_cpu(hdr);
            let unpacked = unpack_rgbe_cpu(packed);
            let max_c = hdr[0].max(hdr[1]).max(hdr[2]);
            for c in 0..3 {
                let err = (hdr[c] - unpacked[c]).abs();
                assert!(
                    err <= (max_c / 255.0) * 1.1 + 1e-5,
                    "channel {c}: expected {}, got {} (err={err})",
                    hdr[c],
                    unpacked[c]
                );
            }
        }
    }

    #[test]
    fn invalid_custom_font_path_returns_err_not_silent() {
        let mut engine = match GpuEngine::new_with_options(128, 72, true) {
            Ok(e) => e,
            Err(e) if std::env::var("OXIDEREEL_ALLOW_NO_GPU").is_ok() && e == "No suitable GPU adapter found" => return,
            Err(e) => panic!("Fallback GPU init failed: {e}"),
        };
        let spec = FilmSpec {
            width: 128,
            height: 72,
            fps: 30,
            font_path: Some("definitely_missing_font_xyz.ttf".to_string()),
            scenes: vec![SceneSpec {
                id: "s1".to_string(),
                duration: 1.0,
                ..Default::default()
            }],
            ..Default::default()
        };
        let res = engine.render_frame_rgba_checked(&spec, 0);
        assert!(res.is_err());
    }

    #[test]
    fn gpu_params_and_custom_slot_change_rendered_pixels() {
        let mut engine = match GpuEngine::new_with_options(160, 90, false) {
            Ok(e) => e,
            Err(e) if std::env::var("OXIDEREEL_ALLOW_NO_GPU").is_ok() && e == "No suitable GPU adapter found" => return,
            Err(e) => panic!("GPU init failed: {e}"),
        };
        let mut spec = FilmSpec {
            width: 160,
            height: 90,
            fps: 30,
            scenes: vec![SceneSpec {
                id: "s1".to_string(),
                duration: 2.0,
                shader: "crystal_field".to_string(),
                ..Default::default()
            }],
            ..Default::default()
        };

        let base = engine.render_frame_rgba_checked(&spec, 15).expect("base render");
        spec.params.insert("custom_magic".to_string(), 1.75);
        let modified = engine
            .render_frame_rgba_checked(&spec, 15)
            .expect("modified render");
        assert_ne!(base, modified, "custom param must alter rendered pixels");

        spec.params.clear();
        spec.params.insert("exposure".to_string(), 2.2);
        let bright = engine
            .render_frame_rgba_checked(&spec, 15)
            .expect("exposure render");
        assert_ne!(base, bright, "exposure param must alter rendered pixels");
    }

    #[test]
    fn gpu_renders_hybrid_scene3d_vector_codecard_and_transitions() {
        let mut engine = match GpuEngine::new_with_options(192, 108, false) {
            Ok(e) => e,
            Err(e) if std::env::var("OXIDEREEL_ALLOW_NO_GPU").is_ok() && e == "No suitable GPU adapter found" => return,
            Err(e) => panic!("GPU init failed: {e}"),
        };

        let spec = FilmSpec {
            width: 192,
            height: 108,
            fps: 30,
            scenes: vec![
                SceneSpec {
                    id: "s1".to_string(),
                    duration: 1.5,
                    shader: "crystal_field".to_string(),
                    transition: Some(crate::timeline::TransitionSpec {
                        kind: TransitionKind::Wipe,
                        duration: 0.5,
                        direction: Some("left".to_string()),
                    }),
                    layers: vec![
                        LayerSpec {
                            id: Some("mask".to_string()),
                            mask_only: true,
                            kind: LayerKind::Vector {
                                paths: vec![crate::timeline::VectorPathSpec {
                                    d: "M 10 10 L 180 10 L 180 98 L 10 98 Z".to_string(),
                                    fill: Some([255, 255, 255, 255]),
                                    viewbox: Some([0.0, 0.0, 192.0, 108.0]),
                                    ..Default::default()
                                }],
                            },
                            ..Default::default()
                        },
                        LayerSpec {
                            id: Some("three_d".to_string()),
                            z_index: 2,
                            mask_layer: Some("mask".to_string()),
                            blend_mode: BlendMode::Add,
                            kind: LayerKind::Scene3D {
                                camera: CameraSpec::default(),
                                meshes: vec![MeshObjectSpec::default()],
                                sdf_nodes: vec![SdfNodeSpec::default()],
                                lights: vec![LightSpec::default()],
                                background: None,
                            },
                            ..Default::default()
                        },
                    ],
                    ..Default::default()
                },
                SceneSpec {
                    id: "s2".to_string(),
                    duration: 1.5,
                    shader: "speed_beam".to_string(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };

        // Transition midpoint frame
        let frame = engine
            .render_frame_rgba_checked(&spec, 38)
            .expect("hybrid 3d + transition frame");
        assert_eq!(frame.len(), 192 * 108 * 4);
        assert!(frame.as_chunks::<4>().0.iter().any(|p| p[0] > 20 || p[1] > 20 || p[2] > 20));

        let png = GpuEngine::encode_rgba_to_png_bytes(&frame, 192, 108).expect("png encode");
        assert_eq!(&png[0..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn gpu_subtitles_beatgrid_and_parent_child_layers_render() {
        let mut engine = match GpuEngine::new_with_options(160, 90, false) {
            Ok(e) => e,
            Err(e) if std::env::var("OXIDEREEL_ALLOW_NO_GPU").is_ok() && e == "No suitable GPU adapter found" => return,
            Err(e) => panic!("GPU init failed: {e}"),
        };

        let spec = FilmSpec {
            width: 160,
            height: 90,
            fps: 30,
            beat_grid: Some(crate::timeline::BeatGridSpec {
                bpm: 120.0,
                offset: 0.0,
                beats_per_bar: 4,
            }),
            subtitles: vec![SubtitleTrackSpec {
                content: Some("1\n00:00:00,000 --> 00:00:02,000\nHello world".to_string()),
                format: Some("srt".to_string()),
                word_highlight: true,
                bg_color: Some([0, 0, 0, 140]),
                font_size: 20.0,
                ..Default::default()
            }],
            scenes: vec![SceneSpec {
                id: "s1".to_string(),
                duration: 2.0,
                layers: vec![
                    LayerSpec {
                        id: Some("root".to_string()),
                        visible: false,
                        rotation: crate::animation::AnimatableF32::Scalar(15.0),
                        opacity: crate::animation::AnimatableF32::Scalar(0.8),
                        ..Default::default()
                    },
                    LayerSpec {
                        id: Some("child".to_string()),
                        parent: Some("root".to_string()),
                        width: crate::animation::AnimatableF32::Scalar(0.5),
                        height: crate::animation::AnimatableF32::Scalar(0.5),
                        border_radius: 8.0,
                        kind: LayerKind::Vector {
                            paths: vec![crate::timeline::VectorPathSpec {
                                d: "M 0 0 L 80 0 L 80 45 L 0 45 Z".to_string(),
                                fill: Some([40, 200, 180, 255]),
                                viewbox: Some([0.0, 0.0, 80.0, 45.0]),
                                ..Default::default()
                            }],
                        },
                        ..Default::default()
                    },
                ],
                ..Default::default()
            }],
            ..Default::default()
        };

        let f0 = engine.render_frame_rgba_checked(&spec, 0).expect("f0");
        let f15 = engine.render_frame_rgba_checked(&spec, 15).expect("f15");
        assert_eq!(f0.len(), 160 * 90 * 4);
        assert_ne!(f0, f15);
    }

    #[test]
    fn scene3d_gpu_instancing_direct_and_transition_paths() {
        let mut engine = match GpuEngine::new_with_options(160, 90, false) {
            Ok(e) => e,
            Err(e)
                if std::env::var("OXIDEREEL_ALLOW_NO_GPU").is_ok()
                    && e == "No suitable GPU adapter found" =>
            {
                return
            }
            Err(e) => panic!("GPU init failed: {e}"),
        };

        let make_mesh = |rot_y_end: f32, color: [f32; 4]| MeshObjectSpec {
            primitive: Some(PrimitiveKind::Box),
            rotation: [
                crate::animation::AnimatableF32::Scalar(15.0),
                crate::animation::AnimatableF32::Keyframes {
                    keyframes: vec![
                        crate::animation::Keyframe {
                            time: 0.0,
                            value: 0.0,
                            easing: crate::animation::EasingSpec::Linear,
                        },
                        crate::animation::Keyframe {
                            time: 1.0,
                            value: rot_y_end,
                            easing: crate::animation::EasingSpec::Linear,
                        },
                    ],
                },
                crate::animation::AnimatableF32::Scalar(0.0),
            ],
            scale: [
                crate::animation::AnimatableF32::Scalar(1.4),
                crate::animation::AnimatableF32::Scalar(0.7),
                crate::animation::AnimatableF32::Scalar(1.0),
            ],
            material: PbrMaterialSpec {
                base_color: color,
                metallic: 0.3,
                roughness: 0.35,
                emissive: [0.0; 3],
            },
            ..Default::default()
        };

        let spec = FilmSpec {
            width: 160,
            height: 90,
            fps: 30,
            scenes: vec![
                SceneSpec {
                    id: "s3d_a".to_string(),
                    duration: 1.0,
                    transition: Some(crate::timeline::TransitionSpec {
                        kind: TransitionKind::Crossfade,
                        duration: 0.4,
                        direction: None,
                    }),
                    layers: vec![LayerSpec {
                        id: Some("hero_a".to_string()),
                        kind: LayerKind::Scene3D {
                            camera: CameraSpec::default(),
                            meshes: vec![make_mesh(90.0, [0.9, 0.2, 0.2, 1.0])],
                            sdf_nodes: vec![],
                            lights: vec![LightSpec::default()],
                            background: Some([0.05, 0.06, 0.08, 1.0]),
                        },
                        ..Default::default()
                    }],
                    ..Default::default()
                },
                SceneSpec {
                    id: "s3d_b".to_string(),
                    duration: 1.0,
                    layers: vec![LayerSpec {
                        id: Some("hero_b".to_string()),
                        kind: LayerKind::Scene3D {
                            camera: CameraSpec::default(),
                            meshes: vec![make_mesh(45.0, [0.2, 0.8, 0.9, 1.0])],
                            sdf_nodes: vec![],
                            lights: vec![LightSpec::default()],
                            background: Some([0.05, 0.06, 0.08, 1.0]),
                        },
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ],
            ..Default::default()
        };

        let f0 = engine.render_frame_rgba_checked(&spec, 0).expect("f0");
        let f10 = engine.render_frame_rgba_checked(&spec, 10).expect("f10");
        let f_tr = engine.render_frame_rgba_checked(&spec, 24).expect("f_tr");
        let f0_again = engine.render_frame_rgba_checked(&spec, 0).expect("f0_again");

        assert_eq!(f0, f0_again, "GPU instanced Scene3D must be deterministic");
        assert_ne!(f0, f10, "Animated GPU rotation must change rendered pixels");
        assert_ne!(f10, f_tr, "Direct 3D-to-3D transition midpoint must differ");
        assert_eq!(engine.scene3d_gpu.mesh_cache.len(), 1);
        assert!(engine.scene3d_gpu.rt_cache.is_some());
    }

    #[test]
    fn box_blur_sliding_window_matches_naive_reference() {
        let w = 23u32;
        let h = 17u32;
        let rad = 4i32;
        let mut data = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                data[i] = ((x * 11 + y * 7) % 256) as u8;
                data[i + 1] = ((x * 5 + y * 13) % 256) as u8;
                data[i + 2] = ((x * 17 + y * 3) % 256) as u8;
                data[i + 3] = if (x + y) % 5 == 0 { 0 } else { 180 + ((x * 3) % 75) as u8 };
            }
        }
        let mut fast = RgbaBuffer::from_raw(w, h, data.clone()).unwrap();
        box_blur_rgba(&mut fast, rad);

        // Naive O(W*H*R) reference
        let mut temp = vec![0u8; data.len()];
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let mut acc = [0.0f64; 4];
                let mut cnt = 0.0f64;
                for sx in (x - rad).max(0)..=(x + rad).min(w as i32 - 1) {
                    let idx = ((y * w as i32 + sx) * 4) as usize;
                    let a = data[idx + 3] as f64 / 255.0;
                    acc[0] += data[idx] as f64 * a;
                    acc[1] += data[idx + 1] as f64 * a;
                    acc[2] += data[idx + 2] as f64 * a;
                    acc[3] += data[idx + 3] as f64;
                    cnt += 1.0;
                }
                let out_idx = ((y * w as i32 + x) * 4) as usize;
                let avg_a = acc[3] / cnt;
                if avg_a > 1e-3 {
                    let inv_a = 255.0 / (avg_a * cnt);
                    temp[out_idx] = (acc[0] * inv_a).round().clamp(0.0, 255.0) as u8;
                    temp[out_idx + 1] = (acc[1] * inv_a).round().clamp(0.0, 255.0) as u8;
                    temp[out_idx + 2] = (acc[2] * inv_a).round().clamp(0.0, 255.0) as u8;
                    temp[out_idx + 3] = avg_a.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        let mut ref_out = vec![0u8; data.len()];
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let mut acc = [0.0f64; 4];
                let mut cnt = 0.0f64;
                for sy in (y - rad).max(0)..=(y + rad).min(h as i32 - 1) {
                    let idx = ((sy * w as i32 + x) * 4) as usize;
                    let a = temp[idx + 3] as f64 / 255.0;
                    acc[0] += temp[idx] as f64 * a;
                    acc[1] += temp[idx + 1] as f64 * a;
                    acc[2] += temp[idx + 2] as f64 * a;
                    acc[3] += temp[idx + 3] as f64;
                    cnt += 1.0;
                }
                let out_idx = ((y * w as i32 + x) * 4) as usize;
                let avg_a = acc[3] / cnt;
                if avg_a > 1e-3 {
                    let inv_a = 255.0 / (avg_a * cnt);
                    ref_out[out_idx] = (acc[0] * inv_a).round().clamp(0.0, 255.0) as u8;
                    ref_out[out_idx + 1] = (acc[1] * inv_a).round().clamp(0.0, 255.0) as u8;
                    ref_out[out_idx + 2] = (acc[2] * inv_a).round().clamp(0.0, 255.0) as u8;
                    ref_out[out_idx + 3] = avg_a.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        for (i, (&got, &want)) in fast.data.iter().zip(ref_out.iter()).enumerate() {
            assert!(
                (got as i32 - want as i32).abs() <= 1,
                "blur mismatch at byte {i}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn encoder_parse_odd_dim_guard_bt709_and_start_frame_audio_sync() {
        assert_eq!(VideoEncoder::parse("libx264").unwrap(), VideoEncoder::Libx264);
        assert_eq!(VideoEncoder::parse("h264_nvenc").unwrap(), VideoEncoder::H264Nvenc);
        assert_eq!(
            VideoEncoder::parse("hevc_videotoolbox").unwrap(),
            VideoEncoder::HevcVideotoolbox
        );
        assert_eq!(VideoEncoder::parse("h264_vaapi").unwrap(), VideoEncoder::H264Vaapi);
        assert_eq!(VideoEncoder::parse("auto").unwrap(), VideoEncoder::Auto);
        assert!(VideoEncoder::parse("invalid_codec").is_err());

        // Odd dimensions must fail fast before spawning FFmpeg
        let mut odd_eng = match GpuEngine::new_with_options(161, 91, false) {
            Ok(e) => e,
            Err(e)
                if std::env::var("OXIDEREEL_ALLOW_NO_GPU").is_ok()
                    && e == "No suitable GPU adapter found" =>
            {
                return
            }
            Err(e) => panic!("GPU init failed: {e}"),
        };
        let odd_spec = FilmSpec {
            width: 161,
            height: 91,
            fps: 30,
            scenes: vec![SceneSpec {
                id: "odd".to_string(),
                duration: 0.2,
                ..Default::default()
            }],
            ..Default::default()
        };
        let tmp_dir = std::env::temp_dir().join(format!(
            "oxidereel_issue9_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let odd_err = odd_eng
            .render_mp4(&odd_spec, &tmp_dir.join("odd.mp4"))
            .unwrap_err();
        assert!(
            odd_err.contains("even width and height"),
            "Expected even-dimension validation error, got: {odd_err}"
        );

        // BT.709 color tags + --start-frame 30 audio alignment test:
        // Create 2.0s WAV: silence in [0.0, 1.0s), loud 1kHz sine in [1.0, 2.0s).
        let sr = audio::SAMPLE_RATE as usize;
        let mut wav_samples = vec![0.0f32; sr * 2 * 2];
        for f in sr..(sr * 2) {
            let s = 0.6 * (2.0 * std::f32::consts::PI * 1000.0 * (f as f32) / (sr as f32)).sin();
            wav_samples[f * 2] = s;
            wav_samples[f * 2 + 1] = s;
        }
        let wav_path = tmp_dir.join("start_frame_sync.wav");
        audio::write_wav_f32(&wav_path, &wav_samples, audio::SAMPLE_RATE).unwrap();

        let mut eng = match GpuEngine::new_with_options(160, 90, false) {
            Ok(e) => e,
            Err(e)
                if std::env::var("OXIDEREEL_ALLOW_NO_GPU").is_ok()
                    && e == "No suitable GPU adapter found" =>
            {
                let _ = std::fs::remove_dir_all(&tmp_dir);
                return;
            }
            Err(e) => panic!("GPU init failed: {e}"),
        };
        let sync_spec = FilmSpec {
            width: 160,
            height: 90,
            fps: 30,
            audio: Some(wav_path.to_string_lossy().to_string()),
            scenes: vec![SceneSpec {
                id: "sync".to_string(),
                duration: 2.0,
                ..Default::default()
            }],
            ..Default::default()
        };
        let out_mp4 = tmp_dir.join("range_from_30.mp4");
        let (nf, _) = eng
            .render_mp4_range(&sync_spec, 30, 60, &out_mp4, true)
            .expect("render range [30..60) with aligned audio");
        assert_eq!(nf, 30);

        // Verify BT.709 color tags via ffprobe
        let probe = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=color_space,color_primaries,color_transfer",
                "-of",
                "default=noprint_wrappers=1",
            ])
            .arg(&out_mp4)
            .output()
            .expect("ffprobe color metadata");
        let probe_str = String::from_utf8_lossy(&probe.stdout);
        assert!(probe_str.contains("color_space=bt709"), "probe: {probe_str}");
        assert!(probe_str.contains("color_primaries=bt709"), "probe: {probe_str}");
        assert!(probe_str.contains("color_transfer=bt709"), "probe: {probe_str}");

        // Verify rendered audio starts at t=1.0s (loud 1kHz tone, NOT the silent [0..1s) half!)
        let decoded = audio::decode_audio_f32(&out_mp4).expect("decode range mp4 audio");
        let rms: f32 = (decoded.iter().map(|s| s * s).sum::<f32>() / decoded.len().max(1) as f32).sqrt();
        assert!(
            rms > 0.25,
            "Expected --start-frame 30 to seek audio to loud 1.0s segment, got RMS={rms}"
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn gpu_engine_hot_reloads_modified_image_and_subtitle_assets() {
        let mut eng = match GpuEngine::new_with_options(160, 90, false) {
            Ok(e) => e,
            Err(e)
                if std::env::var("OXIDEREEL_ALLOW_NO_GPU").is_ok()
                    && e == "No suitable GPU adapter found" =>
            {
                return
            }
            Err(e) => panic!("GPU init failed: {e}"),
        };

        let tmp = std::env::temp_dir().join(format!(
            "oxidereel_engine_hotreload_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let img_path = tmp.join("bg.png");
        let srt_path = tmp.join("cap.srt");

        let write_solid_png = |path: &Path, w: u32, h: u32, rgba: [u8; 4]| {
            let mut f = File::create(path).unwrap();
            let mut enc = png::Encoder::new(&mut f, w, h);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().unwrap();
            let mut pixels = Vec::with_capacity((w * h * 4) as usize);
            for _ in 0..(w * h) {
                pixels.extend_from_slice(&rgba);
            }
            writer.write_image_data(&pixels).unwrap();
        };

        write_solid_png(&img_path, 16, 16, [235, 30, 30, 255]);
        std::fs::write(&srt_path, "1\n00:00:00,000 --> 00:00:02,000\nALPHA\n").unwrap();

        let spec = FilmSpec {
            width: 160,
            height: 90,
            fps: 30,
            crt_strength: 0.0,
            base_dir: Some(tmp.clone()),
            subtitles: vec![SubtitleTrackSpec {
                path: Some("cap.srt".to_string()),
                ..Default::default()
            }],
            scenes: vec![SceneSpec {
                id: "s0".to_string(),
                duration: 1.0,
                shader: "bg_pulse".to_string(),
                layers: vec![LayerSpec {
                    kind: LayerKind::Image {
                        source: "bg.png".to_string(),
                        fit: crate::timeline::FitMode::Cover,
                        crop: None,
                        zoom_start: 1.0,
                        zoom_end: 1.0,
                        pan_start: [0.0, 0.0],
                        pan_end: [0.0, 0.0],
                    },
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        spec.validate().unwrap();

        let frame_a = eng.render_frame_rgba_checked(&spec, 5).unwrap();
        let center_idx = ((15 * 160 + 20) * 4) as usize;
        assert!(
            frame_a[center_idx] > 180 && frame_a[center_idx + 2] < 80,
            "initial image must render red, got {:?}",
            &frame_a[center_idx..center_idx + 4]
        );

        // Overwrite image (different size -> guaranteed stamp change) and subtitle text.
        write_solid_png(&img_path, 24, 24, [25, 70, 240, 255]);
        std::fs::write(
            &srt_path,
            "1\n00:00:00,000 --> 00:00:02,000\nUPDATED SUBTITLE TEXT\n",
        )
        .unwrap();

        let frame_b = eng.render_frame_rgba_checked(&spec, 5).unwrap();
        assert!(
            frame_b[center_idx + 2] > 180 && frame_b[center_idx] < 80,
            "reused GpuEngine must invalidate static_cache and render updated blue image, got {:?}",
            &frame_b[center_idx..center_idx + 4]
        );
        // Subtitle region near bottom center must also differ after SRT overwrite.
        let sub_diff = (55..88)
            .flat_map(|y| (10..150).map(move |x| ((y * 160 + x) * 4) as usize))
            .filter(|&i| frame_a[i].abs_diff(frame_b[i]) > 20)
            .count();
        assert!(sub_diff > 20, "reused GpuEngine must reload modified SRT file");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn oversized_canvas_rejected_by_limits_precheck() {
        let res = GpuEngine::new_with_options(200_000, 200_000, false);
        if let Err(msg) = res {
            assert!(
                msg.contains("overflow")
                    || msg.contains("max_buffer_size")
                    || msg.contains("max_storage_buffer_binding_size")
                    || msg.contains("No suitable GPU adapter found"),
                "Unexpected error: {msg}"
            );
        } else {
            panic!("200000x200000 canvas should not succeed");
        }
    }
}
