//! GPU-accelerated 4-stage compositor, text/subtitle rasterizer, hierarchical layer evaluator,
//! hybrid 3D mesh + sparse SDF renderer, and streaming FFmpeg video encoder.

mod encode;
mod overlay;
mod scene3d;
mod stage_b;

pub use encode::VideoEncoder;
pub use overlay::wrap_text_lines;

use crate::media::MediaCache;
use crate::timeline::{shader_name_to_id, FilmSpec, LayerKind, SceneSpec, TransitionKind, TransitionState};
use bytemuck::{Pod, Zeroable};
use overlay::OverlayState;
use scene3d::Scene3dGpuState;
use stage_b::{StageBContext, StageBGpuState};
use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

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
    overlay: OverlayState,
    media_cache: MediaCache,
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
            source: wgpu::ShaderSource::Wgsl(include_str!("../compositor.wgsl").into()),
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

        let scene3d_gpu = scene3d::create_scene3d_pipelines(&adapter, &device, &queue);
        let stage_b_gpu = stage_b::create_stage_b_pipeline(&device, byte_len);

        let overlay = OverlayState::new(byte_len)?;
        queue.write_buffer(&overlay_buf, 0, overlay.overlay_cpu());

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
            overlay,
            media_cache: MediaCache::default(),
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


    pub fn render_frame_rgba_checked(
        &mut self,
        spec: &FilmSpec,
        frame_idx: u32,
    ) -> Result<Vec<u8>, String> {
        let total_dur = spec.total_duration();
        let res = spec.resolve_frame_with_transition(frame_idx);
        let global_t = res.global_time;
        let (beat_index, beat_phase, beat_pulse) = spec.evaluate_beat(global_t);

        self.overlay.preload_scene_fonts(spec, res.scene)?;
        self.overlay.update_if_needed(
            &self.queue,
            &self.overlay_buf,
            self.width,
            self.height,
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

            let overlay_flag = if self.overlay.is_empty() {
                0u32
            } else {
                32u32
            };
            let mut mode_flags = overlay_flag;
            let (a_has_layers, a_needs_rgbe) =
                stage_b::inspect_scene_layers(tr.outgoing_scene, tr.outgoing_local_t);
            let (b_has_layers, b_needs_rgbe) =
                stage_b::inspect_scene_layers(tr.incoming_scene, tr.incoming_local_t);

            if a_has_layers {
                mode_flags |= self.render_scene_layers(
                    spec,
                    tr.outgoing_scene,
                    &out_u,
                    tr.outgoing_local_t,
                    beat_pulse,
                    a_needs_rgbe,
                    false,
                    byte_len,
                )?;
            }

            if b_has_layers {
                mode_flags |= self.render_scene_layers(
                    spec,
                    tr.incoming_scene,
                    &in_u,
                    tr.incoming_local_t,
                    beat_pulse,
                    b_needs_rgbe,
                    true,
                    byte_len,
                )?;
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

            let overlay_flag = if self.overlay.is_empty() {
                0u32
            } else {
                32u32
            };
            let (has_layers, needs_rgbe) = stage_b::inspect_scene_layers(res.scene, res.local_t);
            let mut mode_flags = overlay_flag;

            if has_layers {
                mode_flags |= self.render_scene_layers(
                    spec,
                    res.scene,
                    &u,
                    res.local_t,
                    beat_pulse,
                    needs_rgbe,
                    false,
                    byte_len,
                )?;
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
    fn render_scene_layers(
        &mut self,
        spec: &FilmSpec,
        scene: &SceneSpec,
        stage_a_u: &Uniforms,
        local_t: f32,
        beat_pulse: f32,
        needs_rgbe: bool,
        to_layer_b: bool,
        byte_len: u64,
    ) -> Result<u32, String> {
        let device = &self.device;
        let queue = &self.queue;
        let uniform_buf = &self.uniform_buf;
        let tr_uniform_buf = &self.tr_uniform_buf;
        let stage_a_pipeline = &self.stage_a_pipeline;
        let bind_group = &self.bind_group;
        let storage_buf = &self.storage_buf;
        let width = self.width;
        let height = self.height;

        let mut ctx = StageBContext {
            device,
            queue,
            adapter_limits: &self.adapter_limits,
            width,
            height,
            layer_a_buf: &self.layer_a_buf,
            layer_b_buf: &self.layer_b_buf,
            media_cache: &mut self.media_cache,
            overlay: &mut self.overlay,
            scene3d: &mut self.scene3d_gpu,
        };

        let layer_bit = if to_layer_b { 8u32 } else { 4u32 };
        let rgbe_bit = if to_layer_b { 2u32 } else { 1u32 };

        if !needs_rgbe
            && self.stage_b_gpu.try_submit_direct_scene3d(
                &mut ctx,
                spec,
                scene,
                local_t,
                beat_pulse,
                to_layer_b,
            )?
        {
            return Ok(layer_bit);
        }

        self.stage_b_gpu.composite_scene_layers_gpu(
            &mut ctx,
            spec,
            scene,
            local_t,
            beat_pulse,
            needs_rgbe,
            to_layer_b,
            |dst_buf| {
                let tr_u = zero_tr_uniforms();
                queue.write_buffer(uniform_buf, 0, bytemuck::bytes_of(stage_a_u));
                queue.write_buffer(tr_uniform_buf, 0, bytemuck::bytes_of(&tr_u));
                let mut enc =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("stage-a-rgbe-gpu"),
                    });
                {
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("stage-a-rgbe-pass"),
                        timestamp_writes: None,
                    });
                    cp.set_pipeline(stage_a_pipeline);
                    cp.set_bind_group(0, bind_group, &[]);
                    cp.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
                }
                enc.copy_buffer_to_buffer(storage_buf, 0, dst_buf, 0, byte_len);
                queue.submit(Some(enc.finish()));
            },
        )?;

        Ok(if needs_rgbe { rgbe_bit | layer_bit } else { layer_bit })
    }

    // -----------------------------------------------------------------------
    // Encoding, Contact Sheet & Sharded Streaming MP4 Export
    // -----------------------------------------------------------------------

    pub fn encode_rgba_to_png_bytes(
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        encode::encode_rgba_to_png_bytes(rgba, width, height)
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
        let width = self.width;
        let height = self.height;
        let mut result = encode::stream_mp4_range(
            width,
            height,
            spec,
            start_frame,
            end_frame,
            out_mp4,
            include_audio,
            resolved,
            |f| self.render_frame_rgba_checked(spec, f),
        );
        // Graceful fallback to libx264 when `auto` hardware encoding fails (e.g. NVENC session cap).
        if result.is_err() && encoder == VideoEncoder::Auto && resolved != VideoEncoder::Libx264 {
            result = encode::stream_mp4_range(
                width,
                height,
                spec,
                start_frame,
                end_frame,
                out_mp4,
                include_audio,
                VideoEncoder::Libx264,
                |f| self.render_frame_rgba_checked(spec, f),
            );
        }
        self.media_cache.set_streaming_mode(prev_streaming);
        if !prev_streaming {
            self.media_cache.close_video_streams();
        }
        result
    }

    pub fn render_contact_sheet(
        &mut self,
        spec: &FilmSpec,
        frame_indices: &[u32],
        cols: u32,
        thumb_width: u32,
        out_path: &Path,
    ) -> Result<f64, String> {
        let width = self.width;
        let height = self.height;
        let default_font_bytes = self.overlay.default_font_bytes().to_vec();
        let fallback_arc = self.overlay.cjk_fallback_fonts();
        encode::render_contact_sheet(
            width,
            height,
            &default_font_bytes,
            fallback_arc.as_deref().map(|v| v.as_slice()),
            spec,
            frame_indices,
            cols,
            thumb_width,
            out_path,
            |f| self.render_frame_rgba_checked(spec, f),
        )
    }
}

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
// Unit Tests (100% Pure English; Unicode Escapes for CJK)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use super::overlay::{blend_porter_duff_over, load_system_font};
    use super::stage_b::{box_blur_rgba, pack_rgbe_cpu, unpack_rgbe_cpu};
    use crate::audio;
    use crate::media::RgbaBuffer;
    use crate::timeline::{
        BlendMode, CameraSpec, LayerKind, LayerSpec, LightSpec, MeshObjectSpec, PbrMaterialSpec,
        PrimitiveKind, SdfNodeSpec, SubtitleTrackSpec, TransitionKind,
    };
    use ab_glyph::{FontRef, PxScale};
    use std::process::Command;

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
                ..Default::default()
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
        assert_eq!(engine.scene3d_gpu.mesh_cache_len(), 1);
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
    fn scene3d_renders_gltf_base_color_texture_alpha_mask_and_aces_hdr() {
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
            "oxidereel_scene3d_tex_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let glb_path = tmp.join("quad_tex.glb");

        // Build a 4x4 PNG texture:
        // Left half (u < 0.5): opaque red [245, 25, 25, 255]
        // Top-right (u >= 0.5, v < 0.5): transparent [0, 0, 0, 0] (discarded by alphaMode=MASK)
        // Bottom-right (u >= 0.5, v >= 0.5): opaque blue [25, 45, 245, 255]
        let mut png_bytes = Vec::new();
        {
            let mut pixels = vec![0u8; 4 * 4 * 4];
            for y in 0..4usize {
                for x in 0..4usize {
                    let i = (y * 4 + x) * 4;
                    let px = if x < 2 {
                        [245, 25, 25, 255]
                    } else if y < 2 {
                        [0, 0, 0, 0]
                    } else {
                        [25, 45, 245, 255]
                    };
                    pixels[i..i + 4].copy_from_slice(&px);
                }
            }
            let mut enc = png::Encoder::new(&mut png_bytes, 4, 4);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().unwrap().write_image_data(&pixels).unwrap();
        }

        // Front-facing quad on Z=0 covering [-1.2, 1.2] in X and Y.
        // v=0 at top (+Y), v=1 at bottom (-Y) matching glTF top-left texture origin.
        let positions: [f32; 12] = [
            -1.2, -1.2, 0.0, // BL (u=0, v=1)
            1.2, -1.2, 0.0, // BR (u=1, v=1)
            1.2, 1.2, 0.0, // TR (u=1, v=0)
            -1.2, 1.2, 0.0, // TL (u=0, v=0)
        ];
        let uvs: [f32; 8] = [0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];

        let mut bin = Vec::new();
        for f in positions {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        let uv_off = bin.len();
        for f in uvs {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        let idx_off = bin.len();
        for idx in indices {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        let img_off = bin.len();
        bin.extend_from_slice(&png_bytes);
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }

        let json_str = format!(
            r#"{{
                "asset": {{"version": "2.0"}},
                "buffers": [{{"byteLength": {}}}],
                "bufferViews": [
                    {{"buffer": 0, "byteOffset": 0, "byteLength": 48}},
                    {{"buffer": 0, "byteOffset": {}, "byteLength": 32}},
                    {{"buffer": 0, "byteOffset": {}, "byteLength": 12}},
                    {{"buffer": 0, "byteOffset": {}, "byteLength": {}}}
                ],
                "accessors": [
                    {{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"}},
                    {{"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"}},
                    {{"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"}}
                ],
                "images": [{{"bufferView": 3, "mimeType": "image/png"}}],
                "textures": [{{"source": 0}}],
                "materials": [{{
                    "pbrMetallicRoughness": {{
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "baseColorTexture": {{"index": 0}},
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.8
                    }},
                    "alphaMode": "MASK",
                    "alphaCutoff": 0.5
                }}],
                "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0, "TEXCOORD_0": 1}}, "indices": 2, "material": 0}}]}}]
            }}"#,
            bin.len(),
            uv_off,
            idx_off,
            img_off,
            png_bytes.len()
        );
        let mut json_bytes = json_str.into_bytes();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(&0x46546C67u32.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);
        std::fs::write(&glb_path, &glb).unwrap();

        let spec = FilmSpec {
            width: 160,
            height: 90,
            fps: 30,
            crt_strength: 0.0,
            base_dir: Some(tmp.clone()),
            scenes: vec![SceneSpec {
                id: "s3d_tex".to_string(),
                duration: 1.0,
                layers: vec![LayerSpec {
                    kind: LayerKind::Scene3D {
                        camera: CameraSpec {
                            position: [
                                crate::animation::AnimatableF32::Scalar(0.0),
                                crate::animation::AnimatableF32::Scalar(0.0),
                                crate::animation::AnimatableF32::Scalar(3.0),
                            ],
                            target: [
                                crate::animation::AnimatableF32::Scalar(0.0),
                                crate::animation::AnimatableF32::Scalar(0.0),
                                crate::animation::AnimatableF32::Scalar(0.0),
                            ],
                            ..Default::default()
                        },
                        meshes: vec![MeshObjectSpec {
                            gltf_path: Some("quad_tex.glb".to_string()),
                            ..Default::default()
                        }],
                        sdf_nodes: vec![],
                        lights: vec![LightSpec {
                            position: Some([0.0, 0.0, 5.0]),
                            color: [1.0, 1.0, 1.0],
                            intensity: 2.5,
                            ..Default::default()
                        }],
                        background: Some([0.04, 0.55, 0.08, 1.0]),
                    },
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        spec.validate().unwrap();

        let frame = eng.render_frame_rgba_checked(&spec, 0).unwrap();
        let px = |x: usize, y: usize| -> [u8; 4] {
            let i = (y * 160 + x) * 4;
            [frame[i], frame[i + 1], frame[i + 2], frame[i + 3]]
        };
        // Left side of quad (x=62, y=45) -> red from baseColorTexture
        let left_px = px(62, 45);
        assert!(
            left_px[0] > 140 && left_px[0] > left_px[1] + 60 && left_px[0] > left_px[2] + 60,
            "left half of textured GLB quad must sample red, got {:?}",
            left_px
        );
        // Bottom-right of quad (x=96, y=60) -> blue from baseColorTexture
        let br_px = px(96, 60);
        assert!(
            br_px[2] > 140 && br_px[2] > br_px[0] + 60 && br_px[2] > br_px[1] + 40,
            "bottom-right of textured GLB quad must sample blue, got {:?}",
            br_px
        );
        // Top-right of quad (x=96, y=30) -> alpha=0 discarded by alphaMode=MASK, showing green bg
        let tr_px = px(96, 30);
        assert!(
            tr_px[1] > tr_px[0] + 40 && tr_px[1] > tr_px[2] + 40,
            "top-right alpha-masked quadrant must discard to green background, got {:?}",
            tr_px
        );

        // Verify ACES filmic tonemapping preserves chromatic highlight rolloff for HDR emissive:
        // Both R=4.0 and G=1.2 exceed 1.0 (hard clamping would flatten R == G == 255), while ACES
        // preserves distinct R > G > B separation (with Stage D tonemap disabled to avoid double ACES).
        let mut hdr_params = std::collections::HashMap::new();
        hdr_params.insert("tonemap".to_string(), 0.0);
        let hdr_spec = FilmSpec {
            width: 160,
            height: 90,
            fps: 30,
            crt_strength: 0.0,
            scenes: vec![SceneSpec {
                id: "s3d_hdr".to_string(),
                duration: 1.0,
                params: hdr_params,
                layers: vec![LayerSpec {
                    kind: LayerKind::Scene3D {
                        camera: CameraSpec {
                            position: [
                                crate::animation::AnimatableF32::Scalar(0.0),
                                crate::animation::AnimatableF32::Scalar(0.0),
                                crate::animation::AnimatableF32::Scalar(3.0),
                            ],
                            target: [
                                crate::animation::AnimatableF32::Scalar(0.0),
                                crate::animation::AnimatableF32::Scalar(0.0),
                                crate::animation::AnimatableF32::Scalar(0.0),
                            ],
                            ..Default::default()
                        },
                        meshes: vec![MeshObjectSpec {
                            primitive: Some(PrimitiveKind::Sphere),
                            material: PbrMaterialSpec {
                                base_color: [0.0, 0.0, 0.0, 1.0],
                                emissive: [4.0, 1.2, 0.1],
                                ..Default::default()
                            },
                            ..Default::default()
                        }],
                        sdf_nodes: vec![],
                        lights: vec![LightSpec {
                            position: Some([0.0, 0.0, 5.0]),
                            color: [0.0, 0.0, 0.0],
                            intensity: 0.0,
                            ..Default::default()
                        }],
                        background: Some([0.0, 0.0, 0.0, 1.0]),
                    },
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let hdr_frame = eng.render_frame_rgba_checked(&hdr_spec, 0).unwrap();
        let ci = (45 * 160 + 80) * 4;
        let hdr_px = [hdr_frame[ci], hdr_frame[ci + 1], hdr_frame[ci + 2]];
        assert!(
            hdr_px[0] > 240 && hdr_px[0] > hdr_px[1] + 10 && hdr_px[1] > hdr_px[2] + 80,
            "ACES tonemapping must preserve HDR highlight hue separation (R > G > B), got {:?}",
            hdr_px
        );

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
