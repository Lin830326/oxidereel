//! GPU-accelerated Stage B 2D layer compositor (`src/stage_b.wgsl`), affine hierarchy, and O(1) blur.

use super::overlay::OverlayState;
use super::scene3d::Scene3dGpuState;
use crate::code_card::{self, CodeCardSpec, PreRenderedCodeCard};
use crate::media::{self, MediaCache, RgbaBuffer};
use crate::timeline::{BlendMode, FilmSpec, LayerKind, LayerSpec, MaskMode, SceneSpec};
use crate::vector;
use bytemuck::{Pod, Zeroable};
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use wgpu::util::DeviceExt;

pub(super) struct StageBContext<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub adapter_limits: &'a wgpu::Limits,
    pub width: u32,
    pub height: u32,
    pub layer_a_buf: &'a wgpu::Buffer,
    pub layer_b_buf: &'a wgpu::Buffer,
    pub media_cache: &'a mut MediaCache,
    pub overlay: &'a mut OverlayState,
    pub scene3d: &'a mut Scene3dGpuState,
}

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

pub(super) struct StageBGpuState {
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
    layer_raster_cache: BoundedRasterCache,
    code_card_strip_cache: HashMap<u64, Option<PreRenderedCodeCard>>,
    code_text_cache: HashMap<std::path::PathBuf, ((u64, u128), String)>,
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

    fn ensure_static_src_into(
        static_cache: &mut HashMap<u64, StaticGpuSrcEntry>,
        static_order: &mut VecDeque<u64>,
        static_bytes: &mut usize,
        device: &wgpu::Device,
        key: u64,
        data: &[u8],
    ) {
        if static_cache.contains_key(&key) {
            if let Some(pos) = static_order.iter().position(|&k| k == key) {
                static_order.remove(pos);
                static_order.push_back(key);
            }
            return;
        }
        let byte_len = data.len();
        while (static_cache.len() >= MAX_STAGE_B_STATIC_ENTRIES
            || *static_bytes + byte_len > MAX_STAGE_B_STATIC_BYTES)
            && !static_order.is_empty()
        {
            if let Some(old_k) = static_order.pop_front() {
                if let Some(removed) = static_cache.remove(&old_k) {
                    *static_bytes = static_bytes.saturating_sub(removed.byte_len);
                }
            }
        }
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stage-b-static-src"),
            contents: if data.is_empty() { &[0u8; 4] } else { data },
            usage: wgpu::BufferUsages::STORAGE,
        });
        *static_bytes += byte_len;
        static_cache.insert(key, StaticGpuSrcEntry { buf, byte_len });
        static_order.push_back(key);
    }

    fn ensure_static_src(&mut self, device: &wgpu::Device, key: u64, data: &[u8]) {
        Self::ensure_static_src_into(
            &mut self.static_cache,
            &mut self.static_order,
            &mut self.static_bytes,
            device,
            key,
            data,
        );
    }

    fn upload_cached_raster(&mut self, device: &wgpu::Device, cache_key: u64) -> (u32, u32) {
        let hit = self
            .layer_raster_cache
            .get(cache_key)
            .expect("raster layer cached");
        let w = hit.width;
        let h = hit.height;
        Self::ensure_static_src_into(
            &mut self.static_cache,
            &mut self.static_order,
            &mut self.static_bytes,
            device,
            cache_key,
            &hit.data,
        );
        (w, h)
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


const MAX_RASTER_CACHE_ENTRIES: usize = 32;
const MAX_RASTER_CACHE_BYTES: usize = 64 * 1024 * 1024;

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


impl StageBGpuState {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn composite_scene_layers_gpu(
        &mut self,
        ctx: &mut StageBContext<'_>,
        spec: &FilmSpec,
        scene: &SceneSpec,
        local_t: f32,
        beat_pulse: f32,
        needs_rgbe: bool,
        to_layer_b: bool,
        init_rgbe_canvas: impl FnOnce(&wgpu::Buffer),
    ) -> Result<(), String> {
        let byte_len = (ctx.width as u64) * (ctx.height as u64) * 4;
        let evaluated = Self::prepare_layer_hierarchy(ctx.width, ctx.height, scene, local_t, beat_pulse);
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
                && ev.layer_w.round() as u32 == ctx.width
                && ev.layer_h.round() as u32 == ctx.height
                && is_identity_affine(&ev.world_mat)
                && self.try_direct_upload_1to1_layer(ctx, spec, scene, layer, local_t, to_layer_b)?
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
            let dst_buf = if to_layer_b {
                ctx.layer_b_buf
            } else {
                ctx.layer_a_buf
            };
            init_rgbe_canvas(dst_buf);
        } else {
            let mut enc = ctx.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("stage-b-clear"),
                });
            let dst_buf = if to_layer_b {
                ctx.layer_b_buf
            } else {
                ctx.layer_a_buf
            };
            enc.clear_buffer(dst_buf, 0, None);
            ctx.queue.submit(Some(enc.finish()));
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
                    self.ensure_mask_buf(ctx.device, byte_len);
                    let mut clear_enc =
                        ctx.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("stage-b-mask-clear"),
                            });
                    if let Some(ref mb) = self.mask_buf {
                        clear_enc.clear_buffer(mb, 0, None);
                    }
                    ctx.queue.submit(Some(clear_enc.finish()));

                    let mask_layer = &scene.layers[mask_idx];
                    let mask_ev = &evaluated[mask_idx];
                    if mask_ev.world_opacity > 1e-4 {
                        self.dispatch_stage_b_layer(
                            ctx,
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
                ctx,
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
        ctx: &mut StageBContext<'_>,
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
            ctx.layer_b_buf
        } else {
            ctx.layer_a_buf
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
                ctx.width,
                ctx.height,
                fit,
                crop,
                zoom_start,
                zoom_end,
                pan_start,
                pan_end,
                layer_prog,
            );
            if is_source_identity(src.width, src.height, ctx.width, ctx.height, &tf) {
                ctx.queue.write_buffer(dst_buf, 0, &src.data);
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
                let src = ctx.media_cache.load_static_image(&path)?;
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
                let src = ctx.media_cache.load_sequence_frame(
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
                let src = ctx.media_cache.load_video_frame(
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
        ctx: &mut StageBContext<'_>,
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
            let dx0 = ox.max(0).min(ctx.width as i32) as u32;
            let dy0 = oy.max(0).min(ctx.height as i32) as u32;
            let dx1 = (ox + lw as i32).max(0).min(ctx.width as i32) as u32;
            let dy1 = (oy + lh as i32).max(0).min(ctx.height as i32) as u32;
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
            let dx0 = min_x.floor().max(0.0).min(ctx.width as f32) as u32;
            let dy0 = min_y.floor().max(0.0).min(ctx.height as f32) as u32;
            let dx1 = max_x.ceil().max(0.0).min(ctx.width as f32) as u32;
            let dy1 = max_y.ceil().max(0.0).min(ctx.height as f32) as u32;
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
        let max_src_bytes = ctx.adapter_limits
            .max_buffer_size
            .min(ctx.adapter_limits.max_storage_buffer_binding_size as u64);

        let mut enc = ctx.device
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
                let src = ctx.media_cache.load_static_image(&path)?;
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
                    if self.static_cache.contains_key(&blur_key) {
                        self.touch_static(blur_key);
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
                            self
                                .ensure_static_src(ctx.device, blur_key, &buf.data);
                            (
                                StageBSrcRef::Static(blur_key),
                                buf.width,
                                buf.height,
                                [0.0, 0.0, 1.0, 1.0],
                                [0.0, 0.0, 1.0, 1.0],
                                true,
                            )
                        } else {
                            self
                                .ensure_dynamic_src(ctx.device, ctx.queue, &buf.data);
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
                    self.ensure_static_src(ctx.device, key, &src.data);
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
                let src = ctx.media_cache.load_sequence_frame(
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
                    self
                        .ensure_dynamic_src(ctx.device, ctx.queue, &buf.data);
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
                    self
                        .ensure_dynamic_src(ctx.device, ctx.queue, &src.data);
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
                let src = ctx.media_cache.load_video_frame(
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
                    self
                        .ensure_dynamic_src(ctx.device, ctx.queue, &buf.data);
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
                    self
                        .ensure_dynamic_src(ctx.device, ctx.queue, &src.data);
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
                    let stamp = media::file_stamp(&path);
                    let hit = self
                        .code_text_cache
                        .get(&path)
                        .and_then(|(s, txt)| (*s == stamp && stamp != (0, 0)).then(|| txt.clone()));
                    if let Some(cached) = hit {
                        cached
                    } else {
                        let loaded = std::fs::read_to_string(&path).map_err(|e| {
                            format!("Failed to read code_card source '{}': {e}", path.display())
                        })?;
                        if self.code_text_cache.len() >= 16 {
                            self.code_text_cache.clear();
                        }
                        self.code_text_cache.insert(path, (stamp, loaded.clone()));
                        loaded
                    }
                } else {
                    String::new()
                };
                let resolved_font = font_path.as_deref().map(|fp| spec.resolve_path(fp));
                ctx.overlay.ensure_code_font_cached(&resolved_font)?;
                let code_font_stamp = ctx.overlay
                    .code_font_entry(&resolved_font)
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
                        let fonts = &ctx.overlay
                            .code_font_entry(&resolved_font)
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
                        let fonts = &ctx.overlay
                            .code_font_entry(&resolved_font)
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
                    self
                        .ensure_dynamic_src(ctx.device, ctx.queue, &buf.data);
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
                    if self.static_cache.contains_key(&cache_key) {
                        self.touch_static(cache_key);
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
                            let fonts = &ctx.overlay
                                .code_font_entry(&resolved_font)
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
                        let (w, h_px) = self.upload_cached_raster(ctx.device, cache_key);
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
                paths.len().hash(&mut hasher);
                for vp in paths {
                    vp.d.hash(&mut hasher);
                    vp.fill.hash(&mut hasher);
                    vp.stroke.hash(&mut hasher);
                    vp.stroke_width.to_bits().hash(&mut hasher);
                    (vp.fill_rule as u8).hash(&mut hasher);
                    if let Some(vb) = vp.viewbox {
                        1u8.hash(&mut hasher);
                        for v in vb {
                            v.to_bits().hash(&mut hasher);
                        }
                    } else {
                        0u8.hash(&mut hasher);
                    }
                }
                let cache_key = hasher.finish();
                if self.static_cache.contains_key(&cache_key) {
                    self.touch_static(cache_key);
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
                    let (w, h_px) = self.upload_cached_raster(ctx.device, cache_key);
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
                    let mut buf = ctx.scene3d.render_layer(ctx.device, ctx.queue, ctx.adapter_limits, 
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
                    self
                        .ensure_dynamic_src(ctx.device, ctx.queue, &buf.data);
                    (
                        StageBSrcRef::Dynamic,
                        buf.width,
                        buf.height,
                        [0.0, 0.0, 1.0, 1.0],
                        [0.0, 0.0, 1.0, 1.0],
                        true,
                    )
                } else {
                    ctx.scene3d.encode_passes(
                        ctx.device,
                        ctx.queue,
                        ctx.adapter_limits,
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
            canvas_w: ctx.width,
            canvas_h: ctx.height,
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
        ctx.queue
            .write_buffer(&self.u_buf, 0, bytemuck::bytes_of(&sb_u));

        let src_buf: &wgpu::Buffer = match src_ref {
            StageBSrcRef::Dynamic => &self.dynamic_src_buf,
            StageBSrcRef::Static(k) => &self.static_cache[&k].buf,
            StageBSrcRef::Scene3d => {
                ctx.scene3d.out_buf()
            }
        };
        let mask_buf: &wgpu::Buffer = if mask_code != 0 {
            self
                .mask_buf
                .as_ref()
                .expect("mask_buf allocated")
        } else {
            &self.dummy_mask_buf
        };
        let dst_buf: &wgpu::Buffer = match dst_target {
            StageBDstTarget::LayerA => ctx.layer_a_buf,
            StageBDstTarget::LayerB => ctx.layer_b_buf,
            StageBDstTarget::Mask => self
                .mask_buf
                .as_ref()
                .expect("mask_buf allocated"),
        };

        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("stage-b-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.u_buf.as_entire_binding(),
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
            cp.set_pipeline(&self.pipeline);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups(roi_w.div_ceil(16), roi_h.div_ceil(16), 1);
        }
        ctx.queue.submit(Some(enc.finish()));
        Ok(())
    }

    fn prepare_layer_hierarchy(
        width: u32,
        height: u32,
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
                width as f32,
                height as f32,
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
    pub(super) fn try_submit_direct_scene3d(
        &mut self,
        ctx: &mut StageBContext<'_>,
        spec: &FilmSpec,
        scene: &SceneSpec,
        local_t: f32,
        beat_pulse: f32,
        to_layer_b: bool,
    ) -> Result<bool, String> {
        let evaluated = Self::prepare_layer_hierarchy(ctx.width, ctx.height, scene, local_t, beat_pulse);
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
        if lw != ctx.width || lh != ctx.height {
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

        let mut enc = ctx.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("scene3d-direct-enc"),
            });
        let out_bytes = ctx.scene3d.encode_passes(
            ctx.device,
            ctx.queue,
            ctx.adapter_limits,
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
        let dst_buf = if to_layer_b {
            ctx.layer_b_buf
        } else {
            ctx.layer_a_buf
        };
        enc.copy_buffer_to_buffer(ctx.scene3d.out_buf(), 0, dst_buf, 0, out_bytes);
        ctx.queue.submit(Some(enc.finish()));
        Ok(true)
    }
}

pub(super) fn create_stage_b_pipeline(device: &wgpu::Device, initial_src_cap: u64) -> StageBGpuState {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("oxidereel-stage-b"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../stage_b.wgsl").into()),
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
        layer_raster_cache: BoundedRasterCache::new(
            MAX_RASTER_CACHE_ENTRIES,
            MAX_RASTER_CACHE_BYTES,
        ),
        code_card_strip_cache: HashMap::new(),
        code_text_cache: HashMap::new(),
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

pub(super) fn inspect_scene_layers(scene: &SceneSpec, local_t: f32) -> (bool, bool) {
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
pub(super) fn box_blur_rgba(buf: &mut RgbaBuffer, rad: i32) {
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
pub(super) fn unpack_rgbe_cpu(p: [u8; 4]) -> [f32; 3] {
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
pub(super) fn pack_rgbe_cpu(col: [f32; 3]) -> [u8; 4] {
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
