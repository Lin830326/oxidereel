//! Hybrid 3D Mesh + Sparse SDF GPU renderer (`src/scene3d.wgsl`).

use crate::gltf_scene::{self, Mat4, Vertex3D};
use crate::media::{self, RgbaBuffer};
use crate::timeline::{
    AlphaMode, CameraSpec, FilmSpec, LightSpec, MeshObjectSpec, PbrMaterialSpec, PrimitiveKind,
    SdfNodeSpec, SdfOp, SdfShape,
};
use bytemuck::{Pod, Zeroable};
use std::collections::HashMap;
use std::path::PathBuf;
use wgpu::util::DeviceExt;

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

struct GpuPrimitiveMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
    default_material: PbrMaterialSpec,
    _base_tex: Option<wgpu::Texture>,
    tex_bg: Option<wgpu::BindGroup>,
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

pub(super) struct Scene3dTargets {
    width: u32,
    height: u32,
    _msaa_color_tex: Option<wgpu::Texture>,
    msaa_color_view: Option<wgpu::TextureView>,
    _color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    depth_buf: wgpu::Buffer,
    pub(super) out_buf: wgpu::Buffer,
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
    depth_resolve_bg: wgpu::BindGroup,
    sdf_bg: wgpu::BindGroup,
}

const MAX_SCENE3D_MESH_CACHE: usize = 128;

pub(super) struct Scene3dGpuState {
    msaa_samples: u32,
    mesh_pipeline: wgpu::RenderPipeline,
    blend_pipeline: wgpu::RenderPipeline,
    mesh_bgl: wgpu::BindGroupLayout,
    tex_bgl: wgpu::BindGroupLayout,
    linear_sampler: wgpu::Sampler,
    _white_tex: wgpu::Texture,
    white_tex_bg: wgpu::BindGroup,
    depth_resolve_pipeline: wgpu::ComputePipeline,
    depth_resolve_bgl: wgpu::BindGroupLayout,
    sdf_pipeline: wgpu::ComputePipeline,
    sdf_bgl: wgpu::BindGroupLayout,
    mesh_cache: HashMap<Scene3dAssetKey, Vec<GpuPrimitiveMesh>>,
    pub(super) rt_cache: Option<Scene3dTargets>,
}


impl Scene3dGpuState {
    #[cfg(test)]
    pub(super) fn mesh_cache_len(&self) -> usize {
        self.mesh_cache.len()
    }

    pub(super) fn out_buf(&self) -> &wgpu::Buffer {
        &self
            .rt_cache
            .as_ref()
            .expect("scene3d rt_cache initialized")
            .out_buf
    }

    fn ensure_asset(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: &Scene3dAssetKey,
        prim_kind: Option<PrimitiveKind>,
    ) -> Result<(), String> {
        if self.mesh_cache.contains_key(key) {
            return Ok(());
        }
        if self.mesh_cache.len() >= MAX_SCENE3D_MESH_CACHE {
            self.mesh_cache.clear();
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
            let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scene3d-cached-vb"),
                contents: bytemuck::cast_slice(&m.vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scene3d-cached-ib"),
                contents: bytemuck::cast_slice(&m.indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            let (base_tex, tex_bg) = if let Some(ref rgba) = m.base_color_texture {
                if rgba.width > 0 && rgba.height > 0 {
                    let tex = upload_srgb_texture(device, queue, rgba.width, rgba.height, &rgba.data);
                    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                    let bg = create_scene3d_tex_bg(device, &self.tex_bgl, &view, &self.linear_sampler);
                    (Some(tex), Some(bg))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
            gpu_prims.push(GpuPrimitiveMesh {
                vb,
                ib,
                index_count: m.indices.len() as u32,
                default_material: m.material,
                _base_tex: base_tex,
                tex_bg,
            });
        }
        self.mesh_cache.insert(key.clone(), gpu_prims);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_targets(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        out_bytes: u64,
        need_mats: usize,
        need_lights: usize,
        need_insts: usize,
        need_sdfs: usize,
    ) {
        let recreate_rt = self
            .rt_cache
            .as_ref()
            .is_none_or(|rt| rt.width != width || rt.height != height);

        if recreate_rt {
            let (msaa_color_tex, msaa_color_view) = if self.msaa_samples > 1 {
                let t = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("scene3d-mesh-color-msaa"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: self.msaa_samples,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                let v = t.create_view(&wgpu::TextureViewDescriptor::default());
                (Some(t), Some(v))
            } else {
                (None, None)
            };

            let color_tex = device.create_texture(&wgpu::TextureDescriptor {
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

            let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("scene3d-mesh-depth"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: self.msaa_samples,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let depth_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-depth-resolved"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });

            let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-out"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let rb_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-readback"),
                size: out_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let u_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-u"),
                size: std::mem::size_of::<Scene3DUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let mats_cap = need_mats.max(64).next_power_of_two();
            let lights_cap = need_lights.max(16).next_power_of_two();
            let inst_cap = need_insts.max(64).next_power_of_two();
            let sdf_cap = need_sdfs.max(32).next_power_of_two();

            let mats_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-mats"),
                size: (mats_cap * std::mem::size_of::<PbrMaterialGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let lights_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-lights"),
                size: (lights_cap * std::mem::size_of::<LightGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-insts"),
                size: (inst_cap * std::mem::size_of::<InstanceGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let sdf_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-sdfs"),
                size: (sdf_cap * std::mem::size_of::<SdfNodeGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let mesh_bg = create_scene3d_mesh_bg(
                device,
                &self.mesh_bgl,
                &u_buf,
                &mats_buf,
                &lights_buf,
                &inst_buf,
            );
            let depth_resolve_bg = create_depth_resolve_bg(
                device,
                &self.depth_resolve_bgl,
                &u_buf,
                &depth_view,
                &depth_buf,
            );
            let sdf_bg = create_scene3d_sdf_bg(
                device,
                &self.sdf_bgl,
                &u_buf,
                &color_view,
                &depth_buf,
                &sdf_buf,
                &lights_buf,
                &out_buf,
            );

            self.rt_cache = Some(Scene3dTargets {
                width,
                height,
                _msaa_color_tex: msaa_color_tex,
                msaa_color_view,
                _color_tex: color_tex,
                color_view,
                _depth_tex: depth_tex,
                depth_view,
                depth_buf,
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
                depth_resolve_bg,
                sdf_bg,
            });
            return;
        }

        let rt = self
            .rt_cache
            .as_mut()
            .expect("rt_cache present");
        let mut rebuild_mesh_bg = false;
        let mut rebuild_sdf_bg = false;

        if need_mats > rt.mats_cap {
            rt.mats_cap = need_mats.next_power_of_two();
            rt.mats_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-mats"),
                size: (rt.mats_cap * std::mem::size_of::<PbrMaterialGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            rebuild_mesh_bg = true;
        }
        if need_lights > rt.lights_cap {
            rt.lights_cap = need_lights.next_power_of_two();
            rt.lights_buf = device.create_buffer(&wgpu::BufferDescriptor {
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
            rt.inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-insts"),
                size: (rt.inst_cap * std::mem::size_of::<InstanceGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            rebuild_mesh_bg = true;
        }
        if need_sdfs > rt.sdf_cap {
            rt.sdf_cap = need_sdfs.next_power_of_two();
            rt.sdf_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene3d-sdfs"),
                size: (rt.sdf_cap * std::mem::size_of::<SdfNodeGpu>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            rebuild_sdf_bg = true;
        }

        if rebuild_mesh_bg {
            rt.mesh_bg = create_scene3d_mesh_bg(
                device,
                &self.mesh_bgl,
                &rt.u_buf,
                &rt.mats_buf,
                &rt.lights_buf,
                &rt.inst_buf,
            );
        }
        if rebuild_sdf_bg {
            rt.sdf_bg = create_scene3d_sdf_bg(
                device,
                &self.sdf_bgl,
                &rt.u_buf,
                &rt.color_view,
                &rt.depth_buf,
                &rt.sdf_buf,
                &rt.lights_buf,
                &rt.out_buf,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_passes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        adapter_limits: &wgpu::Limits,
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
        let max_dim = adapter_limits.max_texture_dimension_2d;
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
        if out_bytes > adapter_limits.max_buffer_size
            || out_bytes > adapter_limits.max_storage_buffer_binding_size as u64
        {
            return Err(format!(
                "Scene3D layer {}x{} exceeds GPU storage buffer limits",
                width, height
            ));
        }

        // Upload each static glTF/primitive asset to GPU once, then transform per-frame on GPU!
        let mut opaque_items: Vec<(Scene3dAssetKey, usize, u32)> = Vec::new();
        let mut blend_items: Vec<(Scene3dAssetKey, usize, u32)> = Vec::new();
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

            self.ensure_asset(device, queue, &key, prim_kind)?;

            if let Some(prims) = self.mesh_cache.get(&key) {
                for (prim_idx, pm) in prims.iter().enumerate() {
                    // Per-field override for glTF so overriding only e.g. roughness preserves glTF base_color/alpha_mode.
                    let mat = if is_gltf {
                        let mut m = pm.default_material.clone();
                        if obj.material.base_color != def_mat.base_color {
                            m.base_color = obj.material.base_color;
                        }
                        if (obj.material.metallic - def_mat.metallic).abs() > 1e-5 {
                            m.metallic = obj.material.metallic;
                        }
                        if (obj.material.roughness - def_mat.roughness).abs() > 1e-5 {
                            m.roughness = obj.material.roughness;
                        }
                        if obj.material.emissive != def_mat.emissive {
                            m.emissive = obj.material.emissive;
                        }
                        if obj.material.alpha_mode != def_mat.alpha_mode {
                            m.alpha_mode = obj.material.alpha_mode;
                        }
                        if (obj.material.alpha_cutoff - def_mat.alpha_cutoff).abs() > 1e-5 {
                            m.alpha_cutoff = obj.material.alpha_cutoff;
                        }
                        m
                    } else {
                        obj.material.clone()
                    };
                    let alpha_mode_code = match mat.alpha_mode {
                        AlphaMode::Opaque => 0.0,
                        AlphaMode::Mask => 1.0,
                        AlphaMode::Blend => 2.0,
                    };
                    let mat_idx = gpu_mats.len() as u32;
                    gpu_mats.push(PbrMaterialGpu {
                        base_color: mat.base_color,
                        params: [mat.metallic, mat.roughness, alpha_mode_code, mat.alpha_cutoff],
                        emissive: [mat.emissive[0], mat.emissive[1], mat.emissive[2], 0.0],
                    });
                    let inst_idx = gpu_instances.len() as u32;
                    gpu_instances.push(InstanceGpu {
                        model: obj_mat,
                        normal_mat,
                        mat_idx,
                        _pad: [0; 3],
                    });
                    if mat.alpha_mode == AlphaMode::Blend {
                        blend_items.push((key.clone(), prim_idx, inst_idx));
                    } else {
                        opaque_items.push((key.clone(), prim_idx, inst_idx));
                    }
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

        self.ensure_targets(device, 
            width,
            height,
            out_bytes,
            gpu_mats.len(),
            gpu_lights.len(),
            gpu_instances.len(),
            sdf_slice.len(),
        );

        let rt = self
            .rt_cache
            .as_ref()
            .expect("rt_cache initialized");

        queue
            .write_buffer(&rt.u_buf, 0, bytemuck::bytes_of(&scene_u));
        queue
            .write_buffer(&rt.mats_buf, 0, bytemuck::cast_slice(&gpu_mats));
        queue
            .write_buffer(&rt.lights_buf, 0, bytemuck::cast_slice(&gpu_lights));
        queue
            .write_buffer(&rt.inst_buf, 0, bytemuck::cast_slice(&gpu_instances));
        queue
            .write_buffer(&rt.sdf_buf, 0, bytemuck::cast_slice(sdf_slice));

        {
            let (color_attach_view, resolve_target) = if let Some(ref mv) = rt.msaa_color_view {
                (mv, Some(&rt.color_view))
            } else {
                (&rt.color_view, None)
            };
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene3d-mesh-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_attach_view,
                    resolve_target,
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

            if !opaque_items.is_empty() {
                rp.set_pipeline(&self.mesh_pipeline);
                rp.set_bind_group(0, &rt.mesh_bg, &[]);
                for (key, prim_idx, inst_idx) in &opaque_items {
                    let pm = &self.mesh_cache[key][*prim_idx];
                    rp.set_bind_group(1, pm.tex_bg.as_ref().unwrap_or(&self.white_tex_bg), &[]);
                    rp.set_vertex_buffer(0, pm.vb.slice(..));
                    rp.set_index_buffer(pm.ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..pm.index_count, 0, *inst_idx..(*inst_idx + 1));
                }
            }
            if !blend_items.is_empty() {
                rp.set_pipeline(&self.blend_pipeline);
                rp.set_bind_group(0, &rt.mesh_bg, &[]);
                for (key, prim_idx, inst_idx) in &blend_items {
                    let pm = &self.mesh_cache[key][*prim_idx];
                    rp.set_bind_group(1, pm.tex_bg.as_ref().unwrap_or(&self.white_tex_bg), &[]);
                    rp.set_vertex_buffer(0, pm.vb.slice(..));
                    rp.set_index_buffer(pm.ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..pm.index_count, 0, *inst_idx..(*inst_idx + 1));
                }
            }
        }

        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scene3d-depth-resolve-pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.depth_resolve_pipeline);
            cp.set_bind_group(0, &rt.depth_resolve_bg, &[]);
            cp.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
        }

        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scene3d-sdf-pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.sdf_pipeline);
            cp.set_bind_group(0, &rt.sdf_bg, &[]);
            cp.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
        }

        Ok(out_bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_layer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        adapter_limits: &wgpu::Limits,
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
        let mut enc = device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("scene3d-enc"),
            });
        let out_bytes = self.encode_passes(
            device,
            queue,
            adapter_limits,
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
            .rt_cache
            .as_ref()
            .expect("rt_cache initialized");
        enc.copy_buffer_to_buffer(&rt.out_buf, 0, &rt.rb_buf, 0, out_bytes);
        queue.submit(Some(enc.finish()));

        let slice = rt.rb_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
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
}

fn upload_srgb_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> wgpu::Texture {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("scene3d-base-color-tex"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    tex
}

fn create_scene3d_tex_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    tex_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("scene3d-tex-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(tex_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn create_depth_resolve_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    u_buf: &wgpu::Buffer,
    depth_view: &wgpu::TextureView,
    depth_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("scene3d-depth-resolve-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: u_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: depth_buf.as_entire_binding(),
            },
        ],
    })
}

pub(super) fn create_scene3d_pipelines(
    adapter: &wgpu::Adapter,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Scene3dGpuState {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("oxidereel-scene3d"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../scene3d.wgsl").into()),
    });

    let force_1x = std::env::var("OXIDEREEL_3D_MSAA")
        .ok()
        .is_some_and(|v| v.trim() == "1");
    let color_msaa = adapter
        .get_texture_format_features(wgpu::TextureFormat::Rgba16Float)
        .flags
        .contains(
            wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4
                | wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE,
        );
    let depth_msaa = adapter
        .get_texture_format_features(wgpu::TextureFormat::Depth32Float)
        .flags
        .contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4);
    let msaa_samples = if !force_1x && color_msaa && depth_msaa {
        4
    } else {
        1
    };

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

    let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("scene3d-tex-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });

    let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("scene3d-linear-sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Nearest,
        ..Default::default()
    });
    let white_tex = upload_srgb_texture(device, queue, 1, 1, &[255, 255, 255, 255]);
    let white_view = white_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let white_tex_bg = create_scene3d_tex_bg(device, &tex_bgl, &white_view, &linear_sampler);

    let mesh_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("scene3d-mesh-pl"),
        bind_group_layouts: &[&mesh_bgl, &tex_bgl],
        push_constant_ranges: &[],
    });

    let vertex_buffers = [wgpu::VertexBufferLayout {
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
    }];

    let multisample = wgpu::MultisampleState {
        count: msaa_samples,
        mask: !0,
        alpha_to_coverage_enabled: false,
    };

    let mesh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("scene3d-mesh-pipeline"),
        layout: Some(&mesh_pl),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_mesh"),
            compilation_options: Default::default(),
            buffers: &vertex_buffers,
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
        multisample,
        multiview: None,
        cache: None,
    });

    let blend_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("scene3d-blend-pipeline"),
        layout: Some(&mesh_pl),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_mesh"),
            compilation_options: Default::default(),
            buffers: &vertex_buffers,
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_mesh"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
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
            depth_write_enabled: false,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample,
        multiview: None,
        cache: None,
    });

    let depth_resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("scene3d-depth-resolve-bgl"),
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
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: msaa_samples > 1,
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
        ],
    });
    let depth_resolve_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("scene3d-depth-resolve-pl"),
        bind_group_layouts: &[&depth_resolve_bgl],
        push_constant_ranges: &[],
    });
    let depth_resolve_pipeline =
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("scene3d-depth-resolve-pipeline"),
            layout: Some(&depth_resolve_pl),
            module: &shader,
            entry_point: Some(if msaa_samples > 1 {
                "cs_resolve_depth_msaa4"
            } else {
                "cs_resolve_depth_1x"
            }),
            compilation_options: Default::default(),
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
        msaa_samples,
        mesh_pipeline,
        blend_pipeline,
        mesh_bgl,
        tex_bgl,
        linear_sampler,
        _white_tex: white_tex,
        white_tex_bg,
        depth_resolve_pipeline,
        depth_resolve_bgl,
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
    depth_buf: &wgpu::Buffer,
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
                resource: depth_buf.as_entire_binding(),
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

