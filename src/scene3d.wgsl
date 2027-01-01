// OxideReel Hybrid 3D Mesh + Sparse SDF Raymarching + Cook-Torrance PBR Shader (WGSL)
// Pass 1 (vs_mesh / fs_mesh): Renders triangle meshes with Depth32Float hardware occlusion.
// Pass 2 (cs_sdf_merge): Raymarches sparse SDF nodes bounded by mesh depth, shades with PBR,
// and packs straight sRGB RGBA8 into out_rgba for Stage B compositing.

struct Scene3DUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    bg_color: vec4<f32>,
    viewport: vec4<f32>, // x=width, y=height, z=sdf_count, w=light_count
};

struct PbrMaterialGpu {
    base_color: vec4<f32>,
    params: vec4<f32>,   // x=metallic, y=roughness, z=alpha_mode (0=Opaque,1=Mask,2=Blend), w=alpha_cutoff
    emissive: vec4<f32>, // xyz=emissive, w=unused
};

struct LightGpu {
    pos_or_dir: vec4<f32>,      // xyz=direction or position, w=0.0 (dir) / 1.0 (point)
    color_intensity: vec4<f32>, // rgb=color, w=intensity
};

struct SdfNodeGpu {
    pos_shape: vec4<f32>,    // xyz=center, w=shape (0=Sphere, 1=Box, 2=Torus, 3=Capsule)
    size_op: vec4<f32>,      // xyz=size, w=op (0=Union, 1=SmoothUnion, 2=Subtract, 3=Intersect)
    extra: vec4<f32>,        // x=smooth_k
    base_color: vec4<f32>,
    pbr_params: vec4<f32>,   // x=metallic, y=roughness
    emissive: vec4<f32>,     // xyz=emissive
};

const PI: f32 = 3.14159265359;

// ---------------------------------------------------------------------------
// Shared Cook-Torrance PBR Lighting
// ---------------------------------------------------------------------------

fn distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = (n_dot_h * n_dot_h * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 1e-5);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-5);
}

fn geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(n_dot_v, roughness) * geometry_schlick_ggx(n_dot_l, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn eval_pbr_light(
    world_pos: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    f0: vec3<f32>,
    n_dot_v: f32,
    lt: LightGpu,
) -> vec3<f32> {
    var l = vec3<f32>(0.0, 1.0, 0.0);
    var atten = 1.0;
    if (lt.pos_or_dir.w > 0.5) {
        let delta = lt.pos_or_dir.xyz - world_pos;
        let dist_sq = max(dot(delta, delta), 0.01);
        l = normalize(delta);
        atten = 1.0 / (1.0 + 0.09 * sqrt(dist_sq) + 0.032 * dist_sq);
    } else {
        l = normalize(-lt.pos_or_dir.xyz);
    }
    let h = normalize(v + l);
    let n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let n_dot_h = max(dot(n, h), 0.0);
    let h_dot_v = max(dot(h, v), 0.0);

    let ndf = distribution_ggx(n_dot_h, roughness);
    let g = geometry_smith(n_dot_v, n_dot_l, roughness);
    let f = fresnel_schlick(h_dot_v, f0);

    let spec = (ndf * g * f) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let radiance = lt.color_intensity.rgb * lt.color_intensity.w * atten;
    return (kd * albedo / PI + spec) * radiance * n_dot_l;
}

fn eval_pbr_ambient(n: vec3<f32>, albedo: vec3<f32>, metallic: f32, emissive: vec3<f32>) -> vec3<f32> {
    let hemi = 0.5 + 0.5 * n.y;
    let ambient = mix(vec3<f32>(0.04, 0.05, 0.07), vec3<f32>(0.16, 0.19, 0.24), hemi) * albedo * (1.0 - 0.5 * metallic);
    return ambient + emissive;
}

// ---------------------------------------------------------------------------
// Pass 1: Triangle Mesh Vertex & Fragment Shaders
// ---------------------------------------------------------------------------

@group(0) @binding(0) var<uniform> mesh_scene: Scene3DUniforms;
@group(0) @binding(1) var<storage, read> mesh_materials: array<PbrMaterialGpu>;
@group(0) @binding(2) var<storage, read> mesh_lights: array<LightGpu>;

struct InstanceGpu {
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    mat_idx: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(3) var<storage, read> mesh_instances: array<InstanceGpu>;
@group(1) @binding(0) var base_color_tex: texture_2d<f32>;
@group(1) @binding(1) var base_color_sampler: sampler;

struct MeshVertIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct MeshVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) mat_idx: u32,
};

@vertex
fn vs_mesh(vin: MeshVertIn, @builtin(instance_index) inst: u32) -> MeshVertOut {
    let inst_data = mesh_instances[inst];
    let wp = inst_data.model * vec4<f32>(vin.position, 1.0);
    let nmat = mat3x3<f32>(
        inst_data.normal_mat[0].xyz,
        inst_data.normal_mat[1].xyz,
        inst_data.normal_mat[2].xyz,
    );
    let wn = nmat * vin.normal;
    let wn_len = length(wn);
    var out: MeshVertOut;
    out.clip_pos = mesh_scene.view_proj * wp;
    out.world_pos = wp.xyz;
    out.world_normal = select(vec3<f32>(0.0, 1.0, 0.0), wn / wn_len, wn_len > 1e-7);
    out.uv = vin.uv;
    out.mat_idx = inst_data.mat_idx;
    return out;
}

@fragment
fn fs_mesh(fin: MeshVertOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let mat = mesh_materials[fin.mat_idx];
    let tex_col = textureSample(base_color_tex, base_color_sampler, fin.uv);
    let base_rgba = mat.base_color * tex_col;
    let alpha_mode = i32(round(mat.params.z));
    let alpha_cutoff = mat.params.w;
    if (alpha_mode == 1 && base_rgba.a < alpha_cutoff) {
        discard;
    }

    let light_count = u32(mesh_scene.viewport.w);
    let raw_n = normalize(fin.world_normal);
    let n = select(-raw_n, raw_n, is_front);
    let v = normalize(mesh_scene.cam_pos.xyz - fin.world_pos);
    let albedo = base_rgba.rgb;
    let met = clamp(mat.params.x, 0.0, 1.0);
    let rough = clamp(mat.params.y, 0.04, 1.0);
    let f0 = mix(vec3<f32>(0.04), albedo, met);
    let n_dot_v = max(dot(n, v), 1e-4);

    var lit = eval_pbr_ambient(n, albedo, met, mat.emissive.rgb);
    for (var i = 0u; i < light_count; i = i + 1u) {
        lit += eval_pbr_light(
            fin.world_pos,
            n,
            v,
            albedo,
            met,
            rough,
            f0,
            n_dot_v,
            mesh_lights[i],
        );
    }
    let out_alpha = select(base_rgba.a, 1.0, alpha_mode == 0);
    return vec4<f32>(lit, out_alpha);
}

// ---------------------------------------------------------------------------
// Depth Resolve Passes (4x MSAA or 1x -> linear f32 depth buffer for SDF pass)
// ---------------------------------------------------------------------------

@group(0) @binding(0) var<uniform> dr_scene: Scene3DUniforms;
@group(0) @binding(1) var dr_depth_1x: texture_depth_2d;
@group(0) @binding(2) var<storage, read_write> dr_depth_out: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_resolve_depth_1x(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(dr_scene.viewport.x);
    let h = u32(dr_scene.viewport.y);
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    dr_depth_out[gid.y * w + gid.x] = textureLoad(dr_depth_1x, coord, 0);
}

@group(0) @binding(0) var<uniform> dr4_scene: Scene3DUniforms;
@group(0) @binding(1) var dr_depth_msaa4: texture_depth_multisampled_2d;
@group(0) @binding(2) var<storage, read_write> dr4_depth_out: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn cs_resolve_depth_msaa4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(dr4_scene.viewport.x);
    let h = u32(dr4_scene.viewport.y);
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let d0 = textureLoad(dr_depth_msaa4, coord, 0);
    let d1 = textureLoad(dr_depth_msaa4, coord, 1);
    let d2 = textureLoad(dr_depth_msaa4, coord, 2);
    let d3 = textureLoad(dr_depth_msaa4, coord, 3);
    dr4_depth_out[gid.y * w + gid.x] = min(min(d0, d1), min(d2, d3));
}

// ---------------------------------------------------------------------------
// Pass 2: Sparse SDF Raymarching + Depth-Bounded Hybrid Merge
// ---------------------------------------------------------------------------

@group(0) @binding(0) var<uniform> sdf_scene: Scene3DUniforms;
@group(0) @binding(1) var mesh_color_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> mesh_depth_buf: array<f32>;
@group(0) @binding(3) var<storage, read> sdf_nodes: array<SdfNodeGpu>;
@group(0) @binding(4) var<storage, read> sdf_lights: array<LightGpu>;
@group(0) @binding(5) var<storage, read_write> out_rgba: array<u32>;

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let c = max(x, vec3<f32>(0.0));
    let a = 2.51;
    let b = 0.03;
    let c_k = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((c * (a * c + b)) / (c * (c_k * c + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sd_box(p: vec3<f32>, b: vec3<f32>) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn sd_torus(p: vec3<f32>, t: vec2<f32>) -> f32 {
    let q = vec2<f32>(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

fn sd_capsule(p: vec3<f32>, h: f32, r: f32) -> f32 {
    var q = p;
    q.y -= clamp(q.y, -h, h);
    return length(q) - r;
}

fn eval_single_sdf(p: vec3<f32>, node: SdfNodeGpu) -> f32 {
    let lp = p - node.pos_shape.xyz;
    let shape = i32(round(node.pos_shape.w));
    let sz = max(node.size_op.xyz, vec3<f32>(1e-4));
    if (shape == 1) {
        return sd_box(lp, sz);
    } else if (shape == 2) {
        return sd_torus(lp, vec2<f32>(sz.x, sz.y));
    } else if (shape == 3) {
        return sd_capsule(lp, sz.y, sz.x);
    }
    return length(lp) - sz.x;
}

struct SdfHit {
    dist: f32,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    emissive: vec3<f32>,
};

fn eval_sdf_scene(p: vec3<f32>, count: u32) -> SdfHit {
    var acc = SdfHit(
        1e5,
        vec3<f32>(0.8, 0.85, 0.9),
        0.0,
        0.45,
        vec3<f32>(0.0),
    );
    for (var i = 0u; i < count; i = i + 1u) {
        let node = sdf_nodes[i];
        let d = eval_single_sdf(p, node);
        let op = i32(round(node.size_op.w));
        let k = max(node.extra.x, 1e-4);

        if (i == 0u) {
            acc.dist = d;
            acc.albedo = node.base_color.rgb;
            acc.metallic = node.pbr_params.x;
            acc.roughness = node.pbr_params.y;
            acc.emissive = node.emissive.rgb;
        } else if (op == 1) {
            // SmoothUnion
            let h = clamp(0.5 + 0.5 * (d - acc.dist) / k, 0.0, 1.0);
            acc.dist = mix(d, acc.dist, h) - k * h * (1.0 - h);
            acc.albedo = mix(node.base_color.rgb, acc.albedo, h);
            acc.metallic = mix(node.pbr_params.x, acc.metallic, h);
            acc.roughness = mix(node.pbr_params.y, acc.roughness, h);
            acc.emissive = mix(node.emissive.rgb, acc.emissive, h);
        } else if (op == 2) {
            // Subtract (acc - d)
            if (-d > acc.dist) {
                acc.dist = -d;
                acc.albedo = node.base_color.rgb;
                acc.metallic = node.pbr_params.x;
                acc.roughness = node.pbr_params.y;
                acc.emissive = node.emissive.rgb;
            }
        } else if (op == 3) {
            // Intersect
            if (d > acc.dist) {
                acc.dist = d;
                acc.albedo = node.base_color.rgb;
                acc.metallic = node.pbr_params.x;
                acc.roughness = node.pbr_params.y;
                acc.emissive = node.emissive.rgb;
            }
        } else {
            // Hard Union
            if (d < acc.dist) {
                acc.dist = d;
                acc.albedo = node.base_color.rgb;
                acc.metallic = node.pbr_params.x;
                acc.roughness = node.pbr_params.y;
                acc.emissive = node.emissive.rgb;
            }
        }
    }
    return acc;
}

fn calc_sdf_normal(p: vec3<f32>, count: u32) -> vec3<f32> {
    let e = 0.0015;
    let dx = eval_sdf_scene(p + vec3<f32>(e, 0.0, 0.0), count).dist - eval_sdf_scene(p - vec3<f32>(e, 0.0, 0.0), count).dist;
    let dy = eval_sdf_scene(p + vec3<f32>(0.0, e, 0.0), count).dist - eval_sdf_scene(p - vec3<f32>(0.0, e, 0.0), count).dist;
    let dz = eval_sdf_scene(p + vec3<f32>(0.0, 0.0, e), count).dist - eval_sdf_scene(p - vec3<f32>(0.0, 0.0, e), count).dist;
    return normalize(vec3<f32>(dx, dy, dz));
}

@compute @workgroup_size(16, 16, 1)
fn cs_sdf_merge(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(sdf_scene.viewport.x);
    let h = u32(sdf_scene.viewport.y);
    if (gid.x >= w || gid.y >= h) {
        return;
    }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let mesh_col = textureLoad(mesh_color_tex, coord, 0);
    let ndc_depth = mesh_depth_buf[gid.y * w + gid.x];

    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) / vec2<f32>(f32(w), f32(h));
    let ndc_xy = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let near_h = sdf_scene.inv_view_proj * vec4<f32>(ndc_xy, 0.0, 1.0);
    let far_h = sdf_scene.inv_view_proj * vec4<f32>(ndc_xy, 1.0, 1.0);
    let near_p = near_h.xyz / max(abs(near_h.w), 1e-6) * sign(near_h.w);
    let far_p = far_h.xyz / max(abs(far_h.w), 1e-6) * sign(far_h.w);
    let ro = sdf_scene.cam_pos.xyz;
    let rd = normalize(far_p - near_p);

    var max_t = 250.0;
    let has_mesh_hit = ndc_depth < 0.99995;
    if (has_mesh_hit) {
        let hit_h = sdf_scene.inv_view_proj * vec4<f32>(ndc_xy, ndc_depth, 1.0);
        let hit_p = hit_h.xyz / max(abs(hit_h.w), 1e-6) * sign(hit_h.w);
        max_t = length(hit_p - ro);
    }

    var final_lin = sdf_scene.bg_color;
    if (has_mesh_hit) {
        final_lin = vec4<f32>(
            mix(final_lin.rgb * final_lin.a, mesh_col.rgb, mesh_col.a),
            max(final_lin.a, mesh_col.a),
        );
        if (final_lin.a > 1e-5 && mesh_col.a < 1.0 && sdf_scene.bg_color.a > 0.0) {
            final_lin = vec4<f32>(
                mix(sdf_scene.bg_color.rgb, mesh_col.rgb, mesh_col.a),
                max(sdf_scene.bg_color.a, mesh_col.a),
            );
        } else if (sdf_scene.bg_color.a <= 0.0) {
            final_lin = mesh_col;
        }
    }

    let sdf_count = u32(sdf_scene.viewport.z);
    if (sdf_count > 0u) {
        var t = 0.05;
        var hit = false;
        var hit_res = SdfHit(1e5, vec3<f32>(0.0), 0.0, 0.45, vec3<f32>(0.0));
        for (var step = 0; step < 96; step = step + 1) {
            if (t >= max_t) {
                break;
            }
            let p = ro + rd * t;
            let res = eval_sdf_scene(p, sdf_count);
            if (res.dist < 0.0012) {
                hit = true;
                hit_res = res;
                break;
            }
            t += max(res.dist * 0.85, 0.002);
        }

        if (hit && t < max_t) {
            let p = ro + rd * t;
            let n = normalize(calc_sdf_normal(p, sdf_count));
            let v = normalize(ro - p);
            let met = clamp(hit_res.metallic, 0.0, 1.0);
            let rough = clamp(hit_res.roughness, 0.04, 1.0);
            let f0 = mix(vec3<f32>(0.04), hit_res.albedo, met);
            let n_dot_v = max(dot(n, v), 1e-4);
            let light_count = u32(sdf_scene.viewport.w);

            var sdf_lit = eval_pbr_ambient(n, hit_res.albedo, met, hit_res.emissive);
            for (var i = 0u; i < light_count; i = i + 1u) {
                sdf_lit += eval_pbr_light(
                    p,
                    n,
                    v,
                    hit_res.albedo,
                    met,
                    rough,
                    f0,
                    n_dot_v,
                    sdf_lights[i],
                );
            }
            final_lin = vec4<f32>(sdf_lit, 1.0);
        }
    }

    // ACES Filmic HDR tonemapping + sRGB gamma encoding for Stage B straight RGBA8 output
    let mapped = aces_tonemap(final_lin.rgb);
    let srgb = pow(mapped, vec3<f32>(1.0 / 2.2));
    let r = u32(round(srgb.r * 255.0));
    let g = u32(round(srgb.g * 255.0));
    let b = u32(round(srgb.b * 255.0));
    let a = u32(round(clamp(final_lin.a, 0.0, 1.0) * 255.0));
    out_rgba[gid.y * w + gid.x] = r | (g << 8u) | (b << 16u) | (a << 24u);
}
