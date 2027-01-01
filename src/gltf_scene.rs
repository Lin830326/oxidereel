//! Pure-Rust glTF 2.0 / GLB loader, procedural 3D primitives, and PBR/SDF scene math.

use crate::media::{self, RgbaBuffer};
use crate::timeline::{AlphaMode, CameraSpec, PbrMaterialSpec, PrimitiveKind};
use bytemuck::{Pod, Zeroable};
use std::collections::HashMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// Column-major 4x4 matrix matching WGSL `mat4x4<f32>`.
pub type Mat4 = [[f32; 4]; 4];

/// GPU-ready 3D vertex with position, normal, and UV coordinates (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct Vertex3D {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

const _: () = assert!(std::mem::size_of::<Vertex3D>() == 32);

/// Indexed 3D triangle mesh paired with a PBR material specification and optional baseColorTexture.
#[derive(Debug, Clone)]
pub struct MeshData {
    pub vertices: Vec<Vertex3D>,
    pub indices: Vec<u32>,
    pub material: PbrMaterialSpec,
    pub base_color_texture: Option<Arc<RgbaBuffer>>,
}

// ---------------------------------------------------------------------------
// 4x4 Column-Major Matrix & Camera Math Helpers
// ---------------------------------------------------------------------------

#[inline]
pub fn mat4_identity() -> Mat4 {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

#[inline]
pub fn mat4_mul(a: Mat4, b: Mat4) -> Mat4 {
    let mut out = [[0.0f32; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            out[col][row] = a[0][row] * b[col][0]
                + a[1][row] * b[col][1]
                + a[2][row] * b[col][2]
                + a[3][row] * b[col][3];
        }
    }
    out
}

/// Build a column-major TRS matrix from `translation`, `[x, y, z, w]` quaternion, and `scale`.
pub fn trs_to_mat4(translation: [f32; 3], rotation_quat: [f32; 4], scale: [f32; 3]) -> Mat4 {
    let [qx, qy, qz, qw] = rotation_quat;
    let norm = (qx * qx + qy * qy + qz * qz + qw * qw).sqrt();
    let (x, y, z, w) = if norm > 1e-6 {
        (qx / norm, qy / norm, qz / norm, qw / norm)
    } else {
        (0.0, 0.0, 0.0, 1.0)
    };

    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;

    let r00 = 1.0 - 2.0 * (yy + zz);
    let r01 = 2.0 * (xy - wz);
    let r02 = 2.0 * (xz + wy);

    let r10 = 2.0 * (xy + wz);
    let r11 = 1.0 - 2.0 * (xx + zz);
    let r12 = 2.0 * (yz - wx);

    let r20 = 2.0 * (xz - wy);
    let r21 = 2.0 * (yz + wx);
    let r22 = 1.0 - 2.0 * (xx + yy);

    [
        [r00 * scale[0], r10 * scale[0], r20 * scale[0], 0.0],
        [r01 * scale[1], r11 * scale[1], r21 * scale[1], 0.0],
        [r02 * scale[2], r12 * scale[2], r22 * scale[2], 0.0],
        [translation[0], translation[1], translation[2], 1.0],
    ]
}

/// Build a column-major TRS matrix from `translation`, Euler XYZ angles in degrees, and `scale`.
pub fn euler_trs_to_mat4(translation: [f32; 3], rotation_deg: [f32; 3], scale: [f32; 3]) -> Mat4 {
    let (sx, cx) = (rotation_deg[0].to_radians() * 0.5).sin_cos();
    let (sy, cy) = (rotation_deg[1].to_radians() * 0.5).sin_cos();
    let (sz, cz) = (rotation_deg[2].to_radians() * 0.5).sin_cos();

    // Intrinsic ZYX / extrinsic XYZ quaternion composition.
    let qx = sx * cy * cz - cx * sy * sz;
    let qy = cx * sy * cz + sx * cy * sz;
    let qz = cx * cy * sz - sx * sy * cz;
    let qw = cx * cy * cz + sx * sy * sz;
    trs_to_mat4(translation, [qx, qy, qz, qw], scale)
}

/// Right-handed perspective projection mapping depth to `[0.0, 1.0]` for `wgpu`.
pub fn perspective_rh(fov_y_rad: f32, aspect: f32, z_near: f32, z_far: f32) -> Mat4 {
    let f = 1.0 / (fov_y_rad.max(1e-3) * 0.5).tan();
    let asp = aspect.max(1e-4);
    let nf = 1.0 / (z_near - z_far);
    [
        [f / asp, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, z_far * nf, -1.0],
        [0.0, 0.0, z_near * z_far * nf, 0.0],
    ]
}

/// Right-handed look-at view matrix.
pub fn look_at_rh(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> Mat4 {
    let f = normalize3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
    let up_n = normalize3(up);
    let mut s = cross3(f, up_n);
    if len3(s) < 1e-6 {
        s = cross3(f, [0.0, 0.0, 1.0]);
    }
    s = normalize3(s);
    let u = cross3(s, f);

    [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [
            -dot3(s, eye),
            -dot3(u, eye),
            dot3(f, eye),
            1.0,
        ],
    ]
}

/// Compute camera position on a sphere orbiting `center`.
pub fn orbit_camera_pos(
    center: [f32; 3],
    radius: f32,
    azimuth_deg: f32,
    elevation_deg: f32,
) -> [f32; 3] {
    let r = radius.max(1e-3);
    let az = azimuth_deg.to_radians();
    let el = elevation_deg.clamp(-89.5, 89.5).to_radians();
    let cos_el = el.cos();
    [
        center[0] + r * cos_el * az.sin(),
        center[1] + r * el.sin(),
        center[2] + r * cos_el * az.cos(),
    ]
}

/// Evaluate `(eye, target, fov_deg)` for a `CameraSpec` at `local_t` and `beat_pulse`.
pub fn evaluate_camera(
    cam: &CameraSpec,
    local_t: f32,
    beat_pulse: f32,
) -> ([f32; 3], [f32; 3], f32) {
    let fov_deg = cam.fov_deg.evaluate(local_t, beat_pulse).clamp(10.0, 150.0);
    if let Some(ref orbit) = cam.orbit {
        let radius = orbit.radius.evaluate(local_t, beat_pulse);
        let az = orbit.azimuth_deg.evaluate(local_t, beat_pulse);
        let el = orbit.elevation_deg.evaluate(local_t, beat_pulse);
        let eye = orbit_camera_pos(orbit.center, radius, az, el);
        (eye, orbit.center, fov_deg)
    } else {
        let eye = [
            cam.position[0].evaluate(local_t, beat_pulse),
            cam.position[1].evaluate(local_t, beat_pulse),
            cam.position[2].evaluate(local_t, beat_pulse),
        ];
        let target = [
            cam.target[0].evaluate(local_t, beat_pulse),
            cam.target[1].evaluate(local_t, beat_pulse),
            cam.target[2].evaluate(local_t, beat_pulse),
        ];
        (eye, target, fov_deg)
    }
}

#[inline]
pub fn transform_point(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
        m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
        m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
    ]
}

#[inline]
pub fn transform_normal(nmat: &[[f32; 3]; 3], n: [f32; 3]) -> [f32; 3] {
    normalize3([
        nmat[0][0] * n[0] + nmat[1][0] * n[1] + nmat[2][0] * n[2],
        nmat[0][1] * n[0] + nmat[1][1] * n[1] + nmat[2][1] * n[2],
        nmat[0][2] * n[0] + nmat[1][2] * n[1] + nmat[2][2] * n[2],
    ])
}

pub fn inverse_transpose_3x3(m: &Mat4) -> ([[f32; 3]; 3], f32) {
    let a = m[0][0];
    let b = m[1][0];
    let c = m[2][0];
    let d = m[0][1];
    let e = m[1][1];
    let f = m[2][1];
    let g = m[0][2];
    let h = m[1][2];
    let i = m[2][2];

    let c00 = e * i - f * h;
    let c01 = -(d * i - f * g);
    let c02 = d * h - e * g;
    let c10 = -(b * i - c * h);
    let c11 = a * i - c * g;
    let c12 = -(a * h - b * g);
    let c20 = b * f - c * e;
    let c21 = -(a * f - c * d);
    let c22 = a * e - b * d;

    let det = a * c00 + b * c01 + c * c02;
    if det.abs() < 1e-10 {
        return ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 1.0);
    }
    let inv = 1.0 / det;
    // Column-major inverse-transpose (cofactor matrix / det: col j holds [c0j, c1j, c2j]).
    (
        [
            [c00 * inv, c10 * inv, c20 * inv],
            [c01 * inv, c11 * inv, c21 * inv],
            [c02 * inv, c12 * inv, c22 * inv],
        ],
        det,
    )
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn len3(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = len3(v);
    if l > 1e-7 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

// ---------------------------------------------------------------------------
// Procedural 3D Primitives
// ---------------------------------------------------------------------------

/// Generate a procedural 3D primitive mesh with outward normals and UVs.
pub fn generate_primitive(kind: PrimitiveKind, material: PbrMaterialSpec) -> MeshData {
    match kind {
        PrimitiveKind::Box => make_box(material),
        PrimitiveKind::Sphere => make_sphere(32, 16, material),
        PrimitiveKind::Plane => make_plane(material),
        PrimitiveKind::Cylinder => make_cylinder(32, material),
        PrimitiveKind::Torus => make_torus(32, 16, 0.38, 0.14, material),
    }
}

pub fn make_box(material: PbrMaterialSpec) -> MeshData {
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        // +Z
        (
            [0.0, 0.0, 1.0],
            [
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
        ),
        // -Z
        (
            [0.0, 0.0, -1.0],
            [
                [0.5, -0.5, -0.5],
                [-0.5, -0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [0.5, 0.5, -0.5],
            ],
        ),
        // +X
        (
            [1.0, 0.0, 0.0],
            [
                [0.5, -0.5, 0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
            ],
        ),
        // -X
        (
            [-1.0, 0.0, 0.0],
            [
                [-0.5, -0.5, -0.5],
                [-0.5, -0.5, 0.5],
                [-0.5, 0.5, 0.5],
                [-0.5, 0.5, -0.5],
            ],
        ),
        // +Y
        (
            [0.0, 1.0, 0.0],
            [
                [-0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
            ],
        ),
        // -Y
        (
            [0.0, -1.0, 0.0],
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, -0.5, 0.5],
                [-0.5, -0.5, 0.5],
            ],
        ),
    ];
    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];

    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (normal, corners) in faces {
        let base = vertices.len() as u32;
        for i in 0..4 {
            vertices.push(Vertex3D {
                position: corners[i],
                normal,
                uv: uvs[i],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    MeshData {
        vertices,
        indices,
        material,
        base_color_texture: None,
    }
}

pub fn make_plane(material: PbrMaterialSpec) -> MeshData {
    let vertices = vec![
        Vertex3D {
            position: [-0.5, 0.0, 0.5],
            normal: [0.0, 1.0, 0.0],
            uv: [0.0, 1.0],
        },
        Vertex3D {
            position: [0.5, 0.0, 0.5],
            normal: [0.0, 1.0, 0.0],
            uv: [1.0, 1.0],
        },
        Vertex3D {
            position: [0.5, 0.0, -0.5],
            normal: [0.0, 1.0, 0.0],
            uv: [1.0, 0.0],
        },
        Vertex3D {
            position: [-0.5, 0.0, -0.5],
            normal: [0.0, 1.0, 0.0],
            uv: [0.0, 0.0],
        },
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    MeshData {
        vertices,
        indices,
        material,
        base_color_texture: None,
    }
}

pub fn make_sphere(slices: u32, stacks: u32, material: PbrMaterialSpec) -> MeshData {
    let slices = slices.max(6);
    let stacks = stacks.max(4);
    let radius = 0.5f32;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for stack in 0..=stacks {
        let v = stack as f32 / stacks as f32;
        let phi = v * std::f32::consts::PI;
        let (sin_phi, cos_phi) = phi.sin_cos();

        for slice in 0..=slices {
            let u = slice as f32 / slices as f32;
            let theta = u * std::f32::consts::TAU;
            let (sin_theta, cos_theta) = theta.sin_cos();

            let nx = sin_phi * cos_theta;
            let ny = cos_phi;
            let nz = sin_phi * sin_theta;

            vertices.push(Vertex3D {
                position: [nx * radius, ny * radius, nz * radius],
                normal: [nx, ny, nz],
                uv: [u, v],
            });
        }
    }

    let stride = slices + 1;
    for stack in 0..stacks {
        for slice in 0..slices {
            let a = stack * stride + slice;
            let b = (stack + 1) * stride + slice;
            let c = (stack + 1) * stride + (slice + 1);
            let d = stack * stride + (slice + 1);
            indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
    }

    MeshData {
        vertices,
        indices,
        material,
        base_color_texture: None,
    }
}

pub fn make_cylinder(segments: u32, material: PbrMaterialSpec) -> MeshData {
    let segs = segments.max(6);
    let radius = 0.5f32;
    let half_h = 0.5f32;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    // Side ring vertices
    for i in 0..=segs {
        let u = i as f32 / segs as f32;
        let ang = u * std::f32::consts::TAU;
        let (s, c) = ang.sin_cos();
        let n = [c, 0.0, s];
        vertices.push(Vertex3D {
            position: [c * radius, -half_h, s * radius],
            normal: n,
            uv: [u, 1.0],
        });
        vertices.push(Vertex3D {
            position: [c * radius, half_h, s * radius],
            normal: n,
            uv: [u, 0.0],
        });
    }

    for i in 0..segs {
        let b0 = i * 2;
        let t0 = b0 + 1;
        let b1 = b0 + 2;
        let t1 = b0 + 3;
        indices.extend_from_slice(&[b0, t0, b1, b1, t0, t1]);
    }

    // Top cap (+Y)
    let top_center = vertices.len() as u32;
    vertices.push(Vertex3D {
        position: [0.0, half_h, 0.0],
        normal: [0.0, 1.0, 0.0],
        uv: [0.5, 0.5],
    });
    let top_ring = vertices.len() as u32;
    for i in 0..=segs {
        let ang = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let (s, c) = ang.sin_cos();
        vertices.push(Vertex3D {
            position: [c * radius, half_h, s * radius],
            normal: [0.0, 1.0, 0.0],
            uv: [0.5 + 0.5 * c, 0.5 + 0.5 * s],
        });
    }
    for i in 0..segs {
        indices.extend_from_slice(&[top_center, top_ring + i + 1, top_ring + i]);
    }

    // Bottom cap (-Y)
    let bot_center = vertices.len() as u32;
    vertices.push(Vertex3D {
        position: [0.0, -half_h, 0.0],
        normal: [0.0, -1.0, 0.0],
        uv: [0.5, 0.5],
    });
    let bot_ring = vertices.len() as u32;
    for i in 0..=segs {
        let ang = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let (s, c) = ang.sin_cos();
        vertices.push(Vertex3D {
            position: [c * radius, -half_h, s * radius],
            normal: [0.0, -1.0, 0.0],
            uv: [0.5 + 0.5 * c, 0.5 + 0.5 * s],
        });
    }
    for i in 0..segs {
        indices.extend_from_slice(&[bot_center, bot_ring + i, bot_ring + i + 1]);
    }

    MeshData {
        vertices,
        indices,
        material,
        base_color_texture: None,
    }
}

pub fn make_torus(
    major_segs: u32,
    minor_segs: u32,
    major_r: f32,
    minor_r: f32,
    material: PbrMaterialSpec,
) -> MeshData {
    let maj = major_segs.max(8);
    let min = minor_segs.max(6);
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for i in 0..=maj {
        let u = i as f32 / maj as f32;
        let theta = u * std::f32::consts::TAU;
        let (sin_t, cos_t) = theta.sin_cos();

        for j in 0..=min {
            let v = j as f32 / min as f32;
            let phi = v * std::f32::consts::TAU;
            let (sin_p, cos_p) = phi.sin_cos();

            let r_ring = major_r + minor_r * cos_p;
            let px = r_ring * cos_t;
            let py = minor_r * sin_p;
            let pz = r_ring * sin_t;

            let nx = cos_p * cos_t;
            let ny = sin_p;
            let nz = cos_p * sin_t;

            vertices.push(Vertex3D {
                position: [px, py, pz],
                normal: normalize3([nx, ny, nz]),
                uv: [u, v],
            });
        }
    }

    let stride = min + 1;
    for i in 0..maj {
        for j in 0..min {
            let a = i * stride + j;
            let b = (i + 1) * stride + j;
            let c = (i + 1) * stride + (j + 1);
            let d = i * stride + (j + 1);
            indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
    }

    MeshData {
        vertices,
        indices,
        material,
        base_color_texture: None,
    }
}

/// Apply a `Mat4` world transform in-place to a `MeshData` (including normals & winding).
pub fn apply_transform_to_mesh(mesh: &mut MeshData, mat: &Mat4) {
    let (nmat, det) = inverse_transpose_3x3(mat);
    for v in &mut mesh.vertices {
        v.position = transform_point(mat, v.position);
        v.normal = transform_normal(&nmat, v.normal);
    }
    if det < 0.0 {
        for tri in mesh.indices.as_chunks_mut::<3>().0 {
            tri.swap(1, 2);
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust glTF 2.0 / GLB Parser
// ---------------------------------------------------------------------------

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const GLB_CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

type GltfCacheKey = (PathBuf, u64, u128);

fn gltf_cache() -> &'static Mutex<HashMap<GltfCacheKey, Vec<MeshData>>> {
    static CACHE: OnceLock<Mutex<HashMap<GltfCacheKey, Vec<MeshData>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Load a `.glb` or `.gltf` asset with in-memory caching keyed by path, size, and mtime.
pub fn load_gltf_cached(path: &Path) -> Result<Vec<MeshData>, String> {
    let meta = fs::metadata(path)
        .map_err(|e| format!("Failed to stat glTF asset '{}': {}", path.display(), e))?;
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let key = (path.to_path_buf(), meta.len(), mtime_ns);
    if let Ok(guard) = gltf_cache().lock() {
        if let Some(hit) = guard.get(&key) {
            return Ok(hit.clone());
        }
    }
    let parsed = load_gltf(path)?;
    if let Ok(mut guard) = gltf_cache().lock() {
        if guard.len() > 64 {
            guard.clear();
        }
        guard.insert(key, parsed.clone());
    }
    Ok(parsed)
}

/// Load a `.glb` or `.gltf` file into transformed `MeshData` primitives.
pub fn load_gltf(path: &Path) -> Result<Vec<MeshData>, String> {
    let bytes = fs::read(path)
        .map_err(|e| format!("Failed to read glTF asset '{}': {}", path.display(), e))?;
    let base_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty());

    if bytes.len() >= 4 && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == GLB_MAGIC
    {
        load_glb_bytes(&bytes, base_dir)
    } else {
        let json_str = std::str::from_utf8(&bytes).map_err(|e| {
            format!(
                "glTF file '{}' is neither valid GLB nor UTF-8 JSON: {}",
                path.display(),
                e
            )
        })?;
        parse_gltf_json(json_str, None, base_dir)
    }
}

/// Parse `.glb` binary container bytes into `MeshData` primitives.
pub fn load_glb_bytes(bytes: &[u8], base_dir: Option<&Path>) -> Result<Vec<MeshData>, String> {
    if bytes.len() < 12 {
        return Err("GLB buffer too short for 12-byte header".into());
    }
    let magic = read_u32_le(bytes, 0)?;
    if magic != GLB_MAGIC {
        return Err(format!("Invalid GLB magic: 0x{:08X}", magic));
    }
    let version = read_u32_le(bytes, 4)?;
    if version != 2 {
        return Err(format!("Unsupported GLB version: {}", version));
    }
    let total_len = read_u32_le(bytes, 8)? as usize;
    if total_len > bytes.len() {
        return Err(format!(
            "GLB header length {} exceeds file size {}",
            total_len,
            bytes.len()
        ));
    }

    let mut offset = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;

    while offset + 8 <= total_len {
        let chunk_len = read_u32_le(bytes, offset)? as usize;
        let chunk_type = read_u32_le(bytes, offset + 4)?;
        let data_start = offset + 8;
        let data_end = data_start
            .checked_add(chunk_len)
            .ok_or_else(|| "GLB chunk length overflow".to_string())?;
        if data_end > total_len {
            return Err("GLB chunk extends past container length".into());
        }
        let chunk_data = &bytes[data_start..data_end];
        if chunk_type == GLB_CHUNK_JSON && json_chunk.is_none() {
            json_chunk = Some(chunk_data);
        } else if chunk_type == GLB_CHUNK_BIN && bin_chunk.is_none() {
            bin_chunk = Some(chunk_data);
        }
        offset = data_end;
    }

    let json_bytes = json_chunk.ok_or_else(|| "GLB missing JSON chunk".to_string())?;
    let json_str = std::str::from_utf8(json_bytes)
        .map_err(|e| format!("GLB JSON chunk is not valid UTF-8: {}", e))?;
    parse_gltf_json(json_str, bin_chunk, base_dir)
}

fn parse_gltf_json(
    json_str: &str,
    glb_bin: Option<&[u8]>,
    base_dir: Option<&Path>,
) -> Result<Vec<MeshData>, String> {
    let root: serde_json::Value =
        serde_json::from_str(json_str).map_err(|e| format!("Invalid glTF JSON: {}", e))?;

    if let Some(req_exts) = root.get("extensionsRequired").and_then(|v| v.as_array()) {
        let unsupported: Vec<&str> = req_exts.iter().filter_map(|v| v.as_str()).collect();
        if !unsupported.is_empty() {
            return Err(format!(
                "Unsupported glTF extensionsRequired: [{}]. Re-export as standard uncompressed glTF 2.0 / GLB (without Draco/KTX2/meshopt compression).",
                unsupported.join(", ")
            ));
        }
    }

    let buffers = load_gltf_buffers(&root, glb_bin, base_dir)?;
    let buffer_views = root
        .get("bufferViews")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let accessors = root
        .get("accessors")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let materials = root
        .get("materials")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let textures = root
        .get("textures")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let images = root
        .get("images")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let meshes = root
        .get("meshes")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let nodes = root
        .get("nodes")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    if meshes.is_empty() {
        return Err("glTF asset contains no meshes".into());
    }

    let mut image_cache: HashMap<usize, Arc<RgbaBuffer>> = HashMap::new();
    let mut out = Vec::new();

    if !nodes.is_empty() {
        let root_nodes = collect_root_nodes(&root, nodes);
        let mut visited = vec![false; nodes.len()];
        for root_idx in root_nodes {
            traverse_gltf_node(
                root_idx,
                mat4_identity(),
                nodes,
                meshes,
                materials,
                textures,
                images,
                accessors,
                buffer_views,
                &buffers,
                base_dir,
                &mut image_cache,
                &mut visited,
                &mut out,
            )?;
        }
    } else {
        for mesh_val in meshes {
            extract_gltf_mesh(
                mesh_val,
                &mat4_identity(),
                materials,
                textures,
                images,
                accessors,
                buffer_views,
                &buffers,
                base_dir,
                &mut image_cache,
                &mut out,
            )?;
        }
    }

    if out.is_empty() {
        return Err("glTF asset yielded no triangle primitives".into());
    }
    Ok(out)
}

fn collect_root_nodes(root: &serde_json::Value, nodes: &[serde_json::Value]) -> Vec<usize> {
    if let Some(scenes) = root.get("scenes").and_then(|v| v.as_array()) {
        let scene_idx = root
            .get("scene")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        if let Some(scene) = scenes.get(scene_idx) {
            if let Some(arr) = scene.get("nodes").and_then(|v| v.as_array()) {
                return arr
                    .iter()
                    .filter_map(|v| v.as_u64().map(|n| n as usize))
                    .collect();
            }
        }
    }

    // Fallback: nodes not referenced as a child of any node.
    let mut is_child = vec![false; nodes.len()];
    for node in nodes {
        if let Some(children) = node.get("children").and_then(|v| v.as_array()) {
            for c in children {
                if let Some(idx) = c.as_u64().map(|v| v as usize) {
                    if idx < is_child.len() {
                        is_child[idx] = true;
                    }
                }
            }
        }
    }
    (0..nodes.len()).filter(|&i| !is_child[i]).collect()
}

#[allow(clippy::too_many_arguments)]
fn traverse_gltf_node(
    node_idx: usize,
    parent_mat: Mat4,
    nodes: &[serde_json::Value],
    meshes: &[serde_json::Value],
    materials: &[serde_json::Value],
    textures: &[serde_json::Value],
    images: &[serde_json::Value],
    accessors: &[serde_json::Value],
    buffer_views: &[serde_json::Value],
    buffers: &[Vec<u8>],
    base_dir: Option<&Path>,
    image_cache: &mut HashMap<usize, Arc<RgbaBuffer>>,
    visited: &mut [bool],
    out: &mut Vec<MeshData>,
) -> Result<(), String> {
    let node = nodes
        .get(node_idx)
        .ok_or_else(|| format!("Invalid glTF node index {}", node_idx))?;
    if visited[node_idx] {
        return Err(format!("Cycle detected in glTF node hierarchy at {}", node_idx));
    }
    visited[node_idx] = true;

    let local_mat = parse_node_transform(node)?;
    let world_mat = mat4_mul(parent_mat, local_mat);

    if let Some(mesh_idx) = node.get("mesh").and_then(|v| v.as_u64()) {
        let mesh_val = meshes
            .get(mesh_idx as usize)
            .ok_or_else(|| format!("Invalid glTF mesh index {}", mesh_idx))?;
        extract_gltf_mesh(
            mesh_val,
            &world_mat,
            materials,
            textures,
            images,
            accessors,
            buffer_views,
            buffers,
            base_dir,
            image_cache,
            out,
        )?;
    }

    if let Some(children) = node.get("children").and_then(|v| v.as_array()) {
        for c in children {
            if let Some(c_idx) = c.as_u64().map(|v| v as usize) {
                traverse_gltf_node(
                    c_idx,
                    world_mat,
                    nodes,
                    meshes,
                    materials,
                    textures,
                    images,
                    accessors,
                    buffer_views,
                    buffers,
                    base_dir,
                    image_cache,
                    visited,
                    out,
                )?;
            }
        }
    }

    visited[node_idx] = false;
    Ok(())
}

fn parse_node_transform(node: &serde_json::Value) -> Result<Mat4, String> {
    if let Some(arr) = node.get("matrix").and_then(|v| v.as_array()) {
        if arr.len() != 16 {
            return Err("glTF node matrix must contain 16 floats".into());
        }
        let mut m = [[0.0f32; 4]; 4];
        for col in 0..4 {
            for row in 0..4 {
                m[col][row] = arr[col * 4 + row].as_f64().unwrap_or(0.0) as f32;
            }
        }
        return Ok(m);
    }

    let t = parse_f32_3(node.get("translation"), [0.0, 0.0, 0.0]);
    let r = parse_f32_4(node.get("rotation"), [0.0, 0.0, 0.0, 1.0]);
    let s = parse_f32_3(node.get("scale"), [1.0, 1.0, 1.0]);
    Ok(trs_to_mat4(t, r, s))
}

#[allow(clippy::too_many_arguments)]
fn extract_gltf_mesh(
    mesh_val: &serde_json::Value,
    world_mat: &Mat4,
    materials: &[serde_json::Value],
    textures: &[serde_json::Value],
    images: &[serde_json::Value],
    accessors: &[serde_json::Value],
    buffer_views: &[serde_json::Value],
    buffers: &[Vec<u8>],
    base_dir: Option<&Path>,
    image_cache: &mut HashMap<usize, Arc<RgbaBuffer>>,
    out: &mut Vec<MeshData>,
) -> Result<(), String> {
    let primitives = mesh_val
        .get("primitives")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "glTF mesh missing primitives array".to_string())?;

    for prim in primitives {
        let mode = prim.get("mode").and_then(|v| v.as_u64()).unwrap_or(4);
        if mode != 4 {
            return Err(format!("Unsupported glTF primitive mode {} (only TRIANGLES=4 supported)", mode));
        }

        let attrs = prim
            .get("attributes")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "glTF primitive missing attributes".to_string())?;

        let pos_idx = attrs
            .get("POSITION")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| "glTF primitive missing POSITION attribute".to_string())?
            as usize;
        let positions = read_accessor_vec3(pos_idx, accessors, buffer_views, buffers)?;

        let normals = if let Some(norm_idx) = attrs.get("NORMAL").and_then(|v| v.as_u64()) {
            Some(read_accessor_vec3(
                norm_idx as usize,
                accessors,
                buffer_views,
                buffers,
            )?)
        } else {
            None
        };

        let uvs = if let Some(uv_idx) = attrs.get("TEXCOORD_0").and_then(|v| v.as_u64()) {
            read_accessor_vec2(uv_idx as usize, accessors, buffer_views, buffers)?
        } else {
            vec![[0.0, 0.0]; positions.len()]
        };

        let indices = if let Some(idx_acc) = prim.get("indices").and_then(|v| v.as_u64()) {
            read_accessor_indices(idx_acc as usize, accessors, buffer_views, buffers)?
        } else {
            (0..positions.len() as u32).collect()
        };

        for &idx in &indices {
            if idx as usize >= positions.len() {
                return Err(format!(
                    "glTF index {} out of bounds for {} vertices",
                    idx,
                    positions.len()
                ));
            }
        }

        let (vertices, final_indices) = match normals {
            Some(n) if n.len() == positions.len() => {
                let mut verts = Vec::with_capacity(positions.len());
                for i in 0..positions.len() {
                    verts.push(Vertex3D {
                        position: positions[i],
                        normal: n[i],
                        uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                    });
                }
                (verts, indices)
            }
            // Per glTF 2.0 section 3.7.2.1, omitted NORMAL requires flat per-triangle normals.
            _ => expand_flat_normals(&positions, &uvs, &indices),
        };

        let mat_val = prim
            .get("material")
            .and_then(|v| v.as_u64())
            .and_then(|idx| materials.get(idx as usize));

        let (material, base_color_texture) = if let Some(mv) = mat_val {
            let mat = parse_gltf_material(mv);
            let tex_opt = resolve_base_color_texture(
                mv,
                textures,
                images,
                buffer_views,
                buffers,
                base_dir,
                image_cache,
            )?;
            (mat, tex_opt)
        } else {
            (PbrMaterialSpec::default(), None)
        };

        let mut mesh = MeshData {
            vertices,
            indices: final_indices,
            material,
            base_color_texture,
        };
        apply_transform_to_mesh(&mut mesh, world_mat);
        out.push(mesh);
    }

    Ok(())
}

/// Generate glTF 2.0 spec-compliant flat normals by unsharing vertices per triangle face.
fn expand_flat_normals(
    positions: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> (Vec<Vertex3D>, Vec<u32>) {
    let tri_count = indices.len() / 3;
    let mut vertices = Vec::with_capacity(tri_count * 3);
    let mut out_indices = Vec::with_capacity(tri_count * 3);
    for &[i0, i1, i2] in indices.as_chunks::<3>().0 {
        let p0 = positions[i0 as usize];
        let p1 = positions[i1 as usize];
        let p2 = positions[i2 as usize];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let fnrm = normalize3(cross3(e1, e2));
        let base = vertices.len() as u32;
        for &idx in &[i0 as usize, i1 as usize, i2 as usize] {
            vertices.push(Vertex3D {
                position: positions[idx],
                normal: fnrm,
                uv: uvs.get(idx).copied().unwrap_or([0.0, 0.0]),
            });
        }
        out_indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    (vertices, out_indices)
}

fn decode_image_bytes(raw: &[u8], mime_hint: Option<&str>) -> Result<RgbaBuffer, String> {
    let is_png = raw.starts_with(b"\x89PNG\r\n\x1a\n")
        || mime_hint.is_some_and(|m| m.eq_ignore_ascii_case("image/png"));
    if is_png {
        let mut decoder = png::Decoder::new(std::io::Cursor::new(raw));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder
            .read_info()
            .map_err(|e| format!("Failed to decode embedded glTF PNG: {e}"))?;
        let mut buf = vec![0u8; reader.output_buffer_size()];
        let info = reader
            .next_frame(&mut buf)
            .map_err(|e| format!("Failed to read embedded glTF PNG frame: {e}"))?;
        let bytes = &buf[..info.buffer_size()];
        let rgba = match info.color_type {
            png::ColorType::Rgba => bytes.to_vec(),
            png::ColorType::Rgb => {
                let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
                for px in bytes.as_chunks::<3>().0 {
                    out.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
                out
            }
            png::ColorType::Grayscale => {
                let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
                for &g in bytes {
                    out.extend_from_slice(&[g, g, g, 255]);
                }
                out
            }
            png::ColorType::GrayscaleAlpha => {
                let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
                for px in bytes.as_chunks::<2>().0 {
                    out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
                }
                out
            }
            other => {
                return Err(format!("Unsupported glTF PNG color type: {:?}", other));
            }
        };
        return RgbaBuffer::from_raw(info.width, info.height, rgba);
    }

    let ext = if raw.starts_with(&[0xFF, 0xD8, 0xFF])
        || mime_hint.is_some_and(|m| m.eq_ignore_ascii_case("image/jpeg"))
    {
        "jpg"
    } else {
        "img"
    };
    let tmp_path = std::env::temp_dir().join(format!(
        "oxidereel_gltf_tex_{}_{}.{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0),
        ext
    ));
    let _guard = crate::audio::TempFileGuard::from_path(tmp_path.clone());
    fs::write(&tmp_path, raw)
        .map_err(|e| format!("Failed writing temp glTF texture '{}': {e}", tmp_path.display()))?;
    media::decode_static_image(&tmp_path)
}

#[allow(clippy::too_many_arguments)]
fn resolve_base_color_texture(
    mat_val: &serde_json::Value,
    textures: &[serde_json::Value],
    images: &[serde_json::Value],
    buffer_views: &[serde_json::Value],
    buffers: &[Vec<u8>],
    base_dir: Option<&Path>,
    image_cache: &mut HashMap<usize, Arc<RgbaBuffer>>,
) -> Result<Option<Arc<RgbaBuffer>>, String> {
    let Some(tex_idx) = mat_val
        .get("pbrMetallicRoughness")
        .and_then(|p| p.get("baseColorTexture"))
        .and_then(|t| t.get("index"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
    else {
        return Ok(None);
    };
    let Some(tex_val) = textures.get(tex_idx) else {
        return Err(format!("Invalid glTF texture index {tex_idx}"));
    };
    let Some(img_idx) = tex_val
        .get("source")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
    else {
        return Ok(None);
    };
    if let Some(cached) = image_cache.get(&img_idx) {
        return Ok(Some(Arc::clone(cached)));
    }
    let img_val = images
        .get(img_idx)
        .ok_or_else(|| format!("Invalid glTF image index {img_idx}"))?;
    let mime = img_val.get("mimeType").and_then(|v| v.as_str());

    let decoded = if let Some(bv_idx) = img_val.get("bufferView").and_then(|v| v.as_u64()) {
        let bv = buffer_views
            .get(bv_idx as usize)
            .ok_or_else(|| format!("Invalid glTF image bufferView index {bv_idx}"))?;
        let buf_idx = bv
            .get("buffer")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("glTF image bufferView {bv_idx} missing buffer"))?
            as usize;
        let buf = buffers
            .get(buf_idx)
            .ok_or_else(|| format!("Invalid glTF buffer index {buf_idx}"))?;
        let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let len = bv
            .get("byteLength")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("glTF image bufferView {bv_idx} missing byteLength"))?
            as usize;
        let end = off
            .checked_add(len)
            .ok_or_else(|| "glTF image bufferView overflow".to_string())?;
        if end > buf.len() {
            return Err("glTF image bufferView extends past buffer length".into());
        }
        decode_image_bytes(&buf[off..end], mime)?
    } else if let Some(uri) = img_val.get("uri").and_then(|v| v.as_str()) {
        if uri.starts_with("data:") {
            let (header, payload) = uri
                .split_once(',')
                .ok_or_else(|| "Malformed data URI in glTF image".to_string())?;
            if !header.to_ascii_lowercase().contains(";base64") {
                return Err("Only base64 glTF image data URIs are supported".into());
            }
            let raw = decode_base64(payload)?;
            decode_image_bytes(&raw, mime)?
        } else {
            let rel_path = Path::new(uri);
            if rel_path.is_absolute()
                || rel_path.components().any(|c| {
                    matches!(
                        c,
                        Component::ParentDir | Component::RootDir | Component::Prefix(_)
                    )
                })
            {
                return Err(format!("Unsafe external glTF image path rejected: '{uri}'"));
            }
            let parent = base_dir.ok_or_else(|| {
                format!("Cannot resolve external glTF image '{uri}' without base directory")
            })?;
            media::decode_static_image(&parent.join(rel_path))?
        }
    } else {
        return Ok(None);
    };

    let arc = Arc::new(decoded);
    image_cache.insert(img_idx, Arc::clone(&arc));
    Ok(Some(arc))
}

fn parse_gltf_material(mat_val: &serde_json::Value) -> PbrMaterialSpec {
    let pbr = mat_val.get("pbrMetallicRoughness");
    let base_color = pbr
        .and_then(|p| p.get("baseColorFactor"))
        .map(|v| parse_f32_4(Some(v), [1.0, 1.0, 1.0, 1.0]))
        .unwrap_or([1.0, 1.0, 1.0, 1.0]);
    let metallic = pbr
        .and_then(|p| p.get("metallicFactor"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let roughness = pbr
        .and_then(|p| p.get("roughnessFactor"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let emissive = parse_f32_3(mat_val.get("emissiveFactor"), [0.0, 0.0, 0.0]);
    let alpha_mode = match mat_val
        .get("alphaMode")
        .and_then(|v| v.as_str())
        .unwrap_or("OPAQUE")
        .to_ascii_uppercase()
        .as_str()
    {
        "MASK" => AlphaMode::Mask,
        "BLEND" => AlphaMode::Blend,
        _ => AlphaMode::Opaque,
    };
    let alpha_cutoff = mat_val
        .get("alphaCutoff")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(0.5)
        .clamp(0.0, 1.0);
    let double_sided = mat_val
        .get("doubleSided")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    PbrMaterialSpec {
        base_color,
        metallic: metallic.clamp(0.0, 1.0),
        roughness: roughness.clamp(0.04, 1.0),
        emissive,
        alpha_mode,
        alpha_cutoff,
        double_sided,
    }
}

fn load_gltf_buffers(
    root: &serde_json::Value,
    glb_bin: Option<&[u8]>,
    base_dir: Option<&Path>,
) -> Result<Vec<Vec<u8>>, String> {
    let buf_defs = root
        .get("buffers")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut out = Vec::with_capacity(buf_defs.len());
    for (idx, bdef) in buf_defs.iter().enumerate() {
        if let Some(uri) = bdef.get("uri").and_then(|v| v.as_str()) {
            if uri.starts_with("data:") {
                let (header, payload) = uri
                    .split_once(',')
                    .ok_or_else(|| "Malformed data URI in glTF buffer".to_string())?;
                if !header.to_ascii_lowercase().contains(";base64") {
                    return Err("Only base64 glTF data URIs are supported".into());
                }
                let decoded = decode_base64(payload)?;
                out.push(decoded);
            } else {
                let rel_path = Path::new(uri);
                if rel_path.is_absolute()
                    || rel_path.components().any(|c| {
                        matches!(
                            c,
                            Component::ParentDir | Component::RootDir | Component::Prefix(_)
                        )
                    })
                {
                    return Err(format!(
                        "Unsafe external glTF buffer path rejected: '{}'",
                        uri
                    ));
                }
                let parent = base_dir.ok_or_else(|| {
                    format!(
                        "Cannot resolve external glTF buffer '{}' without base directory",
                        uri
                    )
                })?;
                let full_path = parent.join(rel_path);
                let data = fs::read(&full_path).map_err(|e| {
                    format!(
                        "Failed to read external glTF buffer '{}': {}",
                        full_path.display(),
                        e
                    )
                })?;
                out.push(data);
            }
        } else if idx == 0 {
            let bin = glb_bin.ok_or_else(|| {
                "glTF buffer 0 omits uri but no GLB BIN chunk is present".to_string()
            })?;
            out.push(bin.to_vec());
        } else {
            return Err(format!("glTF buffer {} missing uri", idx));
        }
    }
    Ok(out)
}

fn accessor_slice<'a>(
    acc_idx: usize,
    accessors: &'a [serde_json::Value],
    buffer_views: &'a [serde_json::Value],
    buffers: &'a [Vec<u8>],
) -> Result<(&'a [u8], usize, usize, u64, &'a str), String> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| format!("Invalid glTF accessor index {}", acc_idx))?;
    if acc.get("sparse").is_some() {
        return Err(format!(
            "glTF sparse accessors are not supported (accessor {acc_idx}). Re-export with dense accessors."
        ));
    }
    let bv_idx = acc
        .get("bufferView")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| format!("glTF accessor {} missing bufferView", acc_idx))?
        as usize;
    let bv = buffer_views
        .get(bv_idx)
        .ok_or_else(|| format!("Invalid glTF bufferView index {}", bv_idx))?;
    let buf_idx = bv
        .get("buffer")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| format!("glTF bufferView {} missing buffer", bv_idx))?
        as usize;
    let buf = buffers
        .get(buf_idx)
        .ok_or_else(|| format!("Invalid glTF buffer index {}", buf_idx))?;

    let bv_offset = bv
        .get("byteOffset")
        .and_then(|v| v.as_u64())
        .map(|v| usize::try_from(v).map_err(|_| "glTF bufferView byteOffset overflow".to_string()))
        .transpose()?
        .unwrap_or(0);
    let acc_offset = acc
        .get("byteOffset")
        .and_then(|v| v.as_u64())
        .map(|v| usize::try_from(v).map_err(|_| "glTF accessor byteOffset overflow".to_string()))
        .transpose()?
        .unwrap_or(0);
    let start = bv_offset
        .checked_add(acc_offset)
        .ok_or_else(|| "glTF accessor offset overflow".to_string())?;
    if start > buf.len() {
        return Err(format!(
            "glTF accessor {} start offset {} exceeds buffer length {}",
            acc_idx,
            start,
            buf.len()
        ));
    }
    let count_u64 = acc
        .get("count")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| format!("glTF accessor {} missing count", acc_idx))?;
    let count = usize::try_from(count_u64)
        .map_err(|_| format!("glTF accessor {} count overflow", acc_idx))?;
    let comp_type = acc
        .get("componentType")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| format!("glTF accessor {} missing componentType", acc_idx))?;
    let acc_type = acc
        .get("type")
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("glTF accessor {} missing type", acc_idx))?;

    let elem_size = component_byte_size(comp_type)? * type_component_count(acc_type)?;
    let stride = bv
        .get("byteStride")
        .and_then(|v| v.as_u64())
        .map(|s| usize::try_from(s).map_err(|_| "glTF bufferView byteStride overflow".to_string()))
        .transpose()?
        .unwrap_or(elem_size);

    if stride < elem_size {
        return Err("glTF bufferView byteStride smaller than element size".into());
    }
    if count > 0 {
        let last_end = (count - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(elem_size))
            .and_then(|v| start.checked_add(v))
            .ok_or_else(|| "glTF accessor bounds overflow".to_string())?;
        if last_end > buf.len() {
            return Err(format!(
                "glTF accessor {} reads past end of buffer ({} > {})",
                acc_idx,
                last_end,
                buf.len()
            ));
        }
    }

    Ok((&buf[start..], count, stride, comp_type, acc_type))
}

fn read_accessor_vec3(
    acc_idx: usize,
    accessors: &[serde_json::Value],
    buffer_views: &[serde_json::Value],
    buffers: &[Vec<u8>],
) -> Result<Vec<[f32; 3]>, String> {
    let (data, count, stride, comp_type, acc_type) =
        accessor_slice(acc_idx, accessors, buffer_views, buffers)?;
    if acc_type != "VEC3" || comp_type != 5126 {
        return Err(format!(
            "Expected VEC3 float32 accessor, got {} componentType {}",
            acc_type, comp_type
        ));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = i * stride;
        out.push([
            read_f32_le(data, off)?,
            read_f32_le(data, off + 4)?,
            read_f32_le(data, off + 8)?,
        ]);
    }
    Ok(out)
}

fn read_accessor_vec2(
    acc_idx: usize,
    accessors: &[serde_json::Value],
    buffer_views: &[serde_json::Value],
    buffers: &[Vec<u8>],
) -> Result<Vec<[f32; 2]>, String> {
    let (data, count, stride, comp_type, acc_type) =
        accessor_slice(acc_idx, accessors, buffer_views, buffers)?;
    if acc_type != "VEC2" {
        return Err(format!("Expected VEC2 accessor, got {}", acc_type));
    }
    let mut out = Vec::with_capacity(count);
    match comp_type {
        5126 => {
            for i in 0..count {
                let off = i * stride;
                out.push([read_f32_le(data, off)?, read_f32_le(data, off + 4)?]);
            }
        }
        5121 => {
            for i in 0..count {
                let off = i * stride;
                out.push([data[off] as f32 / 255.0, data[off + 1] as f32 / 255.0]);
            }
        }
        5123 => {
            for i in 0..count {
                let off = i * stride;
                let u = u16::from_le_bytes([data[off], data[off + 1]]) as f32 / 65535.0;
                let v = u16::from_le_bytes([data[off + 2], data[off + 3]]) as f32 / 65535.0;
                out.push([u, v]);
            }
        }
        other => {
            return Err(format!(
                "Unsupported VEC2 componentType {} in glTF accessor",
                other
            ));
        }
    }
    Ok(out)
}

fn read_accessor_indices(
    acc_idx: usize,
    accessors: &[serde_json::Value],
    buffer_views: &[serde_json::Value],
    buffers: &[Vec<u8>],
) -> Result<Vec<u32>, String> {
    let (data, count, stride, comp_type, acc_type) =
        accessor_slice(acc_idx, accessors, buffer_views, buffers)?;
    if acc_type != "SCALAR" {
        return Err(format!("Expected SCALAR index accessor, got {}", acc_type));
    }
    let mut out = Vec::with_capacity(count);
    match comp_type {
        5121 => {
            for i in 0..count {
                out.push(data[i * stride] as u32);
            }
        }
        5123 => {
            for i in 0..count {
                let off = i * stride;
                out.push(u16::from_le_bytes([data[off], data[off + 1]]) as u32);
            }
        }
        5125 => {
            for i in 0..count {
                let off = i * stride;
                out.push(read_u32_le(data, off)?);
            }
        }
        other => {
            return Err(format!(
                "Unsupported glTF index componentType {}",
                other
            ));
        }
    }
    Ok(out)
}

fn component_byte_size(comp_type: u64) -> Result<usize, String> {
    match comp_type {
        5120 | 5121 => Ok(1),
        5122 | 5123 => Ok(2),
        5125 | 5126 => Ok(4),
        other => Err(format!("Unsupported glTF componentType {}", other)),
    }
}

fn type_component_count(acc_type: &str) -> Result<usize, String> {
    match acc_type {
        "SCALAR" => Ok(1),
        "VEC2" => Ok(2),
        "VEC3" => Ok(3),
        "VEC4" => Ok(4),
        "MAT2" => Ok(4),
        "MAT3" => Ok(9),
        "MAT4" => Ok(16),
        other => Err(format!("Unsupported glTF accessor type '{}'", other)),
    }
}

fn parse_f32_3(val: Option<&serde_json::Value>, default: [f32; 3]) -> [f32; 3] {
    if let Some(arr) = val.and_then(|v| v.as_array()) {
        if arr.len() >= 3 {
            return [
                arr[0].as_f64().unwrap_or(default[0] as f64) as f32,
                arr[1].as_f64().unwrap_or(default[1] as f64) as f32,
                arr[2].as_f64().unwrap_or(default[2] as f64) as f32,
            ];
        }
    }
    default
}

fn parse_f32_4(val: Option<&serde_json::Value>, default: [f32; 4]) -> [f32; 4] {
    if let Some(arr) = val.and_then(|v| v.as_array()) {
        if arr.len() >= 4 {
            return [
                arr[0].as_f64().unwrap_or(default[0] as f64) as f32,
                arr[1].as_f64().unwrap_or(default[1] as f64) as f32,
                arr[2].as_f64().unwrap_or(default[2] as f64) as f32,
                arr[3].as_f64().unwrap_or(default[3] as f64) as f32,
            ];
        }
    }
    default
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, String> {
    if off + 4 > bytes.len() {
        return Err("Unexpected EOF reading u32".into());
    }
    Ok(u32::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
    ]))
}

#[inline]
fn read_f32_le(bytes: &[u8], off: usize) -> Result<f32, String> {
    if off + 4 > bytes.len() {
        return Err("Unexpected EOF reading f32".into());
    }
    Ok(f32::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
    ]))
}

/// Pure-Rust RFC 4648 Base64 decoder (ignores ASCII whitespace).
pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut vals = Vec::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        vals.push(b);
    }
    if vals.len() % 4 != 0 {
        return Err("Invalid base64 length".into());
    }
    let mut out = Vec::with_capacity((vals.len() / 4) * 3);
    for chunk in vals.as_chunks::<4>().0 {
        let a = b64_val(chunk[0])?;
        let b = b64_val(chunk[1])?;
        let c = if chunk[2] == b'=' {
            None
        } else {
            Some(b64_val(chunk[2])?)
        };
        let d = if chunk[3] == b'=' {
            None
        } else {
            Some(b64_val(chunk[3])?)
        };

        out.push((a << 2) | (b >> 4));
        if let Some(cv) = c {
            out.push((b << 4) | (cv >> 2));
            if let Some(dv) = d {
                out.push((cv << 6) | dv);
            }
        } else if d.is_some() {
            return Err("Invalid base64 padding".into());
        }
    }
    Ok(out)
}

#[inline]
fn b64_val(b: u8) -> Result<u8, String> {
    match b {
        b'A'..=b'Z' => Ok(b - b'A'),
        b'a'..=b'z' => Ok(b - b'a' + 26),
        b'0'..=b'9' => Ok(b - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err(format!("Invalid base64 byte '{}'", b as char)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_base64(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = *chunk.get(1).unwrap_or(&0) as u32;
            let b2 = *chunk.get(2).unwrap_or(&0) as u32;
            let triple = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(triple & 0x3F) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    #[test]
    fn procedural_primitives_have_valid_geometry() {
        for kind in [
            PrimitiveKind::Box,
            PrimitiveKind::Sphere,
            PrimitiveKind::Plane,
            PrimitiveKind::Cylinder,
            PrimitiveKind::Torus,
        ] {
            let mesh = generate_primitive(kind, PbrMaterialSpec::default());
            assert!(!mesh.vertices.is_empty());
            assert_eq!(mesh.indices.len() % 3, 0);
            for &idx in &mesh.indices {
                assert!((idx as usize) < mesh.vertices.len());
            }
            for v in &mesh.vertices {
                let n_len = len3(v.normal);
                assert!((n_len - 1.0).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn parses_glb_with_node_translation_and_u16_indices() {
        let mut bin = Vec::new();
        let verts: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        for p in verts {
            for f in p {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let idx_offset = bin.len();
        for idx in [0u16, 1u16, 2u16] {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let json = format!(
            r#"{{
                "asset": {{"version": "2.0"}},
                "scene": 0,
                "scenes": [{{"nodes": [0]}}],
                "nodes": [{{"mesh": 0, "translation": [2.0, 3.0, 0.0]}}],
                "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 1, "material": 0}}]}}],
                "materials": [{{"pbrMetallicRoughness": {{"baseColorFactor": [0.2, 0.6, 0.9, 1.0], "metallicFactor": 0.5, "roughnessFactor": 0.3}}}}],
                "buffers": [{{"byteLength": {}}}],
                "bufferViews": [
                    {{"buffer": 0, "byteOffset": 0, "byteLength": 36}},
                    {{"buffer": 0, "byteOffset": {}, "byteLength": 6}}
                ],
                "accessors": [
                    {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}},
                    {{"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}}
                ]
            }}"#,
            bin.len(),
            idx_offset
        );
        let mut json_bytes = json.into_bytes();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }

        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&GLB_CHUNK_BIN.to_le_bytes());
        glb.extend_from_slice(&bin);

        let meshes = load_glb_bytes(&glb, None).expect("valid GLB");
        assert_eq!(meshes.len(), 1);
        assert_eq!(meshes[0].vertices.len(), 3);
        assert_eq!(meshes[0].indices, vec![0, 1, 2]);
        assert!((meshes[0].vertices[0].position[0] - 2.0).abs() < 1e-4);
        assert!((meshes[0].vertices[0].position[1] - 3.0).abs() < 1e-4);
        assert!((meshes[0].material.metallic - 0.5).abs() < 1e-4);
        // Normal auto-computed for XY triangle facing +Z.
        assert!((meshes[0].vertices[0].normal[2] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn parses_gltf_data_uri_without_indices() {
        let mut raw = Vec::new();
        for f in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            raw.extend_from_slice(&f.to_le_bytes());
        }
        let b64 = encode_base64(&raw);
        let json = format!(
            r#"{{
                "asset": {{"version": "2.0"}},
                "buffers": [{{"uri": "data:application/octet-stream;base64,{}", "byteLength": {}}}],
                "bufferViews": [{{"buffer": 0, "byteOffset": 0, "byteLength": {}}}],
                "accessors": [{{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}}],
                "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}}}]}}]
            }}"#,
            b64,
            raw.len(),
            raw.len()
        );
        let meshes = parse_gltf_json(&json, None, None).expect("valid base64 gltf");
        assert_eq!(meshes.len(), 1);
        assert_eq!(meshes[0].indices, vec![0, 1, 2]);
    }

    #[test]
    fn rejects_zero_count_accessor_with_oob_byte_offset_without_panic() {
        let raw = [0u8; 12];
        let b64 = encode_base64(&raw);
        let json = format!(
            r#"{{
                "asset": {{"version": "2.0"}},
                "buffers": [{{"uri": "data:application/octet-stream;base64,{}", "byteLength": 12}}],
                "bufferViews": [{{"buffer": 0, "byteOffset": 64, "byteLength": 0}}],
                "accessors": [{{"bufferView": 0, "byteOffset": 8, "componentType": 5126, "count": 0, "type": "VEC3"}}],
                "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}}}]}}]
            }}"#,
            b64
        );
        let res = parse_gltf_json(&json, None, None);
        assert!(res.is_err());
    }

    #[test]
    fn matrix_helpers_transform_points_and_orbit() {
        let pos = orbit_camera_pos([0.0, 0.0, 0.0], 5.0, 0.0, 0.0);
        assert!((pos[0]).abs() < 1e-4);
        assert!((pos[1]).abs() < 1e-4);
        assert!((pos[2] - 5.0).abs() < 1e-4);

        let view = look_at_rh(pos, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let proj = perspective_rh(60.0f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        let vp = mat4_mul(proj, view);
        assert!(vp[0][0].is_finite());
    }

    #[test]
    fn inverse_transpose_rotates_and_scales_normals_correctly() {
        // Column-major +90 deg rotation around Z: col0=[0,1,0,0], col1=[-1,0,0,0], col2=[0,0,1,0].
        let rot_z90: Mat4 = [
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let (nmat, det) = inverse_transpose_3x3(&rot_z90);
        assert!((det - 1.0).abs() < 1e-4);
        let p = transform_point(&rot_z90, [1.0, 0.0, 0.0]);
        let n = transform_normal(&nmat, [1.0, 0.0, 0.0]);
        assert!((p[0]).abs() < 1e-4 && (p[1] - 1.0).abs() < 1e-4);
        assert!(
            (n[0]).abs() < 1e-4 && (n[1] - 1.0).abs() < 1e-4,
            "normal must rotate +90 deg to [0,1,0], got {:?}",
            n
        );

        // Non-uniform scale (2, 1, 1): normal (1, 1, 0) scales inversely to (0.5, 1, 0) normalized.
        let sc: Mat4 = [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let (snmat, _) = inverse_transpose_3x3(&sc);
        let sn = transform_normal(&snmat, normalize3([1.0, 1.0, 0.0]));
        let expected = normalize3([0.5, 1.0, 0.0]);
        assert!((sn[0] - expected[0]).abs() < 1e-4 && (sn[1] - expected[1]).abs() < 1e-4);
    }

    #[test]
    fn rejects_unsupported_extensions_required_and_sparse_accessors() {
        let ext_json = r#"{
            "asset": {"version": "2.0"},
            "extensionsRequired": ["KHR_draco_mesh_compression"],
            "meshes": []
        }"#;
        let err = parse_gltf_json(ext_json, None, None).unwrap_err();
        assert!(
            err.contains("KHR_draco_mesh_compression"),
            "expected extensionsRequired error, got: {err}"
        );

        let raw = [0u8; 36];
        let b64 = encode_base64(&raw);
        let sparse_json = format!(
            r#"{{
                "asset": {{"version": "2.0"}},
                "buffers": [{{"uri": "data:application/octet-stream;base64,{}", "byteLength": 36}}],
                "bufferViews": [{{"buffer": 0, "byteOffset": 0, "byteLength": 36}}],
                "accessors": [{{
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": 3,
                    "type": "VEC3",
                    "sparse": {{"count": 1}}
                }}],
                "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}}}]}}]
            }}"#,
            b64
        );
        let err = parse_gltf_json(&sparse_json, None, None).unwrap_err();
        assert!(
            err.contains("sparse"),
            "expected sparse accessor rejection, got: {err}"
        );
    }

    #[test]
    fn generates_flat_per_face_normals_when_normal_attribute_omitted() {
        // Two perpendicular triangles sharing edge (0,0,0)-(0,1,0):
        // Tri 0 on XY plane -> normal (0, 0, +1)
        // Tri 1 on YZ plane -> normal (+1, 0, 0)
        let positions: [f32; 12] = [
            0.0, 0.0, 0.0, // v0
            1.0, 0.0, 0.0, // v1
            0.0, 1.0, 0.0, // v2
            0.0, 0.0, -1.0, // v3
        ];
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let mut raw = Vec::new();
        for f in positions {
            raw.extend_from_slice(&f.to_le_bytes());
        }
        let idx_off = raw.len();
        for i in indices {
            raw.extend_from_slice(&i.to_le_bytes());
        }
        let b64 = encode_base64(&raw);
        let json = format!(
            r#"{{
                "asset": {{"version": "2.0"}},
                "buffers": [{{"uri": "data:application/octet-stream;base64,{}", "byteLength": {}}}],
                "bufferViews": [
                    {{"buffer": 0, "byteOffset": 0, "byteLength": {}}},
                    {{"buffer": 0, "byteOffset": {}, "byteLength": 12}}
                ],
                "accessors": [
                    {{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"}},
                    {{"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"}}
                ],
                "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}, "indices": 1}}]}}]
            }}"#,
            b64,
            raw.len(),
            idx_off,
            idx_off
        );
        let meshes = parse_gltf_json(&json, None, None).expect("flat normal mesh");
        assert_eq!(meshes.len(), 1);
        let m = &meshes[0];
        // Shared vertices must be expanded per triangle so face normals remain flat.
        assert_eq!(m.vertices.len(), 6);
        // Tri 0 on XY plane: (v1-v0)x(v2-v0) = (1,0,0)x(0,1,0) = (0, 0, +1)
        // Tri 1 on YZ plane: (v2-v0)x(v3-v0) = (0,1,0)x(0,0,-1) = (-1, 0, 0)
        for v in &m.vertices[0..3] {
            assert!(
                (v.normal[2] - 1.0).abs() < 1e-4 && v.normal[0].abs() < 1e-4,
                "tri 0 normal must be +Z, got {:?}",
                v.normal
            );
        }
        for v in &m.vertices[3..6] {
            assert!(
                (v.normal[0] + 1.0).abs() < 1e-4 && v.normal[2].abs() < 1e-4,
                "tri 1 normal must be -X, got {:?}",
                v.normal
            );
        }
    }

    #[test]
    fn loads_embedded_glb_base_color_texture_and_alpha_mode() {
        let mut png_bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png_bytes, 2, 1);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut w = enc.write_header().unwrap();
            w.write_image_data(&[250, 10, 20, 255, 15, 30, 240, 128])
                .unwrap();
        }
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let uvs: [f32; 6] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0];

        let mut bin = Vec::new();
        for f in positions {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        let uv_off = bin.len();
        for f in uvs {
            bin.extend_from_slice(&f.to_le_bytes());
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
                    {{"buffer": 0, "byteOffset": 0, "byteLength": 36}},
                    {{"buffer": 0, "byteOffset": {}, "byteLength": 24}},
                    {{"buffer": 0, "byteOffset": {}, "byteLength": {}}}
                ],
                "accessors": [
                    {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}},
                    {{"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"}}
                ],
                "images": [{{"bufferView": 2, "mimeType": "image/png"}}],
                "textures": [{{"source": 0}}],
                "materials": [{{
                    "pbrMetallicRoughness": {{
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "baseColorTexture": {{"index": 0}}
                    }},
                    "alphaMode": "MASK",
                    "alphaCutoff": 0.4,
                    "doubleSided": true
                }}],
                "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0, "TEXCOORD_0": 1}}, "material": 0}}]}}]
            }}"#,
            bin.len(),
            uv_off,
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

        let meshes = load_glb_bytes(&glb, None).expect("embedded PNG GLB");
        assert_eq!(meshes.len(), 1);
        let m = &meshes[0];
        assert_eq!(m.material.alpha_mode, crate::timeline::AlphaMode::Mask);
        assert!((m.material.alpha_cutoff - 0.4).abs() < 1e-4);
        assert!(m.material.double_sided);
        let tex = m.base_color_texture.as_ref().expect("base_color_texture");
        assert_eq!((tex.width, tex.height), (2, 1));
        assert_eq!(&tex.data[0..4], &[250, 10, 20, 255]);
        assert_eq!(&tex.data[4..8], &[15, 30, 240, 128]);
    }
}
