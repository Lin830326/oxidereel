// OxideReel 4-Stage GPU Compositor & Procedural VFX Shader (WGSL)
// Stage A: Procedural backgrounds & overlapping scene transitions (Crossfade, Slide, Wipe, Glitch, Dissolve)
// Stage B: Hierarchical layer composite (linear light) + optional RGBE8 HDR blend buffer
// Stage C: Text overlays & subtitles with 9-tap optical bloom + dark contrast halo
// Stage D: ACES Filmic tonemapping, analog CRT optics, vignette, 1/2.2 gamma, and sRGB film grain

struct Uniforms {
    width: u32,
    height: u32,
    time: f32,
    duration: f32,
    scene_id: u32,
    crt_strength: f32,
    accent_r: f32,
    accent_g: f32,
    accent_b: f32,
    progress: f32,
    global_time: f32,
    total_duration: f32,
    beat_phase: f32,
    beat_pulse: f32,
    beat_index: u32,
    _u_pad: u32,
    params: array<vec4<f32>, 4>,
};

struct TransitionUniforms {
    is_active: u32,
    kind: u32,       // 0=Crossfade, 1=Slide, 2=Wipe, 3=Glitch, 4=Dissolve
    progress: f32,
    dir_code: u32,   // 0=left, 1=right, 2=up, 3=down
    mode_flags: u32, // bit 0: layer_a is RGBE8, bit 1: layer_b is RGBE8, bit 2: layer_a active, bit 3: layer_b active, bit 4: stage_a_rgbe target is B, bit 5: overlay active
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
    b_params: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> overlay_rgba: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_pixels: array<u32>;
@group(0) @binding(3) var<storage, read> layer_a_rgba: array<u32>;
@group(0) @binding(4) var<uniform> tr: TransitionUniforms;
@group(0) @binding(5) var<storage, read> layer_b_rgba: array<u32>;

const PI: f32 = 3.14159265359;

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash11(x: f32) -> f32 {
    var p = fract(x * 0.1031);
    p *= p + 33.33;
    p *= p + p;
    return fract(p);
}

fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

fn sd_equilateral_tri(p_in: vec2<f32>, r: f32) -> f32 {
    var p = p_in;
    let k = 1.7320508;
    p.x = abs(p.x) - r;
    p.y = p.y + r / k;
    if (p.x + k * p.y > 0.0) {
        p = vec2<f32>(p.x - k * p.y, -k * p.x - p.y) * 0.5;
    }
    p.x -= clamp(p.x, -2.0 * r, 0.0);
    return -length(p) * sign(p.y);
}

fn hex_dist(p: vec2<f32>) -> f32 {
    let q = abs(p);
    return max(dot(q, normalize(vec2<f32>(1.0, 1.7320508))), q.x);
}

fn hex_grid(uv: vec2<f32>) -> f32 {
    let r = vec2<f32>(1.0, 1.7320508);
    let h = r * 0.5;
    let a = uv - r * floor(uv / r) - h;
    let b = (uv - h) - r * floor((uv - h) / r) - h;
    let gv = select(b, a, dot(a, a) < dot(b, b));
    return 0.5 - hex_dist(gv);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn rotate_hue(col: vec3<f32>, angle: f32) -> vec3<f32> {
    if (abs(angle) < 1e-6) {
        return col;
    }
    let k = vec3<f32>(0.57735027);
    let cos_a = cos(angle);
    let sin_a = sin(angle);
    return max(col * cos_a + cross(k, col) * sin_a + k * dot(k, col) * (1.0 - cos_a), vec3<f32>(0.0));
}

// Scene 1: Faceted Crystal Nebula & Floating Diamond Shards
fn scene_crystal_field(p: vec2<f32>, t: f32, accent: vec3<f32>, freq: f32) -> vec3<f32> {
    var col = vec3<f32>(0.005, 0.010, 0.016);
    let r = length(p);

    let f1 = smoothstep(0.015, 0.0, abs(p.x * 0.7 + p.y * 0.4 - sin(t * 0.4 * freq) * 0.3));
    let f2 = smoothstep(0.015, 0.0, abs(p.x * 0.5 - p.y * 0.8 + cos(t * 0.3 * freq) * 0.25));
    col += accent * (f1 + f2) * 0.16;

    let q = abs(p);
    let dia = (q.x * 0.85 + q.y) - (0.38 + 0.02 * sin(t * 2.2 * freq));
    let rim = exp(-abs(dia) * 65.0) * 2.4;
    let halo = exp(-max(dia, 0.0) * 6.5) * 0.55;
    let flare = exp(-abs(p.y) * 90.0) * exp(-abs(p.x) * 2.0) * 1.1;
    col += accent * (rim + halo) + mix(accent, vec3<f32>(1.0), 0.45) * flare;

    for (var i = 0; i < 18; i = i + 1) {
        let fi = f32(i);
        let ang = fi * 0.35 + t * (0.18 + hash11(fi * 7.1) * 0.22);
        let rad = 0.55 + hash11(fi * 13.3) * 1.15;
        let sp = vec2<f32>(cos(ang) * rad * 1.35, sin(ang) * rad * 0.72);
        let d = length(p - sp);
        col += accent * exp(-d * 85.0) * 1.6;
    }
    return col + accent * exp(-r * 2.6) * 0.18;
}

// Scene 2: 3D Perspective Hexagonal Crystal Shield Blocking Crimson Arcs
fn scene_shield_block(p: vec2<f32>, t: f32, accent: vec3<f32>, freq: f32) -> vec3<f32> {
    var col = vec3<f32>(0.004, 0.010, 0.015);
    let bx = 0.10;
    let dx = p.x - bx;
    let dz = 1.0 + abs(dx) * 1.45 + p.y * p.y * 0.35;
    let hg = hex_grid(vec2<f32>(dx * dz * 1.1, p.y * dz) * 4.4 * freq + vec2<f32>(0.0, t * 0.12));
    let hex_line = smoothstep(0.042, 0.008, hg);

    let cycle = fract(t * 0.55);
    let hit_x = mix(-1.85, bx - 0.02, clamp(cycle * 2.2, 0.0, 1.0));
    let d_arc = abs(p.y - sin(p.x * 26.0 * freq + t * 48.0) * 0.025);
    let bolt_mask = smoothstep(hit_x + 0.05, hit_x - 0.02, p.x) * smoothstep(bx + 0.02, bx - 0.02, p.x);
    let red_bolt = vec3<f32>(1.0, 0.15, 0.20) * (exp(-d_arc * 90.0) * 5.0 + exp(-d_arc * 16.0) * 1.2) * bolt_mask;

    let imp_t = max(cycle - 0.42, 0.0);
    let d_imp = length(p - vec2<f32>(bx, 0.0));
    let ripple = exp(-abs(d_imp - imp_t * 2.1) * 26.0) * exp(-imp_t * 3.5) * 2.6;
    let flash = exp(-d_imp * 7.0) * exp(-imp_t * 5.0) * 2.5;

    let zone = exp(-abs(dx) * 2.5) * exp(-p.y * p.y * 0.65);
    col += accent * hex_line * (0.16 + ripple * 2.2 + flash * 1.4) * zone * 1.6;
    col += mix(accent, vec3<f32>(1.0), 0.5) * exp(-abs(dx) * 135.0) * (1.1 + flash * 2.2);
    col += red_bolt;
    return col;
}

// Scene 3: Analog CRT Metric / Electromagnetic Pulse Backdrop
fn scene_crt_metric(p: vec2<f32>, t: f32, accent: vec3<f32>, freq: f32) -> vec3<f32> {
    var col = vec3<f32>(0.004, 0.009, 0.014);
    let rad = length(p);
    let rings = pow(0.5 + 0.5 * sin(rad * 22.0 * freq - t * 7.0), 6.0) * exp(-rad * 1.2);
    col += accent * rings * 0.85;
    let scan_bar = exp(-pow(fract(t * 0.35) * 2.0 - 1.0 - p.y, 2.0) * 45.0);
    col += accent * scan_bar * 0.22;
    return col;
}

// Scene 4: Hyper-Velocity Speed Beam & Sonic Boom Rings
fn scene_speed_beam(p: vec2<f32>, t: f32, accent: vec3<f32>, freq: f32) -> vec3<f32> {
    var col = vec3<f32>(0.004, 0.008, 0.014);
    let depth = 1.0 / (abs(p.y) + 0.16);
    let gx = abs(fract(p.x * depth * 0.55 * freq - t * 2.4) - 0.5);
    let gz = abs(fract(depth * 0.45 * freq - t * 4.0) - 0.5);
    col += accent * (smoothstep(0.03, 0.0, gx) + smoothstep(0.04, 0.0, gz)) * exp(-depth * 0.24) * smoothstep(0.18, 0.65, abs(p.y)) * 0.30;

    let d_f = abs(p.y + 0.15);
    col += accent * (exp(-d_f * 120.0) * 5.8 + exp(-d_f * 18.0) * 1.25);
    for (var i = 0; i < 4; i = i + 1) {
        let rx = -1.1 + f32(i) * 0.75;
        let rt = fract(t * 0.45 - f32(i) * 0.18) * 2.5;
        let rp = vec2<f32>((p.x - rx) * 2.6, p.y + 0.15);
        col += accent * exp(-abs(length(rp) - rt * 0.42) * 32.0) * exp(-rt * 1.4) * 2.0;
    }
    return col;
}

// Scene 5: Spectral Prism Split into 5 Parallel Beams
fn scene_prism_split(p: vec2<f32>, t: f32, accent: vec3<f32>, freq: f32) -> vec3<f32> {
    var col = vec3<f32>(0.004, 0.008, 0.014);
    let pc = vec2<f32>(-0.22, 0.0);
    if (p.x <= pc.x - 0.06) {
        let d_in = abs(p.y - pc.y);
        col += vec3<f32>(0.85, 1.0, 0.99) * (exp(-d_in * 110.0) * 4.8 + exp(-d_in * 18.0) * 1.0);
    }
    let dt = sd_equilateral_tri(p - pc, 0.34);
    col += accent * (smoothstep(0.01, -0.01, dt) * 0.35 + exp(-abs(dt) * 95.0) * 2.8);

    if (p.x >= pc.x + 0.08) {
        let colors = array<vec3<f32>, 5>(
            vec3<f32>(0.22, 0.98, 0.92), vec3<f32>(0.25, 0.68, 1.00),
            vec3<f32>(0.32, 0.96, 0.56), vec3<f32>(0.42, 0.88, 1.00),
            vec3<f32>(1.00, 0.58, 0.28)
        );
        for (var i = 0; i < 5; i = i + 1) {
            let fi = f32(i) - 2.0;
            let sp = vec2<f32>(pc.x + 0.14, pc.y + fi * 0.045);
            let ux = clamp((p.x - sp.x) / 0.85, 0.0, 1.0);
            let ly = mix(sp.y, pc.y + fi * 0.26, ux * ux * (3.0 - 2.0 * ux));
            let d_l = abs(p.y - ly);
            let pulse = exp(-abs(p.x - (sp.x + fract(t * 0.6 * freq - f32(i) * 0.14) * 1.95)) * 12.0) * 1.8;
            col += colors[i] * (exp(-d_l * 115.0) * (3.0 + pulse * 3.0) + exp(-d_l * 18.0) * 0.60);
        }
    }
    return col;
}

// Scene 6: Classic Analog CRT Power-Off Collapse
fn scene_crt_poweroff(p: vec2<f32>, t: f32, duration: f32) -> vec3<f32> {
    var col = vec3<f32>(0.0);
    let u_t = clamp(t / max(duration, 0.1), 0.0, 1.0);
    if (u_t < 0.45) {
        let k = u_t / 0.45;
        let half_h = mix(0.65, 0.006, k * k);
        col += vec3<f32>(0.78, 0.99, 1.0) * exp(-max(abs(p.y) - half_h, 0.0) * 120.0) * mix(1.2, 4.5, k);
    } else {
        let k = (u_t - 0.45) / 0.55;
        let half_w = mix(1.80, 0.015, k * k);
        let fade = 1.0 - smoothstep(0.65, 1.0, k);
        col += vec3<f32>(0.82, 0.99, 1.0) * (exp(-sd_segment(p, vec2<f32>(-half_w, 0.0), vec2<f32>(half_w, 0.0)) * 140.0) * 5.0 * fade + exp(-length(p) * 18.0) * 3.5 * fade);
    }
    return col;
}

fn eval_stage_a(
    uv_raw: vec2<f32>,
    scene_id: u32,
    raw_time: f32,
    duration: f32,
    crt_strength: f32,
    accent_in: vec3<f32>,
    beat_pulse: f32,
    params: array<vec4<f32>, 4>,
) -> vec3<f32> {
    let aspect = f32(u.width) / f32(u.height);
    let speed = max(params[0].x, 0.0);
    let intensity = max(params[0].y, 0.0);
    let scale = max(params[0].z, 0.05);
    let freq = max(params[0].w, 0.05);
    let hue_shift = params[1].w;

    let t = raw_time * speed;
    let accent = rotate_hue(accent_in, hue_shift);

    var uv = uv_raw;
    let pc = uv * 2.0 - 1.0;
    uv = (pc * (1.0 + dot(pc, pc) * 0.024 * crt_strength)) * 0.5 + 0.5;
    uv.x += sin(uv.y * 24.0 * freq - t * 6.0) * 0.0010 * crt_strength;

    let custom_offset = vec2<f32>(
        params[2].x * 0.08 - params[2].z * 0.06,
        params[2].y * 0.08 - params[2].w * 0.06,
    );
    let p = vec2<f32>((uv.x * 2.0 - 1.0) * aspect, 1.0 - uv.y * 2.0) / scale + custom_offset;

    var col = vec3<f32>(0.0);
    if (scene_id == 1u)      { col = scene_crystal_field(p, t, accent, freq); }
    else if (scene_id == 2u) { col = scene_shield_block(p, t, accent, freq); }
    else if (scene_id == 3u) { col = scene_crt_metric(p, t, accent, freq); }
    else if (scene_id == 4u) { col = scene_speed_beam(p, t, accent, freq); }
    else if (scene_id == 5u) { col = scene_prism_split(p, t, accent, freq); }
    else                     { col = scene_crt_poweroff(p, t, duration); }

    col *= intensity * (1.0 + beat_pulse * 0.35);

    if (scene_id != 6u) {
        col += accent * exp(-t * 8.0) * 1.1 * intensity;
        if (duration > 1e-4) {
            let end_edge0 = min(max(duration - 0.25, 0.0), duration - 1e-4);
            col += accent * smoothstep(end_edge0, duration, t) * 1.2 * intensity;
        }
    }

    // Custom parameter slots 8..15 (identity when zero)
    let custom_mag = abs(params[2].x) + abs(params[2].y) + abs(params[2].z) + abs(params[2].w)
        + abs(params[3].x) + abs(params[3].y) + abs(params[3].z) + abs(params[3].w);
    if (custom_mag > 1e-6) {
        let custom_phase = params[2].x * 0.7 + params[2].y * 1.3 + params[2].z * 1.9 + params[2].w * 2.3;
        let custom_tint = params[3].x * vec3<f32>(0.45, -0.25, 0.35)
            + params[3].y * vec3<f32>(-0.30, 0.45, 0.25)
            + params[3].z * vec3<f32>(0.25, 0.35, -0.40)
            + params[3].w * vec3<f32>(0.35, 0.35, 0.35);
        let wave = 0.5 + 0.5 * sin(length(p) * 8.0 + custom_phase + p.x * 2.0);
        col += accent * (0.14 * min(custom_mag, 3.0) * wave);
        col = max(col + custom_tint * (0.28 * wave), vec3<f32>(0.0));
    }

    return col;
}

fn unpack_rgba(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(packed & 255u) / 255.0,
        f32((packed >> 8u) & 255u) / 255.0,
        f32((packed >> 16u) & 255u) / 255.0,
        f32((packed >> 24u) & 255u) / 255.0
    );
}

fn pack_rgbe(col: vec3<f32>) -> u32 {
    let c = max(col, vec3<f32>(0.0));
    let v = max(c.r, max(c.g, c.b));
    if (v < 1e-32) {
        return 0u;
    }
    let exp_f = ceil(log2(v));
    let exp_i = clamp(i32(exp_f) + 128, 0, 255);
    let scale = exp2(f32(exp_i - 128));
    let r = u32(clamp(round((c.r / scale) * 255.0), 0.0, 255.0));
    let g = u32(clamp(round((c.g / scale) * 255.0), 0.0, 255.0));
    let b = u32(clamp(round((c.b / scale) * 255.0), 0.0, 255.0));
    return r | (g << 8u) | (b << 16u) | (u32(exp_i) << 24u);
}

fn unpack_rgbe(packed: u32) -> vec3<f32> {
    let e = (packed >> 24u) & 255u;
    if (e == 0u && (packed & 0x00FFFFFFu) == 0u) {
        return vec3<f32>(0.0);
    }
    let scale = exp2(f32(i32(e) - 128));
    let r = (f32(packed & 255u) / 255.0) * scale;
    let g = (f32((packed >> 8u) & 255u) / 255.0) * scale;
    let b = (f32((packed >> 16u) & 255u) / 255.0) * scale;
    return vec3<f32>(r, g, b);
}

fn sample_overlay(gx: i32, gy: i32) -> vec4<f32> {
    let x = clamp(gx, 0, i32(u.width) - 1);
    let y = clamp(gy, 0, i32(u.height) - 1);
    return unpack_rgba(overlay_rgba[u32(y) * u.width + u32(x)]);
}

fn sample_layer_a_uv(uv: vec2<f32>) -> vec4<f32> {
    let x = clamp(i32(floor(uv.x * f32(u.width))), 0, i32(u.width) - 1);
    let y = clamp(i32(floor(uv.y * f32(u.height))), 0, i32(u.height) - 1);
    return unpack_rgba(layer_a_rgba[u32(y) * u.width + u32(x)]);
}

fn sample_layer_b_uv(uv: vec2<f32>) -> vec4<f32> {
    let x = clamp(i32(floor(uv.x * f32(u.width))), 0, i32(u.width) - 1);
    let y = clamp(i32(floor(uv.y * f32(u.height))), 0, i32(u.height) - 1);
    return unpack_rgba(layer_b_rgba[u32(y) * u.width + u32(x)]);
}

fn eval_scene_a_ab(uv: vec2<f32>, idx: u32) -> vec3<f32> {
    if ((tr.mode_flags & 1u) != 0u) {
        let px = clamp(i32(floor(uv.x * f32(u.width))), 0, i32(u.width) - 1);
        let py = clamp(i32(floor(uv.y * f32(u.height))), 0, i32(u.height) - 1);
        return unpack_rgbe(layer_a_rgba[u32(py) * u.width + u32(px)]);
    }
    var col = eval_stage_a(
        uv,
        u.scene_id,
        u.time,
        u.duration,
        u.crt_strength,
        vec3<f32>(u.accent_r, u.accent_g, u.accent_b),
        u.beat_pulse,
        u.params,
    );
    if ((tr.mode_flags & 4u) != 0u) {
        let lay = unpack_rgba(layer_a_rgba[idx]);
        if (lay.a > 0.0) {
            let lin = pow(lay.rgb, vec3<f32>(2.2));
            col = mix(col, lin, lay.a);
        }
    }
    return col;
}

fn eval_scene_b_ab(uv: vec2<f32>, idx: u32) -> vec3<f32> {
    if ((tr.mode_flags & 2u) != 0u) {
        let px = clamp(i32(floor(uv.x * f32(u.width))), 0, i32(u.width) - 1);
        let py = clamp(i32(floor(uv.y * f32(u.height))), 0, i32(u.height) - 1);
        return unpack_rgbe(layer_b_rgba[u32(py) * u.width + u32(px)]);
    }
    var col = eval_stage_a(
        uv,
        tr.b_scene_id,
        tr.b_time,
        tr.b_duration,
        tr.b_crt_strength,
        vec3<f32>(tr.b_accent_r, tr.b_accent_g, tr.b_accent_b),
        tr.b_beat_pulse,
        tr.b_params,
    );
    if ((tr.mode_flags & 8u) != 0u) {
        let lay = unpack_rgba(layer_b_rgba[idx]);
        if (lay.a > 0.0) {
            let lin = pow(lay.rgb, vec3<f32>(2.2));
            col = mix(col, lin, lay.a);
        }
    }
    return col;
}

fn eval_scene_a_ab_at_uv(uv: vec2<f32>) -> vec3<f32> {
    if ((tr.mode_flags & 1u) != 0u) {
        let px = clamp(i32(floor(uv.x * f32(u.width))), 0, i32(u.width) - 1);
        let py = clamp(i32(floor(uv.y * f32(u.height))), 0, i32(u.height) - 1);
        return unpack_rgbe(layer_a_rgba[u32(py) * u.width + u32(px)]);
    }
    var col = eval_stage_a(
        uv,
        u.scene_id,
        u.time,
        u.duration,
        u.crt_strength,
        vec3<f32>(u.accent_r, u.accent_g, u.accent_b),
        u.beat_pulse,
        u.params,
    );
    if ((tr.mode_flags & 4u) != 0u) {
        let lay = sample_layer_a_uv(uv);
        if (lay.a > 0.0) {
            let lin = pow(lay.rgb, vec3<f32>(2.2));
            col = mix(col, lin, lay.a);
        }
    }
    return col;
}

fn eval_scene_b_ab_at_uv(uv: vec2<f32>) -> vec3<f32> {
    if ((tr.mode_flags & 2u) != 0u) {
        let px = clamp(i32(floor(uv.x * f32(u.width))), 0, i32(u.width) - 1);
        let py = clamp(i32(floor(uv.y * f32(u.height))), 0, i32(u.height) - 1);
        return unpack_rgbe(layer_b_rgba[u32(py) * u.width + u32(px)]);
    }
    var col = eval_stage_a(
        uv,
        tr.b_scene_id,
        tr.b_time,
        tr.b_duration,
        tr.b_crt_strength,
        vec3<f32>(tr.b_accent_r, tr.b_accent_g, tr.b_accent_b),
        tr.b_beat_pulse,
        tr.b_params,
    );
    if ((tr.mode_flags & 8u) != 0u) {
        let lay = sample_layer_b_uv(uv);
        if (lay.a > 0.0) {
            let lin = pow(lay.rgb, vec3<f32>(2.2));
            col = mix(col, lin, lay.a);
        }
    }
    return col;
}

// Auxiliary entry point: render Stage A linear HDR into out_pixels as RGBE8
// when Stage B layers require non-Normal blend modes over procedural Stage A.
@compute @workgroup_size(16, 16, 1)
fn stage_a_rgbe(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) { return; }
    let uv_raw = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) / vec2<f32>(f32(u.width), f32(u.height));
    var col = vec3<f32>(0.0);
    if ((tr.mode_flags & 16u) != 0u) {
        col = eval_stage_a(
            uv_raw,
            tr.b_scene_id,
            tr.b_time,
            tr.b_duration,
            tr.b_crt_strength,
            vec3<f32>(tr.b_accent_r, tr.b_accent_g, tr.b_accent_b),
            tr.b_beat_pulse,
            tr.b_params,
        );
    } else {
        col = eval_stage_a(
            uv_raw,
            u.scene_id,
            u.time,
            u.duration,
            u.crt_strength,
            vec3<f32>(u.accent_r, u.accent_g, u.accent_b),
            u.beat_pulse,
            u.params,
        );
    }
    out_pixels[gid.y * u.width + gid.x] = pack_rgbe(col);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) { return; }
    let idx = gid.y * u.width + gid.x;
    let uv_raw = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) / vec2<f32>(f32(u.width), f32(u.height));

    // Stage A + Stage B (with optional overlapping scene transition)
    var col = vec3<f32>(0.0);
    if (tr.is_active == 0u) {
        col = eval_scene_a_ab(uv_raw, idx);
    } else {
        let p = clamp(tr.progress, 0.0, 1.0);
        if (tr.kind == 1u) {
            // Slide
            var delta = vec2<f32>(-1.0, 0.0);
            if (tr.dir_code == 1u) { delta = vec2<f32>(1.0, 0.0); }
            else if (tr.dir_code == 2u) { delta = vec2<f32>(0.0, -1.0); }
            else if (tr.dir_code == 3u) { delta = vec2<f32>(0.0, 1.0); }

            let uv_a = uv_raw - delta * p;
            let uv_b = uv_raw - delta * (p - 1.0);
            let in_b = uv_b.x >= 0.0 && uv_b.x <= 1.0 && uv_b.y >= 0.0 && uv_b.y <= 1.0;
            if (in_b) {
                col = eval_scene_b_ab_at_uv(uv_b);
            } else {
                col = eval_scene_a_ab_at_uv(clamp(uv_a, vec2<f32>(0.0), vec2<f32>(1.0)));
            }
        } else if (tr.kind == 2u) {
            // Wipe
            var coord = uv_raw.x;
            if (tr.dir_code == 1u) { coord = 1.0 - uv_raw.x; }
            else if (tr.dir_code == 2u) { coord = uv_raw.y; }
            else if (tr.dir_code == 3u) { coord = 1.0 - uv_raw.y; }
            let mask = smoothstep(p - 0.02, p + 0.02, coord);
            let col_a = eval_scene_a_ab(uv_raw, idx);
            let col_b = eval_scene_b_ab(uv_raw, idx);
            col = mix(col_b, col_a, mask);
        } else if (tr.kind == 3u) {
            // Glitch
            let slice_id = floor(uv_raw.y * 36.0) + floor(p * 24.0) * 17.0;
            let n = hash11(slice_id);
            let burst = sin(p * PI);
            let jitter = (n - 0.5) * 0.09 * burst;
            let uv_j = vec2<f32>(clamp(uv_raw.x + jitter, 0.0, 1.0), uv_raw.y);
            let col_a = eval_scene_a_ab_at_uv(uv_j);
            let col_b = eval_scene_b_ab_at_uv(uv_j);
            let pick = step(n, p);
            col = mix(col_a, col_b, pick);
            if (abs(jitter) > 0.015) {
                col.r *= 1.15;
                col.b *= 0.90;
            }
        } else if (tr.kind == 4u) {
            // Dissolve
            let n = hash21(vec2<f32>(f32(gid.x), f32(gid.y)));
            let mask = smoothstep(p - 0.05, p + 0.05, n);
            let col_a = eval_scene_a_ab(uv_raw, idx);
            let col_b = eval_scene_b_ab(uv_raw, idx);
            col = mix(col_b, col_a, mask);
        } else {
            // Crossfade (default)
            let col_a = eval_scene_a_ab(uv_raw, idx);
            let col_b = eval_scene_b_ab(uv_raw, idx);
            col = mix(col_a, col_b, p);
        }
    }

    // Stage C: GPU-accelerated Text Overlay & Subtitle Composite + 9-Tap Optical Bloom Glow
    // Skip all 9 VRAM reads when overlay is empty (mode_flags bit 5 == 0).
    if ((tr.mode_flags & 32u) != 0u) {
        let ix = i32(gid.x);
        let iy = i32(gid.y);
        let ov = sample_overlay(ix, iy);
        var glow_acc = 0.0;
        let rad = 5;
        glow_acc += sample_overlay(ix - rad, iy).a + sample_overlay(ix + rad, iy).a;
        glow_acc += sample_overlay(ix, iy - rad).a + sample_overlay(ix, iy + rad).a;
        glow_acc += sample_overlay(ix - rad, iy - rad).a + sample_overlay(ix + rad, iy + rad).a;
        glow_acc += sample_overlay(ix - rad, iy + rad).a + sample_overlay(ix + rad, iy - rad).a;
        let intensity_c = max(u.params[0].y, 0.0);
        let bloom = (glow_acc * 0.125) * 0.72 * intensity_c;
        let accent_c = rotate_hue(vec3<f32>(u.accent_r, u.accent_g, u.accent_b), u.params[1].w);
        col *= 1.0 - clamp(bloom * 0.75, 0.0, 0.65);
        col += accent_c * bloom;
        col = mix(col, ov.rgb * 1.45, ov.a);
    }

    // Stage D: Optional ACES Filmic Tone Mapping + CRT Scanlines + Vignette + 1/2.2 Gamma + sRGB Film Grain
    let exposure = max(u.params[1].x, 0.0);
    if ((u._u_pad & 1u) != 0u) {
        col = col * exposure;
    } else {
        col = aces_tonemap(col * 1.12 * exposure);
    }

    let eff_crt = select(u.crt_strength, mix(u.crt_strength, tr.b_crt_strength, tr.progress), tr.is_active != 0u);
    let eff_vignette = max(u.params[1].z, 0.0);
    let eff_grain = max(u.params[1].y, 0.0);
    let is_poweroff_only = (u.scene_id == 6u) && (tr.is_active == 0u);

    if (!is_poweroff_only) {
        col *= 1.0 - (0.12 * eff_crt) * (0.5 + 0.5 * sin(uv_raw.y * f32(u.height) * PI * 0.90));
        let vp = uv_raw * 2.0 - 1.0;
        col *= clamp(1.0 - dot(vp * vec2<f32>(0.58, 0.70), vp * vec2<f32>(0.58, 0.70)) * 0.45 * eff_vignette, 0.15, 1.0);
    }

    var srgb = pow(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    if (!is_poweroff_only) {
        let grain = (hash21(uv_raw * vec2<f32>(f32(u.width), f32(u.height)) + u.time * 13.7) - 0.5) * 0.014 * eff_grain;
        srgb = clamp(srgb + grain, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let r = u32(round(srgb.r * 255.0));
    let g = u32(round(srgb.g * 255.0));
    let b = u32(round(srgb.b * 255.0));
    out_pixels[idx] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
