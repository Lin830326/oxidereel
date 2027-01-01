// OxideReel Stage B GPU 2D Layer Compositor Shader (WGSL)
// Handles per-layer Fit/Crop/Ken Burns bilinear sampling, affine transform (rotate/scale/translate),
// chroma key, color filters, SDF border_radius, layer masks (Alpha/InvertedAlpha/Luma),
// and all 5 blend modes (Normal, Multiply, Screen, Overlay, Add) in straight RGBA8 or linear HDR RGBE8.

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

    inv0: vec4<f32>, // (a, b, tx, 0)
    inv1: vec4<f32>, // (c, d, ty, 0)

    src_uv: vec4<f32>,   // (u0, v0, u1, v1)
    dst_rect: vec4<f32>, // (dx0, dy0, dx1, dy1)

    ck_params: vec4<f32>, // (key_cb, key_cr, similarity, smoothness)
    ck_extra: vec4<f32>,  // (spill, green_dominant, 0, 0)

    flt_params0: vec4<f32>, // (brightness, contrast, saturation, grayscale)
    flt_params1: vec4<f32>, // (sepia, vignette, 0, 0)

    // flags:
    // bit 0 (1u):  pixel_aligned (exact translation, no edge_aa)
    // bit 1 (2u):  source_identity (src_w == layer_w && src_h == layer_h && full UV/dst_rect)
    // bit 2 (4u):  has_chroma_key
    // bit 3 (8u):  has_filters
    // bit 4 (16u): dst_is_rgbe (linear HDR RGBE8 canvas)
    flags: u32,
    blend_mode: u32, // 0=Normal, 1=Multiply, 2=Screen, 3=Overlay, 4=Add
    mask_mode: u32,  // 0=None, 1=Alpha, 2=InvertedAlpha, 3=Luma
    _pad: u32,
};

@group(0) @binding(0) var<uniform> sb: StageBUniforms;
@group(0) @binding(1) var<storage, read> src_rgba: array<u32>;
@group(0) @binding(2) var<storage, read> mask_rgba: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst_buf: array<u32>;

fn unpack_rgba(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(packed & 255u) / 255.0,
        f32((packed >> 8u) & 255u) / 255.0,
        f32((packed >> 16u) & 255u) / 255.0,
        f32((packed >> 24u) & 255u) / 255.0
    );
}

fn pack_rgba(c: vec4<f32>) -> u32 {
    let r = u32(round(clamp(c.r, 0.0, 1.0) * 255.0));
    let g = u32(round(clamp(c.g, 0.0, 1.0) * 255.0));
    let b = u32(round(clamp(c.b, 0.0, 1.0) * 255.0));
    let a = u32(round(clamp(c.a, 0.0, 1.0) * 255.0));
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

fn unpack_rgbe(packed: u32) -> vec3<f32> {
    let e = (packed >> 24u) & 255u;
    if (e == 0u && (packed & 0x00FFFFFFu) == 0u) {
        return vec3<f32>(0.0);
    }
    let scale = exp2(f32(i32(e) - 128));
    return vec3<f32>(
        (f32(packed & 255u) / 255.0) * scale,
        (f32((packed >> 8u) & 255u) / 255.0) * scale,
        (f32((packed >> 16u) & 255u) / 255.0) * scale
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

fn fetch_src(x: u32, y: u32) -> vec4<f32> {
    return unpack_rgba(src_rgba[y * sb.src_w + x]);
}

fn sample_src_bilinear_premul(fx: f32, fy: f32) -> vec4<f32> {
    let max_x = f32(sb.src_w - 1u);
    let max_y = f32(sb.src_h - 1u);
    let fx_c = clamp(fx, 0.0, max_x);
    let fy_c = clamp(fy, 0.0, max_y);
    let x0 = u32(floor(fx_c));
    let y0 = u32(floor(fy_c));
    let x1 = min(x0 + 1u, sb.src_w - 1u);
    let y1 = min(y0 + 1u, sb.src_h - 1u);
    let tx = fx_c - f32(x0);
    let ty = fy_c - f32(y0);

    let p00 = fetch_src(x0, y0);
    let p10 = fetch_src(x1, y0);
    let p01 = fetch_src(x0, y1);
    let p11 = fetch_src(x1, y1);

    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;

    let out_a = w00 * p00.a + w10 * p10.a + w01 * p01.a + w11 * p11.a;
    if (out_a <= 1e-6) {
        return vec4<f32>(0.0);
    }
    let premul = p00.rgb * (w00 * p00.a)
        + p10.rgb * (w10 * p10.a)
        + p01.rgb * (w01 * p01.a)
        + p11.rgb * (w11 * p11.a);
    return vec4<f32>(clamp(premul / out_a, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(out_a, 0.0, 1.0));
}

fn overlay_chan(dc: f32, sc: f32) -> f32 {
    let d_c = clamp(dc, 0.0, 1.0);
    if (d_c < 0.5) {
        return 2.0 * d_c * sc;
    }
    return 1.0 - 2.0 * (1.0 - d_c) * (1.0 - sc);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= sb.roi_w || gid.y >= sb.roi_h) {
        return;
    }
    let cx_u = sb.roi_x0 + gid.x;
    let cy_u = sb.roi_y0 + gid.y;
    if (cx_u >= sb.canvas_w || cy_u >= sb.canvas_h) {
        return;
    }

    let cx = f32(cx_u) + 0.5;
    let cy = f32(cy_u) + 0.5;
    let lx = sb.inv0.x * cx + sb.inv0.y * cy + sb.inv0.z;
    let ly = sb.inv1.x * cx + sb.inv1.y * cy + sb.inv1.z;

    if (lx < 0.0 || lx >= sb.layer_w || ly < 0.0 || ly >= sb.layer_h) {
        return;
    }

    let pixel_aligned = (sb.flags & 1u) != 0u;
    let source_identity = (sb.flags & 2u) != 0u;

    var col: vec4<f32>;
    if (source_identity) {
        if (pixel_aligned) {
            let sx = min(u32(floor(lx)), sb.src_w - 1u);
            let sy = min(u32(floor(ly)), sb.src_h - 1u);
            col = fetch_src(sx, sy);
        } else {
            col = sample_src_bilinear_premul(lx - 0.5, ly - 0.5);
        }
    } else {
        let dw = max(sb.dst_rect.z - sb.dst_rect.x, 1e-5);
        let dh = max(sb.dst_rect.w - sb.dst_rect.y, 1e-5);
        let nx = (lx / sb.layer_w - sb.dst_rect.x) / dw;
        let ny = (ly / sb.layer_h - sb.dst_rect.y) / dh;
        if (nx < 0.0 || nx > 1.0 || ny < 0.0 || ny > 1.0) {
            return;
        }
        let u = sb.src_uv.x + (sb.src_uv.z - sb.src_uv.x) * nx;
        let v = sb.src_uv.y + (sb.src_uv.w - sb.src_uv.y) * ny;
        let fx = clamp(u, 0.0, 1.0) * f32(sb.src_w - 1u);
        let fy = clamp(v, 0.0, 1.0) * f32(sb.src_h - 1u);
        col = sample_src_bilinear_premul(fx, fy);
    }

    if (col.a <= 1e-6) {
        return;
    }

    // Optional chroma key
    if ((sb.flags & 4u) != 0u) {
        var r = col.r;
        var g = col.g;
        var b = col.b;
        let cb = -0.168736 * r - 0.331264 * g + 0.5 * b;
        let cr = 0.5 * r - 0.418688 * g - 0.081312 * b;
        let dcb = cb - sb.ck_params.x;
        let dcr = cr - sb.ck_params.y;
        let dist = sqrt(dcb * dcb + dcr * dcr);
        let u_ck = clamp((dist - sb.ck_params.z) / sb.ck_params.w, 0.0, 1.0);
        let ck_mask = u_ck * u_ck * (3.0 - 2.0 * u_ck);
        let spill = sb.ck_extra.x;
        if (spill > 0.0) {
            if (sb.ck_extra.y > 0.5) {
                let avg = 0.5 * (r + b);
                if (g > avg) {
                    g = g - (g - avg) * spill;
                }
            } else {
                let avg = 0.5 * (r + g);
                if (b > avg) {
                    b = b - (b - avg) * spill;
                }
            }
        }
        col = vec4<f32>(clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(1.0)), col.a * ck_mask);
        if (col.a <= 1e-6) {
            return;
        }
    }

    // Optional color filters (brightness, contrast, saturation, grayscale, sepia, vignette)
    if ((sb.flags & 8u) != 0u) {
        let bright = sb.flt_params0.x;
        let contrast = sb.flt_params0.y;
        let sat = sb.flt_params0.z;
        let gray = sb.flt_params0.w;
        let sepia = sb.flt_params1.x;
        let vig = sb.flt_params1.y;

        var rgb = col.rgb * bright;
        if (abs(contrast - 1.0) > 1e-4) {
            rgb = (rgb - 0.5) * contrast + 0.5;
        }
        if (abs(sat - 1.0) > 1e-4 || gray > 1e-4) {
            let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            if (abs(sat - 1.0) > 1e-4) {
                rgb = vec3<f32>(luma) + (rgb - vec3<f32>(luma)) * sat;
            }
            if (gray > 1e-4) {
                let luma2 = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
                rgb = mix(rgb, vec3<f32>(luma2), gray);
            }
        }
        if (sepia > 1e-4) {
            let srgb_sep = vec3<f32>(
                min(rgb.r * 0.393 + rgb.g * 0.769 + rgb.b * 0.189, 1.0),
                min(rgb.r * 0.349 + rgb.g * 0.686 + rgb.b * 0.168, 1.0),
                min(rgb.r * 0.272 + rgb.g * 0.534 + rgb.b * 0.131, 1.0)
            );
            rgb = mix(rgb, srgb_sep, sepia);
        }
        if (vig > 1e-4) {
            let nx_v = (lx / max(sb.layer_w, 1.0)) * 2.0 - 1.0;
            let ny_v = (ly / max(sb.layer_h, 1.0)) * 2.0 - 1.0;
            let d2 = nx_v * nx_v + ny_v * ny_v;
            let factor = clamp(1.0 - d2 * 0.35 * vig, 0.05, 1.0);
            rgb *= factor;
        }
        col = vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), col.a);
    }

    // Optional SDF border_radius in layer-local coordinates
    if (sb.border_radius > 0.0) {
        let r = min(sb.border_radius, min(sb.layer_w, sb.layer_h) * 0.5);
        let hx = max(sb.layer_w * 0.5 - r, 0.0);
        let hy = max(sb.layer_h * 0.5 - r, 0.0);
        let dx = abs(lx - sb.layer_w * 0.5) - hx;
        let dy = abs(ly - sb.layer_h * 0.5) - hy;
        let out_d = length(max(vec2<f32>(dx, dy), vec2<f32>(0.0)));
        let in_d = min(max(dx, dy), 0.0);
        let sdf = out_d + in_d - r;
        let cov = clamp(0.5 - sdf, 0.0, 1.0);
        col.a *= cov;
        if (col.a <= 1e-6) {
            return;
        }
    }

    // Layer opacity + affine edge anti-aliasing (disabled on exact pixel-aligned layers)
    var eff_a = col.a * sb.opacity;
    if (!pixel_aligned) {
        let edge_x = min(min(lx, sb.layer_w - lx), 1.0);
        let edge_y = min(min(ly, sb.layer_h - ly), 1.0);
        let edge_aa = clamp(min(edge_x, edge_y), 0.0, 1.0);
        eff_a *= edge_aa;
    }

    let dst_idx = cy_u * sb.canvas_w + cx_u;

    // Optional layer mask
    if (sb.mask_mode != 0u) {
        let m_px = unpack_rgba(mask_rgba[dst_idx]);
        var factor = m_px.a;
        if (sb.mask_mode == 2u) {
            factor = 1.0 - m_px.a;
        } else if (sb.mask_mode == 3u) {
            let luma = dot(m_px.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            factor = luma * m_px.a;
        }
        eff_a *= factor;
    }

    if (eff_a <= 1e-5) {
        return;
    }

    let sa = clamp(eff_a, 0.0, 1.0);

    // Composite into destination canvas (either linear HDR RGBE8 or straight RGBA8)
    if ((sb.flags & 16u) != 0u) {
        var d = unpack_rgbe(dst_buf[dst_idx]);
        let s_lin = pow(clamp(col.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
        if (sb.blend_mode == 1u) {
            // Multiply
            let b = d * s_lin;
            d = mix(d, b, sa);
        } else if (sb.blend_mode == 2u) {
            // Screen
            let b = vec3<f32>(1.0) - (vec3<f32>(1.0) - min(d, vec3<f32>(1.0))) * (vec3<f32>(1.0) - s_lin);
            d = mix(d, max(b, d), sa);
        } else if (sb.blend_mode == 3u) {
            // Overlay
            let b = vec3<f32>(
                overlay_chan(d.r, s_lin.r),
                overlay_chan(d.g, s_lin.g),
                overlay_chan(d.b, s_lin.b)
            );
            d = mix(d, b, sa);
        } else if (sb.blend_mode == 4u) {
            // Add
            d = d + s_lin * sa;
        } else {
            // Normal
            d = mix(d, s_lin, sa);
        }
        dst_buf[dst_idx] = pack_rgbe(d);
    } else {
        if (sa >= 0.998) {
            dst_buf[dst_idx] = pack_rgba(vec4<f32>(col.rgb, 1.0));
            return;
        }
        let d = unpack_rgba(dst_buf[dst_idx]);
        let out_a = sa + d.a * (1.0 - sa);
        if (out_a > 1e-6) {
            let out_rgb = (col.rgb * sa + d.rgb * d.a * (1.0 - sa)) / out_a;
            dst_buf[dst_idx] = pack_rgba(vec4<f32>(out_rgb, out_a));
        }
    }
}
