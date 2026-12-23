// GPU effects, Skin Retouch's smoothing: see src/fx_skin.rs. Every kernel mirrors a step of
// skin_retouch::smooth operation for operation. The skin mask (bytes, three per f32 of `data`)
// comes from the CPU analysis; the crop is the square `side` × `side` at (x0, y0) of `src`.
//
// u[0] = (x0, y0, side, linear working space); u[1] = (stage, tap radius);
// f[0] = (k, k · BLOTCH, RELIEF, MIN_WEIGHT).

fn fsk_luma(c: vec3<f32>) -> f32 {
    return 0.299 * c.x + 0.587 * c.y + 0.114 * c.z;
}

// Mask byte `i` of the crop, as m = byte / 255.
fn fsk_mask(i: u32) -> f32 {
    let at = i / 3u;
    if (at >= arrayLength(&data)) {
        return 0.0;
    }
    let v = u32(data[at]);
    return f32((v >> (8u * (i % 3u))) & 255u) / 255.0;
}

// The straight sRGB-encoded colour and the weight m of crop pixel `i` (smooth's first loop):
// zero where the mask is 0, the pixel transparent or its colour not finite. Finiteness is
// read from the loaded texel's bits: a driver may assume arithmetic results are finite and fold
// the same test on the quotient away. The test comes before the sRGB transfer in both working
// spaces, as on the CPU: the transfer maps NaN to a finite value.
fn fsk_pixel(p: vec4<f32>, i: u32) -> vec4<f32> {
    let m = fsk_mask(i);
    if (!(m > 0.0) || fsk_unusable(p)) {
        return vec4<f32>(0.0);
    }
    var s = p.xyz / p.w;
    if (P.u[0].w != 0u) {
        s = vec3<f32>(linear_to_srgb(s.x), linear_to_srgb(s.y), linear_to_srgb(s.z));
    }
    return vec4<f32>(s, m);
}

// The CPU's rejection of a pixel: not opaque enough, a non-finite channel, or a colour whose
// un-premultiplied value overflows (a finite colour over a tiny alpha). The overflow is tested
// before dividing, so no infinite quotient has to be recognised.
fn fsk_unusable(p: vec4<f32>) -> bool {
    let mag = bitcast<vec4<u32>>(p) & vec4<u32>(0x7fffffffu);
    return !(p.w > 1e-6) || any(mag >= vec4<u32>(0x7f800000u)) || any(abs(p.xyz) > vec3<f32>(p.w * bitcast<f32>(0x7f7fffffu)));
}

// tanh without overflow for large arguments.
fn fsk_tanh(x: f32) -> f32 {
    let t = exp(-2.0 * abs(x));
    let r = (1.0 - t) / (1.0 + t);
    return select(r, -r, x < 0.0);
}

// Reflect-101 (dcb|abcd|cba) index of `i` on `n` samples.
fn fsk_reflect(i: i32, n: i32) -> i32 {
    if (n <= 1) {
        return 0;
    }
    let p = 2 * (n - 1);
    let j = imod(i, p);
    return select(j, p - j, j >= n);
}

// One blur's normalised result `g` folded into the accumulator `a`. The blurs run widest
// luma band first: g3 → (y3); g2 → (y2, b2); g1 → (g1, cut); gT → (gT − g1, cut). Stage 4
// is a plain result (the quarter grid, before it is resized).
fn fsk_stage(g: vec3<f32>, a: vec4<f32>) -> vec4<f32> {
    switch P.u[1].x {
        case 0u: {
            return vec4<f32>(fsk_luma(g), 0.0, 0.0, 0.0);
        }
        case 1u: {
            let y2 = fsk_luma(g);
            return vec4<f32>(y2, y2 - a.x, 0.0, 0.0);
        }
        case 2u: {
            let cut = P.f[0].x * (fsk_luma(g) - a.x) + P.f[0].y * a.y;
            let relief = P.f[0].z;
            return vec4<f32>(g, relief * fsk_tanh(cut / relief));
        }
        case 3u: {
            return vec4<f32>(g - a.xyz, a.w);
        }
        default: {
            return vec4<f32>(g, 0.0);
        }
    }
}

fn fsk_inside(p: vec2<i32>) -> bool {
    let d = out_dims();
    return p.x < d.x && p.y < d.y;
}

// The crop as (straight sRGB colour, m).
@compute @workgroup_size(16, 16)
fn fsk_prep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = vec2<i32>(gid.xy);
    if (!fsk_inside(p)) {
        return;
    }
    let px = textureLoad(src, vec2<i32>(i32(P.u[0].x) + p.x, i32(P.u[0].y) + p.y), 0);
    textureStore(out, p, fsk_pixel(px, gid.y * P.u[0].z + gid.x));
}

// The quarter grid: each cell the mean of its 4×4 block, colour and weight separately.
@compute @workgroup_size(16, 16)
fn fsk_quarter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = vec2<i32>(gid.xy);
    if (!fsk_inside(p)) {
        return;
    }
    var acc = vec3<f32>(0.0);
    var wa = 0.0;
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            let s = textureLoad(src, vec2<i32>(4 * p.x + x, 4 * p.y + y), 0);
            wa += s.w;
            acc += s.xyz;
        }
    }
    textureStore(out, p, vec4<f32>(acc / 16.0, wa / 16.0));
}

// Horizontal Gaussian of (colour · m, m); the weights are `data`.
@compute @workgroup_size(16, 16)
fn fsk_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = vec2<i32>(gid.xy);
    if (!fsk_inside(p)) {
        return;
    }
    let n = out_dims().x;
    let r = i32(P.u[1].y);
    var acc = vec4<f32>(0.0);
    for (var t = 0; t <= 2 * r; t++) {
        let s = textureLoad(src, vec2<i32>(fsk_reflect(p.x + t - r, n), p.y), 0);
        acc += data[t] * vec4<f32>(s.xyz * s.w, s.w);
    }
    textureStore(out, p, acc);
}

// Vertical Gaussian, then the division by the blurred weight, folded into the accumulator `aux`.
@compute @workgroup_size(16, 16)
fn fsk_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = vec2<i32>(gid.xy);
    if (!fsk_inside(p)) {
        return;
    }
    let n = out_dims().y;
    let r = i32(P.u[1].y);
    var acc = vec4<f32>(0.0);
    for (var t = 0; t <= 2 * r; t++) {
        acc += data[t] * textureLoad(src, vec2<i32>(p.x, fsk_reflect(p.y + t - r, n)), 0);
    }
    let g = acc.xyz / max(acc.w, P.f[0].w);
    textureStore(out, p, fsk_stage(g, tex_get(aux, p.x, p.y)));
}

// The quarter grid's result resized back to the crop (INTER_LINEAR; `data` holds the taps
// (first, second, weight of the second) per index), folded into the accumulator `aux`.
@compute @workgroup_size(16, 16)
fn fsk_up(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = vec2<i32>(gid.xy);
    if (!fsk_inside(p)) {
        return;
    }
    let tx = vec3<f32>(data[3 * p.x], data[3 * p.x + 1], data[3 * p.x + 2]);
    let ty = vec3<f32>(data[3 * p.y], data[3 * p.y + 1], data[3 * p.y + 2]);
    let xa = i32(tx.x);
    let xb = i32(tx.y);
    let ya = i32(ty.x);
    let yb = i32(ty.y);
    let aa = textureLoad(src, vec2<i32>(xa, ya), 0).xyz;
    let ab = textureLoad(src, vec2<i32>(xb, ya), 0).xyz;
    let ba = textureLoad(src, vec2<i32>(xa, yb), 0).xyz;
    let bb = textureLoad(src, vec2<i32>(xb, yb), 0).xyz;
    let a = aa + (ab - aa) * tx.z;
    let b = ba + (bb - ba) * tx.z;
    textureStore(out, p, fsk_stage(a + (b - a) * ty.z, tex_get(aux, p.x, p.y)));
}

// The whole buffer: treated crop pixels get the luma cut and the chroma evening (`aux` =
// (gT − g1, cut)); everything else is copied.
@compute @workgroup_size(16, 16)
fn fsk_final(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = vec2<i32>(gid.xy);
    if (!fsk_inside(p)) {
        return;
    }
    let px = textureLoad(src, p, 0);
    let side = i32(P.u[0].z);
    let q = p - vec2<i32>(i32(P.u[0].x), i32(P.u[0].y));
    if (q.x < 0 || q.y < 0 || q.x >= side || q.y >= side) {
        textureStore(out, p, px);
        return;
    }
    let c = fsk_pixel(px, u32(q.y * side + q.x));
    let mv = c.w;
    if (!(mv > 0.0)) {
        textureStore(out, p, px);
        return;
    }
    let a = textureLoad(aux, q, 0);
    let d = a.xyz;
    let k = P.f[0].x;
    let yd = fsk_luma(d);
    let dy = -mv * a.w;
    let dcr = mv * k * (d.x - yd) * 0.713;
    let dcb = mv * k * (d.z - yd) * 0.564;
    var o = vec3<f32>(c.x + dy + 1.403 * dcr, c.y + dy - 0.714 * dcr - 0.344 * dcb, c.z + dy + 1.773 * dcb);
    if (P.u[0].w != 0u) {
        o = vec3<f32>(srgb_to_linear(o.x), srgb_to_linear(o.y), srgb_to_linear(o.z));
    }
    textureStore(out, p, vec4<f32>(o * px.w, px.w));
}

// Spot healing (spots::apply_heal): `data` = [count, count × (x0, y0, w, h, first), then per
// patch pixel (Δr, Δg, Δb, healed)], the changes of the straight sRGB colour planned on the CPU.
// A healed pixel gets every patch's change in order; every other pixel is copied.
@compute @workgroup_size(16, 16)
fn fsk_heal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = vec2<i32>(gid.xy);
    if (!fsk_inside(p)) {
        return;
    }
    let px = textureLoad(src, p, 0);
    let len = arrayLength(&data);
    let n = u32(data[0]);
    var c = vec3<f32>(0.0);
    var healed = false;
    for (var i = 0u; i < n; i++) {
        let at = 1u + 5u * i;
        if (at + 4u >= len) {
            break;
        }
        let q = p - vec2<i32>(i32(data[at]), i32(data[at + 1u]));
        let w = i32(data[at + 2u]);
        if (q.x < 0 || q.y < 0 || q.x >= w || q.y >= i32(data[at + 3u])) {
            continue;
        }
        let k = u32(data[at + 4u]) + 4u * u32(q.y * w + q.x);
        if (k + 3u >= len || !(data[k + 3u] > 0.0)) {
            continue;
        }
        if (!healed) {
            // The CPU's test, as fsk_pixel's.
            if (fsk_unusable(px)) {
                break;
            }
            c = px.xyz / px.w;
            if (P.u[0].w != 0u) {
                c = vec3<f32>(linear_to_srgb(c.x), linear_to_srgb(c.y), linear_to_srgb(c.z));
            }
            healed = true;
        }
        c += vec3<f32>(data[k], data[k + 1u], data[k + 2u]);
    }
    if (!healed) {
        textureStore(out, p, px);
        return;
    }
    if (P.u[0].w != 0u) {
        c = vec3<f32>(srgb_to_linear(c.x), srgb_to_linear(c.y), srgb_to_linear(c.z));
    }
    textureStore(out, p, vec4<f32>(c * px.w, px.w));
}
