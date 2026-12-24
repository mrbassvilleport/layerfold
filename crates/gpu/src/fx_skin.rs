//! GPU effects, Skin Retouch (kernels in `shaders/fx_skin.wgsl`, every entry point prefixed
//! `fsk_`): the smoothing ([`effectcraft_effects::skin_retouch::smooth`]) runs on the GPU, the
//! analysis (the neural networks and the skin mask) stays on the CPU and is uploaded.
//!
//! The analysis needs the effect's input on the CPU: it is fetched through the effect host
//! (`self_at`, the layer up to this effect, as the time effects do) and hashed by the
//! analysis cache, so a slider drag only pays the fetch and the hash, never the networks. When
//! the fetched frame is not on the buffer's grid, the smoothing runs on the fetched frame (as
//! `fx_time` does); no host means the CPU effect renders.
//!
//! Passes: `fsk_prep` writes the crop as (straight sRGB colour, m); each of the four blurs is
//! `fsk_h` + `fsk_v` (weights from the CPU's own kernel in `data`), on the quarter grid
//! `fsk_quarter` + `fsk_h` + `fsk_v` + `fsk_up` (the CPU's bilinear taps in `data`). The blurs
//! run widest luma band first and each one's last pass folds its result into an accumulator
//! (`aux`), so the final pass needs one texture: `fsk_final` adds the luma cut and the chroma
//! change to the treated pixels and copies every other pixel of the buffer unchanged.
//!
//! The healing comes first (`fsk_heal`, one pass over the buffer). Its plan is made on the CPU
//! from the same fetched frame and its analysis (`skin_retouch::plan_frame`, the CPU effect's own
//! planning and its cache; the analysis runs whenever Blemishes is above 0, not only when
//! smoothing): the spots' patches (`spots::plan_heal`, whose skin plane keeps them off what is not
//! skin), then one window of the soft blemish filter (`spots::plan_soften`, planned from a CPU copy
//! of the frame with the patches applied). It is uploaded in `data`: a header (count, then per
//! window its rectangle and where its pixels start) and per window pixel the change of the straight
//! sRGB colour and a healed flag, four f32 each, cut to the pixels a window changes (a 1080p
//! frame's few spots: tens of kilobytes; the filter's window covers the changed part of the face,
//! a few megabytes). The kernel adds every window's change to the pixel in the CPU's order (the
//! filter's last), so the sums round as on the CPU; per pixel it reads one header per window and,
//! inside a window, its four floats. A plan past the storage-buffer limit or the exact-integer
//! range gives `None`: the whole frame renders on the CPU, by the same plan.

use effectcraft_effects::EffectCtx;
use effectcraft_effects::skin_retouch::spots::Heal;
use effectcraft_effects::skin_retouch::{self, Portrait};

use crate::context::{Enc, GpuImage, Params};
use crate::effects::GBuf;

/// Compute entry points in `fx_skin.wgsl`.
pub(crate) const KERNELS: &[&str] = &["fsk_prep", "fsk_quarter", "fsk_h", "fsk_v", "fsk_up", "fsk_final", "fsk_heal"];

/// The stage of a plain blur result (see `fsk_stage`).
const PLAIN: u32 = 4;
/// Header floats per patch (`x0, y0, w, h, first`).
const HEAL_HEADER: usize = 5;
/// Integers travel as f32: exact below 2^24.
const EXACT: usize = 1 << 24;

/// Smoothings that ran their kernels (tests check the GPU path really ran).
#[cfg(test)]
pub(crate) static RUNS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Healings that ran their kernel.
#[cfg(test)]
pub(crate) static HEALS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Run effect `id` ([`skin_retouch::ID`]); `None` = this frame renders on the CPU.
pub(crate) fn apply(e: &mut Enc, id: &str, ctx: &EffectCtx, b: GBuf) -> Option<GBuf> {
    if id != skin_retouch::ID {
        return None;
    }
    let k = (ctx.params.f("strength") / 100.0) as f32;
    let smoothing = !(k.is_nan() || k <= 0.0);
    // The CPU effect's pass-throughs: no skin model, or nothing to smooth or heal (Blemishes 0;
    // idle does not depend on the grid).
    if skin_retouch::models().1.is_none() || (!smoothing && skin_retouch::frame_healing(ctx, b.offset, b.scale).is_idle()) {
        return Some(b);
    }
    let host = ctx.env.host?;
    let frame = host.self_at(ctx.time, ctx.env.effect_index)?;
    let linear = ctx.env.working_linear;
    // Planned on the fetched frame's own grid, which the GPU works on below.
    let healing = skin_retouch::frame_healing(ctx, frame.offset, frame.scale);
    let (mut portraits, heals) = skin_retouch::plan_frame(&frame.img, &healing, smoothing, linear);
    if !smoothing {
        portraits.clear();
    }
    if portraits.is_empty() && heals.is_empty() {
        return Some(b);
    }
    let same_grid = frame.img.width == b.img.width
        && frame.img.height == b.img.height
        && (frame.scale - b.scale).abs() < 1e-9
        && (frame.offset[0] - b.offset[0]).abs() < 1e-6
        && (frame.offset[1] - b.offset[1]).abs() < 1e-6;
    let b = if same_grid { b } else { GBuf { img: e.g.upload_image(&frame.img)?, offset: frame.offset, scale: frame.scale } };
    let b = if heals.is_empty() { b } else { heal(e, b, &heals, linear)? };
    // (one after the other, as the CPU effect does with several faces)
    portraits.iter().try_fold(b, |b, p| smooth(e, b, p, k, linear))
}

/// `skin_retouch::spots::apply_heal` of `b` by `heals` (planned on this grid). `None` for patches
/// that do not fit the upload.
pub(crate) fn heal(e: &mut Enc, mut b: GBuf, heals: &[Heal], linear: bool) -> Option<GBuf> {
    if heals.is_empty() {
        return Some(b);
    }
    let mut data: Vec<f32> = vec![heals.len() as f32];
    let mut first = 1usize.checked_add(heals.len().checked_mul(HEAL_HEADER)?)?;
    for h in heals {
        let n = h.w.checked_mul(h.h)?;
        if h.add.len() != n || [h.x0, h.y0, h.w, h.h, first].iter().any(|v| *v >= EXACT) {
            return None;
        }
        data.extend([h.x0, h.y0, h.w, h.h, first].map(|v| v as f32));
        first = first.checked_add(n.checked_mul(4)?)?;
    }
    let limit = usize::try_from(e.g.device.limits().max_storage_buffer_binding_size).unwrap_or(usize::MAX);
    if first >= EXACT || first.checked_mul(4).is_none_or(|n| n > limit) {
        return None;
    }
    data.reserve(first.saturating_sub(data.len()));
    for h in heals {
        data.extend(h.add.iter().flatten());
    }
    let data = e.data(&data);
    let mut pr = Params::default();
    pr.u[0] = [0, 0, 0, linear as u32];
    let out = e.scratch(b.img.width, b.img.height);
    e.pixels("fsk_heal", &pr, &b.img, None, &out, Some(&data));
    b.img = out;
    #[cfg(test)]
    HEALS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(b)
}

/// `skin_retouch::smooth` of `b` by the analysis `p` at `strength` (0..1). `None` for an
/// analysis that does not fit the buffer or the device.
pub(crate) fn smooth(e: &mut Enc, mut b: GBuf, p: &Portrait, strength: f32, linear: bool) -> Option<GBuf> {
    if strength.is_nan() || strength <= 0.0 {
        return Some(b);
    }
    let k = strength.min(1.0);
    let (w, h, side) = (b.img.width as usize, b.img.height as usize, p.side);
    let fits = side >= skin_retouch::MIN_SIDE
        && p.x0.checked_add(side).is_some_and(|x1| x1 <= w)
        && p.y0.checked_add(side).is_some_and(|y1| y1 <= h)
        && side.checked_mul(side).is_some_and(|n| n == p.mask.len())
        && p.face_h.is_finite()
        && p.face_h > 0.0;
    if !fits {
        return None;
    }
    let (x0, y0, s) = (u32::try_from(p.x0).ok()?, u32::try_from(p.y0).ok()?, u32::try_from(side).ok()?);
    if !e.g.fits(s, s) {
        return None;
    }
    // Three mask bytes per f32 (exact below 2^24): a third of the upload of one f32 per pixel.
    let packed: Vec<f32> = p.mask.chunks(3).map(|c| c.iter().rev().fold(0u32, |v, &b| (v << 8) | u32::from(b)) as f32).collect();
    let limit = usize::try_from(e.g.device.limits().max_storage_buffer_binding_size).unwrap_or(usize::MAX);
    if packed.len().checked_mul(4).is_none_or(|n| n > limit) {
        return None;
    }
    let mask = e.data(&packed);
    let mut pr = Params::default();
    pr.u[0] = [x0, y0, s, linear as u32];
    pr.f[0] = [k, k * skin_retouch::BLOTCH, skin_retouch::RELIEF, skin_retouch::MIN_WEIGHT];
    let crop = e.scratch(s, s);
    e.pixels("fsk_prep", &pr, &b.img, None, &crop, Some(&mask));
    let fh = p.face_h;
    let mut acc: Option<GpuImage> = None;
    for (stage, scale) in [(0, skin_retouch::S_LOW), (1, skin_retouch::S_MID), (2, skin_retouch::S_FINE), (3, skin_retouch::S_TONE)] {
        pr.u[1] = [stage, 0, 0, 0];
        acc = Some(nblur(e, &crop, scale * fh, &pr, acc.as_ref())?);
    }
    let out = e.scratch(b.img.width, b.img.height);
    e.pixels("fsk_final", &pr, &b.img, acc.as_ref(), &out, Some(&mask));
    b.img = out;
    #[cfg(test)]
    RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(b)
}

/// skin_retouch's `nblur` of the crop, folded into `acc` by stage `pr.u[1].x`.
fn nblur(e: &mut Enc, crop: &GpuImage, sigma: f32, pr: &Params, acc: Option<&GpuImage>) -> Option<GpuImage> {
    let sigma = sigma.max(skin_retouch::MIN_SIGMA);
    if sigma < skin_retouch::QUARTER_SIGMA {
        return blur(e, crop, sigma, pr, acc);
    }
    let side = crop.width;
    let q = (side / 4).max(1);
    let cells = e.scratch(q, q);
    e.pixels("fsk_quarter", pr, crop, None, &cells, None);
    let mut plain = *pr;
    plain.u[1][0] = PLAIN;
    let small = blur(e, &cells, sigma / 4.0, &plain, None)?;
    let taps: Vec<f32> = skin_retouch::linear_taps(q as usize, side as usize).into_iter().flat_map(|(a, b, t)| [a as f32, b as f32, t]).collect();
    let taps = e.data(&taps);
    let out = e.scratch(side, side);
    e.pixels("fsk_up", pr, &small, acc, &out, Some(&taps));
    Some(out)
}

/// skin_retouch's `masked_blur` of (colour, m) at `sigma`, folded into `acc`.
fn blur(e: &mut Enc, src: &GpuImage, sigma: f32, pr: &Params, acc: Option<&GpuImage>) -> Option<GpuImage> {
    let weights = skin_retouch::kernel(sigma);
    let r = u32::try_from(weights.len() / 2).ok()?;
    let data = e.data(&weights);
    let mut p = *pr;
    p.u[1][1] = r;
    let rows = e.scratch(src.width, src.height);
    e.pixels("fsk_h", &p, src, None, &rows, Some(&data));
    let out = e.scratch(src.width, src.height);
    e.pixels("fsk_v", &p, &rows, acc, &out, Some(&data));
    Some(out)
}
