//! The soft blemish filter: lifts every small round dark dip and flattens every small round red or
//! yellow bump of the skin of one frame. No decisions and no patches: the correction is a
//! continuous function of the frame, so a mark that fades in or out over a clip is corrected by an
//! amount that fades with it instead of switching. A mark is "small and round" when a straight
//! segment of length `ELL` cannot lie inside it in ANY of `NDIR` directions (the minimum over the
//! directions of the closings by segments), so creases, folds, hair, shadow edges and broad blush
//! stay as they are. It was first written with OpenCV in Python (a prototype that is not in the
//! repository); this is its port, step by step, with OpenCV's semantics.
//!
//! **Sizes.** Constants are fractions of the face height `face_h` ([`Portrait::face_h`], pixels of
//! the frame) unless said otherwise. The filter works on the face scaled by `s = min(1, WORK /
//! face_h)`; `hw = s·face_h` is the face height there. On it: `ell = round(ELL·hw) | 1` (the
//! longest mark, odd), `pre = max(PRE_MIN, PRE·hw)` (the pre-blur), `mg = max(1, round(MARGIN·hw))`
//! (the mask's erosion radius), `fine = max(1, mg/3)`. Rounding is half to even, as Python's.
//!
//! **Steps** (`lab` is OpenCV's float `RGB2Lab` of the straight sRGB-encoded colour, L 0..100, as
//! OpenCV computes it: interpolated in a table, see [`cv_lab`]):
//! 1. With `s < 1` the frame (0..1) and the mask (bytes) are scaled to `round(W·s) × round(H·s)` by
//!    OpenCV's `INTER_AREA` (the mask rounded back to bytes), `lab` taken after scaling; else the
//!    frame itself. `sm = gauss(lab, pre)`.
//! 2. `wm = gauss(erode(mask, disc(2mg + 1))/255, fine)`; `hf = wm > 0.5`; `ref = gauss(sm.L·hf,
//!    REF·hw) / max(gauss(hf, REF·hw), 1e-3)` (the skin's local lightness); `hole = dilate(ref −
//!    sm.L > HOLE, disc(2mg + 1))` (a nostril: never a wall of a dip); `weight = sstep(EDGE,
//!    wm)·(1 − gauss(hole, fine))`, times `sstep(g, g + ZONE_SOFT·hw, distance)` for every zone
//!    of the portrait ([`Portrait::zones`], the distance to its hull scaled to the work grid, `g =
//!    grow·hw`): the mesh's eyes and nose base, which the picture alone does not keep out (the end
//!    of a lid's crease in a blink is a small round dip, see [`zones`]). This step is not the
//!    reference's: its prototype had no mesh.
//! 3. `dips(P) = max(min_dir close(P', seg_dir) − P', 0)` off `hole`, `P' = P` with `hole` at
//!    −1000: `D = dips(sm.L)`, `R = dips(−sm.a)`, `Y = dips(−sm.b)`. `seg_i` (i < `NDIR`) holds the
//!    offsets `(rint(j cos t), rint(j sin t))`, `t = π i / NDIR`, `j = −c..=c`, `c = (ell − 1)/2`;
//!    closings are OpenCV's (dilate then erode, outside the plane ignored).
//! 4. `stay = 1 − sstep(MOLE, dilate(D, disc(ell)))` (a deep dip is a mole: kept whole), times
//!    `1 − a·(1 − sstep(r0, KEEP_R.2·r0, distance))` for every [`KeepPlace`], `r0 = max(KEEP_R.0·
//!    r, KEEP_R.1·face_h)·s` (with `a` = 1 the reference's own factor; a place's strength `a` lets
//!    it fade in and out with its track). `gate = sstep(GATE, dilate(max(D/T_DARK, R/T_RED),
//!    disc(GATE_SPREAD)))`.
//!    `amt = amount·gate·stay·weight`; `corr = gauss((D, R, Y)·amt, FEATHER)`.
//! 5. With `s < 1`, `corr` and `amt` are scaled back to the frame by OpenCV's `INTER_LINEAR` and
//!    `sm_f = gauss(lab_f, max(PRE_MIN, PRE·face_h))` on the frame's own `lab_f`; else `sm_f = sm`.
//!    `core = max((sm_f − lab_f)·sign, 0)`, `sign = (1, −1, −1)`, times `sstep(CORE, core)·amt`
//!    (inside a mark, detail darker or redder than the pre-blurred frame goes too).
//! 6. The result is OpenCV's float `Lab2RGB` of `lab_f + (corr + core)·sign` (clamped to 0..1).
//!
//! `sstep(a, b, x)` is the smoothstep of `(x − a)/max(b − a, 1e-6)`; `gauss` OpenCV's
//! `GaussianBlur` of a float plane (`round(8σ + 1) | 1` taps, reflect-101); `disc(d)` its
//! `MORPH_ELLIPSE` of size `d`; dilation and erosion ignore what is outside the plane.
//!
//! **Here.** The mask is the portrait's, on its square; the reference reads it as a whole frame
//! that is 0 outside the square. `amt` is 0 wherever the mask is 0 a few pixels around, so only
//! the box of the mask above 0 is worked on, grown by everything that reaches into it: `3·ell +
//! 2mg + REACH` scaled pixels (the closings, the mole's dilation, the gate's, the erosion and the
//! small blurs) and at least the radius of the `REF` blur (so its reflected border mirrors only
//! pixels where `hf` is 0). It is cut on the scaled frame's own pixel grid, so it matches the
//! whole-frame computation. Inside it the closings are computed only where `D`, `R`, `Y` are read
//! (the mask's box grown by `c` and the small reaches), the mole's dilation only around dips deeper
//! than `MOLE.0` (elsewhere `stay` is 1), and the frame's own part of step 5 only where `amt` is
//! above 0 (grown by the feather and the bilinear taps). The result is one [`Heal`] ([`SOFTEN`] as
//! its index): the change of the straight sRGB-encoded colour, `Lab2RGB(lab_f + total) −
//! Lab2RGB(lab_f)` (so a colour outside 0..1 keeps its excess, and nothing changes where `total` is
//! 0; the reference writes `Lab2RGB(lab_f + total)` itself, so it also moves untouched pixels by
//! the round trip through the Lab table: 0.2 levels on average, up to about one), on the pixels of the square
//! whose change exceeds [`MIN_CHANGE`] in some channel. Transparent and non-finite pixels never
//! change; they take the square's mean colour and count as `hole` (no wall, no correction) on the
//! scaled frame.

use effectcraft_color::linear_to_srgb;
use effectcraft_raster::{Image, Px};
use rayon::prelude::*;

use super::super::{FEATURES, Portrait, Zone, convex_hull, reflect101};
use super::fit::cv_kernel;
use super::patch::Heal;
use super::{NOSE_BASE, ellipse};
use crate::util::unpremul;

/// The filter works on the face scaled to at most this height, pixels.
pub const WORK: f64 = 720.0;
/// The longest mark.
const ELL: f64 = 0.036;
/// The pre-blur's sigma, at least `PRE_MIN` pixels.
const PRE: f64 = 0.0022;
const PRE_MIN: f64 = 0.8;
/// Directions of the segments.
const NDIR: usize = 12;
/// The mask is eroded by this radius.
const MARGIN: f64 = 0.004;
/// Sigma of the local skin lightness the holes are measured against.
const REF: f64 = 0.03;
/// Darker than the skin around by this (Lab L): a hole (a nostril), never a wall.
const HOLE: f32 = 16.0;
/// A dip of this depth (Lab L) is a mark for sure; of `T_DARK·GATE.0`, not at all.
const T_DARK: f32 = 2.2;
/// The same for a bump of Lab a.
const T_RED: f32 = 1.6;
const GATE: (f32, f32) = (0.35, 1.0);
/// Side of the ellipse the gate is dilated by, scaled pixels.
const GATE_SPREAD: usize = 5;
/// A dip this deep (Lab L, after the pre-blur) is a mole: kept whole.
const MOLE: (f32, f32) = (9.0, 14.0);
/// Inside a mark, detail darker/redder than the pre-blurred frame by this goes too.
const CORE: (f32, f32) = (1.0, 3.0);
/// Mask weights the filter fades in over.
const EDGE: (f32, f32) = (0.15, 0.6);
/// Sigma of the last blur of the smooth correction, scaled pixels.
const FEATHER: f64 = 0.7;
/// Scaled pixels the small blurs reach (`fine`, `FEATHER`) and a margin.
const REACH: usize = 12;
/// A kept place: inner radius `max(2.2 r, 0.016 face_h)`, outer 1.5 × that.
const KEEP_R: (f64, f64, f64) = (2.2, 0.016, 1.5);
/// The value a hole takes in the planes the closings see.
const HOLE_FLOOR: f32 = -1000.0;
/// A pixel whose straight colour changes by less than this in every channel is left as it is.
pub const MIN_CHANGE: f32 = 1e-4;
/// [`Heal::index`] of the filter's change (no spot has it).
pub const SOFTEN: usize = usize::MAX;
/// The zones the filter stays out of, grown past the mesh's hulls by these (face heights): the
/// eyes and the nose base (the spot search's own margin; nostrils are kept as walls by the `HOLE`
/// rule as well). The skin mask fades out over the eyes' 0.030 margin (blurred by 0.010), and the
/// end of a lid's crease in a blink is a small round dip the filter lightened there: on a generated
/// clip's blink (the filter's face height taken as 1000 px, the reference's) 0.020 still let it
/// flicker, 0.025 did not. The zone's weight is 0 within the margin, not the mask's soft fade.
pub const EYE_ZONE: f32 = 0.025;
pub const NOSE_ZONE: f32 = 0.012;
/// The filter fades back in over this past a zone's margin (face heights).
const ZONE_SOFT: f64 = 0.010;

/// A place the filter leaves alone (pixels of the frame): a mark kept (a mole the clip analysis
/// found, or one the user keeps), of radius `r`,
/// kept by `a` (0..1: the tracked place's alpha, so the kept disc fades with its track).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeepPlace {
    pub x: f32,
    pub y: f32,
    pub r: f32,
    pub a: f32,
}

/// The zones of a face mesh (frame pixels; see [`EYE_ZONE`]): the hulls of the eyes of
/// [`FEATURES`] and of [`NOSE_BASE`]. Points that are not finite are left out.
pub(in super::super) fn zones(mesh: &[[f32; 3]]) -> Vec<Zone> {
    let eyes = FEATURES.iter().take(2).map(|f| (f.0, EYE_ZONE));
    eyes.chain(std::iter::once((&NOSE_BASE[..], NOSE_ZONE)))
        .filter_map(|(idx, grow)| {
            let pts: Vec<[f64; 2]> =
                idx.iter().filter_map(|&i| mesh.get(i)).filter(|p| p[0].is_finite() && p[1].is_finite()).map(|p| [f64::from(p[0]), f64::from(p[1])]).collect();
            let hull = convex_hull(pts);
            (!hull.is_empty()).then(|| Zone { hull: hull.into_iter().map(|p| [p[0] as f32, p[1] as f32]).collect(), grow })
        })
        .collect()
}

/// The distance of `p` to the convex polygon `poly` (0 inside); fewer than three points are a
/// segment or a point.
fn poly_dist(poly: &[[f64; 2]], p: [f64; 2]) -> f64 {
    let n = poly.len();
    let (mut best, mut pos, mut neg) = (f64::INFINITY, false, false);
    for (i, a) in poly.iter().enumerate() {
        let b = poly.get((i + 1) % n).unwrap_or(a);
        let (ex, ey, px, py) = (b[0] - a[0], b[1] - a[1], p[0] - a[0], p[1] - a[1]);
        let cross = ex * py - ey * px;
        pos |= cross > 0.0;
        neg |= cross < 0.0;
        let l2 = ex * ex + ey * ey;
        let t = if l2 > 0.0 { ((px * ex + py * ey) / l2).clamp(0.0, 1.0) } else { 0.0 };
        best = best.min((px - t * ex).hypot(py - t * ey));
    }
    if n >= 3 && !(pos && neg) { 0.0 } else { best }
}

/// `weight ·= sstep(g, g + ZONE_SOFT·hw, distance to the zone)` on the work region (step 2).
fn zone_weight(weight: &mut [f32], wk: &Work, z: &Sizes, zone: &Zone, scale: [f64; 2]) {
    let hull: Vec<[f64; 2]> = zone.hull.iter().map(|p| [f64::from(p[0]) * scale[0], f64::from(p[1]) * scale[1]]).collect();
    let g = f64::from(zone.grow) * z.hw;
    let out = g + ZONE_SOFT * z.hw;
    if hull.is_empty() || !(g.is_finite() && g >= 0.0) || hull.iter().flatten().any(|v| !v.is_finite()) {
        return;
    }
    let (lo, hi) =
        hull.iter().fold(([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]), |(l, h), p| ([l[0].min(p[0]), l[1].min(p[1])], [h[0].max(p[0]), h[1].max(p[1])]));
    let span = |a: f64, b: f64, o: usize, n: usize| {
        (((a - out).floor() - o as f64).clamp(0.0, n as f64) as usize, ((b + out).ceil() + 1.0 - o as f64).clamp(0.0, n as f64) as usize)
    };
    let (xa, xb) = span(lo[0], hi[0], wk.x0, wk.w);
    let (ya, yb) = span(lo[1], hi[1], wk.y0, wk.h);
    for j in ya..yb {
        for i in xa..xb {
            let d = poly_dist(&hull, [(wk.x0 + i) as f64, (wk.y0 + j) as f64]);
            if let Some(v) = weight.get_mut(j * wk.w + i) {
                *v *= sstep(g as f32, out as f32, d as f32);
            }
        }
    }
}

/// The sizes of one frame's filter (see the module doc).
#[derive(Clone, Copy, Debug)]
struct Sizes {
    face_h: f64,
    s: f64,
    hw: f64,
    ell: usize,
    pre: f64,
    mg: usize,
    fine: f64,
}

impl Sizes {
    fn new(face_h: f64) -> Sizes {
        let s = (WORK / face_h).min(1.0);
        let hw = face_h * s;
        let ell = ((ELL * hw).round_ties_even() as usize) | 1;
        let mg = ((MARGIN * hw).round_ties_even() as usize).max(1);
        Sizes { face_h, s, hw, ell, pre: (PRE * hw).max(PRE_MIN), mg, fine: (mg as f64 / 3.0).max(1.0) }
    }
}

/// Python's `sstep`.
fn sstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The straight sRGB-encoded colour of a pixel (`None`: transparent or not finite; tested before
/// the transfer, which maps NaN to a finite value).
fn straight(px: Px, linear: bool) -> Option<[f32; 3]> {
    let (s, a) = unpremul(px);
    if !(a > 1e-6 && a.is_finite() && s.iter().all(|v| v.is_finite())) {
        return None;
    }
    Some(if linear { s.map(linear_to_srgb) } else { s })
}

/// The nodes per axis of OpenCV's table of its float `RGB2Lab`.
const LAB_DIM: usize = 33;
/// OpenCV's fixed point of that table: `LAB_BASE` = 1.0.
const LAB_BASE: f64 = 16384.0;

/// OpenCV's table: the exact Lab of every node `(i, j, k)/32` (sRGB, D65), in its fixed point
/// (`L/100`, `(a + 128)/256`, `(b + 128)/256` times `LAB_BASE`, rounded).
fn lab_table() -> &'static [[i32; 3]] {
    static T: std::sync::OnceLock<Vec<[i32; 3]>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let n = LAB_DIM;
        (0..n * n * n)
            .map(|i| {
                let c = [i / (n * n), (i / n) % n, i % n].map(|v| {
                    let v = v as f64 / (n - 1) as f64;
                    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
                });
                let x = (0.412453 * c[0] + 0.357580 * c[1] + 0.180423 * c[2]) / 0.950456;
                let y = 0.212671 * c[0] + 0.715160 * c[1] + 0.072169 * c[2];
                let z = (0.019334 * c[0] + 0.119193 * c[1] + 0.950227 * c[2]) / 1.088754;
                let f = |t: f64| if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
                let l = if y > 0.008856 { 116.0 * y.cbrt() - 16.0 } else { 903.3 * y };
                let (a, b) = (500.0 * (f(x) - f(y)), 200.0 * (f(y) - f(z)));
                [l / 100.0, (a + 128.0) / 256.0, (b + 128.0) / 256.0].map(|v| (v * LAB_BASE).round_ties_even() as i32)
            })
            .collect()
    })
}

/// OpenCV's float `RGB2Lab` of a straight sRGB-encoded colour (clamped to 0..1): not the formula
/// but its trilinear interpolation in [`lab_table`], each cell cut into 16 steps per axis, all in
/// fixed point. It is up to 0.24 L and 0.55 a, b from the formula; the reference's hard `HOLE`
/// threshold sees that difference.
fn cv_lab(c: [f32; 3]) -> [f32; 3] {
    let t = lab_table();
    let n = LAB_DIM;
    let q = c.map(|v| (if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 } * LAB_BASE as f32).round_ties_even() as usize);
    let cell = q.map(|v| (v >> 9).min(n - 1));
    let next = cell.map(|v| (v + 1).min(n - 1));
    let step = q.map(|v| (v >> 5) & 15);
    let mut acc = [0i64; 3];
    for corner in 0..8 {
        let mut wt = 1i64;
        let mut at = [0usize; 3];
        for k in 0..3 {
            let up = (corner >> (2 - k)) & 1 == 1;
            wt *= if up { step[k] } else { 16 - step[k] } as i64;
            at[k] = if up { next[k] } else { cell[k] };
        }
        let v = t.get((at[0] * n + at[1]) * n + at[2]).copied().unwrap_or([0; 3]);
        for k in 0..3 {
            acc[k] += wt * i64::from(v[k]);
        }
    }
    let v = acc.map(|a| ((a + (1 << 11)) >> 12) as f32 / LAB_BASE as f32);
    [v[0] * 100.0, v[1] * 256.0 - 128.0, v[2] * 256.0 - 128.0]
}

/// OpenCV's float `Lab2RGB` (D65, sRGB; the linear colour clamped to 0..1).
fn rgb_of_lab(c: [f32; 3]) -> [f32; 3] {
    let [l, a, b] = c;
    const F_A: f32 = 16.0 / 116.0;
    let (y, fy) = if l <= 0.008856 * 903.3 {
        let y = l / 903.3;
        (y, 7.787 * y + F_A)
    } else {
        let fy = (l + 16.0) / 116.0;
        (fy * fy * fy, fy)
    };
    let inv = |t: f32| if t <= 7.787 * 0.008856 + F_A { (t - F_A) / 7.787 } else { t * t * t };
    let (x, z) = (inv(a / 500.0 + fy), inv(fy - b / 200.0));
    let (wx, wz) = (0.950456, 1.088754);
    let r = 3.240479 * wx * x - 1.53715 * y - 0.498535 * wz * z;
    let g = -0.969256 * wx * x + 1.875991 * y + 0.041556 * wz * z;
    let bl = 0.055648 * wx * x - 0.204043 * y + 1.057311 * wz * z;
    let gamma = |v: f32| {
        let v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
        if v <= 0.0031308 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
    };
    [gamma(r), gamma(g), gamma(bl)]
}

/// OpenCV's `GaussianBlur` of a float plane `w × h`, reflect-101 borders.
fn gauss(src: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    if w == 0 || h == 0 || src.len() != w * h || !(sigma.is_finite() && sigma > 0.0) {
        return src.to_vec();
    }
    let k = cv_kernel(sigma);
    let r = k.len() / 2;
    let xt: Vec<usize> = (0..w + 2 * r).map(|p| reflect101(p as isize - r as isize, w)).collect();
    let yt: Vec<usize> = (0..h + 2 * r).map(|p| reflect101(p as isize - r as isize, h)).collect();
    let mut tmp = vec![0f32; w * h];
    // Taps over whole rows (a padded copy for the horizontal pass), the symmetric ones paired, so
    // both passes vectorise.
    let kc = k.get(r).copied().unwrap_or(1.0);
    tmp.par_chunks_mut(w).zip(src.par_chunks(w)).for_each(|(d, s)| {
        let pad: Vec<f32> = xt.iter().map(|&i| s.get(i).copied().unwrap_or(0.0)).collect();
        if let Some(c) = pad.get(r..r + w) {
            for (dv, cv) in d.iter_mut().zip(c) {
                *dv = kc * cv;
            }
        }
        for (t, kt) in k.iter().enumerate().take(r) {
            let (Some(a), Some(b)) = (pad.get(t..t + w), pad.get(2 * r - t..2 * r - t + w)) else { continue };
            for ((dv, av), bv) in d.iter_mut().zip(a).zip(b) {
                *dv += kt * (av + bv);
            }
        }
    });
    let mut out = vec![0f32; w * h];
    let row = |y: Option<&usize>| y.and_then(|&sy| tmp.get(sy * w..sy * w + w));
    out.par_chunks_mut(w).enumerate().for_each(|(y, d)| {
        if let Some(c) = row(yt.get(y + r)) {
            for (dv, cv) in d.iter_mut().zip(c) {
                *dv = kc * cv;
            }
        }
        for (t, kt) in k.iter().enumerate().take(r) {
            let (Some(a), Some(b)) = (row(yt.get(y + t)), row(yt.get(y + 2 * r - t))) else { continue };
            for ((dv, av), bv) in d.iter_mut().zip(a).zip(b) {
                *dv += kt * (av + bv);
            }
        }
    });
    out
}

/// Grey-level dilation by an element of half widths `half` (its rows `−R..=R`, as [`ellipse`]
/// gives them), outside the plane ignored. Each row's window maximum grows from the narrower one
/// (`H_{a+s}(x) = max(H_a(x − s), H_a(x + s))`, `s ≤ a`, the centres clamped to the row: the two
/// windows still meet), so every pass is one vectorised sweep however wide the element.
fn dilate(p: &[f32], w: usize, h: usize, half: &[usize]) -> Vec<f32> {
    let mut out = vec![f32::NEG_INFINITY; p.len()];
    if p.len() != w * h || w == 0 {
        return out;
    }
    let r = half.len() / 2;
    let mut widths = half.to_vec();
    widths.sort_unstable();
    widths.dedup();
    let (mut cur, mut a) = (p.to_vec(), 0usize);
    for hw in widths {
        while a < hw {
            let s = if a == 0 { 1 } else { (hw - a).min(a) };
            cur = grow(&cur, w, a, s);
            a += s;
        }
        out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (d, _) in half.iter().enumerate().filter(|(_, v)| **v == hw) {
                let yy = (y + d).checked_sub(r).filter(|v| *v < h);
                let Some(src) = yy.and_then(|yy| cur.get(yy * w..yy * w + w)) else { continue };
                for (o, v) in row.iter_mut().zip(src) {
                    *o = if *v > *o { *v } else { *o };
                }
            }
        });
    }
    out
}

/// The row window maxima of half width `a + s` from those of `a` (`s ≤ a`, or `a = 0` and `s = 1`).
fn grow(cur: &[f32], w: usize, a: usize, s: usize) -> Vec<f32> {
    let mut out = vec![0f32; cur.len()];
    out.par_chunks_mut(w).zip(cur.par_chunks(w)).for_each(|(o, c)| {
        let at = |x: usize| c.get(x).copied().unwrap_or(f32::NEG_INFINITY);
        let one = |x: usize| {
            let m = at(x.saturating_sub(s)).max(at((x + s).min(w - 1)));
            if a == 0 { m.max(at(x)) } else { m }
        };
        // The middle as whole slices (it vectorises), the ends where the centres clamp one by one.
        let mid = s..w.saturating_sub(s);
        if let (Some(dst), Some(l), Some(r)) = (o.get_mut(mid.clone()), c.get(..mid.len()), c.get(2 * s..2 * s + mid.len())) {
            for ((d, lv), rv) in dst.iter_mut().zip(l).zip(r) {
                *d = if *rv > *lv { *rv } else { *lv };
            }
            let centre = if a == 0 { c.get(mid.clone()) } else { None };
            for (d, v) in dst.iter_mut().zip(centre.unwrap_or(&[])) {
                *d = if *v > *d { *v } else { *d };
            }
        }
        for x in (0..w).filter(|x| !mid.contains(x)) {
            if let Some(d) = o.get_mut(x) {
                *d = one(x);
            }
        }
    });
    out
}

/// Erosion by an element of half widths `half` (outside the plane ignored).
fn erode(p: &[f32], w: usize, h: usize, half: &[usize]) -> Vec<f32> {
    let neg: Vec<f32> = p.iter().map(|v| -v).collect();
    dilate(&neg, w, h, half).into_iter().map(|v| -v).collect()
}

/// The segments' offsets `[dx, dy]` (see the module doc).
fn segments(ell: usize) -> Vec<Vec<[isize; 2]>> {
    let c = (ell.max(1) - 1) / 2;
    (0..NDIR)
        .map(|i| {
            let t = std::f64::consts::PI * i as f64 / NDIR as f64;
            (-(c as isize)..=c as isize).map(|j| [(j as f64 * t.cos()).round_ties_even() as isize, (j as f64 * t.sin()).round_ties_even() as isize]).collect()
        })
        .collect()
}

/// One row of a grey-level dilation (`MAX`) or erosion of `p` by the flat element `offs` (outside
/// the plane ignored), folded into `row`: every offset is one slice of a source row, so the loop
/// vectorises.
fn morph_row<const MAX: bool>(p: &[f32], w: usize, h: usize, offs: &[[isize; 2]], y: usize, cols: [usize; 2], row: &mut [f32]) {
    let (wi, hi) = (w as isize, h as isize);
    for &[dx, dy] in offs {
        let yy = y as isize + dy;
        let (xa, xb) = ((-dx).max(0).max(cols[0] as isize), (wi - dx).min(wi).min(cols[1] as isize));
        if yy < 0 || yy >= hi || xb <= xa {
            continue;
        }
        let at = (yy * wi + xa + dx) as usize;
        let (Some(src), Some(dst)) = (p.get(at..at + (xb - xa) as usize), row.get_mut(xa as usize..xb as usize)) else { continue };
        // An unconditional store of a select: this is what vectorises to max/min instructions.
        for (d, s) in dst.iter_mut().zip(src) {
            *d = if (MAX && *s > *d) || (!MAX && *s < *d) { *s } else { *d };
        }
    }
}

/// `dips(P)` of step 3 on the window `win` (`[x0, y0, x1, y1)`; 0 outside it): how far each pixel
/// lies below the smallest closing of `plane` by the segments; 0 on `hole`.
fn dips(plane: &[f32], hole: &[bool], w: usize, h: usize, segs: &[Vec<[isize; 2]>], win: [usize; 4]) -> Vec<f32> {
    let p: Vec<f32> = plane.iter().zip(hole).map(|(v, o)| if *o { HOLE_FLOOR } else { *v }).collect();
    let mut best = vec![f32::INFINITY; p.len()];
    if p.len() != w * h || w == 0 {
        return vec![0.0; p.len()];
    }
    // The erosion at `win` reads the dilation within the element's reach of it, and no further.
    let reach = segs.iter().flatten().map(|o| o[0].unsigned_abs().max(o[1].unsigned_abs())).max().unwrap_or(0);
    let dwin = [win[0].saturating_sub(reach), win[1].saturating_sub(reach), (win[2] + reach).min(w), (win[3] + reach).min(h)];
    // One dilated plane for every direction; each erosion goes row by row straight into `best`.
    let mut dil = vec![f32::NEG_INFINITY; p.len()];
    for seg in segs {
        let mut offs = seg.clone();
        offs.sort_unstable();
        offs.dedup();
        dil.par_chunks_mut(w).enumerate().filter(|(y, _)| (dwin[1]..dwin[3]).contains(y)).for_each(|(y, row)| {
            row.fill(f32::NEG_INFINITY);
            morph_row::<true>(&p, w, h, &offs, y, [dwin[0], dwin[2]], row);
        });
        best.par_chunks_mut(w).enumerate().filter(|(y, _)| (win[1]..win[3]).contains(y)).for_each_init(
            || vec![0f32; w],
            |buf, (y, row)| {
                buf.fill(f32::INFINITY);
                morph_row::<false>(&dil, w, h, &offs, y, [win[0], win[2]], buf);
                for (b, e) in row.iter_mut().zip(buf.iter()) {
                    *b = if *e < *b { *e } else { *b };
                }
            },
        );
    }
    (0..p.len())
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let inside = x >= win[0] && x < win[2] && y >= win[1] && y < win[3] && !hole[i];
            if inside { (best[i] - p[i]).max(0.0) } else { 0.0 }
        })
        .collect()
}

/// One frame's source: its straight colour and whether it is usable, the square's mask.
struct Src<'a> {
    img: &'a Image,
    linear: bool,
    fw: usize,
    fh: usize,
    p: &'a Portrait,
    /// What an unusable pixel is taken as.
    fill: [f32; 3],
}

impl Src<'_> {
    /// The colour, the mask (0..255) and 1 where the pixel is unusable.
    fn at(&self, x: usize, y: usize) -> [f32; 5] {
        let c = if x < self.fw && y < self.fh { self.img.data.get(y * self.fw + x).and_then(|px| straight(*px, self.linear)) } else { None };
        match c {
            Some(c) => [c[0], c[1], c[2], self.mask(x, y), 0.0],
            None => [self.fill[0], self.fill[1], self.fill[2], 0.0, 1.0],
        }
    }

    fn mask(&self, x: usize, y: usize) -> f32 {
        let p = self.p;
        if x < p.x0 || y < p.y0 || x - p.x0 >= p.side || y - p.y0 >= p.side {
            return 0.0;
        }
        p.mask.get((y - p.y0) * p.side + x - p.x0).map_or(0.0, |v| f32::from(*v))
    }

    fn lab_at(&self, x: usize, y: usize) -> [f32; 3] {
        let v = self.at(x, y);
        cv_lab([v[0], v[1], v[2]])
    }
}

/// OpenCV's `INTER_AREA` table from `ssize` to `dsize` pixels (`dsize ≤ ssize`): per destination
/// pixel, its source pixels and weights.
fn area_tab(ssize: usize, dsize: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = ssize as f64 / dsize.max(1) as f64;
    let last = ssize.saturating_sub(1) as f64;
    (0..dsize)
        .map(|dx| {
            let fsx1 = dx as f64 * scale;
            let fsx2 = fsx1 + scale;
            let cell = scale.min(ssize as f64 - fsx1);
            let sx2 = fsx2.floor().min(last);
            let sx1 = fsx1.ceil().min(sx2);
            let mut t = Vec::new();
            if sx1 - fsx1 > 1e-3 {
                t.push(((sx1 - 1.0).max(0.0) as usize, ((sx1 - fsx1) / cell) as f32));
            }
            for sx in sx1 as usize..sx2 as usize {
                t.push((sx, (1.0 / cell) as f32));
            }
            if fsx2 - sx2 > 1e-3 {
                t.push((sx2 as usize, ((fsx2 - sx2).min(1.0).min(cell) / cell) as f32));
            }
            t
        })
        .collect()
}

/// OpenCV's `INTER_LINEAR` taps of destination pixels `dst` from `ssize` to `dsize` pixels: the
/// two source pixels (relative to `lo`, clamped to `0..n`) and the second's weight.
fn linear_tab(dst: std::ops::Range<usize>, ssize: usize, dsize: usize, lo: usize, n: usize) -> Vec<(usize, usize, f32)> {
    let scale = ssize as f64 / dsize.max(1) as f64;
    let last = ssize as isize - 1;
    let loc = |v: isize| (v - lo as isize).clamp(0, n as isize - 1) as usize;
    dst.map(|dx| {
        let fx = ((dx as f64 + 0.5) * scale - 0.5) as f32;
        let fl = fx.floor();
        let (mut sx, mut a) = (fl as isize, fx - fl);
        if sx < 0 {
            (sx, a) = (0, 0.0);
        }
        if sx >= last {
            (sx, a) = (last, 0.0);
        }
        (loc(sx), loc((sx + 1).min(last)), a)
    })
    .collect()
}

/// The scaled frame's planes on the work region `[x0, x1) × [y0, y1)` of the scaled grid.
struct Work {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    /// Lab per channel.
    lab: [Vec<f32>; 3],
    /// 0..255, rounded to whole values.
    mask: Vec<f32>,
    bad: Vec<bool>,
}

/// Step 1 on the region: the frame itself (`s = 1`) or scaled by `INTER_AREA`.
fn work_planes(src: &Src, grid: [usize; 2], reg: [usize; 4]) -> Option<Work> {
    let [x0, y0, x1, y1] = reg;
    let (w, h) = (x1.checked_sub(x0)?, y1.checked_sub(y0)?);
    if w == 0 || h == 0 {
        return None;
    }
    let vals: Vec<[f32; 5]> = if grid == [src.fw, src.fh] {
        (0..w * h).into_par_iter().map(|i| src.at(x0 + i % w, y0 + i / w)).collect()
    } else {
        let tx: Vec<Vec<(usize, f32)>> = area_tab(src.fw, grid[0]).into_iter().skip(x0).take(w).collect();
        let ty: Vec<Vec<(usize, f32)>> = area_tab(src.fh, grid[1]).into_iter().skip(y0).take(h).collect();
        let sx0 = tx.iter().flatten().map(|t| t.0).min()?;
        let sx1 = tx.iter().flatten().map(|t| t.0).max()? + 1;
        let sy0 = ty.iter().flatten().map(|t| t.0).min()?;
        let sy1 = ty.iter().flatten().map(|t| t.0).max()? + 1;
        // Rows first, then columns: the same sums as OpenCV's, in another order.
        let rows: Vec<Vec<[f32; 5]>> = (sy0..sy1)
            .into_par_iter()
            .map(|sy| {
                let line: Vec<[f32; 5]> = (sx0..sx1).map(|sx| src.at(sx, sy)).collect();
                tx.iter()
                    .map(|taps| {
                        let mut acc = [0f32; 5];
                        for &(sx, wt) in taps {
                            let v = line.get(sx - sx0).copied().unwrap_or([0.0; 5]);
                            for (a, b) in acc.iter_mut().zip(v) {
                                *a += wt * b;
                            }
                        }
                        acc
                    })
                    .collect()
            })
            .collect();
        (0..w * h)
            .into_par_iter()
            .map(|i| {
                let mut acc = [0f32; 5];
                for &(sy, wt) in ty.get(i / w).map_or(&[][..], |t| t.as_slice()) {
                    let v = rows.get(sy - sy0).and_then(|r| r.get(i % w)).copied().unwrap_or([0.0; 5]);
                    for (a, b) in acc.iter_mut().zip(v) {
                        *a += wt * b;
                    }
                }
                // The reference scales the mask as bytes.
                acc[3] = acc[3].round_ties_even().clamp(0.0, 255.0);
                acc
            })
            .collect()
    };
    let labs: Vec<[f32; 3]> = vals.par_iter().map(|v| cv_lab([v[0], v[1], v[2]])).collect();
    Some(Work {
        x0,
        y0,
        w,
        h,
        lab: [0, 1, 2].map(|c| labs.iter().map(|l| l[c]).collect()),
        mask: vals.iter().map(|v| v[3]).collect(),
        bad: vals.iter().map(|v| v[4] > 0.0).collect(),
    })
}

/// Step 2 on the work region: `weight` and `hole`.
fn weights(wk: &Work, sl: &[f32], z: &Sizes, zones: &[Zone], scale: [f64; 2]) -> (Vec<f32>, Vec<bool>) {
    let (w, h) = (wk.w, wk.h);
    let disc_mg = ellipse(z.mg);
    let wm: Vec<f32> = erode(&wk.mask, w, h, &disc_mg).iter().map(|v| v / 255.0).collect();
    let wm = gauss(&wm, w, h, z.fine);
    let hf: Vec<f32> = wm.iter().map(|v| if *v > 0.5 { 1.0 } else { 0.0 }).collect();
    let lhf: Vec<f32> = sl.iter().zip(&hf).map(|(l, f)| l * f).collect();
    let (num, den) = rayon::join(|| gauss(&lhf, w, h, REF * z.hw), || gauss(&hf, w, h, REF * z.hw));
    let hole0: Vec<f32> = (0..w * h).map(|i| if num[i] / den[i].max(1e-3) - sl[i] > HOLE || wk.bad[i] { 1.0 } else { 0.0 }).collect();
    let hole_f: Vec<f32> = dilate(&hole0, w, h, &disc_mg).iter().map(|v| if *v > 0.0 { 1.0 } else { 0.0 }).collect();
    let hole: Vec<bool> = hole_f.iter().map(|v| *v > 0.0).collect();
    let mut weight: Vec<f32> = wm.iter().zip(gauss(&hole_f, w, h, z.fine)).map(|(m, g)| sstep(EDGE.0, EDGE.1, *m) * (1.0 - g)).collect();
    for zone in zones {
        zone_weight(&mut weight, wk, z, zone, scale);
    }
    (weight, hole)
}

/// Steps 2 to 4 on the work region: `amt` and `corr` (D, R, Y); `None` when nothing is corrected.
fn correction(wk: &Work, sm: &[Vec<f32>; 3], z: &Sizes, amount: f32, keep: &[KeepPlace], zones: &[Zone], scale: [f64; 2]) -> Option<(Vec<f32>, [Vec<f32>; 3])> {
    let (w, h) = (wk.w, wk.h);
    let [sl, sa, sb] = sm;
    let (weight, hole) = weights(wk, sl, z, zones, scale);
    if !weight.iter().any(|v| *v > 0.0) {
        return None;
    }
    let segs = segments(z.ell);
    let neg = |p: &[f32]| -> Vec<f32> { p.iter().map(|v| -v).collect() };
    // Only where `amt` can be above 0 (the skin and the small blurs' reach) and what the mole's and
    // the gate's dilations read from there.
    let win = grown(&wk.mask, w, h, z.ell / 2 + GATE_SPREAD / 2 + REACH);
    let ((d, r), y) = rayon::join(
        || rayon::join(|| dips(sl, &hole, w, h, &segs, win), || dips(&neg(sa), &hole, w, h, &segs, win)),
        || dips(&neg(sb), &hole, w, h, &segs, win),
    );
    drop(hole);
    let mut stay = moles(&d, w, h, (z.ell - 1) / 2);
    for kp in keep {
        keep_place(&mut stay, wk, z, kp, scale);
    }
    let gate = {
        let dr: Vec<f32> = d.iter().zip(&r).map(|(d, r)| (d / T_DARK).max(r / T_RED)).collect();
        dilate(&dr, w, h, &ellipse(GATE_SPREAD / 2))
    };
    let amt: Vec<f32> = (0..w * h).map(|i| amount * sstep(GATE.0, GATE.1, gate[i]) * stay[i] * weight[i]).collect();
    if !amt.iter().any(|v| *v > 0.0) {
        return None;
    }
    let corr = [d, r, y].map(|v| {
        let va: Vec<f32> = v.iter().zip(&amt).map(|(v, a)| v * a).collect();
        gauss(&va, w, h, FEATHER)
    });
    Some((amt, corr))
}

/// The box of `plane` above 0 grown by `by` (`[x0, y0, x1, y1)`, clipped; empty when none is).
fn grown(plane: &[f32], w: usize, h: usize, by: usize) -> [usize; 4] {
    let (mut lo, mut hi) = ([usize::MAX; 2], [0usize; 2]);
    for (i, _) in plane.iter().enumerate().filter(|(_, v)| **v > 0.0) {
        lo = [lo[0].min(i % w), lo[1].min(i / w)];
        hi = [hi[0].max(i % w + 1), hi[1].max(i / w + 1)];
    }
    if lo[0] == usize::MAX {
        return [0; 4];
    }
    [lo[0].saturating_sub(by), lo[1].saturating_sub(by), (hi[0] + by).min(w), (hi[1] + by).min(h)]
}

/// `1 − sstep(MOLE, dilate(D, disc))` (`disc` of radius `r`): dilated only around the dips deeper
/// than `MOLE.0`; everywhere else the dilation is at most `MOLE.0` and the value 1.
fn moles(d: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut stay = vec![1f32; d.len()];
    let deep: Vec<f32> = d.iter().map(|v| if *v > MOLE.0 { 1.0 } else { 0.0 }).collect();
    let b = grown(&deep, w, h, r);
    let (cw, ch) = (b[2] - b[0], b[3] - b[1]);
    if cw == 0 || ch == 0 {
        return stay;
    }
    let crop: Vec<f32> = (0..cw * ch).map(|i| d.get((b[1] + i / cw) * w + b[0] + i % cw).copied().unwrap_or(0.0)).collect();
    for (i, v) in dilate(&crop, cw, ch, &ellipse(r)).into_iter().enumerate() {
        if let Some(s) = stay.get_mut((b[1] + i / cw) * w + b[0] + i % cw) {
            *s = 1.0 - sstep(MOLE.0, MOLE.1, v);
        }
    }
    stay
}

/// The depth step 4's mole rule reads at each of the points `at` of a lightness plane (Lab L
/// 0..100, row-major `w × h`) of a face `face_h` pixels high, at that size (no work scale): the
/// deepest `D` (step 3: `dips` of `gauss(L, pre)` by the segments of `ell`, `hole` pixels no wall)
/// within the rule's disc of radius `(ell − 1)/2` around the point, i.e. `dilate(D, disc)` there.
/// Pass 1 measures its candidates with it on the clip's mean face texture, so that a mark is kept
/// by default only where the filter's own rule keeps it ([`MOLE`]). A point outside the plane is
/// 0.
pub(super) fn mole_depths(l: &[f32], hole: &[bool], w: usize, h: usize, face_h: f64, at: &[[usize; 2]]) -> Vec<f32> {
    if w == 0 || l.len() != w * h || hole.len() != w * h || !(face_h.is_finite() && face_h > 0.0) || at.is_empty() {
        return vec![0.0; at.len()];
    }
    let ell = ((ELL * face_h).round_ties_even() as usize) | 1;
    let c = (ell - 1) / 2;
    let sm = gauss(l, w, h, (PRE * face_h).max(PRE_MIN));
    // Only the box of the points grown by the disc is read (`dips` reaches past it by itself).
    let (lo, hi) = at
        .iter()
        .filter(|p| p[0] < w && p[1] < h)
        .fold(([usize::MAX; 2], [0usize; 2]), |(l, u), p| ([l[0].min(p[0]), l[1].min(p[1])], [u[0].max(p[0] + 1), u[1].max(p[1] + 1)]));
    if lo[0] == usize::MAX {
        return vec![0.0; at.len()];
    }
    let win = [lo[0].saturating_sub(c), lo[1].saturating_sub(c), (hi[0] + c).min(w), (hi[1] + c).min(h)];
    let d = dips(&sm, hole, w, h, &segments(ell), win);
    let disc = ellipse(c);
    at.iter()
        .map(|p| {
            if p[0] >= w || p[1] >= h {
                return 0.0;
            }
            let mut best = 0f32;
            for (k, hw) in disc.iter().enumerate() {
                let Some(y) = (p[1] + k).checked_sub(c).filter(|y| *y < h) else { continue };
                let (xa, xb) = (p[0].saturating_sub(*hw), (p[0] + hw + 1).min(w));
                best = d.get(y * w + xa..y * w + xb).map_or(best, |r| r.iter().fold(best, |m, v| m.max(*v)));
            }
            best
        })
        .collect()
}

/// `stay ·= 1 − a·(1 − sstep(r0, KEEP_R.2·r0, distance to the place))` (1 beyond the outer radius).
fn keep_place(stay: &mut [f32], wk: &Work, z: &Sizes, kp: &KeepPlace, scale: [f64; 2]) {
    let (x, y, r) = (f64::from(kp.x) * scale[0], f64::from(kp.y) * scale[1], f64::from(kp.r));
    let r0 = (KEEP_R.0 * r).max(KEEP_R.1 * z.face_h) * z.s;
    let a = if kp.a.is_finite() { kp.a.clamp(0.0, 1.0) } else { 0.0 };
    if !(x.is_finite() && y.is_finite() && r0.is_finite()) || a <= 0.0 {
        return;
    }
    let out = KEEP_R.2 * r0;
    let span = |c: f64, lo: usize, n: usize| {
        (((c - out).floor() - lo as f64).clamp(0.0, n as f64) as usize, ((c + out).ceil() + 1.0 - lo as f64).clamp(0.0, n as f64) as usize)
    };
    let (xa, xb) = span(x, wk.x0, wk.w);
    let (ya, yb) = span(y, wk.y0, wk.h);
    for j in ya..yb {
        for i in xa..xb {
            let dist = ((wk.x0 + i) as f64 - x).hypot((wk.y0 + j) as f64 - y);
            if let Some(v) = stay.get_mut(j * wk.w + i) {
                *v *= 1.0 - a * (1.0 - sstep(r0 as f32, out as f32, dist as f32));
            }
        }
    }
}

/// The whole filter on frame `img` (premultiplied RGBA in the working space) with its analysis `p`
/// (the square, the face height, the skin mask and the zones, all in pixels of `img`) at `amount`
/// (0..1), the places `keep` left alone: one [`Heal`] over the changed pixels (see the module doc);
/// `None` when nothing changes.
pub fn plan_soften(img: &Image, p: &Portrait, amount: f32, keep: &[KeepPlace], working_linear: bool) -> Option<Heal> {
    let (fw, fh) = (img.width as usize, img.height as usize);
    let amount = if amount.is_finite() { amount.min(1.0) } else { 0.0 };
    let face_h = f64::from(p.face_h);
    if fw == 0 || fh == 0 || fw.checked_mul(fh).is_none_or(|n| n > img.data.len()) || amount <= 0.0 || !(face_h.is_finite() && face_h > 0.0) {
        return None;
    }
    if p.side == 0 || p.side.checked_mul(p.side) != Some(p.mask.len()) {
        return None;
    }
    let sq = [p.x0.min(fw), p.y0.min(fh), p.x0.saturating_add(p.side).min(fw), p.y0.saturating_add(p.side).min(fh)];
    if sq[2] <= sq[0] || sq[3] <= sq[1] {
        return None;
    }
    let z = Sizes::new(face_h);
    let grid =
        if z.s < 1.0 { [((fw as f64 * z.s).round_ties_even() as usize).max(1), ((fh as f64 * z.s).round_ties_even() as usize).max(1)] } else { [fw, fh] };
    let fill = mean_colour(img, working_linear, sq)?;
    let src = Src { img, linear: working_linear, fw, fh, p, fill };
    // The skin on the scaled grid, grown by everything that reaches it (see the module doc).
    let mb = mask_box(p, sq)?;
    let (kx, ky) = (grid[0] as f64 / fw as f64, grid[1] as f64 / fh as f64);
    let pad = ((3 * z.ell + 2 * z.mg + REACH) as f64).max((cv_kernel(REF * z.hw).len() / 2 + 2) as f64);
    let reg = [
        ((mb[0] as f64 * kx).floor() - pad).max(0.0) as usize,
        ((mb[1] as f64 * ky).floor() - pad).max(0.0) as usize,
        ((mb[2] as f64 * kx).ceil() + pad).min(grid[0] as f64) as usize,
        ((mb[3] as f64 * ky).ceil() + pad).min(grid[1] as f64) as usize,
    ];
    let wk = work_planes(&src, grid, reg)?;
    let sm: [Vec<f32>; 3] = [0, 1, 2].map(|c| gauss(&wk.lab[c], wk.w, wk.h, z.pre));
    let (amt, corr) = correction(&wk, &sm, &z, amount, keep, &p.zones, [kx, ky])?;
    let fin = Finish { src: &src, z: &z, wk: &wk, sm: &sm, grid, sq };
    fin.run(&amt, &corr)
}

/// The box `[x0, y0, x1, y1)` (frame pixels, inside `sq`) of the portrait's mask above 0; `None`
/// when there is none.
fn mask_box(p: &Portrait, sq: [usize; 4]) -> Option<[usize; 4]> {
    let (mut lo, mut hi) = ([usize::MAX; 2], [0usize; 2]);
    for (j, row) in p.mask.chunks(p.side.max(1)).enumerate().take(sq[3].saturating_sub(p.y0)) {
        let row = row.get(..sq[2].saturating_sub(p.x0).min(row.len())).unwrap_or(&[]);
        let (Some(a), Some(b)) = (row.iter().position(|v| *v > 0), row.iter().rposition(|v| *v > 0)) else { continue };
        lo = [lo[0].min(p.x0 + a), lo[1].min(p.y0 + j)];
        hi = [hi[0].max(p.x0 + b + 1), hi[1].max(p.y0 + j + 1)];
    }
    (lo[0] != usize::MAX).then_some([lo[0].max(sq[0]), lo[1].max(sq[1]), hi[0].min(sq[2]), hi[1].min(sq[3])])
}

/// The mean usable colour of the square (sampled), which unusable pixels are taken as; `None`
/// when no pixel of it is usable.
fn mean_colour(img: &Image, linear: bool, sq: [usize; 4]) -> Option<[f32; 3]> {
    let fw = img.width as usize;
    let step = ((sq[2] - sq[0]).max(sq[3] - sq[1]) / 256).max(1);
    let (sum, n) = (sq[1]..sq[3])
        .step_by(step)
        .flat_map(|y| (sq[0]..sq[2]).step_by(step).map(move |x| (x, y)))
        .filter_map(|(x, y)| img.data.get(y * fw + x).and_then(|px| straight(*px, linear)))
        .fold(([0f64; 3], 0usize), |(s, n), c| ([s[0] + f64::from(c[0]), s[1] + f64::from(c[1]), s[2] + f64::from(c[2])], n + 1));
    // Pixels between the samples may be usable when none sampled is: then any colour will do.
    if n == 0 {
        return (sq[1]..sq[3])
            .flat_map(|y| (sq[0]..sq[2]).map(move |x| (x, y)))
            .find_map(|(x, y)| img.data.get(y * fw + x).and_then(|px| straight(*px, linear)));
    }
    Some(sum.map(|v| (v / n as f64) as f32))
}

/// What steps 5 and 6 read.
struct Finish<'a> {
    src: &'a Src<'a>,
    z: &'a Sizes,
    wk: &'a Work,
    sm: &'a [Vec<f32>; 3],
    grid: [usize; 2],
    sq: [usize; 4],
}

impl Finish<'_> {
    /// Steps 5 and 6 on the frame: the change of every pixel of the square the correction reaches.
    fn run(&self, amt: &[f32], corr: &[Vec<f32>; 3]) -> Option<Heal> {
        let Finish { src, z, wk, sm, grid, sq } = *self;
        let (w, h) = (wk.w, wk.h);
        // Where the correction is not 0 (`corr` spreads by its blur), on the frame.
        let r = cv_kernel(FEATHER).len() / 2 + 1;
        let (mut lo, mut hi) = ([usize::MAX; 2], [0usize; 2]);
        for (i, a) in amt.iter().enumerate() {
            if *a > 0.0 {
                lo = [lo[0].min(i % w), lo[1].min(i / w)];
                hi = [hi[0].max(i % w), hi[1].max(i / w)];
            }
        }
        let (kx, ky) = (src.fw as f64 / grid[0] as f64, src.fh as f64 / grid[1] as f64);
        let to_frame = |v: usize, o: usize, k: f64, grow: bool| -> f64 {
            let g = (o + v) as f64 + if grow { (r + 2) as f64 } else { -((r + 1) as f64) };
            g * k
        };
        let o = [
            (to_frame(lo[0], wk.x0, kx, false).floor().max(0.0) as usize).max(sq[0]),
            (to_frame(lo[1], wk.y0, ky, false).floor().max(0.0) as usize).max(sq[1]),
            (to_frame(hi[0], wk.x0, kx, true).ceil().max(0.0) as usize).min(sq[2]),
            (to_frame(hi[1], wk.y0, ky, true).ceil().max(0.0) as usize).min(sq[3]),
        ];
        let (ow, oh) = (o[2].checked_sub(o[0])?, o[3].checked_sub(o[1])?);
        if ow == 0 || oh == 0 {
            return None;
        }
        let scaled = grid != [src.fw, src.fh];
        let tx = if scaled { linear_tab(o[0]..o[2], grid[0], src.fw, wk.x0, w) } else { (o[0]..o[2]).map(|x| (x - wk.x0, x - wk.x0, 0.0)).collect() };
        let ty = if scaled { linear_tab(o[1]..o[3], grid[1], src.fh, wk.y0, h) } else { (o[1]..o[3]).map(|y| (y - wk.y0, y - wk.y0, 0.0)).collect() };
        let full = if scaled { Some(Frame::new(src, z, o)) } else { None };
        let change: Vec<Option<[f32; 3]>> = (0..ow * oh)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (o[0] + i % ow, o[1] + i / ow);
                src.img.data.get(y * src.fw + x).and_then(|px| straight(*px, src.linear))?;
                let (&(x0, x1, ax), &(y0, y1, ay)) = (tx.get(i % ow)?, ty.get(i / ow)?);
                let bil = |p: &[f32]| {
                    let g = |xx: usize, yy: usize| p.get(yy * w + xx).copied().unwrap_or(0.0);
                    (g(x0, y0) * (1.0 - ax) + g(x1, y0) * ax) * (1.0 - ay) + (g(x0, y1) * (1.0 - ax) + g(x1, y1) * ax) * ay
                };
                let a = bil(amt);
                let c = [bil(&corr[0]), bil(&corr[1]), bil(&corr[2])];
                if a <= 0.0 && c.iter().all(|v| *v == 0.0) {
                    return None;
                }
                let (lab_f, sm_f) = match &full {
                    Some(f) => f.at(x, y)?,
                    None => {
                        let j = y0 * w + x0;
                        ([0, 1, 2].map(|k| wk.lab[k].get(j).copied().unwrap_or(0.0)), [0, 1, 2].map(|k| sm[k].get(j).copied().unwrap_or(0.0)))
                    }
                };
                let sign = [1.0f32, -1.0, -1.0];
                let out: [f32; 3] = std::array::from_fn(|k| {
                    let core = ((sm_f[k] - lab_f[k]) * sign[k]).max(0.0);
                    let total = c[k] + core * sstep(CORE.0, CORE.1, core) * a;
                    lab_f[k] + total * sign[k]
                });
                let (new, old) = (rgb_of_lab(out), rgb_of_lab(lab_f));
                let d: [f32; 3] = std::array::from_fn(|k| new[k] - old[k]);
                (d.iter().any(|v| v.abs() > MIN_CHANGE) && d.iter().all(|v| v.is_finite())).then_some(d)
            })
            .collect();
        heal_of(&change, o, ow)
    }
}

/// The frame's own Lab and its pre-blur (step 5 with `s < 1`) on the pixels `o` the change is
/// computed for, read with the blur's margin.
struct Frame {
    x0: usize,
    y0: usize,
    w: usize,
    lab: [Vec<f32>; 3],
    sm: [Vec<f32>; 3],
}

impl Frame {
    fn new(src: &Src, z: &Sizes, o: [usize; 4]) -> Frame {
        let sigma = (PRE * z.face_h).max(PRE_MIN);
        let m = cv_kernel(sigma).len() / 2;
        let (x0, y0) = (o[0].saturating_sub(m), o[1].saturating_sub(m));
        let (x1, y1) = ((o[2] + m).min(src.fw), (o[3] + m).min(src.fh));
        let (w, h) = (x1 - x0, y1 - y0);
        let labs: Vec<[f32; 3]> = (0..w * h).into_par_iter().map(|i| src.lab_at(x0 + i % w, y0 + i / w)).collect();
        let lab = [0, 1, 2].map(|c| labs.iter().map(|l| l[c]).collect::<Vec<f32>>());
        let sm = [0, 1, 2].map(|c| gauss(&lab[c], w, h, sigma));
        Frame { x0, y0, w, lab, sm }
    }

    fn at(&self, x: usize, y: usize) -> Option<([f32; 3], [f32; 3])> {
        let j = (y.checked_sub(self.y0)?) * self.w + x.checked_sub(self.x0)?;
        let g = |p: &[Vec<f32>; 3]| -> Option<[f32; 3]> { Some([*p[0].get(j)?, *p[1].get(j)?, *p[2].get(j)?]) };
        Some((g(&self.lab)?, g(&self.sm)?))
    }
}

/// The changes of the pixels `o` (`ow` wide) as one [`Heal`] cut to the changed ones.
fn heal_of(change: &[Option<[f32; 3]>], o: [usize; 4], ow: usize) -> Option<Heal> {
    let (mut lo, mut hi) = ([usize::MAX; 2], [0usize; 2]);
    for (i, c) in change.iter().enumerate() {
        if c.is_some() {
            lo = [lo[0].min(i % ow), lo[1].min(i / ow)];
            hi = [hi[0].max(i % ow), hi[1].max(i / ow)];
        }
    }
    if lo[0] == usize::MAX {
        return None;
    }
    let (bw, bh) = (hi[0] - lo[0] + 1, hi[1] - lo[1] + 1);
    let add = (0..bw * bh)
        .map(|k| match change.get((lo[1] + k / bw) * ow + lo[0] + k % bw).copied().flatten() {
            Some(d) => [d[0], d[1], d[2], 1.0],
            None => [0.0; 4],
        })
        .collect();
    Some(Heal { index: SOFTEN, x0: o[0] + lo[0], y0: o[1] + lo[1], w: bw, h: bh, add })
}

#[cfg(test)]
#[path = "soften_tests.rs"]
mod tests;
