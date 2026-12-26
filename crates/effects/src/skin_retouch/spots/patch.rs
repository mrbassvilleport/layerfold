//! Spot healing at render time: the fill of every patch the fit (`fit`) placed in a frame.
//!
//! A [`Patch`] is one spot's fit in one frame, mapped to the buffer ([`HealTracks::patches`]):
//! its exact place `(x, y)` (buffer pixels, pixel centres on whole numbers), the 2×2 `m` carrying
//! the spot's shape from its reference frame to the buffer (the fit's `lin` times the buffer's
//! scale per axis), the amount (the fit's, times Blemishes), the shape (`(2·half + 1)²`, row-major),
//! the grain's direction and the skin's colour. Everything is computed from the untouched frame, on
//! the straight sRGB-encoded colour scaled to 0..255 (the transfer curve only, as the smoothing),
//! so the constants read as in the reference. Pixel distances below are analysed-frame pixels: on a
//! buffer at `k = (kx + ky)/2` of the analysed frame, square sides become the odd number nearest
//! `side·k` (at least 3, so a 3×3 never vanishes), radii and the walk `·k`, the line's ring count
//! `·k²`, the line's gradient `/k`, sigmas `σ·k` (below `k = 1` never under `min(σ, 1)`: the rim
//! blurs are about pixels, not features), the inpainting radius `max(3, round(3k))`. OpenCV's
//! operations are its own (`GaussianBlur`: `round(8σ + 1) | 1` taps, reflect-101; `warpAffine`:
//! the 1/32 grid; `dilate`: outside ignored; `remap`: the 1/32 grid).
//!
//! A large mark's patch ([`Patch::wide`]) is filled by the rules of `wide`, whose distances grow
//! with the mark. The rest of this text is about the others: they are planned on the frame with the
//! large ones already healed.
//!
//! Per frame, over the patches in priority order whose amount exceeds [`MIN_AMOUNT`] (at most
//! [`MAX_PLACES`]):
//! - `here`: the shape warped by `m` to the place (bilinear); `on = here > 0.25` (a patch with no
//!   such pixel is skipped). `hard` = the union of `on`; `soft` = the largest `amount·clamp(1.6·
//!   gauss(here, 0.8), 0, 1)`; `shift` = `m·grain` on `on` grown by a 5×5 square (a later patch
//!   overwrites an earlier one).
//! - `alien` (per patch, on the whole frame): `a₈ < a − 7`, or `|b₈ − b| > 14`, or `L < darkest −
//!   12` (Lab₈ of the rounded colour, float L; `skin = (darkest, a, b)`), grown by a 9×9 square,
//!   gives `barren` (where no grain comes from).
//! - `guard` = (what the frame's skin plane does not call skin, grown by 3×3) ∧ (`hard` grown by
//!   31×31): not-skin stays as it is and gives nothing to the fill. The plane is the render-time
//!   analysis's ([`Portrait::skin`]: cells of the segmenter's square, ≤ 127 is not skin, by the
//!   cell under the pixel's centre, the edge cells outside it); no portrait, no guard. `barren |=
//!   guard` grown by 9×9; `soft ·= 1 − gauss(guard, 0.7)`.
//! - `filled` = Telea's inpainting ([`telea`](super::telea), radius 3) of `hard ∪ guard`; `fine =
//!   colour − gauss(colour, 2)`; `carried = fine(p + shift)·(1 − barren(p + shift))` (bilinear,
//!   reflected at the frame's edges); `lim = 3·median|fine| + 0.5` over the ring `hard` grown by 15×15
//!   minus `hard` (one number per frame, every channel of every patch's ring).
//! - `base` = `gauss(filled·keep, 2) / max(gauss(keep, 2), 1e-3)`, `keep = 1 − guard`; `inside =
//!   gauss(hard, 1)·(1 − clamp(1.5·gauss(barren grown by 3×3, 1.5), 0, 1))` (at an edge the
//!   grainless fill stays: smoothing it would blur the edge); `filled = filled·(1 − inside) + (base
//!   + 1.3·clamp(carried, ±lim))·inside`.
//! - A line through each patch is continued (in order): on the patch's box grown by 26 (cut at
//!   the frame), the structure tensor of `gauss(gray, 1.5)`'s 3×3 Sobel (/8) averaged over the ring
//!   `on` grown by 15×15 minus `on` grown by 5×5 (at least 30 pixels); weight `smoothstep(0.35, 0.6,
//!   (λ₁ − λ₂)/(λ₁ + λ₂))·smoothstep(0.8, 1.6, √λ₁)`. Each pixel of `on` grown by 3×3 walks both ways
//!   along the line (square to the direction of change) to the first pixel that is neither that
//!   nor `guard`, takes `gauss(colour, 1)` one step further (bilinear, edges repeated), and mixes the
//!   two sides by `1/steps`; `filled = filled·(1 − weight) + (that + 1.3·clamp(carried, ±lim))·weight`.
//! - The change is `soft·(filled − colour)/255` wherever `soft > 0` (the mix clamped to 0..255 for
//!   a colour in range).
//!
//! The frame-wide maps are computed only on windows: each patch's box grown by 48 pixels and its
//! grain shift; patches whose windows overlap are computed together as one [`Heal`]. Two windows
//! apart, nothing one patch reads is changed by the other, so each window equals the whole-frame
//! computation; only `alien` (every patch's test on every window) and `lim` are shared. Pixels
//! that are transparent or not finite are filled like `guard`, give no grain and never change.

use effectcraft_color::{linear_to_srgb, srgb_to_linear};
use effectcraft_raster::{Image, Px};
use effectcraft_segment::selfie;
use rayon::prelude::*;

use super::super::{Portrait, reflect101};
use super::fit::{Grid, cv_kernel, lab8_only, smoothstep, warp};
use super::heal::MAX_HALF;
use super::lightness;
use super::telea::inpaint;
use super::wide::{self, Wide};
use crate::util::{premul, unpremul};

/// Most patches healed in one frame (the first ones in priority order).
pub const MAX_PLACES: usize = 64;
/// The smallest amount that heals.
pub const MIN_AMOUNT: f32 = 0.004;
/// `here` above this is the patch.
const ON: f32 = 0.25;
const RIM: (f64, f32) = (0.8, 1.6);
const SHIFT_GROW: usize = 5;
/// `alien`: a₈ this far below the skin's, b₈ this far from it, L this far below the darkest.
const ALIEN: (f32, f32, f32) = (7.0, 14.0, 12.0);
const BARREN_GROW: usize = 9;
const GUARD: (usize, usize, f64) = (3, 31, 0.7);
const TELEA: f64 = 3.0;
const FINE: f64 = 2.0;
const LIM_RING: usize = 15;
const LIM: (f32, f32) = (3.0, 0.5);
const KEEP_MIN: f32 = 1e-3;
const INSIDE_SIGMA: f64 = 1.0;
const SHARP: (usize, f64, f32) = (3, 1.5, 1.5);
/// The carried grain is laid in softened at the rim and by resampling: this makes up for it.
const GAIN: f32 = 1.3;
/// The line: the box's growth, its ring (outer and inner squares) and fewest ring pixels, the
/// tensor's limits, the colour's and the gray's sigmas, the patch's growth.
const PAD: f64 = 26.0;
const LINE_RING: (usize, usize) = (15, 5);
const LINE_MIN: f64 = 30.0;
const ONE_WAY: (f64, f64) = (0.35, 0.6);
const STRONG: (f64, f64) = (0.8, 1.6);
const LINE_SIGMA: (f64, f64) = (1.0, 1.5);
const LINE_GROW: usize = 3;
/// A patch's window: its box grown by this (and its grain shift): everything it reads.
const REACH: f64 = 48.0;
/// How far past a patch's box (and its grain shift) `barren` is read.
const CORE: f64 = 20.0;
/// Largest patch box side and window: absurd fits heal nothing.
const MAX_SIDE: usize = 4096;
pub(super) const MAX_WINDOW: usize = 1 << 24;
/// Most pixels of one patch's own rectangle.
const MAX_PATCH: usize = 1 << 20;

/// One spot's patch in one frame, in buffer pixels (see the module doc).
#[derive(Clone, Debug, PartialEq)]
pub struct Patch {
    /// The spot's candidate index.
    pub index: usize,
    pub x: f32,
    pub y: f32,
    /// `[m00, m01, m10, m11]`: shape pixels (from the square's centre) to buffer pixels.
    pub m: [f32; 4],
    /// 0..1.
    pub amount: f32,
    pub half: usize,
    pub shape: Vec<bool>,
    /// Reference-frame pixels (carried by `m`).
    pub grain: [f32; 2],
    /// The darkest float L of the mark, the 8-bit Lab a, b of the skin around it.
    pub skin: [f32; 3],
    /// The buffer's scale against the analysed frame (the mean of the two axes).
    pub k: f32,
    /// A large mark's limits: it is filled by the rules of `wide`, `grain` pointing at its donor.
    pub wide: Option<Wide>,
}

/// One window's change: the rectangle `w × h` at `(x0, y0)` of the frame, per pixel the change of
/// the straight sRGB-encoded colour and `1.0` where the pixel is healed (`0.0`: left as it is).
#[derive(Clone, Debug, PartialEq)]
pub struct Heal {
    /// The first patch's candidate index ([`Patch::index`]).
    pub index: usize,
    pub x0: usize,
    pub y0: usize,
    pub w: usize,
    pub h: usize,
    pub add: Vec<[f32; 4]>,
}

impl Heal {
    /// The change at frame pixel `(x, y)` when this spot heals it.
    pub(super) fn at(&self, x: usize, y: usize) -> Option<[f32; 4]> {
        let (i, j) = (x.checked_sub(self.x0)?, y.checked_sub(self.y0)?);
        if i >= self.w || j >= self.h {
            return None;
        }
        self.add.get(j * self.w + i).copied().filter(|a| a[3] > 0.0)
    }
}

/// The straight sRGB-encoded colour of a pixel that may be healed (`None`: transparent or not
/// finite). Tested before the transfer: it maps NaN to a finite value.
pub(super) fn straight(px: Px, linear: bool) -> Option<[f32; 3]> {
    let (s, a) = unpremul(px);
    if !(a > 1e-6 && a.is_finite() && s.iter().all(|v| v.is_finite())) {
        return None;
    }
    Some(if linear { s.map(linear_to_srgb) } else { s })
}

// ------------------------------------------------------------------ sizes and planes

/// Analysed-frame distances on the buffer (see the module doc).
#[derive(Clone, Copy)]
struct Sc(f64);

impl Sc {
    /// The half side of a square of side `s`.
    fn r(self, s: usize) -> usize {
        let v = s as f64 * self.0;
        ((((v - 1.0) / 2.0).round() * 2.0 + 1.0).clamp(3.0, 2001.0) as usize) / 2
    }
    fn sigma(self, s: f64) -> f64 {
        if self.0 >= 1.0 { s * self.0 } else { (s * self.0).max(s.min(1.0)) }
    }
}

/// A rectangle `[x0, y0, x1, y1)` of the frame.
type Rect = [usize; 4];

fn grow(r: Rect, by: usize, fw: usize, fh: usize) -> Rect {
    [r[0].saturating_sub(by), r[1].saturating_sub(by), (r[2] + by).min(fw), (r[3] + by).min(fh)]
}

fn meets(a: Rect, b: Rect) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

/// OpenCV's `GaussianBlur` of `ch` interleaved channels on `w × h`, reflect-101 at the plane's edges.
pub(super) fn gblur(src: &[f32], w: usize, h: usize, ch: usize, sigma: f64) -> Vec<f32> {
    let row = w * ch;
    if row == 0 || h == 0 || src.len() != row * h {
        return src.to_vec();
    }
    let k = cv_kernel(sigma);
    let r = (k.len() / 2) as isize;
    let xt: Vec<usize> = (0..w as isize + 2 * r).map(|p| reflect101(p - r, w)).collect();
    let yt: Vec<usize> = (0..h as isize + 2 * r).map(|p| reflect101(p - r, h)).collect();
    let mut tmp = vec![0f32; src.len()];
    tmp.par_chunks_mut(row).zip(src.par_chunks(row)).for_each(|(d, s)| {
        for x in 0..w {
            for c in 0..ch {
                let mut acc = 0f32;
                for (t, kt) in k.iter().enumerate() {
                    acc += kt * s[xt[x + t] * ch + c];
                }
                d[x * ch + c] = acc;
            }
        }
    });
    let mut out = vec![0f32; src.len()];
    out.par_chunks_mut(row).enumerate().for_each(|(y, d)| {
        for (t, kt) in k.iter().enumerate() {
            let s = &tmp[yt[y + t] * row..yt[y + t] * row + row];
            for (dv, sv) in d.iter_mut().zip(s) {
                *dv += kt * sv;
            }
        }
    });
    out
}

/// OpenCV's dilation by a `(2r + 1)²` square (outside the plane takes no part).
pub(super) fn dilate(m: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    let mut tmp = vec![false; w * h];
    let mut pre = vec![0u32; w.max(h) + 1];
    for y in 0..h {
        for x in 0..w {
            pre[x + 1] = pre[x] + u32::from(m[y * w + x]);
        }
        for x in 0..w {
            tmp[y * w + x] = pre[(x + r + 1).min(w)] > pre[x.saturating_sub(r)];
        }
    }
    let mut out = vec![false; w * h];
    for x in 0..w {
        for y in 0..h {
            pre[y + 1] = pre[y] + u32::from(tmp[y * w + x]);
        }
        for y in 0..h {
            out[y * w + x] = pre[(y + r + 1).min(h)] > pre[y.saturating_sub(r)];
        }
    }
    out
}

/// OpenCV's `remap` position of `v` (a float map): the 1/32 grid, rounded half to even.
fn grid32(v: f32) -> Option<(isize, f32)> {
    let q = (v * 32.0).round_ties_even();
    if !q.is_finite() || q.abs() >= 1e9 {
        return None;
    }
    let i = (q / 32.0).floor();
    Some((i as isize, (q - i * 32.0) / 32.0))
}

// ------------------------------------------------------------------ patches

/// A patch on the frame: its warp, the box `here` can touch, `here` on it, and its window.
pub(super) struct Prep {
    pub(super) index: usize,
    pub(super) amount: f32,
    skin: [f32; 3],
    pub(super) shift: [f32; 2],
    pub(super) rect: Rect,
    pub(super) here: Vec<f32>,
    zone: Rect,
    /// The radius of the shape's area on the buffer, and the limits of a mark that is large there.
    pub(super) r: f64,
    pub(super) wide: Option<Wide>,
}

fn prep(p: &Patch, fw: usize, fh: usize, sc: Sc) -> Option<Prep> {
    let side = 2 * p.half + 1;
    let finite = [p.x, p.y, p.amount, p.k].iter().chain(&p.m).chain(&p.grain).all(|v| v.is_finite());
    if !finite || p.half > MAX_HALF || p.shape.len() != side * side || p.amount <= MIN_AMOUNT || p.x.abs() > 1e7 || p.y.abs() > 1e7 {
        return None;
    }
    if p.m.iter().any(|v| v.abs() > 64.0) || p.grain.iter().any(|v| v.abs() > 1e4) {
        return None;
    }
    let [a, b, c, d] = p.m.map(f64::from);
    let hf = p.half as f64;
    let m = [[a, b, f64::from(p.x) - (a * hf + b * hf)], [c, d, f64::from(p.y) - (c * hf + d * hf)]];
    let s = side as f64;
    let corners = [[-1.0, -1.0], [s, -1.0], [-1.0, s], [s, s]].map(|q| [m[0][0] * q[0] + m[0][1] * q[1] + m[0][2], m[1][0] * q[0] + m[1][1] * q[1] + m[1][2]]);
    let (lo, hi) =
        corners.iter().fold(([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]), |(l, h), q| ([l[0].min(q[0]), l[1].min(q[1])], [h[0].max(q[0]), h[1].max(q[1])]));
    let cl = |v: f64, most: usize| v.clamp(0.0, most as f64) as usize;
    let rect = [cl(lo[0].floor() - 2.0, fw), cl(lo[1].floor() - 2.0, fh), cl(hi[0].ceil() + 3.0, fw), cl(hi[1].ceil() + 3.0, fh)];
    if rect[2] <= rect[0] || rect[3] <= rect[1] || rect[2] - rect[0] > MAX_SIDE || rect[3] - rect[1] > MAX_SIDE {
        return None;
    }
    // A real patch is a few hundred pixels a side even on a buffer larger than the analysed
    // frame; a hostile text's largest shape at its largest change would cover a 4K frame, for
    // each of its spots.
    if (rect[2] - rect[0]) * (rect[3] - rect[1]) > MAX_PATCH {
        return None;
    }
    let src = Grid { w: side, h: side, d: p.shape.iter().map(|v| if *v { 1.0f32 } else { 0.0 }).collect() };
    let here = warp(&src, m, rect, false).d;
    if !here.iter().any(|v| *v > ON) {
        return None;
    }
    let (g0, g1) = (f64::from(p.grain[0]), f64::from(p.grain[1]));
    let shift = [(a * g0 + b * g1) as f32, (c * g0 + d * g1) as f32];
    let by = (REACH * sc.0 + f64::from(shift[0].hypot(shift[1])) + 2.0).ceil() as usize;
    let r = (p.shape.iter().filter(|v| **v).count() as f64 / std::f64::consts::PI * (a * d - b * c).abs()).sqrt();
    let wide = p.wide.and_then(Wide::sane).filter(|_| (wide::SIZES.0..=wide::SIZES.1).contains(&r));
    Some(Prep { index: p.index, amount: p.amount.min(1.0), skin: p.skin, shift, rect, here, zone: grow(rect, by, fw, fh), r, wide })
}

/// The patches of a frame `img` (premultiplied RGBA in the working space): one [`Heal`] per group
/// of patches whose windows meet, in the order of their first patch (see the module doc), after one
/// for every large patch, the largest first. `skin`:
/// the frame's render-time analysis, for its skin plane (`None`: no guard).
pub fn plan_heal(img: &Image, patches: &[Patch], skin: Option<&Portrait>, linear: bool) -> Vec<Heal> {
    let (fw, fh) = (img.width as usize, img.height as usize);
    if fw.checked_mul(fh).is_none_or(|n| n > img.data.len()) || patches.is_empty() {
        return Vec::new();
    }
    let k = patches.first().map_or(1.0, |p| f64::from(p.k));
    if !(k.is_finite() && k > 0.0 && k < 64.0) {
        return Vec::new();
    }
    let sc = Sc(k);
    let all = patches.iter().filter(|p| p.amount > MIN_AMOUNT).take(MAX_PLACES).filter_map(|p| prep(p, fw, fh, sc));
    let (large, preps): (Vec<Prep>, Vec<Prep>) = all.partition(|p| p.wide.is_some());
    let mut frame = Frame { img, linear, fw, fh, skin, sc, preps: &preps, before: Vec::new() };
    if !large.is_empty() {
        frame.before = wide::plan(&frame, &large);
    }
    // Union of patches whose windows meet; groups in the order of their first patch.
    let mut group: Vec<usize> = (0..preps.len()).collect();
    for i in 0..preps.len() {
        for j in 0..i {
            if meets(preps[i].zone, preps[j].zone) {
                let (gi, gj) = (group[i], group[j]);
                let (lo, hi) = (gi.min(gj), gi.max(gj));
                group.iter_mut().filter(|g| **g == hi).for_each(|g| *g = lo);
            }
        }
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for g in 0..preps.len() {
        let members: Vec<usize> = (0..preps.len()).filter(|&i| group[i] == g).collect();
        if !members.is_empty() {
            groups.push(members);
        }
    }
    let works: Vec<Work> = groups.par_iter().filter_map(|m| frame.work(m)).collect();
    let ring: Vec<f32> = works.iter().flat_map(|w| w.ring.iter().copied()).collect();
    let lim = LIM.0 * super::median_f32(&ring).unwrap_or(0.0) + LIM.1;
    let small: Vec<Heal> = works.into_par_iter().filter_map(|w| frame.finish(w, lim)).collect();
    let mut heals = frame.before;
    heals.extend(small);
    heals
}

/// What every window reads.
pub(super) struct Frame<'a> {
    pub(super) img: &'a Image,
    pub(super) linear: bool,
    pub(super) fw: usize,
    pub(super) fh: usize,
    skin: Option<&'a Portrait>,
    sc: Sc,
    /// The patches of ordinary marks.
    pub(super) preps: &'a [Prep],
    /// The changes of the large marks' patches, which the others are planned over.
    before: Vec<Heal>,
}

/// One window, between the two steps (`lim` needs every window's ring).
struct Work {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    members: Vec<usize>,
    col: Vec<[f32; 3]>,
    valid: Vec<bool>,
    hard: Vec<bool>,
    soft: Vec<f32>,
    nogo: Vec<bool>,
    barren: Vec<bool>,
    filled: Vec<[f32; 3]>,
    carried: Vec<[f32; 3]>,
    ring: Vec<f32>,
}

impl Frame<'_> {
    /// The frame's skin plane says pixel `(x, y)` is not skin.
    pub(super) fn not_skin(&self, x: usize, y: usize) -> bool {
        let Some(p) = self.skin else { return false };
        let res = selfie::SIZE;
        if p.side == 0 || p.skin.len() != res * res {
            return false;
        }
        let cell = p.side as f64 / res as f64;
        let at = |v: usize, o: usize| (((v as f64 + 0.5 - o as f64) / cell).trunc()).clamp(0.0, (res - 1) as f64) as usize;
        p.skin.get(at(y, p.y0) * res + at(x, p.x0)).is_some_and(|v| *v <= 127)
    }

    /// The straight colour of a pixel, the large marks healed.
    fn colour(&self, x: usize, y: usize) -> Option<[f32; 3]> {
        let own = self.img.data.get(y * self.fw + x).and_then(|px| straight(*px, self.linear))?;
        Some(wide::healed(own, &self.before, x, y))
    }

    /// The first step on a group's window: everything up to the ring of `lim`.
    fn work(&self, members: &[usize]) -> Option<Work> {
        let zone = members
            .iter()
            .filter_map(|&i| self.preps.get(i))
            .fold([usize::MAX, usize::MAX, 0, 0], |a, p| [a[0].min(p.zone[0]), a[1].min(p.zone[1]), a[2].max(p.zone[2]), a[3].max(p.zone[3])]);
        let (x0, y0) = (zone[0], zone[1]);
        let (w, h) = (zone[2].checked_sub(x0)?, zone[3].checked_sub(y0)?);
        if w == 0 || h == 0 || w * h > MAX_WINDOW {
            return None;
        }
        let n = w * h;
        let sc = self.sc;
        let seen: Vec<Option<[f32; 3]>> = (0..n).map(|i| self.colour(x0 + i % w, y0 + i / w)).collect();
        let valid: Vec<bool> = seen.iter().map(Option::is_some).collect();
        let col: Vec<[f32; 3]> = seen.iter().map(|c| c.map_or([0.0; 3], |c| c.map(|v| v * 255.0))).collect();
        // Every patch's alien test (frame-wide in the reference), only where `barren` is read: next
        // to the patches and where their grain comes from.
        let reach = members.iter().filter_map(|&i| self.preps.get(i)).map(|p| p.shift[0].hypot(p.shift[1])).fold(0f32, f32::max);
        let core = members
            .iter()
            .filter_map(|&i| self.preps.get(i))
            .fold([usize::MAX, usize::MAX, 0, 0], |a, p| [a[0].min(p.rect[0]), a[1].min(p.rect[1]), a[2].max(p.rect[2]), a[3].max(p.rect[3])]);
        let core = grow(core, (f64::from(reach) + CORE * sc.0).ceil() as usize, self.fw, self.fh);
        let alien: Vec<bool> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (fx, fy) = (x0 + i % w, y0 + i / w);
                fx >= core[0] && fy >= core[1] && fx < core[2] && fy < core[3] && seen[i].is_some_and(|c| self.alien(c))
            })
            .collect();
        let ns: Vec<bool> = (0..n).into_par_iter().map(|i| self.not_skin(x0 + i % w, y0 + i / w)).collect();
        let (mut hard, mut soft, mut shift) = (vec![false; n], vec![0f32; n], vec![[0f32; 2]; n]);
        for &i in members {
            let Some(p) = self.preps.get(i) else { continue };
            self.lay(p, [x0, y0, w, h], &mut hard, &mut soft, &mut shift);
        }
        let guard: Vec<bool> = dilate(&ns, w, h, sc.r(GUARD.0)).iter().zip(dilate(&hard, w, h, sc.r(GUARD.1))).map(|(a, b)| *a && b).collect();
        let nogo: Vec<bool> = guard.iter().zip(&valid).map(|(g, v)| *g || !v).collect();
        let bare: Vec<bool> = alien.iter().zip(&nogo).map(|(a, g)| *a || *g).collect();
        let barren = dilate(&bare, w, h, sc.r(BARREN_GROW));
        let gf: Vec<f32> = guard.iter().map(|g| f32::from(u8::from(*g))).collect();
        for (s, g) in soft.iter_mut().zip(gblur(&gf, w, h, 1, sc.sigma(GUARD.2))) {
            *s *= 1.0 - g;
        }
        let mut filled = col.clone();
        let hole: Vec<bool> = hard.iter().zip(&nogo).map(|(a, b)| *a || *b).collect();
        inpaint(&mut filled, &hole, w, h, (TELEA * sc.0).round().max(TELEA) as usize);
        let flat: Vec<f32> = col.iter().flatten().copied().collect();
        let fine: Vec<[f32; 3]> =
            flat.iter().zip(gblur(&flat, w, h, 3, sc.sigma(FINE))).map(|(c, b)| c - b).collect::<Vec<_>>().chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
        let carried = self.carry(&fine, &barren, &shift, [x0, y0, w, h]);
        let around = dilate(&hard, w, h, sc.r(LIM_RING));
        let ring: Vec<f32> = (0..n).filter(|&i| around[i] && !hard[i] && valid[i]).flat_map(|i| fine[i].map(f32::abs)).collect();
        Some(Work { x0, y0, w, h, members: members.to_vec(), col, valid, hard, soft, nogo, barren, filled, carried, ring })
    }

    fn alien(&self, c: [f32; 3]) -> bool {
        let [_, a8, b8] = lab8_only(c.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8));
        let l = lightness(&c);
        let (a8, b8) = (f32::from(a8), f32::from(b8));
        self.preps.iter().any(|p| a8 < p.skin[1] - ALIEN.0 || (b8 - p.skin[2]).abs() > ALIEN.1 || l < p.skin[0] - ALIEN.2)
    }

    /// One patch's `hard`, `soft` and `shift` on the window `[x0, y0, w, h]`.
    fn lay(&self, p: &Prep, win: [usize; 4], hard: &mut [bool], soft: &mut [f32], shift: &mut [[f32; 2]]) {
        let [x0, y0, w, h] = win;
        let r = cv_kernel(self.sc.sigma(RIM.0)).len() / 2 + 1;
        let sub = grow(p.rect, r, self.fw, self.fh);
        let (sw, sh) = (sub[2] - sub[0], sub[3] - sub[1]);
        let rw = p.rect[2] - p.rect[0];
        let mut g = vec![0f32; sw * sh];
        let mut on = vec![false; w * h];
        for (i, v) in p.here.iter().enumerate() {
            let (fx, fy) = (p.rect[0] + i % rw, p.rect[1] + i / rw);
            g[(fy - sub[1]) * sw + fx - sub[0]] = *v;
            if *v > ON && fx >= x0 && fy >= y0 && fx < x0 + w && fy < y0 + h {
                on[(fy - y0) * w + fx - x0] = true;
            }
        }
        for (i, v) in gblur(&g, sw, sh, 1, self.sc.sigma(RIM.0)).into_iter().enumerate() {
            let (fx, fy) = (sub[0] + i % sw, sub[1] + i / sw);
            if fx >= x0 && fy >= y0 && fx < x0 + w && fy < y0 + h {
                let s = &mut soft[(fy - y0) * w + fx - x0];
                *s = s.max(p.amount * (v * RIM.1).clamp(0.0, 1.0));
            }
        }
        for (i, g) in dilate(&on, w, h, self.sc.r(SHIFT_GROW)).into_iter().enumerate() {
            if g {
                shift[i] = p.shift;
            }
        }
        for (h, o) in hard.iter_mut().zip(on) {
            *h |= o;
        }
    }

    /// `fine(p + shift)·(1 − barren(p + shift))` (bilinear, reflected at the frame's edges).
    fn carry(&self, fine: &[[f32; 3]], barren: &[bool], shift: &[[f32; 2]], win: [usize; 4]) -> Vec<[f32; 3]> {
        let [x0, y0, w, h] = win;
        let refl = |p: isize, n: usize| -> isize {
            let n = n as isize;
            if p < 0 {
                (-p - 1).min(n - 1)
            } else if p >= n {
                (2 * n - p - 1).max(0)
            } else {
                p
            }
        };
        (0..w * h)
            .into_par_iter()
            .map(|i| {
                let s = shift[i];
                let (fx, fy) = ((x0 + i % w) as f32 + s[0], (y0 + i / w) as f32 + s[1]);
                let (Some((ix, ax)), Some((iy, ay))) = (grid32(fx), grid32(fy)) else { return [0.0; 3] };
                let mut acc = [0f32; 3];
                let mut keep = 0f32;
                for (dy, wy) in [(0, 1.0 - ay), (1, ay)] {
                    for (dx, wx) in [(0, 1.0 - ax), (1, ax)] {
                        let (px, py) = (refl(ix + dx, self.fw), refl(iy + dy, self.fh));
                        let (lx, ly) = ((px - x0 as isize).clamp(0, w as isize - 1) as usize, (py - y0 as isize).clamp(0, h as isize - 1) as usize);
                        let j = ly * w + lx;
                        let wt = wx * wy;
                        for c in 0..3 {
                            acc[c] += wt * fine[j][c];
                        }
                        keep += wt * if barren[j] { 0.0 } else { 1.0 };
                    }
                }
                acc.map(|v| v * keep)
            })
            .collect()
    }

    /// The second step: the fill, the lines, the change.
    fn finish(&self, mut wk: Work, lim: f32) -> Option<Heal> {
        let (w, h, sc) = (wk.w, wk.h, self.sc);
        let n = w * h;
        let keep: Vec<f32> = wk.nogo.iter().map(|g| if *g { 0.0 } else { 1.0 }).collect();
        let fk: Vec<f32> = wk.filled.iter().zip(&keep).flat_map(|(c, k)| c.map(|v| v * k)).collect();
        let (num, den) = (gblur(&fk, w, h, 3, sc.sigma(FINE)), gblur(&keep, w, h, 1, sc.sigma(FINE)));
        let hf: Vec<f32> = wk.hard.iter().map(|v| f32::from(u8::from(*v))).collect();
        let inside = gblur(&hf, w, h, 1, sc.sigma(INSIDE_SIGMA));
        let bf: Vec<f32> = dilate(&wk.barren, w, h, sc.r(SHARP.0)).iter().map(|v| f32::from(u8::from(*v))).collect();
        let sharp = gblur(&bf, w, h, 1, sc.sigma(SHARP.1));
        for i in 0..n {
            let ins = inside[i] * (1.0 - (sharp[i] * SHARP.2).clamp(0.0, 1.0));
            let d = den[i].max(KEEP_MIN);
            let f = &mut wk.filled[i];
            for c in 0..3 {
                let base = num[i * 3 + c] / d;
                f[c] = f[c] * (1.0 - ins) + (base + GAIN * wk.carried[i][c].clamp(-lim, lim)) * ins;
            }
        }
        for &m in &wk.members.clone() {
            let Some(p) = self.preps.get(m) else { continue };
            let Some((at, cols, weight)) = self.line(&wk, p) else { continue };
            for (i, c) in at.into_iter().zip(cols) {
                let f = &mut wk.filled[i];
                for k in 0..3 {
                    f[k] = f[k] * (1.0 - weight) + (c[k] + GAIN * wk.carried[i][k].clamp(-lim, lim)) * weight;
                }
            }
        }
        change(&wk, wk.members.first().and_then(|&m| self.preps.get(m)).map_or(0, |p| p.index))
    }

    /// A line through patch `p` continued (see the module doc): the window pixels, their colours and
    /// the weight; `None` where nothing runs one way.
    fn line(&self, wk: &Work, p: &Prep) -> Option<(Vec<usize>, Vec<[f32; 3]>, f32)> {
        let sc = self.sc;
        let rw = p.rect[2] - p.rect[0];
        let on_px = p.here.iter().enumerate().filter(|(_, v)| **v > ON).map(|(i, _)| (p.rect[0] + i % rw, p.rect[1] + i / rw));
        let (lo, hi) = on_px.fold(([usize::MAX; 2], [0usize; 2]), |(l, h), (x, y)| ([l[0].min(x), l[1].min(y)], [h[0].max(x), h[1].max(y)]));
        let pad = (PAD * sc.0).round() as usize;
        let sl = [
            lo[0].saturating_sub(pad).max(wk.x0),
            lo[1].saturating_sub(pad).max(wk.y0),
            (hi[0] + pad + 1).min(self.fw).min(wk.x0 + wk.w),
            (hi[1] + pad + 1).min(self.fh).min(wk.y0 + wk.h),
        ];
        let (ww, hh) = (sl[2].checked_sub(sl[0])?, sl[3].checked_sub(sl[1])?);
        if ww < 3 || hh < 3 {
            return None;
        }
        let at = |i: usize| (sl[1] - wk.y0 + i / ww) * wk.w + sl[0] - wk.x0 + i % ww;
        let mut o = vec![false; ww * hh];
        for (i, v) in p.here.iter().enumerate() {
            let (fx, fy) = (p.rect[0] + i % rw, p.rect[1] + i / rw);
            if *v > ON && fx >= sl[0] && fy >= sl[1] && fx < sl[2] && fy < sl[3] {
                o[(fy - sl[1]) * ww + fx - sl[0]] = true;
            }
        }
        let ring: Vec<bool> = dilate(&o, ww, hh, sc.r(LINE_RING.0)).iter().zip(dilate(&o, ww, hh, sc.r(LINE_RING.1))).map(|(a, b)| *a && !b).collect();
        let count = ring.iter().filter(|v| **v).count();
        if (count as f64) < LINE_MIN * sc.0 * sc.0 {
            return None;
        }
        let gray: Vec<f32> = (0..ww * hh).map(|i| wk.col[at(i)]).map(|c| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]).collect();
        let gray = gblur(&gray, ww, hh, 1, sc.sigma(LINE_SIGMA.1));
        let (mut jxx, mut jxy, mut jyy) = (0f64, 0f64, 0f64);
        for i in (0..ww * hh).filter(|&i| ring[i]) {
            let (x, y) = ((i % ww) as isize, (i / ww) as isize);
            let g = |dx: isize, dy: isize| f64::from(gray[reflect101(y + dy, hh) * ww + reflect101(x + dx, ww)]);
            let gx = ((g(1, -1) - g(-1, -1)) + 2.0 * (g(1, 0) - g(-1, 0)) + (g(1, 1) - g(-1, 1))) / 8.0;
            let gy = ((g(-1, 1) - g(-1, -1)) + 2.0 * (g(0, 1) - g(0, -1)) + (g(1, 1) - g(1, -1))) / 8.0;
            (jxx, jxy, jyy) = (jxx + gx * gx, jxy + gx * gy, jyy + gy * gy);
        }
        let cn = count as f64;
        let (a, b, c) = (jxx / cn, jxy / cn, jyy / cn);
        let disc = ((a - c) / 2.0).hypot(b);
        let (l1, l2) = ((a + c) / 2.0 + disc, (a + c) / 2.0 - disc);
        let weight = smoothstep(ONE_WAY.0, ONE_WAY.1, (l1 - l2) / (l1 + l2).max(1e-6)) * smoothstep(STRONG.0, STRONG.1, l1.max(0.0).sqrt() * sc.0);
        if weight.is_nan() || weight <= 0.0 {
            return None;
        }
        // The direction of change is the eigenvector of λ₁; the line is square to it.
        let v = if b == 0.0 {
            if a >= c { [1.0, 0.0] } else { [0.0, 1.0] }
        } else {
            let (p1, p2) = ([b, l1 - a], [l1 - c, b]);
            let v = if p1[0].hypot(p1[1]) >= p2[0].hypot(p2[1]) { p1 } else { p2 };
            let nv = v[0].hypot(v[1]);
            [v[0] / nv, v[1] / nv]
        };
        let t = [-v[1], v[0]];
        let mask = dilate(&o, ww, hh, sc.r(LINE_GROW));
        let blocked: Vec<bool> = (0..ww * hh).map(|i| mask[i] || wk.nogo[at(i)]).collect();
        let flat: Vec<f32> = (0..ww * hh).flat_map(|i| wk.col[at(i)]).collect();
        let soft_img = gblur(&flat, ww, hh, 3, sc.sigma(LINE_SIGMA.0));
        let pts: Vec<usize> = (0..ww * hh).filter(|&i| mask[i]).collect();
        let (cols, wsum) = walk(&pts, &blocked, &soft_img, [ww, hh], t, 2 * pad);
        let (mut idx, mut out) = (Vec::new(), Vec::new());
        for ((i, c), s) in pts.iter().zip(cols).zip(wsum) {
            if s > 0.0 {
                idx.push(at(*i));
                out.push(c.map(|v| v / s));
            }
        }
        (!idx.is_empty()).then_some((idx, out, weight as f32))
    }
}

/// Every pixel of `pts` walks both ways along `t` to the first free pixel (not blocked, off the
/// box's rim) and takes the colour one step further, weighted by `1/steps`: the weighted sums and
/// the weights.
fn walk(pts: &[usize], blocked: &[bool], img: &[f32], size: [usize; 2], t: [f64; 2], steps: usize) -> (Vec<[f32; 3]>, Vec<f32>) {
    let [ww, hh] = size;
    let mut cols = vec![[0f32; 3]; pts.len()];
    let mut wsum = vec![0f32; pts.len()];
    let sample = |x: f32, y: f32| -> [f32; 3] {
        let (Some((ix, ax)), Some((iy, ay))) = (grid32(x), grid32(y)) else { return [0.0; 3] };
        let mut acc = [0f32; 3];
        for (dy, wy) in [(0, 1.0 - ay), (1, ay)] {
            for (dx, wx) in [(0, 1.0 - ax), (1, ax)] {
                let (px, py) = ((ix + dx).clamp(0, ww as isize - 1) as usize, (iy + dy).clamp(0, hh as isize - 1) as usize);
                for c in 0..3 {
                    acc[c] += wx * wy * img[(py * ww + px) * 3 + c];
                }
            }
        }
        acc
    };
    for sign in [1.0f64, -1.0] {
        for (k, &i) in pts.iter().enumerate() {
            let (px, py) = ((i % ww) as f64, (i / ww) as f64);
            for step in 1..steps {
                let (qx, qy) = (px + sign * step as f64 * t[0], py + sign * step as f64 * t[1]);
                let (ix, iy) = (qx.round_ties_even(), qy.round_ties_even());
                if !(ix >= 1.0 && iy >= 1.0 && ix < (ww - 1) as f64 && iy < (hh - 1) as f64) || blocked[iy as usize * ww + ix as usize] {
                    continue;
                }
                // One more step past the patch's rim, so the colour is not the rim's own.
                let val = sample((qx + sign * t[0]) as f32, (qy + sign * t[1]) as f32);
                let wt = 1.0 / (step as f32).max(1.0);
                for c in 0..3 {
                    cols[k][c] += val[c] * wt;
                }
                wsum[k] += wt;
                break;
            }
        }
    }
    (cols, wsum)
}

/// The change of a finished window: `soft·(filled − colour)` where `soft > 0`, cut to those pixels.
fn change(wk: &Work, index: usize) -> Option<Heal> {
    let (w, h) = (wk.w, wk.h);
    let on = |i: usize| wk.valid[i] && wk.soft[i] > 0.0;
    let delta = |i: usize| -> Option<[f32; 3]> {
        let (c, f, s) = (wk.col[i], wk.filled[i], wk.soft[i]);
        let in_range = c.iter().all(|v| (0.0..=255.0).contains(v));
        let d = std::array::from_fn(|k| {
            let mix = c[k] * (1.0 - s) + f[k] * s;
            let mix = if in_range { mix.clamp(0.0, 255.0) } else { mix };
            (mix - c[k]) / 255.0
        });
        d.iter().all(|v: &f32| v.is_finite()).then_some(d)
    };
    let (mut lo, mut hi) = ([usize::MAX; 2], [0usize; 2]);
    for i in (0..w * h).filter(|&i| on(i)) {
        let (x, y) = (i % w, i / w);
        lo = [lo[0].min(x), lo[1].min(y)];
        hi = [hi[0].max(x), hi[1].max(y)];
    }
    if lo[0] == usize::MAX {
        return None;
    }
    let (bw, bh) = (hi[0] - lo[0] + 1, hi[1] - lo[1] + 1);
    let add = (0..bw * bh)
        .map(|k| {
            let i = (lo[1] + k / bw) * w + lo[0] + k % bw;
            match (on(i), delta(i)) {
                (true, Some(d)) => [d[0], d[1], d[2], 1.0],
                _ => [0.0; 4],
            }
        })
        .collect();
    Some(Heal { index, x0: wk.x0 + lo[0], y0: wk.y0 + lo[1], w: bw, h: bh, add })
}

/// Heal `img` (premultiplied RGBA in the working space) by the patches `heals`, planned from this
/// same frame ([`plan_heal`]). Every healed pixel is converted once: its straight sRGB colour plus
/// every patch's change there, in order, then decoded and premultiplied by its own alpha.
pub fn apply_heal(img: &mut Image, heals: &[Heal], linear: bool) {
    let fw = img.width as usize;
    if fw.checked_mul(img.height as usize).is_none_or(|n| n > img.data.len()) {
        return;
    }
    for (i, h) in heals.iter().enumerate() {
        let (earlier, rest) = heals.split_at(i);
        for k in 0..h.w * h.h {
            let (x, y) = (h.x0 + k % h.w, h.y0 + k / h.w);
            if x >= fw || h.at(x, y).is_none() || earlier.iter().any(|o| o.at(x, y).is_some()) {
                continue;
            }
            let Some(px) = img.data.get_mut(y * fw + x) else { continue };
            let Some(mut c) = straight(*px, linear) else { continue };
            for a in rest.iter().filter_map(|o| o.at(x, y)) {
                c = [c[0] + a[0], c[1] + a[1], c[2] + a[2]];
            }
            let out = if linear { c.map(srgb_to_linear) } else { c };
            *px = premul(out, px[3]);
        }
    }
}

#[cfg(test)]
impl Patch {
    /// A round patch of radius `r` at `(x, y)` on skin of colour `skin` (straight 0..1), the shape
    /// grown by 2 as the fit grows its own, the grain from beside it.
    pub(crate) fn disc(x: f32, y: f32, r: f32, skin: [f32; 3]) -> Patch {
        let half = (1.6 * r + 11.0).ceil() as usize;
        let side = 2 * half + 1;
        let shape = (0..side * side).map(|i| ((i % side) as f32 - half as f32).hypot((i / side) as f32 - half as f32) <= r + 2.0).collect();
        let l = super::lab(&skin);
        let skin = [l[0] - 5.0, l[1] + 128.0, l[2] + 128.0];
        Patch { index: 0, x, y, m: [1.0, 0.0, 0.0, 1.0], amount: 1.0, half, shape, grain: [2.0 * r + 5.0, 0.0], skin, k: 1.0, wide: None }
    }
}

#[cfg(test)]
#[path = "patch_tests.rs"]
mod tests;
