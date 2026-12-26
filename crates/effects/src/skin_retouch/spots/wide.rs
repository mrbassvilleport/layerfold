//! Spot healing at render time, large marks: the fill of a patch the fit gave [`Wide`] limits.
//!
//! The fill of `patch` works in fixed distances of a few pixels: right for the marks of an ordinary
//! shot, too short for a pimple 30 pixels wide on a close-up, where its inpainting draws a wedge of
//! light and its grain is too fine. Here every distance is a share of the mark's radius
//! `r = √(shape's area/π · |det m|)` in buffer pixels, so one rule holds at any size and on a
//! reduced buffer. Everything is computed from the untouched frame, on the straight sRGB-encoded
//! colour scaled to 0..255, on windows around the hole and around its donor (outside the frame
//! mirrored, reflect-101).
//!
//! - **Usable skin**: pixels that are opaque and finite, that the frame's skin plane calls skin
//!   (`Portrait::skin`), that lie in no patch's hole (`here > 0.1`, of any size), and whose colour is not
//!   far from the skin right around the mark ([`Around`]: lips, hair, a background the plane missed).
//! - **The tone under the hole** ([`under`]) is a membrane: the smoothest surface (Laplace's
//!   equation) held by the skin at the hole's edge, a blur of `0.1 r` over usable pixels. A blur
//!   that reaches across the hole instead carries the far side's light over: a light or a brown
//!   deposit by a fold. Every hole of the window is solved at once, so two marks that touch do not
//!   take each other for skin, and what is not skin takes no part. Solved on cells of `0.1 r`.
//! - **The pattern** comes from the donor, the clean skin at `p + m·grain` (chosen once for the
//!   clip, see `donor`): the colour less its own tone ([`tone`]). What stands out there (a freckle,
//!   the end of a fold) is held to the level of the skin around the mark: the part finer than
//!   `0.1 r` through `tanh` at 2.2 times [`Wide::fine`], the coarser one at 1.6 times
//!   [`Wide::calm`] and by [`Wide::trust`], as a poor donor should give its grain only. Where the
//!   donor is not usable in this frame its pattern fades to the plain tone.
//! - **The edge**: `clamp(1.15·gauss(here, 0.12 r), 0, 1)` times the amount, and nothing on what
//!   the skin plane does not call skin.
//! - **What lies beside the skin** ([`Beside`]): a turn of the head brings a mark to the face's contour,
//!   where its hole reaches over the background, and the plane is far too coarse to cut it there. The
//!   pixels themselves tell: next to the background each is a mix of its colour and the skin's
//!   ([`skin_share`]), and only the skin's part is filled anew. So the contour stays where it was, as
//!   soft as it was, with the pimple's bump on it. This takes the place of the plane, except on a strand
//!   too thin to have a colour of its own there: what both the plane and its colour call no skin stays.
//!
//! Larger marks go first, each laid over the ones before it; their changes add up like every
//! [`Heal`]'s, and the small patches are planned over them.

use rayon::prelude::*;

use super::super::reflect101;
use super::patch::{Frame, Heal, Prep, dilate, gblur, straight};
use super::{lab, median_f32};

/// What holds a large mark's donor to the skin around the mark, in 0..255 (see the module doc).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Wide {
    /// How strong the coarse part of the skin's pattern is around the mark (its 90th percentile).
    pub calm: f32,
    /// The same of its fine part.
    pub fine: f32,
    /// How far the donor's coarse pattern is trusted, 0..1.
    pub trust: f32,
}

impl Wide {
    /// Largest limit a mark can have (and a project's text may give one).
    pub(super) const MOST: f32 = 64.0;

    /// The limits as they may be used: a text can hold anything.
    pub(super) fn sane(self) -> Option<Wide> {
        let ok = [self.calm, self.fine, self.trust].iter().all(|v| v.is_finite());
        ok.then(|| Wide { calm: self.calm.clamp(0.0, Wide::MOST), fine: self.fine.clamp(0.0, Wide::MOST), trust: self.trust.clamp(0.0, 1.0) })
    }
}

/// A mark smaller than this on the buffer, or absurdly large, is left to the fill of `patch`.
pub(super) const SIZES: (f64, f64) = (1.5, 400.0);
/// `here` above this belongs to the hole (its soft rim is no skin to take the tone from).
const HOLE: f32 = 0.1;
/// Shares of `r`: the edge's blur, the skin averaged at the hole's edge (and the split of the
/// pattern), the rim whose colour is the skin's.
const EDGE: (f64, f32) = (0.12, 1.15);
const FINE: f64 = 0.1;
const RIM: f64 = 0.35;
/// How far the windows reach past the hole and past the donor, in `r`.
const REACH: (f64, f64) = (1.2, 2.2);
/// Times the skin's own level a donor's fine and coarse pattern may reach.
const LEVEL: (f32, f32) = (2.2, 1.6);

// ------------------------------------------------------------------ planes

/// `ch` interleaved channels on `w × h`, averaged over squares of `z` pixels (the last ones may be
/// cut short).
pub(super) fn reduce(src: &[f32], ch: usize, w: usize, h: usize, z: usize) -> (Vec<f32>, usize, usize) {
    if z <= 1 {
        return (src.to_vec(), w, h);
    }
    let (cw, chh) = (w.div_ceil(z), h.div_ceil(z));
    let mut out = vec![0f32; cw * chh * ch];
    out.par_chunks_mut((cw * ch).max(1)).enumerate().for_each(|(j, row)| {
        let (y0, y1) = (j * z, ((j + 1) * z).min(h));
        for y in y0..y1 {
            for (x, px) in src[y * w * ch..(y + 1) * w * ch].chunks(ch).enumerate() {
                for (o, v) in row[x / z * ch..].iter_mut().zip(px) {
                    *o += v;
                }
            }
        }
        for (i, px) in row.chunks_mut(ch).enumerate() {
            let n = (((i + 1) * z).min(w) - i * z) * (y1 - y0);
            px.iter_mut().for_each(|v| *v /= n as f32);
        }
    });
    (out, cw, chh)
}

/// Channel values of cells of `z` pixels at pixel `(x, y)` (bilinear, the outer cells continued).
pub(super) fn cell_at<const N: usize>(cells: &[f32], cw: usize, chh: usize, z: usize, x: usize, y: usize) -> [f32; N] {
    let pos = |v: usize, n: usize| {
        let p = ((v as f32 + 0.5) / z as f32 - 0.5).clamp(0.0, (n - 1) as f32);
        let i = p as usize;
        (i, (i + 1).min(n - 1), p - i as f32)
    };
    let ((xa, xb, fx), (ya, yb, fy)) = (pos(x, cw), pos(y, chh));
    std::array::from_fn(|c| {
        let g = |x: usize, y: usize| cells[(y * cw + x) * N + c];
        let (a, b) = (g(xa, ya) + (g(xb, ya) - g(xa, ya)) * fx, g(xa, yb) + (g(xb, yb) - g(xa, yb)) * fx);
        a + (b - a) * fy
    })
}

/// The skin's own smooth colour at every pixel, for a mark of radius `r`: the mean of the pixels
/// `keep` weighs, over `0.45 r` where enough of them are near, else over up to `3.6 r`.
pub(super) fn tone<const N: usize>(win: &[f32], keep: &[f32], w: usize, h: usize, r: f64) -> Vec<f32> {
    // Nothing in it is finer than 0.45 r: a large mark's is worked out on cells.
    let z = ((0.15 * r) as usize).max(1);
    let held: Vec<f32> = win.chunks(N).zip(keep).flat_map(|(p, k)| p.iter().map(move |v| v * k)).collect();
    let (num, cw, chh) = reduce(&held, N, w, h, z);
    let (den, _, _) = reduce(keep, 1, w, h, z);
    let (mut out, mut have) = (vec![0f32; num.len()], vec![0f32; den.len()]);
    for q in [0.45, 0.9, 1.8, 3.6] {
        let s = q * r / z as f64;
        let (n, d) = (gblur(&num, cw, chh, N, s), gblur(&den, cw, chh, 1, s));
        for (i, o) in out.chunks_mut(N).enumerate() {
            let a = have[i];
            for (o, v) in o.iter_mut().zip(&n[i * N..]) {
                *o = *o * a + v / d[i].max(1e-4) * (1.0 - a);
            }
            have[i] = a.max((d[i] / 0.15).clamp(0.0, 1.0));
        }
        if have.iter().all(|a| *a >= 1.0) {
            break;
        }
    }
    if z == 1 {
        return out;
    }
    let mut full = vec![0f32; w * h * N];
    full.par_chunks_mut((w * N).max(1)).enumerate().for_each(|(y, row)| {
        for (x, px) in row.chunks_mut(N).enumerate() {
            px.copy_from_slice(&cell_at::<N>(&out, cw, chh, z, x, y));
        }
    });
    full
}

/// The colour of the skin right around a mark, and whether a colour is far from it: lips, hair, a
/// background. (Lab; the plane of the segmenter is coarse and calls lips skin.)
pub(super) struct Around {
    med: [f32; 3],
    /// Half side of the square a strange pixel is grown by.
    pub(super) grow: usize,
}

impl Around {
    /// From the pixels `near`; `None`: too few to tell.
    pub(super) fn of(lab: &[f32], near: &[bool]) -> Option<Around> {
        let n = near.iter().filter(|v| **v).count();
        let med = |c: usize| median_f32(&lab.chunks(3).zip(near).filter(|(_, v)| **v).map(|(p, _)| p[c]).collect::<Vec<_>>());
        if n < 20 {
            return None;
        }
        Some(Around { med: [med(0)?, med(1)?, med(2)?], grow: ((0.12 * (n as f64).sqrt()) as usize).max(2) })
    }

    pub(super) fn strange(&self, p: &[f32]) -> bool {
        let d = |c: usize| (p[c] - self.med[c]).abs();
        // Hair and walls are grey beside skin; under a light that leaves the skin no colour of its
        // own that says nothing.
        let own = self.med[1].min(self.med[2]);
        d(1).max(d(2)) > 16.0 || d(0) > 38.0 || (own > 4.0 && p[1].min(p[2]) < 0.45 * own)
    }

    /// Takes the strange pixels of a window (its smoothed Lab) out of `keep`.
    pub(super) fn drop(&self, lab: &[f32], keep: &mut [f32], w: usize, h: usize) {
        let odd: Vec<bool> = lab.chunks(3).map(|p| self.strange(p)).collect();
        for (k, o) in keep.iter_mut().zip(dilate(&odd, w, h, self.grow)) {
            if o {
                *k = 0.0;
            }
        }
    }
}

/// The Lab of a 0..255 colour plane, smoothed by a pixel.
pub(super) fn soft_lab(col: &[f32], w: usize, h: usize) -> Vec<f32> {
    let l: Vec<f32> = col.par_chunks(3).flat_map_iter(|c| lab(&[c[0] / 255.0, c[1] / 255.0, c[2] / 255.0])).collect();
    gblur(&l, w, h, 3, 1.0)
}

/// The smoothest surface over the cells `open` held by the cells `held` of `val` (3 channels):
/// Laplace's equation, by conjugate gradients. Cells that are neither take no part.
fn membrane(val: &mut [f32], held: &[bool], open: &[bool], w: usize, h: usize) {
    let mut index = vec![u32::MAX; w * h];
    let cells: Vec<usize> = (0..w * h).filter(|&i| open[i]).collect();
    for (k, &i) in cells.iter().enumerate() {
        index[i] = k as u32;
    }
    let (mut mean, mut n) = ([0f64; 3], 0f64);
    for (p, _) in val.chunks(3).zip(held).filter(|(_, h)| **h) {
        (0..3).for_each(|c| mean[c] += f64::from(p[c]));
        n += 1.0;
    }
    let mean = mean.map(|v| v / f64::max(n, 1.0));
    // A trace of the mean keeps cells that no skin borders on solvable.
    const TRACE: f64 = 1e-6;
    let mut near = vec![[u32::MAX; 4]; cells.len()];
    let mut diag = vec![TRACE; cells.len()];
    let mut rhs = vec![mean.map(|v| v * TRACE); cells.len()];
    for (k, &i) in cells.iter().enumerate() {
        let (x, y) = (i % w, i / w);
        let sides = [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)];
        for (s, j) in sides.into_iter().enumerate() {
            let Some(j) = j else { continue };
            if open[j] {
                near[k][s] = index[j];
                diag[k] += 1.0;
            } else if held[j] {
                diag[k] += 1.0;
                (0..3).for_each(|c| rhs[k][c] += f64::from(val[j * 3 + c]));
            }
        }
    }
    for c in 0..3 {
        let times = |p: &[f64], out: &mut [f64]| {
            for (k, o) in out.iter_mut().enumerate() {
                *o = diag[k] * p[k] - near[k].iter().filter(|j| **j != u32::MAX).map(|j| p[*j as usize]).sum::<f64>();
            }
        };
        let mut x = vec![mean[c]; cells.len()];
        let mut q = vec![0f64; cells.len()];
        times(&x, &mut q);
        let mut res: Vec<f64> = rhs.iter().zip(&q).map(|(b, a)| b[c] - a).collect();
        let mut p: Vec<f64> = res.iter().zip(&diag).map(|(r, d)| r / d).collect();
        let mut rz: f64 = res.iter().zip(&p).map(|(r, z)| r * z).sum();
        for _ in 0..600 {
            // A hundredth of a level everywhere is as good as exact.
            if res.iter().all(|r| r.abs() < 1e-3) {
                break;
            }
            times(&p, &mut q);
            let pq: f64 = p.iter().zip(&q).map(|(a, b)| a * b).sum();
            if pq.is_nan() || pq <= 0.0 {
                break;
            }
            let a = rz / pq;
            x.iter_mut().zip(&p).for_each(|(x, p)| *x += a * p);
            res.iter_mut().zip(&q).for_each(|(r, q)| *r -= a * q);
            let next: f64 = res.iter().zip(&diag).map(|(r, d)| r * r / d).sum();
            let b = next / rz;
            rz = next;
            p.iter_mut().zip(res.iter().zip(&diag)).for_each(|(p, (r, d))| *p = r / d + b * *p);
        }
        for (v, &i) in x.iter().zip(&cells) {
            val[i * 3 + c] = *v as f32;
        }
    }
}

// ------------------------------------------------------------------ a patch

/// A window of the frame `[x0, y0, x0 + w, y0 + h)`, mirrored past the frame's edges.
struct Win {
    x0: isize,
    y0: isize,
    w: usize,
    h: usize,
    /// 0..255, three channels.
    col: Vec<f32>,
    /// 1: usable skin.
    keep: Vec<f32>,
    hole: Vec<bool>,
    /// What the skin plane does not call skin.
    off: Vec<bool>,
}

/// One patch's fill on the frame rectangle `w × h` at `(x0, y0)`.
struct Fill {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    /// Colour 0..255 and the share it is laid in with.
    px: Vec<[f32; 4]>,
}

struct Job<'a> {
    frame: &'a Frame<'a>,
    /// Every patch of the frame: their holes are no skin.
    all: Vec<&'a Prep>,
}

impl Job<'_> {
    fn window(&self, b: [isize; 4]) -> Option<Win> {
        let (w, h) = (usize::try_from(b[2] - b[0]).ok()?, usize::try_from(b[3] - b[1]).ok()?);
        if w == 0 || h == 0 || w * h > super::patch::MAX_WINDOW {
            return None;
        }
        let f = self.frame;
        let xs: Vec<usize> = (0..w as isize).map(|i| reflect101(b[0] + i, f.fw)).collect();
        let ys: Vec<usize> = (0..h as isize).map(|i| reflect101(b[1] + i, f.fh)).collect();
        let px: Vec<(Option<[f32; 3]>, bool)> = ys
            .par_iter()
            .flat_map_iter(|&y| xs.iter().map(move |&x| (f.img.data.get(y * f.fw + x).and_then(|p| straight(*p, f.linear)), f.not_skin(x, y))))
            .collect();
        let mut hole = vec![false; w * h];
        for p in &self.all {
            let rw = p.rect[2] - p.rect[0];
            for (row, &y) in hole.chunks_mut(w).zip(&ys).filter(|(_, y)| (p.rect[1]..p.rect[3]).contains(y)) {
                for (o, &x) in row.iter_mut().zip(&xs).filter(|(_, x)| (p.rect[0]..p.rect[2]).contains(x)) {
                    *o |= p.here[(y - p.rect[1]) * rw + x - p.rect[0]] > HOLE;
                }
            }
        }
        let keep = px.iter().zip(&hole).map(|((c, off), h)| f32::from(u8::from(c.is_some() && !off && !h))).collect();
        let col = px.iter().flat_map(|(c, _)| c.unwrap_or([0.0; 3]).map(|v| v * 255.0)).collect();
        Some(Win { x0: b[0], y0: b[1], w, h, col, keep, hole, off: px.iter().map(|p| p.1).collect() })
    }

    fn fill(&self, p: &Prep) -> Option<Fill> {
        let (r, wide) = (p.r, p.wide?);
        let rw = p.rect[2] - p.rect[0];
        let own = |x: isize, y: isize| -> f32 {
            let inside = x >= p.rect[0] as isize && y >= p.rect[1] as isize && x < p.rect[2] as isize && y < p.rect[3] as isize;
            if inside { p.here[(y as usize - p.rect[1]) * rw + x as usize - p.rect[0]] } else { 0.0 }
        };
        let (mut lo, mut hi) = ([isize::MAX; 2], [isize::MIN; 2]);
        for (i, _) in p.here.iter().enumerate().filter(|(_, v)| **v > HOLE) {
            let q = [(p.rect[0] + i % rw) as isize, (p.rect[1] + i / rw) as isize];
            (0..2).for_each(|a| (lo[a], hi[a]) = (lo[a].min(q[a]), hi[a].max(q[a] + 1)));
        }
        if lo[0] > hi[0] {
            return None;
        }
        // The tone under the hole.
        let by = (REACH.0 * r).ceil() as isize + 3;
        let mut win = self.window([lo[0] - by, lo[1] - by, hi[0] + by, hi[1] + by])?;
        let (w, h) = (win.w, win.h);
        let here: Vec<f32> = (0..w * h).map(|i| own(win.x0 + (i % w) as isize, win.y0 + (i / w) as isize)).collect();
        let on: Vec<bool> = here.iter().map(|v| *v > HOLE).collect();
        let near: Vec<bool> = dilate(&on, w, h, ((RIM * r) as usize).max(1)).iter().zip(&win.keep).map(|(n, k)| *n && *k > 0.0).collect();
        let lab = soft_lab(&win.col, w, h);
        let around = Around::of(&lab, &near);
        if let Some(a) = &around {
            a.drop(&lab, &mut win.keep, w, h);
        }
        let z = ((FINE * r) as usize).max(1);
        let (cells, cw, chh) = under(&win, r, z)?;
        // The pattern of the donor.
        let out = (4.0 * EDGE.0 * r).ceil() as isize + 1;
        let (sx, sy) = (f64::from(p.shift[0]), f64::from(p.shift[1]));
        let by = out + (REACH.1 * r).ceil() as isize + 3;
        let (dx, dy) = (sx.floor() as isize, sy.floor() as isize);
        let mut far = self.window([lo[0] + dx - by, lo[1] + dy - by, hi[0] + dx + by, hi[1] + dy + by])?;
        if let Some(a) = &around {
            a.drop(&soft_lab(&far.col, far.w, far.h), &mut far.keep, far.w, far.h);
        }
        let det = pattern(&far, r, wide);
        // The edge.
        let a = gblur(&here, w, h, 1, (EDGE.0 * r).max(0.3));
        let beside = around.as_ref().and_then(|a| Beside::of(&win, &lab, a, &on, r));
        let off: Vec<f32> = win.off.iter().map(|v| f32::from(u8::from(*v))).collect();
        let bar = (beside.is_none() && off.contains(&1.0)).then(|| gblur(&off, w, h, 1, (EDGE.0 * r).max(0.3)));
        let clip = |v: isize, n: usize| v.clamp(0, n as isize) as usize;
        let (x0, y0) = (clip(lo[0] - out, self.frame.fw), clip(lo[1] - out, self.frame.fh));
        let (x1, y1) = (clip(hi[0] + out, self.frame.fw), clip(hi[1] + out, self.frame.fh));
        let (bw, bh) = (x1.checked_sub(x0)?, y1.checked_sub(y0)?);
        let (kx, ky) = (cubic((sx - sx.floor()) as f32), cubic((sy - sy.floor()) as f32));
        let px = (0..bw * bh)
            .into_par_iter()
            .map(|i| {
                let (fx, fy) = ((x0 + i % bw) as isize, (y0 + i / bw) as isize);
                let (lx, ly) = ((fx - win.x0) as usize, (fy - win.y0) as usize);
                let j = ly * w + lx;
                let mut share = (a[j] * EDGE.1).clamp(0.0, 1.0) * p.amount * bar.as_ref().map_or(1.0, |b| 1.0 - (2.0 * b[j]).clamp(0.0, 1.0));
                if beside.as_ref().is_some_and(|b| b.thin[j] && !b.edge[j]) {
                    share = 0.0;
                }
                if share <= 0.0 {
                    return [0.0; 4];
                }
                let low = cell_at::<3>(&cells, cw, chh, z, lx, ly);
                let (ox, oy) = ((fx + dx - 1 - far.x0) as usize, (fy + dy - 1 - far.y0) as usize);
                let mut d = [0f32; 3];
                for (t, wy) in ky.iter().enumerate() {
                    for (s, wx) in kx.iter().enumerate() {
                        let q = ((oy + t) * far.w + ox + s) * 3;
                        (0..3).for_each(|c| d[c] += wx * wy * det[q + c]);
                    }
                }
                let full = [low[0] + d[0], low[1] + d[1], low[2] + d[2]];
                match &beside {
                    Some(b) if b.edge[j] => {
                        let other = [b.col[j * 3], b.col[j * 3 + 1], b.col[j * 3 + 2]];
                        let k = skin_share([win.col[j * 3], win.col[j * 3 + 1], win.col[j * 3 + 2]], low, other);
                        let mix = |c: usize| full[c] * k + other[c] * (1.0 - k);
                        [mix(0), mix(1), mix(2), share * (k / 0.15).min(1.0)]
                    }
                    _ => [full[0], full[1], full[2], share],
                }
            })
            .collect();
        Some(Fill { x0, y0, w: bw, h: bh, px })
    }
}

/// What lies beside the skin where a hole reaches it (the background past the face's contour, hair):
/// its own smooth colour at every pixel of the window.
struct Beside {
    col: Vec<f32>,
    /// It, and the pixels next to it, which can be a mix of it and the skin.
    edge: Vec<bool>,
    /// Strands too thin for that, which the skin plane does not call skin either.
    thin: Vec<bool>,
}

/// The pixels of `set` joined within it to one outside the hole `on`.
fn joined(set: &[bool], on: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut stack: Vec<usize> = (0..w * h).filter(|&i| set[i] && !on[i]).collect();
    let mut joined = vec![false; w * h];
    stack.iter().for_each(|&i| joined[i] = true);
    while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        let sides = [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)];
        for j in sides.into_iter().flatten().filter(|&j| set[j]) {
            if !std::mem::replace(&mut joined[j], true) {
                stack.push(j);
            }
        }
    }
    joined
}

impl Beside {
    /// `on`: the hole. `None`: nothing but skin near it.
    fn of(win: &Win, lab: &[f32], around: &Around, on: &[bool], r: f64) -> Option<Beside> {
        let (w, h) = (win.w, win.h);
        // A mark is strange too, but redder than the skin.
        let odd: Vec<bool> = lab.chunks(3).map(|p| around.strange(p) && p[1] < around.med[1] + 2.0).collect();
        // Its pixels less the mixed ones, joined to some outside the hole: a highlight inside is the mark's.
        let inner: Vec<bool> = dilate(&odd.iter().map(|v| !v).collect::<Vec<_>>(), w, h, 1).iter().map(|v| !v).collect();
        let inner = joined(&inner, on, w, h);
        let near = dilate(on, w, h, ((RIM * r) as usize).max(2));
        if inner.iter().zip(&near).filter(|(i, n)| **i && **n).count() < 12 {
            return None;
        }
        let keep: Vec<f32> = inner.iter().map(|v| f32::from(u8::from(*v))).collect();
        // (a hair over the mark takes some of its red, but no pimple is as dark)
        let dark = lab.chunks(3).map(|p| p[0] < around.med[0] - 25.0);
        let thin: Vec<bool> = odd.iter().zip(dark).zip(&win.off).map(|((o, d), f)| (*o || d) && *f).collect();
        let thin = dilate(&joined(&thin, on, w, h), w, h, 1);
        Some(Beside { thin, col: tone::<3>(&win.col, &keep, w, h, r), edge: dilate(&inner, w, h, 3) })
    }
}

/// How much of a pixel is skin, the rest being what lies beside.
fn skin_share(c: [f32; 3], skin: [f32; 3], other: [f32; 3]) -> f32 {
    let (mut aa, mut ca) = (0.0, 0.0);
    for i in 0..3 {
        let axis = skin[i] - other[i];
        aa += axis * axis;
        ca += (c[i] - other[i]) * axis;
    }
    if aa < 100.0 { 1.0 } else { (ca / aa).clamp(0.0, 1.0) }
}

/// The tone under every hole of the window (see the module doc), on cells of `z` pixels; `None`
/// where the window holds no skin.
fn under(win: &Win, r: f64, z: usize) -> Option<(Vec<f32>, usize, usize)> {
    let (w, h) = (win.w, win.h);
    let held: Vec<f32> = win.col.chunks(3).zip(&win.keep).flat_map(|(p, k)| p.iter().map(move |v| v * k)).collect();
    let (num, cw, chh) = reduce(&held, 3, w, h, z);
    let (keep, _, _) = reduce(&win.keep, 1, w, h, z);
    let (hole, _, _) = reduce(&win.hole.iter().map(|v| f32::from(u8::from(*v))).collect::<Vec<_>>(), 1, w, h, z);
    let s = (FINE * r / z as f64).max(0.3);
    let (mut val, den) = (gblur(&num, cw, chh, 3, s), gblur(&keep, cw, chh, 1, s));
    for (p, d) in val.chunks_mut(3).zip(&den) {
        p.iter_mut().for_each(|v| *v /= d.max(1e-3));
    }
    let under: Vec<bool> = hole.iter().map(|v| *v > 0.01).collect();
    let skin: Vec<bool> = keep.iter().zip(&under).map(|(k, u)| *k > 0.5 && !u).collect();
    if !skin.contains(&true) {
        return None;
    }
    // The cells of a hole's rim that are no skin are solved with it: their own colour is another's.
    let open: Vec<bool> = dilate(&under, cw, chh, 1).iter().zip(&skin).map(|(n, s)| *n && !s).collect();
    membrane(&mut val, &skin, &open, cw, chh);
    Some((val, cw, chh))
}

/// The donor window's pattern, held to the skin's level (see the module doc).
fn pattern(far: &Win, r: f64, wide: Wide) -> Vec<f32> {
    let (w, h) = (far.w, far.h);
    let own = tone::<3>(&far.col, &far.keep, w, h, r);
    let det: Vec<f32> = far.col.iter().zip(&own).enumerate().map(|(i, (c, t))| (c - t) * far.keep[i / 3]).collect();
    let s = (FINE * r).max(0.3);
    let mid = gblur(&det, w, h, 3, s);
    let sure = if far.keep.contains(&0.0) { gblur(&far.keep, w, h, 1, s) } else { far.keep.clone() };
    let (thin, top) = (LEVEL.0 * wide.fine + 1e-3, LEVEL.1 * wide.calm + 1e-3);
    det.iter().zip(&mid).enumerate().map(|(i, (d, m))| (thin * ((d - m) / thin).tanh() + wide.trust * top * (m / top).tanh()) * sure[i / 3]).collect()
}

/// OpenCV's bicubic weights (a = −0.75) of the four pixels from one before a point `f` past a pixel.
fn cubic(f: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let a = ((A * (f + 1.0) - 5.0 * A) * (f + 1.0) + 8.0 * A) * (f + 1.0) - 4.0 * A;
    let b = ((A + 2.0) * f - (A + 3.0)) * f * f + 1.0;
    let g = 1.0 - f;
    let c = ((A + 2.0) * g - (A + 3.0)) * g * g + 1.0;
    [a, b, c, 1.0 - a - b - c]
}

/// The changes of the frame's large patches, over the holes of every patch (see the module
/// doc).
pub(super) fn plan(frame: &Frame, wide: &[Prep]) -> Vec<Heal> {
    let job = Job { frame, all: wide.iter().chain(frame.preps).collect() };
    let mut order: Vec<usize> = (0..wide.len()).collect();
    order.sort_by(|a, b| wide[*b].r.total_cmp(&wide[*a].r));
    let fills: Vec<(usize, Fill)> = order.par_iter().filter_map(|&i| Some((wide[i].index, job.fill(&wide[i])?))).collect();
    let mut heals: Vec<Heal> = Vec::new();
    for (index, f) in fills {
        let add = (0..f.w * f.h)
            .map(|i| {
                let [r, g, b, a] = f.px[i];
                let (x, y) = (f.x0 + i % f.w, f.y0 + i / f.w);
                let own = frame.img.data.get(y * frame.fw + x).and_then(|p| straight(*p, frame.linear));
                let Some(own) = own.filter(|_| a > 0.0) else { return [0.0; 4] };
                let now = healed(own, &heals, x, y);
                let in_range = now.iter().all(|v| (0.0..=1.0).contains(v));
                let d: [f32; 3] = std::array::from_fn(|c| {
                    let mix = now[c] * (1.0 - a) + [r, g, b][c] / 255.0 * a;
                    (if in_range { mix.clamp(0.0, 1.0) } else { mix }) - now[c]
                });
                if d.iter().all(|v| v.is_finite()) { [d[0], d[1], d[2], 1.0] } else { [0.0; 4] }
            })
            .collect();
        heals.push(Heal { index, x0: f.x0, y0: f.y0, w: f.w, h: f.h, add });
    }
    heals
}

/// A frame pixel's straight colour with the changes of `heals` on it.
pub(super) fn healed(own: [f32; 3], heals: &[Heal], x: usize, y: usize) -> [f32; 3] {
    heals.iter().filter_map(|h| h.at(x, y)).fold(own, |c, a| [c[0] + a[0], c[1] + a[1], c[2] + a[2]])
}

#[cfg(test)]
use {super::super::Portrait, effectcraft_raster::Image};

#[cfg(test)]
#[path = "wide_tests.rs"]
mod tests;
