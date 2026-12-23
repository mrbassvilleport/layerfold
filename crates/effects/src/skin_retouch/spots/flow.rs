//! Dense optical flow for registering the unwrapped face textures of a clip onto their mean.
//!
//! The method is coarse-to-fine Lucas–Kanade evaluated at every pixel (Lucas & Kanade 1981, with
//! the pyramid and warping of Bouguet's "Pyramidal implementation of the Lucas Kanade feature
//! tracker", 2000): for every pixel the displacement `d` that minimises the Gaussian-weighted sum
//! of `(B(x + d) − A(x) − β)²` over a window around it, where the per-window brightness offset `β`
//! makes it a mean-normalised match (one frame may be brighter than the clip's mean). Each Gauss–
//! Newton step uses the gradients of `A` (the inverse-compositional form, so the window sums of
//! the gradients are taken once per level), damped by a small Tikhonov term. Flat skin tells
//! nothing about the motion and a window there alone drifts, so after every step the field is
//! replaced by its normalised convolution (Knutsson & Westin 1993) with each window's confidence
//! (its smaller structure eigenvalue) as the weight: the motion of textured places spreads over
//! the flat ones. Measured on unwrapped faces against OpenCV's dense inverse search flow (medium
//! preset), the registration residual is within ~15 % of it and the registered mean as sharp.
//!
//! The motion between a frame's unwrapped face and the clip's mean is small and smooth (the mesh
//! slides over the skin by at most a few per cent of the face height), so, like the medium preset
//! of the dense inverse search flow the spot search was designed with, the flow is solved down to
//! the half-resolution level with windows of about a dozen pixels there, and resized to full
//! resolution at the end.

use rayon::prelude::*;

use super::super::{gauss, linear_taps, masked_blur};

/// A single-channel image, row-major.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Plane {
    pub w: usize,
    pub h: usize,
    pub d: Vec<f32>,
}

/// Levels below full resolution: the coarsest one solved (motion up to ~2⁴ times the per-level
/// reach), and the finest (1 = half resolution).
const COARSEST: usize = 4;
const FINEST: usize = 1;
/// No level narrower than this many pixels.
const MIN_SIDE: usize = 12;
/// The matching window's Gaussian σ at every level, in that level's pixels.
const WINDOW: f32 = 3.5;
/// Gauss–Newton steps per level, and the largest change of one step (pixels of the level).
const ITERS: usize = 10;
const MAX_STEP: f32 = 1.0;
/// Tikhonov damping, in squared grey levels (0..255) per pixel: about the gradient energy of
/// fine skin texture, far below that of an eye or a brow.
const DAMP: f32 = 1.0;
/// Structure eigenvalue (squared grey levels per pixel) at which a window is half trusted, and the
/// σ (pixels of the level) over which trusted motion spreads after every step.
const TRUST: f32 = 1.0;
const SPREAD: f32 = 3.0;

impl Plane {
    fn at(&self, x: isize, y: isize) -> f32 {
        let xi = x.clamp(0, self.w as isize - 1) as usize;
        let yi = y.clamp(0, self.h as isize - 1) as usize;
        self.d.get(yi * self.w + xi).copied().unwrap_or(0.0)
    }

    /// Bilinear sample, edge pixels repeated.
    fn sample(&self, x: f32, y: f32) -> f32 {
        let (x, y) = (if x.is_finite() { x } else { 0.0 }, if y.is_finite() { y } else { 0.0 });
        let (fx, fy) = (x.floor(), y.floor());
        let (tx, ty) = (x - fx, y - fy);
        let (xi, yi) = (fx.clamp(-1e6, 1e6) as isize, fy.clamp(-1e6, 1e6) as isize);
        let a = self.at(xi, yi) + (self.at(xi + 1, yi) - self.at(xi, yi)) * tx;
        let b = self.at(xi, yi + 1) + (self.at(xi + 1, yi + 1) - self.at(xi, yi + 1)) * tx;
        a + (b - a) * ty
    }

    /// 2×2 block means (the last row or column repeated on odd sizes).
    fn half(&self) -> Plane {
        let (w, h) = ((self.w / 2).max(1), (self.h / 2).max(1));
        let mut d = vec![0f32; w * h];
        d.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                let (sx, sy) = (2 * x as isize, 2 * y as isize);
                *v = 0.25 * (self.at(sx, sy) + self.at(sx + 1, sy) + self.at(sx, sy + 1) + self.at(sx + 1, sy + 1));
            }
        });
        Plane { w, h, d }
    }
}

/// The flow from `a` to `b` (same size): for every pixel `x` of `a`, the displacement `f` with
/// `b(x + f) ≈ a(x)`, in pixels. Zero for mismatched or empty planes.
pub(crate) fn dense_flow(a: &Plane, b: &Plane) -> Vec<[f32; 2]> {
    let n = a.w * a.h;
    if n == 0 || a.w != b.w || a.h != b.h || a.d.len() != n || b.d.len() != n {
        return vec![[0.0; 2]; n];
    }
    let (mut pa, mut pb) = (vec![a.clone()], vec![b.clone()]);
    while pa.len() <= COARSEST {
        let (Some(la), Some(lb)) = (pa.last(), pb.last()) else { break };
        if la.w / 2 < MIN_SIDE || la.h / 2 < MIN_SIDE {
            break;
        }
        let (ha, hb) = (la.half(), lb.half());
        pa.push(ha);
        pb.push(hb);
    }
    let top = pa.len() - 1;
    let finest = FINEST.min(top);
    let mut flow: Vec<[f32; 2]> = Vec::new();
    let (mut fw, mut fh) = (0, 0);
    for level in (finest..=top).rev() {
        let (Some(la), Some(lb)) = (pa.get(level), pb.get(level)) else { continue };
        let init = if flow.is_empty() { vec![[0.0; 2]; la.w * la.h] } else { resize_flow(&flow, fw, fh, la.w, la.h) };
        flow = level_flow(la, lb, init);
        (fw, fh) = (la.w, la.h);
    }
    if (fw, fh) == (a.w, a.h) { flow } else { resize_flow(&flow, fw, fh, a.w, a.h) }
}

/// Bilinear resize of a flow field (OpenCV `INTER_LINEAR` conventions), its vectors scaled with it.
fn resize_flow(f: &[[f32; 2]], sw: usize, sh: usize, w: usize, h: usize) -> Vec<[f32; 2]> {
    let (tx, ty) = (linear_taps(sw, w), linear_taps(sh, h));
    let (sx, sy) = (w as f32 / sw.max(1) as f32, h as f32 / sh.max(1) as f32);
    let mut out = vec![[0f32; 2]; w * h];
    out.par_chunks_mut(w.max(1)).zip(ty.par_iter()).for_each(|(row, &(ya, yb, wy))| {
        for (o, &(xa, xb, wx)) in row.iter_mut().zip(&tx) {
            let g = |y: usize, x: usize| f.get(y * sw + x).copied().unwrap_or([0.0; 2]);
            let (p, q, r, s) = (g(ya, xa), g(ya, xb), g(yb, xa), g(yb, xb));
            for c in 0..2 {
                let top = p[c] + (q[c] - p[c]) * wx;
                let bot = r[c] + (s[c] - r[c]) * wx;
                o[c] = (top + (bot - top) * wy) * if c == 0 { sx } else { sy };
            }
        }
    });
    out
}

/// Gauss–Newton refinement of `flow` on one level.
fn level_flow(a: &Plane, b: &Plane, mut flow: Vec<[f32; 2]>) -> Vec<[f32; 2]> {
    let (w, h) = (a.w, a.h);
    // Sobel gradients of `a` (divided by 8: grey levels per pixel), and their window moments.
    let mut grad = vec![0f32; w * h * 2];
    grad.par_chunks_mut(w * 2).enumerate().for_each(|(y, row)| {
        let y = y as isize;
        for (x, g) in row.chunks_mut(2).enumerate() {
            let x = x as isize;
            let p = |dx: isize, dy: isize| a.at(x + dx, y + dy);
            g[0] = (p(1, -1) - p(-1, -1) + 2.0 * (p(1, 0) - p(-1, 0)) + p(1, 1) - p(-1, 1)) / 8.0;
            g[1] = (p(-1, 1) - p(-1, -1) + 2.0 * (p(0, 1) - p(0, -1)) + p(1, 1) - p(1, -1)) / 8.0;
        }
    });
    let mut mom = vec![0f32; w * h * 5];
    mom.par_chunks_mut(5).zip(grad.par_chunks(2)).for_each(|(m, g)| m.copy_from_slice(&[g[0], g[1], g[0] * g[0], g[0] * g[1], g[1] * g[1]]));
    let mom = gauss(&mom, w, h, 5, WINDOW);
    let conf = confidence(&mom);
    for _ in 0..ITERS {
        let mut t = vec![0f32; w * h * 3];
        t.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
            for (x, v) in row.chunks_mut(3).enumerate() {
                let i = y * w + x;
                let f = flow.get(i).copied().unwrap_or([0.0; 2]);
                let it = b.sample(x as f32 + f[0], y as f32 + f[1]) - a.d.get(i).copied().unwrap_or(0.0);
                let (gx, gy) = (grad.get(2 * i).copied().unwrap_or(0.0), grad.get(2 * i + 1).copied().unwrap_or(0.0));
                v.copy_from_slice(&[it, gx * it, gy * it]);
            }
        });
        let t = gauss(&t, w, h, 3, WINDOW);
        flow.par_iter_mut().zip(mom.par_chunks(5).zip(t.par_chunks(3))).for_each(|(f, (m, t))| {
            let (mx, my) = (m[0], m[1]);
            let (axx, axy, ayy) = (m[2] - mx * mx + DAMP, m[3] - mx * my, m[4] - my * my + DAMP);
            let (bx, by) = (t[1] - mx * t[0], t[2] - my * t[0]);
            let det = axx * ayy - axy * axy;
            if !(det.is_finite() && det > 1e-12) {
                return;
            }
            let dx = (-(ayy * bx - axy * by) / det).clamp(-MAX_STEP, MAX_STEP);
            let dy = (-(axx * by - axy * bx) / det).clamp(-MAX_STEP, MAX_STEP);
            if dx.is_finite() && dy.is_finite() {
                f[0] += dx;
                f[1] += dy;
            }
        });
        flow = spread(&flow, &conf, w, h);
    }
    flow
}

/// How well a window pins the motion down, 0..1: its smaller structure eigenvalue against
/// [`TRUST`].
fn confidence(mom: &[f32]) -> Vec<f32> {
    mom.par_chunks(5)
        .map(|m| {
            let (mx, my) = (m[0], m[1]);
            let (axx, axy, ayy) = (m[2] - mx * mx, m[3] - mx * my, m[4] - my * my);
            let low = ((axx + ayy) / 2.0 - ((axx - ayy) / 2.0).hypot(axy)).max(0.0);
            if low.is_finite() { low / (low + TRUST) } else { 0.0 }
        })
        .collect()
}

/// Normalised convolution of the flow with the confidence as weights (Knutsson & Westin 1993):
/// the motion of textured windows spreads over flat skin, where a window alone would drift.
fn spread(flow: &[[f32; 2]], conf: &[f32], w: usize, h: usize) -> Vec<[f32; 2]> {
    let flat: Vec<f32> = flow.iter().flatten().copied().collect();
    let s = masked_blur(&flat, conf, w, h, 2, SPREAD);
    s.chunks_exact(2).map(|c| [c[0], c[1]]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth random-ish texture.
    fn texture(w: usize, h: usize, dx: f32, dy: f32) -> Plane {
        let mut d = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let (u, v) = (x as f32 - dx, y as f32 - dy);
                d[y * w + x] = 128.0 + 40.0 * (u * 0.21).sin() * (v * 0.17).cos() + 25.0 * (u * 0.07 + v * 0.11).sin() + 15.0 * ((u - v) * 0.31).cos();
            }
        }
        Plane { w, h, d }
    }

    #[test]
    fn recovers_a_shift() {
        let a = texture(160, 120, 0.0, 0.0);
        let b = texture(160, 120, 5.3, -3.6);
        let f = dense_flow(&a, &b);
        let c = f[60 * 160 + 80];
        assert!((c[0] - 5.3).abs() < 0.2 && (c[1] + 3.6).abs() < 0.2, "{c:?}");
    }

    #[test]
    fn mismatched_planes_give_zero() {
        let a = texture(40, 30, 0.0, 0.0);
        let b = texture(30, 40, 0.0, 0.0);
        assert!(dense_flow(&a, &b).iter().all(|v| *v == [0.0; 2]));
        assert!(dense_flow(&Plane::default(), &Plane::default()).is_empty());
    }
}
