//! OpenCV's `inpaint(..., INPAINT_TELEA)` of a three-channel image, ported operation for operation
//! (its 8-bit arithmetic included), so a patch's fill is the reference's.
//!
//! The image is padded by one pixel. The fast-marching state `f` is known, band (the known pixels
//! 4-adjacent to the hole) or inside (the hole); `t` the distance, 10⁶ where unknown. First the
//! distances outside the hole, within `range` (a square) of it, are marched outwards from the band
//! and negated. Then the hole is marched inwards from the band in order of distance (a stable queue:
//! equal distances leave in the order they came). A pixel reached gets the distance of the 4
//! neighbour pairs' eikonal solutions (the least), the gradient of `t` (central differences where
//! both neighbours are not inside, one-sided where one is), and per channel the weighted mean of
//! the known pixels within the disc of radius `range`: weight `|dst·lev·dir|`, `dst = 1/|r|³`,
//! `lev = 1/(1 + |t' − t|)`, `dir = r·∇t` (10⁻⁶ when `|dir| ≤ 0.01`), plus the image gradient term
//! `J/|J|`, `J = −Σ w·(∇I ∘ r)` where OpenCV's central difference is twice the difference (its
//! own quirk, kept) and reads the image with its border rows and columns clamped inwards; then
//! `+ 0.5` in double precision, rounded half to even and clamped to 0..255. Checked bit for bit
//! against `cv2.inpaint` (OpenCV 5.0.0) on synthetic images, edges included.
//!
//! # Origin
//!
//! A port of the Telea part of OpenCV 5.0.0's `modules/photo/src/inpaint.cpp`
//! (<https://github.com/opencv/opencv>, Apache-2.0), which carries this notice (the Intel License
//! Agreement For Open Source Computer Vision Library):
//!
//! ```text
//! Copyright (C) 2000, Intel Corporation, all rights reserved.
//! Third party copyrights are property of their respective owners.
//!
//! Redistribution and use in source and binary forms, with or without modification,
//! are permitted provided that the following conditions are met:
//!
//!   * Redistribution's of source code must retain the above copyright notice,
//!     this list of conditions and the following disclaimer.
//!
//!   * Redistribution's in binary form must reproduce the above copyright notice,
//!     this list of conditions and the following disclaimer in the documentation
//!     and/or other materials provided with the distribution.
//!
//!   * The name of Intel Corporation may not be used to endorse or promote products
//!     derived from this software without specific prior written permission.
//!
//! This software is provided by the copyright holders and contributors "as is" and
//! any express or implied warranties, including, but not limited to, the implied
//! warranties of merchantability and fitness for a particular purpose are disclaimed.
//! In no event shall the Intel Corporation or contributors be liable for any direct,
//! indirect, incidental, special, exemplary, or consequential damages
//! (including, but not limited to, procurement of substitute goods or services;
//! loss of use, data, or profits; or business interruption) however caused
//! and on any theory of liability, whether in contract, strict liability,
//! or tort (including negligence or otherwise) arising in any way out of
//! the use of this software, even if advised of the possibility of such damage.
//! ```

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

const KNOWN: u8 = 0;
const BAND: u8 = 1;
const INSIDE: u8 = 2;
const CHANGE: u8 = 3;

/// OpenCV's sorted list: the least `t` first, equal ones in the order they were pushed.
#[derive(Default)]
struct Queue {
    heap: BinaryHeap<Reverse<(Key, u64, usize)>>,
    seq: u64,
}

#[derive(Clone, Copy, PartialEq)]
struct Key(f32);

impl Eq for Key {}

impl PartialOrd for Key {
    fn partial_cmp(&self, o: &Key) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for Key {
    fn cmp(&self, o: &Key) -> Ordering {
        self.0.total_cmp(&o.0)
    }
}

impl Queue {
    fn push(&mut self, at: usize, t: f32) {
        // -0.0 and 0.0 are one distance to OpenCV's comparisons.
        let t = if t == 0.0 { 0.0 } else { t };
        self.heap.push(Reverse((Key(t), self.seq, at)));
        self.seq += 1;
    }
    fn pop(&mut self) -> Option<usize> {
        self.heap.pop().map(|Reverse((_, _, at))| at)
    }
}

/// The padded planes: `cols` wide, `rows` high.
struct Pad {
    cols: usize,
    rows: usize,
}

impl Pad {
    fn at(&self, i: usize, j: usize) -> usize {
        i * self.cols + j
    }
}

fn solve(p: &Pad, f: &[u8], t: &[f32], a: (usize, usize), b: (usize, usize)) -> f32 {
    let (ia, ib) = (p.at(a.0, a.1), p.at(b.0, b.1));
    let (a11, a22) = (f64::from(t.get(ia).copied().unwrap_or(1e6)), f64::from(t.get(ib).copied().unwrap_or(1e6)));
    let m12 = a11.min(a22);
    let (fa, fb) = (f.get(ia).copied().unwrap_or(KNOWN), f.get(ib).copied().unwrap_or(KNOWN));
    let sol = if fa != INSIDE {
        if fb != INSIDE { if (a11 - a22).abs() >= 1.0 { 1.0 + m12 } else { (a11 + a22 + (2.0 - (a11 - a22) * (a11 - a22)).sqrt()) * 0.5 } } else { 1.0 + a11 }
    } else if fb != INSIDE {
        1.0 + a22
    } else {
        1.0 + m12
    };
    sol as f32
}

/// The least of the four neighbour pairs' solutions at `(i, j)` (all four indices exist: `(i, j)`
/// is never on the padding).
fn dist(p: &Pad, f: &[u8], t: &[f32], i: usize, j: usize) -> f32 {
    let s = |a, b| solve(p, f, t, a, b);
    s((i - 1, j), (i, j - 1)).min(s((i + 1, j), (i, j - 1))).min(s((i - 1, j), (i, j + 1))).min(s((i + 1, j), (i, j + 1)))
}

fn neighbours(i: usize, j: usize) -> [(usize, usize); 4] {
    [(i.wrapping_sub(1), j), (i, j.wrapping_sub(1)), (i + 1, j), (i, j + 1)]
}

/// The distances outside the hole (`f`: inside = not yet reached), negated.
fn march_out(p: &Pad, f: &mut [u8], t: &mut [f32], q: &mut Queue) {
    while let Some(at) = q.pop() {
        if let Some(v) = f.get_mut(at) {
            *v = CHANGE;
        }
        let (ii, jj) = (at / p.cols, at % p.cols);
        for (i, j) in neighbours(ii, jj) {
            if i == 0 || j == 0 || i >= p.rows - 1 || j >= p.cols - 1 || f.get(p.at(i, j)) != Some(&INSIDE) {
                continue;
            }
            let d = dist(p, f, t, i, j);
            let k = p.at(i, j);
            if let (Some(tv), Some(fv)) = (t.get_mut(k), f.get_mut(k)) {
                (*tv, *fv) = (d, BAND);
            }
            q.push(k, d);
        }
    }
    for (fv, tv) in f.iter_mut().zip(t.iter_mut()) {
        if *fv == CHANGE {
            (*fv, *tv) = (KNOWN, -*tv);
        }
    }
}

/// Inpaints the pixels of `hole` in `img` (`w × h`, row-major, channel values on the 0..255 scale)
/// within radius `range`. Pixels outside the hole are read, never changed.
pub(super) fn inpaint(img: &mut [[f32; 3]], hole: &[bool], w: usize, h: usize, range: usize) {
    if w == 0 || h == 0 || img.len() < w * h || hole.len() < w * h || !hole.iter().any(|v| *v) {
        return;
    }
    let range = range.clamp(1, 100);
    let p = Pad { cols: w + 2, rows: h + 2 };
    let n = p.cols * p.rows;
    let inside: Vec<bool> = (0..n)
        .map(|k| {
            let (i, j) = (k / p.cols, k % p.cols);
            i >= 1 && j >= 1 && i <= h && j <= w && hole.get((i - 1) * w + j - 1).copied().unwrap_or(false)
        })
        .collect();
    let border = |k: usize| {
        let (i, j) = (k / p.cols, k % p.cols);
        i == 0 || j == 0 || i == p.rows - 1 || j == p.cols - 1
    };
    let is = |i: usize, j: usize| i < p.rows && j < p.cols && inside.get(p.at(i, j)).copied().unwrap_or(false);
    // The band: known pixels 4-adjacent to the hole, off the padding.
    let band: Vec<bool> = (0..n)
        .map(|k| {
            let (i, j) = (k / p.cols, k % p.cols);
            !border(k) && !inside.get(k).copied().unwrap_or(false) && neighbours(i, j).iter().any(|&(a, b)| is(a, b))
        })
        .collect();
    let mut f: Vec<u8> = (0..n)
        .map(|k| {
            if inside.get(k).copied().unwrap_or(false) {
                INSIDE
            } else if band.get(k).copied().unwrap_or(false) {
                BAND
            } else {
                KNOWN
            }
        })
        .collect();
    let mut t: Vec<f32> = band.iter().map(|b| if *b { 0.0 } else { 1e6 }).collect();
    // Outside: within the square of `range` around the hole, not the hole, not the band.
    let r = range as isize;
    let mut row_near = vec![false; n];
    for i in 0..p.rows {
        for j in 0..p.cols {
            let lo = (j as isize - r).max(0) as usize;
            let hi = ((j as isize + r) as usize).min(p.cols - 1);
            if let Some(v) = row_near.get_mut(p.at(i, j)) {
                *v = (lo..=hi).any(|jj| inside.get(p.at(i, jj)).copied().unwrap_or(false));
            }
        }
    }
    let mut out_f: Vec<u8> = (0..n)
        .map(|k| {
            let (i, j) = (k / p.cols, k % p.cols);
            let lo = (i as isize - r).max(0) as usize;
            let hi = ((i as isize + r) as usize).min(p.rows - 1);
            let near = (lo..=hi).any(|ii| row_near.get(p.at(ii, j)).copied().unwrap_or(false));
            let outer = near && !inside.get(k).copied().unwrap_or(false) && !band.get(k).copied().unwrap_or(false) && !border(k);
            if outer { INSIDE } else { KNOWN }
        })
        .collect();
    let mut out_q = Queue::default();
    let mut heap = Queue::default();
    for (k, _) in band.iter().enumerate().filter(|(_, b)| **b) {
        out_q.push(k, 0.0);
        heap.push(k, 0.0);
    }
    march_out(&p, &mut out_f, &mut t, &mut out_q);
    fill(&p, &mut f, &mut t, img, w, range, &mut heap);
}

/// The inward march that fills the hole (see the module doc).
fn fill(p: &Pad, f: &mut [u8], t: &mut [f32], img: &mut [[f32; 3]], w: usize, range: usize, q: &mut Queue) {
    let (rows, cols) = (p.rows, p.cols);
    let px = |img: &[[f32; 3]], y: usize, x: usize, c: usize| {
        let at = if x < w { y.checked_mul(w).and_then(|v| v.checked_add(x)) } else { None };
        at.and_then(|at| img.get(at)).and_then(|v| v.get(c)).copied().unwrap_or(0.0)
    };
    let fa = |f: &[u8], i: usize, j: usize| f.get(p.at(i, j)).copied().unwrap_or(KNOWN);
    let ta = |t: &[f32], i: usize, j: usize| t.get(p.at(i, j)).copied().unwrap_or(1e6);
    let rr = (range * range) as isize;
    while let Some(at) = q.pop() {
        if let Some(v) = f.get_mut(at) {
            *v = KNOWN;
        }
        let (ii, jj) = (at / cols, at % cols);
        for (i, j) in neighbours(ii, jj) {
            if i == 0 || j == 0 || i >= rows - 1 || j >= cols - 1 || fa(f, i, j) != INSIDE {
                continue;
            }
            let d = dist(p, f, t, i, j);
            if let Some(tv) = t.get_mut(p.at(i, j)) {
                *tv = d;
            }
            let side = |a: (usize, usize), b: (usize, usize), here: f32| -> f32 {
                let (fa_, fb_) = (fa(f, a.0, a.1) != INSIDE, fa(f, b.0, b.1) != INSIDE);
                match (fa_, fb_) {
                    (true, true) => (ta(t, a.0, a.1) - ta(t, b.0, b.1)) * 0.5,
                    (true, false) => ta(t, a.0, a.1) - here,
                    (false, true) => here - ta(t, b.0, b.1),
                    (false, false) => 0.0,
                }
            };
            let tij = ta(t, i, j);
            let gx = side((i, j + 1), (i, j - 1), tij);
            let gy = side((i + 1, j), (i - 1, j), tij);
            let (mut jx, mut jy, mut ia, mut s) = ([0f32; 3], [0f32; 3], [0f32; 3], [1e-20f32; 3]);
            for k in i as isize - range as isize..=i as isize + range as isize {
                if k <= 0 || k >= rows as isize - 1 {
                    continue;
                }
                let ku = k as usize;
                let km = ku - 1 + usize::from(ku == 1);
                // A one-row image has no row below: the index wraps and reads nothing (0).
                let kp = (ku - 1).wrapping_sub(usize::from(ku == rows - 2));
                for l in j as isize - range as isize..=j as isize + range as isize {
                    if l <= 0 || l >= cols as isize - 1 {
                        continue;
                    }
                    let lu = l as usize;
                    if fa(f, ku, lu) == INSIDE || (l - j as isize).pow(2) + (k - i as isize).pow(2) > rr {
                        continue;
                    }
                    let lm = lu - 1 + usize::from(lu == 1);
                    let lp = (lu - 1).wrapping_sub(usize::from(lu == cols - 2));
                    let (ry, rx) = ((i as isize - k) as f32, (j as isize - l) as f32);
                    let vl = rx * rx + ry * ry;
                    let dst = (1.0 / (f64::from(vl) * f64::from(vl).sqrt())) as f32;
                    let lev = (1.0 / f64::from(1.0 + (ta(t, ku, lu) - tij).abs())) as f32;
                    let mut dir = rx * gx + ry * gy;
                    if dir.abs() <= 0.01 {
                        dir = 0.000001;
                    }
                    let wt = (dst * lev * dir).abs();
                    let (right, left) = (fa(f, ku, lu + 1) != INSIDE, fa(f, ku, lu - 1) != INSIDE);
                    let (down, up) = (fa(f, ku + 1, lu) != INSIDE, fa(f, ku - 1, lu) != INSIDE);
                    for c in 0..3 {
                        let o = |y: usize, x: usize| px(img, y, x, c);
                        let gix = match (right, left) {
                            (true, true) => (o(km, lp.wrapping_add(1)) - o(km, lm.wrapping_sub(1))) * 2.0,
                            (true, false) => o(km, lp.wrapping_add(1)) - o(km, lm),
                            (false, true) => o(km, lp) - o(km, lm.wrapping_sub(1)),
                            (false, false) => 0.0,
                        };
                        let giy = match (down, up) {
                            (true, true) => (o(kp.wrapping_add(1), lm) - o(km.wrapping_sub(1), lm)) * 2.0,
                            (true, false) => o(kp.wrapping_add(1), lm) - o(km, lm),
                            (false, true) => o(kp, lm) - o(km.wrapping_sub(1), lm),
                            (false, false) => 0.0,
                        };
                        ia[c] += wt * o(ku - 1, lu - 1);
                        jx[c] -= wt * (gix * rx);
                        jy[c] -= wt * (giy * ry);
                        s[c] += wt;
                    }
                }
            }
            if let Some(v) = img.get_mut((i - 1) * w + j - 1) {
                for c in 0..3 {
                    let sat = ia[c] / s[c] + (jx[c] + jy[c]) / ((jx[c] * jx[c] + jy[c] * jy[c]).sqrt() + 1.0e-20);
                    v[c] = (f64::from(sat) + 0.5).round_ties_even().clamp(0.0, 255.0) as f32;
                }
            }
            if let Some(v) = f.get_mut(p.at(i, j)) {
                *v = BAND;
            }
            q.push(p.at(i, j), d);
        }
    }
}
