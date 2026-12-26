//! Spot healing, pass 2: the candidates healed by default (red, auto) and the ones kept by default
//! (moles, `keep`: followed so the filter's keep disc stays on them in every frame, and so one click
//! heals them) placed in every frame of the clip, with the candidates their places depend on
//! (their chains of neighbours, see [`Tracker::new`]). "Healed by default" below means both. Spots
//! made by hand are not followed here but by the picture around the click (see `hand`).
//!
//! The frames come in order. A candidate is placed in a frame in two ways:
//! - **by the mesh** ([`Tracker::locate`]): its UV position through the frame's mesh, faded by the
//!   segmenter's skin there (`smoothstep(0.25, 0.6)`) and by how squarely its triangle faces the
//!   camera (`smoothstep(0.25, 0.5, scale / median scale)`), radius `clamp(r·scale, 1.5, 0.022·H)`.
//!   The mesh slides over the skin, so it is corrected by the shift (within `SLIDE·H`) that maximises
//!   the summed blob response of the spot and its neighbours on the face surface (closer than twice
//!   the sliding distance): neighbours share one shift, or a faint spot is pulled onto a stronger
//!   one. The correction, in face heights, follows that shift slowly (a 0.35 step per frame);
//! - **by tracking** (`lk_follow`): pyramidal Lucas–Kanade of a 5×5 grid of points 0.03·H around
//!   the spot from the previous frame (window `max(15, 0.04·H)`, 3 levels), the median shift of the
//!   points that pass a forward–backward check (`max(1, 0.002·H)` px). Without a mesh the tracked
//!   spots are pulled onto their blobs, one shift per chain of neighbours, by a 0.35 step.
//!
//! Where both place a spot and disagree by more than half the sliding distance, the one sitting on
//! the blob clearer by more than one Lab unit places the spot alone. The mesh does so only where it
//! is sure: a mesh in every frame within the alpha ramp on either side, showing the spot's triangle
//! squarely (facing 1). A sure mesh also places the spot alone, whatever the blobs, when the track
//! is further away than the whole sliding distance: a fast turn left that track behind, or it sits
//! on another, clearer mark (a scratch on the neck next to a faint spot on the jaw). A mesh coming
//! back from a turn is not sure, and can be that far off. Otherwise the track carries the motion
//! and the mesh corrects it by a 0.35 step. Placed by the track alone, a spot keeps the radius it
//! had (in face heights) and fades by the skin under it and its facing; a spot turned out of sight
//! (facing 0) is dropped, so it is not carried along the silhouette. Every alpha is also faded by
//! the share of skin in a 5×5 grid `max(2r, 0.015·H)` around it (`smoothstep(0.35, 0.7)`).
//!
//! **Backward**: a spot placed after a frame where it was not is tracked backwards (the same rules,
//! without the mesh) from there, as far as the ring of recent frames reaches: the grey face crops
//! (the mesh points' 1st..99th percentile box grown by 0.6 of its size, the colour crop too
//! without a mesh) within [`RING_BYTES`]. Where that is less than a second of frames, the ring keeps
//! its crops shrunk by the smallest whole factor that holds a second, and tracks at that size.
//! Every new frame redoes the backward steps from the newest frame down until one gives what it
//! gave before, so the result is the same as a backward pass over the whole clip as long as a gap
//! is shorter than the ring.
//!
//! **Alpha** (per spot, at the end): frames where the spot is turning or turned out of sight
//! (`facing < 0.5` with a mesh) are "away", and so is a mesh gap with away frames on both sides.
//! The alpha is averaged over `ramp | 1` frames, `ramp = round(0.2·fps)`, away frames taking no
//! part (and keeping their own); unplaced frames are 0; and the alpha fades in and out over `ramp`
//! frames around every frame where it is ≤ 0.02 and not away.
//!
//! **Hard edges**: in up to 50 mesh frames, a candidate healed by default placed by the mesh (with a fresh
//! correction) is measured: the largest Sobel gradient of the blurred (σ 0.8) Lab L, per pixel, within
//! `1.6·r`. L is cut at the skin's own (the median beyond `1.8·r`) + [`LIT`]: a glossy pimple's highlight has
//! a border as sharp as a ring's (9.2 on a close-up, 6.6 without it). Not cut on an object, which shows
//! something grey that no light lies on (a chroma below half the skin's on [`GREY`] of the disc): the shaded side
//! of metal, 11 % or more of a stud on a generated clip and none of any pimple. A median of [`HARD_EDGE`] or more is an object on the skin (a piercing, a glasses rim):
//! never healed by default. A mole is followed all the same: it is kept, not healed, and a big dark
//! mole's border is that sharp (a generated clip's measured above the threshold).

use std::collections::VecDeque;

use effectcraft_track::klt::{GrayPyramid, LkOpts, track};
use effectcraft_track::plane::Plane as TPlane;
use rayon::prelude::*;

use super::super::{gauss, reflect101};
use super::heal::{HealSpot, HealTracks};
use super::{Candidate, ClipSpots, FrameRecord, Kind, SLIDE, UvMap, gray_u8, lab, lab_la, median_f32, median_f64};
use crate::util::smoothstep;

use std::sync::Arc;

/// Blemishes and moles have soft borders: measured up to 5.7 Lab L per pixel; a nose ring 10.8.
pub const HARD_EDGE: f32 = 8.0;
/// Lab L above the skin from which light is a highlight, and the share of the mark's disc (`πr²`) that is
/// grey below that on an object.
const LIT: f32 = 3.0;
const GREY: f64 = 0.04;
/// Frames sampled for the hard-edge test.
const EDGE_SAMPLES: usize = 50;
/// How much of a disagreement or of a blob's pull is taken per frame.
const STEP: f64 = 0.35;
/// Bytes of recent frames kept for the backward tracking.
pub const RING_BYTES: usize = 128 << 20;
/// Smallest summed blob response (Lab units) a shift needs.
const MIN_PULL: f32 = 1.0;
/// OpenCV's default smallest structure eigenvalue of a Lucas–Kanade window, in grey levels² per
/// pixel (its `1e-4` on Scharr derivatives and its fixed-point scale).
const MIN_EIGEN: f64 = 0.1;

/// A spot's place in one frame: frame pixels, radius, alpha.
type Place = [f64; 4];

fn narrow(p: Place) -> [f32; 4] {
    p.map(|v| v as f32)
}

#[derive(Clone, Copy)]
enum Pix<'a> {
    F32(&'a [[f32; 3]]),
    U8(&'a [u8]),
}

/// Colour pixels of a frame or of a crop of one.
#[derive(Clone, Copy)]
struct View<'a> {
    pix: Pix<'a>,
    w: usize,
    h: usize,
}

impl View<'_> {
    fn rgb(&self, x: usize, y: usize) -> [f32; 3] {
        let i = y * self.w + x;
        let c = match self.pix {
            Pix::F32(d) => d.get(i).copied().unwrap_or([0.0; 3]),
            Pix::U8(d) => d.get(i * 3..i * 3 + 3).map_or([0.0; 3], |c| [c[0], c[1], c[2]].map(|v| f32::from(v) / 255.0)),
        };
        c.map(|v| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 })
    }

    /// Lab (L, a) of the `2p + 1` square at `(xi, yi)`, or `None` when it leaves the view.
    fn lab_patch(&self, xi: f64, yi: f64, p: usize) -> Option<Vec<f32>> {
        self.patch(xi, yi, p, lab_la)
    }

    /// `f` of every colour of that square.
    fn patch<const N: usize>(&self, xi: f64, yi: f64, p: usize, f: fn(&[f32]) -> [f32; N]) -> Option<Vec<f32>> {
        let (x0, y0) = (xi - p as f64, yi - p as f64);
        if !(x0 >= 0.0 && y0 >= 0.0 && xi + (p as f64) < self.w as f64 && yi + (p as f64) < self.h as f64) {
            return None;
        }
        let (x0, y0, side) = (x0 as usize, y0 as usize, 2 * p + 1);
        Some((0..side * side).flat_map(|i| f(&self.rgb(x0 + i % side, y0 + i / side))).collect())
    }
}

/// Dark/red blob response (Lab units) of size `r` for every shift of `(x, y)` within the sliding
/// distance: a `(2T + 1)²` window, or `None` at the view's border.
fn blob_response(v: &View, x: f64, y: f64, r: f64, fh: f64) -> Option<Vec<f32>> {
    let tol = (f64::from(SLIDE) * fh).max(2.0);
    let t = tol as usize;
    let p = (tol + 3.0 * r) as usize + 2;
    if !(x.is_finite() && y.is_finite() && p < 4096) {
        return None;
    }
    let la = v.lab_patch(x.round_ties_even(), y.round_ties_even(), p)?;
    let side = 2 * p + 1;
    let s = (r / 2.2).max(1.0) as f32;
    let (fine, wide) = (gauss(&la, side, side, 2, s), gauss(&la, side, side, 2, 2.5 * s));
    let n = 2 * t + 1;
    Some(
        (0..n * n)
            .map(|i| {
                let j = ((p - t + i / n) * side + p - t + i % n) * 2;
                let g = |b: &[f32], c: usize| b.get(j + c).copied().unwrap_or(0.0);
                (g(&wide, 0) - g(&fine, 0)) + (g(&fine, 1) - g(&wide, 1))
            })
            .collect(),
    )
}

/// The shared shift (pixels) that maximises the summed responses within the sliding distance.
fn snap(responses: &[Vec<f32>], fh: f64) -> Option<[f64; 2]> {
    let tol = (f64::from(SLIDE) * fh).max(2.0);
    let t = tol as usize;
    let n = 2 * t + 1;
    let mut total = vec![0f32; n * n];
    let mut any = false;
    for r in responses.iter().filter(|r| r.len() == n * n) {
        any = true;
        for (a, b) in total.iter_mut().zip(r) {
            *a += b;
        }
    }
    if !any {
        return None;
    }
    let mut best: Option<(usize, f32)> = None;
    for (i, v) in total.iter().enumerate() {
        let (dx, dy) = ((i % n) as f64 - t as f64, (i / n) as f64 - t as f64);
        let v = if dx.hypot(dy) > tol { -1e9 } else { *v };
        if best.is_none_or(|b| v > b.1) {
            best = Some((i, v));
        }
    }
    let (i, v) = best?;
    (v >= MIN_PULL).then(|| [(i % n) as f64 - t as f64, (i / n) as f64 - t as f64])
}

/// Per-axis median (numpy's: the mean of the two middle values of an even count).
fn median2(v: &[[f64; 2]]) -> Option<[f64; 2]> {
    let xs: Vec<f64> = v.iter().map(|p| p[0]).collect();
    let ys: Vec<f64> = v.iter().map(|p| p[1]).collect();
    Some([median_f64(&xs)?, median_f64(&ys)?])
}

fn pyramid(gray: &[u8], w: usize, h: usize) -> GrayPyramid {
    let base = TPlane { w, h, ch: 1, data: gray.iter().map(|v| f32::from(*v)).collect() };
    GrayPyramid::from_plane(base, [0.0, 0.0], 1.0, 3)
}

/// The shift of every placed spot (`pos`, pixel centres at integers) from `a` to `b`.
fn lk_follow(a: &GrayPyramid, b: &GrayPyramid, pos: &[Option<[f64; 2]>], fh: f64) -> Vec<Option<[f64; 2]>> {
    let alive: Vec<(usize, [f64; 2])> = pos.iter().enumerate().filter_map(|(k, p)| p.map(|p| (k, p))).collect();
    let mut out = vec![None; pos.len()];
    if alive.is_empty() || !(fh.is_finite() && fh > 0.0) {
        return out;
    }
    let g: [f64; 5] = std::array::from_fn(|i| -0.03 * fh + 0.015 * fh * i as f64);
    // OpenCV puts pixel centres at integers; the tracker at half-integers.
    let p0: Vec<[f64; 2]> = alive.iter().flat_map(|(_, p)| (0..25).map(move |i| [p[0] + g[i % 5] + 0.5, p[1] + g[i / 5] + 0.5])).collect();
    let win = ((0.04 * fh).max(15.0) as i32) | 1;
    let o = LkOpts { radius: win / 2, iterations: 30, epsilon: 0.01, min_eigen: MIN_EIGEN, fb_max: 0.0 };
    let p1 = track(a, b, &p0, None, &o);
    let (idx, fwd): (Vec<usize>, Vec<[f64; 2]>) = p1.iter().enumerate().filter_map(|(i, q)| q.map(|q| (i, q))).unzip();
    let back = track(b, a, &fwd, None, &o);
    let mut good = vec![None; p0.len()];
    let lim = (0.002 * fh).max(1.0);
    for ((&i, q), bk) in idx.iter().zip(&fwd).zip(&back) {
        if let (Some(bk), Some(s)) = (bk, p0.get(i))
            && (bk[0] - s[0]).hypot(bk[1] - s[1]) < lim
            && let Some(gd) = good.get_mut(i)
        {
            *gd = Some([q[0] - s[0], q[1] - s[1]]);
        }
    }
    for (j, (k, p)) in alive.iter().enumerate() {
        let shifts: Vec<[f64; 2]> = good.get(j * 25..j * 25 + 25).unwrap_or(&[]).iter().flatten().copied().collect();
        if shifts.len() >= 8
            && let (Some(m), Some(o)) = (median2(&shifts), out.get_mut(*k))
        {
            *o = Some([p[0] + m[0], p[1] + m[1]]);
        }
    }
    out
}

/// How hard the border of the mark at `(x, y)` is: the largest per-pixel Sobel gradient of the blurred
/// Lab L within `1.6·r`, the light that lies on a soft mark left out (see the module doc).
fn edge_strength(v: &View, x: f64, y: f64, r: f64) -> Option<f32> {
    let p = (3.0 * r) as usize + 4;
    if !(x.is_finite() && y.is_finite() && p < 4096) {
        return None;
    }
    let patch = v.patch(x.round_ties_even(), y.round_ties_even(), p, lab)?;
    let side = 2 * p + 1;
    let far = |i: usize| ((i % side) as f64 - p as f64).hypot((i / side) as f64 - p as f64);
    let around = |c: usize| median_f32(&(0..side * side).filter(|&i| far(i) > 1.8 * r).filter_map(|i| patch.get(3 * i + c).copied()).collect::<Vec<_>>());
    let skin = [around(0)?, around(1)?, around(2)?];
    let patch = gauss(&patch, side, side, 3, 0.8);
    let lit = skin[0] + LIT;
    let grey = |c: &[f32]| matches!(c, [l, a, b] if *l < lit && a.hypot(*b) < 0.5 * skin[1].hypot(skin[2]));
    let disc = || (0..side * side).filter(|&i| far(i) <= 1.6 * r);
    let object = disc().filter(|&i| patch.get(3 * i..3 * i + 3).is_some_and(grey)).count() as f64 >= GREY * std::f64::consts::PI * r * r;
    let top = if object { f32::INFINITY } else { lit };
    let at = |x: isize, y: isize| patch.get(3 * (reflect101(y, side) * side + reflect101(x, side))).copied().unwrap_or(0.0).min(top);
    let steep = |i: usize| {
        let (x, y) = ((i % side) as isize, (i / side) as isize);
        let gx = at(x + 1, y - 1) - at(x - 1, y - 1) + 2.0 * (at(x + 1, y) - at(x - 1, y)) + at(x + 1, y + 1) - at(x - 1, y + 1);
        let gy = at(x - 1, y + 1) - at(x - 1, y - 1) + 2.0 * (at(x, y + 1) - at(x, y - 1)) + at(x + 1, y + 1) - at(x + 1, y - 1);
        gx.hypot(gy) / 8.0
    };
    disc().map(steep).reduce(f32::max).filter(|v| v.is_finite())
}

/// One frame of the ring: its grey crop (and colour crop without a mesh), the places the forward
/// pass gave and the places after backward tracking.
struct RingFrame {
    index: usize,
    gray: Vec<u8>,
    colour: Option<Vec<u8>>,
    fwd: Vec<Option<Place>>,
    cur: Vec<Option<Place>>,
}

impl RingFrame {
    fn bytes(&self) -> usize {
        self.gray.len() + self.colour.as_ref().map_or(0, Vec::len)
    }
}

/// Pass 2: places the healed candidates of a clip in every frame (see the module doc).
pub struct Tracker {
    /// Every candidate of pass 1 (the input's order).
    all: Vec<Candidate>,
    /// The candidates tracked, and their index in `all`.
    spots: Vec<Candidate>,
    index: Vec<usize>,
    records: Vec<Option<FrameRecord>>,
    uv: Arc<UvMap>,
    size: [usize; 2],
    fps: f64,
    ramp: usize,
    /// Candidates closer than twice the sliding distance on the face surface.
    neighbours: Vec<Vec<usize>>,
    chain: Vec<usize>,
    /// Mesh slide correction per candidate (face heights).
    off: Vec<Option<[f64; 2]>>,
    pos: Vec<Option<[f64; 2]>>,
    rel: Vec<f64>,
    gain: Vec<f64>,
    /// The crop all tracking works on, `[x0, y0, x1, y1)`.
    crop: [usize; 4],
    prev: Option<GrayPyramid>,
    ring: VecDeque<RingFrame>,
    ring_frames: usize,
    /// The ring keeps its crops shrunk by this factor (1 unless a second of full crops would not fit).
    ring_scale: usize,
    next: usize,
    edge_pick: Vec<bool>,
    edges: Vec<Vec<f32>>,
    /// The candidates healed by default (red, auto): their places, facing, per frame.
    healed: Vec<usize>,
    /// As `f32` (what the result keeps): a long clip's rows are most of the tracker's memory.
    rows: Vec<Vec<Option<[f32; 4]>>>,
    geo: Vec<Vec<f32>>,
    has: Vec<bool>,
    peak_ring: usize,
}

impl Tracker {
    /// A tracker for the result of pass 1 of a clip shown at `fps` frames per second.
    ///
    /// Only the chains of neighbours that hold a candidate healed by default (red, auto) are
    /// tracked: a spot's place depends on nothing else (the mesh placement's shared shift reads
    /// its neighbours, the pull without a mesh its chain, and a neighbour is in the chain).
    pub fn new(clip: ClipSpots, fps: f64) -> Tracker {
        Tracker::build(clip, fps, true)
    }

    /// Every candidate tracked, to check that the restriction changes nothing.
    #[cfg(test)]
    pub(super) fn tracking_all(clip: ClipSpots, fps: f64) -> Tracker {
        Tracker::build(clip, fps, false)
    }

    fn build(clip: ClipSpots, fps: f64, restrict: bool) -> Tracker {
        let ClipSpots { candidates: all, records, uv, size } = clip;
        let n = records.len();
        let fps = if fps.is_finite() && fps > 0.0 { fps.min(1000.0) } else { 30.0 };
        let ramp = ((0.2 * fps).round_ties_even() as usize).max(1);
        let reach = 2.0 * ((f64::from(SLIDE) * uv.height()) as usize).max(2) as f64;
        // Followed: healed by default (red, auto) or kept by default (a mole).
        let heals = |k: usize| all.get(k).is_some_and(|s| (s.auto && s.kind == Kind::Red) || s.keep);
        let (_, full) = chains(&all, reach);
        let index: Vec<usize> =
            (0..all.len()).filter(|&k| !restrict || (0..all.len()).any(|j| heals(j) && full.get(j).is_some() && full.get(k) == full.get(j))).collect();
        let spots: Vec<Candidate> = index.iter().filter_map(|&k| all.get(k).copied()).collect();
        let (neighbours, chain) = chains(&spots, reach);
        let has: Vec<bool> = records.iter().map(|r| r.as_ref().is_some_and(|r| r.mesh.is_some())).collect();
        let gain = (0..n)
            .map(|i| {
                let (lo, hi) = (i.saturating_sub(ramp), (i + ramp + 1).min(n));
                (lo..hi).filter(|&j| !has.get(j).copied().unwrap_or(false)).map(|j| j.abs_diff(i)).min().map_or(1.0, |m| m as f64 / ramp as f64)
            })
            .collect();
        let with_mesh: Vec<usize> = (0..n).filter(|&i| has.get(i).copied().unwrap_or(false)).collect();
        let mut edge_pick = vec![false; n];
        for &i in with_mesh.iter().step_by((with_mesh.len() / EDGE_SAMPLES).max(1)) {
            if let Some(p) = edge_pick.get_mut(i) {
                *p = true;
            }
        }
        let crop = face_box(&records, size);
        let (cw, ch) = (crop[2] - crop[0], crop[3] - crop[1]);
        // At least a second of frames: a large face (4K) is kept at a lower resolution instead.
        let second = fps.ceil() as usize;
        let mut ring_scale = 1;
        while ring_scale < 8 && RING_BYTES / ((cw / ring_scale) * (ch / ring_scale)).max(1) < second {
            ring_scale += 1;
        }
        let ring_bytes = ((cw / ring_scale) * (ch / ring_scale)).max(1);
        let healed: Vec<usize> = (0..spots.len()).filter(|&j| index.get(j).is_some_and(|&k| heals(k))).collect();
        let m = spots.len();
        Tracker {
            neighbours,
            chain,
            off: vec![None; m],
            pos: vec![None; m],
            rel: vec![0.0; m],
            edges: vec![Vec::new(); m],
            rows: vec![vec![None; n]; healed.len()],
            geo: vec![vec![1.0; n]; healed.len()],
            healed,
            all,
            spots,
            index,
            records,
            uv,
            size,
            fps,
            ramp,
            gain,
            crop,
            prev: None,
            ring: VecDeque::new(),
            ring_frames: (RING_BYTES / ring_bytes).max(2),
            ring_scale,
            next: 0,
            edge_pick,
            has,
            peak_ring: 0,
        }
    }

    /// Whether pass 2 needs the clip's frames at all: not when no candidate is healed by default
    /// and no spot is kept by default (the result is then empty, and [`finish`](Self::finish) can be
    /// called straight away).
    pub fn needs_frames(&self) -> bool {
        !self.healed.is_empty()
    }

    /// A shorter ring, so a test can reach past it.
    #[cfg(test)]
    pub(super) fn with_ring(mut self, frames: usize, scale: usize) -> Tracker {
        self.ring_frames = frames.max(2);
        self.ring_scale = scale.clamp(1, 8);
        self
    }

    /// How much the ring shrinks its crops (1: full resolution).
    pub fn ring_scale(&self) -> usize {
        self.ring_scale
    }

    /// Frames the ring holds at most (backward tracking reaches this far back).
    pub fn ring_frames(&self) -> usize {
        self.ring_frames
    }

    /// The largest number of bytes the ring held.
    pub fn peak_ring_bytes(&self) -> usize {
        self.peak_ring
    }

    /// Frame `index` of the clip (straight sRGB-encoded 0..1, row-major `w × h`, the size pass 1
    /// saw). Frames must come in order; a skipped frame counts as one without a face.
    pub fn add(&mut self, index: usize, rgb: &[[f32; 3]], w: usize, h: usize) {
        if index < self.next || index >= self.records.len() || self.spots.is_empty() {
            return;
        }
        if index > self.next {
            self.reset();
        }
        self.next = index + 1;
        let ok = [w, h] == self.size && w.checked_mul(h).is_some_and(|n| n > 0 && rgb.len() >= n);
        let rec = if ok { self.records.get(index).cloned().flatten() } else { None };
        let view = View { pix: Pix::F32(rgb), w, h };
        let Some(rec) = rec else {
            // No face: nothing is placed, and nothing is followed into the next frame.
            self.reset();
            if ok {
                self.push_ring(index, &view, false, vec![None; self.spots.len()]);
            }
            return;
        };
        let (gray, cw, ch) = self.gray_crop(&view);
        let pyr = pyramid(&gray, cw, ch);
        if self.edge_pick.get(index).copied().unwrap_or(false) {
            self.measure_edges(index, &view, &rec);
        }
        let row = self.forward(index, &view, &rec, &pyr);
        self.prev = Some(pyr);
        self.push_ring_gray(index, &view, rec.mesh.is_none(), gray, row);
        self.backward();
    }

    fn reset(&mut self) {
        self.pos.iter_mut().for_each(|p| *p = None);
        self.prev = None;
        self.ring.clear();
    }

    fn gray_crop(&self, v: &View) -> (Vec<u8>, usize, usize) {
        let [x0, y0, x1, y1] = self.crop;
        let (cw, ch) = (x1 - x0, y1 - y0);
        let gray = (0..cw * ch)
            .into_par_iter()
            .map(|i| {
                let c = v.rgb(x0 + i % cw, y0 + i / cw).map(|c| (c * 255.0).round() as u8);
                gray_u8(&c) as u8
            })
            .collect();
        (gray, cw, ch)
    }

    fn colour_crop(&self, v: &View) -> Vec<u8> {
        let [x0, y0, x1, y1] = self.crop;
        let cw = x1 - x0;
        (0..cw * (y1 - y0)).flat_map(|i| v.rgb(x0 + i % cw, y0 + i / cw).map(|c| (c * 255.0).round() as u8)).collect()
    }

    fn push_ring(&mut self, index: usize, v: &View, no_mesh: bool, row: Vec<Option<Place>>) {
        let (gray, _, _) = self.gray_crop(v);
        self.push_ring_gray(index, v, no_mesh, gray, row);
    }

    fn push_ring_gray(&mut self, index: usize, v: &View, no_mesh: bool, gray: Vec<u8>, row: Vec<Option<Place>>) {
        let [x0, y0, x1, y1] = self.crop;
        let (cw, ch, sc) = (x1 - x0, y1 - y0, self.ring_scale);
        let colour = no_mesh.then(|| shrink(&self.colour_crop(v), cw, ch, 3, sc));
        let gray = shrink(&gray, cw, ch, 1, sc);
        self.ring.push_back(RingFrame { index, gray, colour, cur: row.clone(), fwd: row });
        while self.ring.len() > self.ring_frames {
            self.ring.pop_front();
        }
        // Colour (only frames without a mesh need it) goes first, oldest first.
        let mut total: usize = self.ring.iter().map(RingFrame::bytes).sum();
        for f in self.ring.iter_mut() {
            if total <= RING_BYTES {
                break;
            }
            if let Some(c) = f.colour.take() {
                total -= c.len();
            }
        }
        self.peak_ring = self.peak_ring.max(total);
    }

    /// Per candidate 0..1: how squarely the mesh shows its surface (1 without a mesh).
    fn facing(&self, rec: &FrameRecord) -> Vec<f32> {
        let Some(mesh) = rec.mesh.as_deref() else { return vec![1.0; self.spots.len()] };
        let scale = self.uv.tri_scale(mesh);
        let front = front_of(&scale);
        self.spots
            .iter()
            .map(|s| match self.uv.triangle_at(f64::from(s.u), f64::from(s.v)) {
                Some(t) => smoothstep(0.25, 0.5, scale.get(t).copied().unwrap_or(0.0) / front),
                None => 0.0,
            })
            .collect()
    }

    /// The candidates the mesh places in this frame: `(index, x, y, r, alpha)`, each corrected by
    /// the shared blob shift of its neighbourhood (`off`: the corrections, updated).
    fn locate(&self, v: &View, rec: &FrameRecord, gain: f64, off: &mut [Option<[f64; 2]>]) -> Vec<(usize, f64, f64, f64, f64)> {
        let Some(mesh) = rec.mesh.as_deref() else { return Vec::new() };
        let fh = f64::from(rec.face_h);
        let scale = self.uv.tri_scale(mesh);
        let front = f64::from(front_of(&scale));
        let mut found = Vec::new();
        for (k, s) in self.spots.iter().enumerate() {
            let Some(([x, y], t)) = self.uv.locate(mesh, f64::from(s.u), f64::from(s.v)) else { continue };
            let sc = f64::from(scale.get(t).copied().unwrap_or(0.0));
            if sc <= 0.0 {
                continue;
            }
            let a = gain * f64::from(smoothstep(0.25, 0.6, rec.skin_at(x, y))) * f64::from(smoothstep(0.25, 0.5, (sc / front) as f32));
            if a <= 0.02 {
                continue;
            }
            found.push((k, x, y, (f64::from(s.r) * sc).clamp(1.5, (0.022 * fh).max(1.5)), a));
        }
        let resp: Vec<Option<Vec<f32>>> = found.par_iter().map(|&(_, x, y, r, _)| blob_response(v, x, y, r, fh)).collect();
        let mut out = Vec::with_capacity(found.len());
        for &(k, x, y, r, a) in &found {
            let near = self.neighbours.get(k).map_or(&[][..], Vec::as_slice);
            let group: Vec<Vec<f32>> = found.iter().zip(&resp).filter(|((j, ..), _)| near.contains(j)).filter_map(|(_, r)| r.clone()).collect();
            let Some(o) = off.get_mut(k) else { continue };
            if let Some(d) = snap(&group, fh) {
                let d = [d[0] / fh, d[1] / fh];
                *o = Some(match *o {
                    Some(p) => [p[0] + STEP * (d[0] - p[0]), p[1] + STEP * (d[1] - p[1])],
                    None => d,
                });
            }
            let (x, y) = o.map_or((x, y), |p| (x + p[0] * fh, y + p[1] * fh));
            out.push((k, x, y, r, a));
        }
        out
    }

    /// Blob response right at `q` times the skin there (0 at the border).
    fn evidence(v: &View, rec: &FrameRecord, q: [f64; 2], r: f64, fh: f64) -> f32 {
        let Some(w) = blob_response(v, q[0], q[1], r, fh) else { return 0.0 };
        let n = (w.len() as f64).sqrt() as usize;
        w.get(n / 2 * n + n / 2).copied().unwrap_or(0.0) * rec.skin_at(q[0], q[1])
    }

    /// Pull tracked spots onto their blobs, one shift per chain of neighbours.
    fn pull(&self, v: &View, track: &mut [Option<[f64; 2]>], radius: &(dyn Fn(usize) -> f64 + Sync), fh: f64) {
        let ks: Vec<usize> = (0..track.len()).filter(|&k| track.get(k).is_some_and(Option::is_some)).collect();
        let mut groups: Vec<usize> = ks.iter().filter_map(|&k| self.chain.get(k).copied()).collect();
        groups.sort_unstable();
        groups.dedup();
        for g in groups {
            let members: Vec<usize> = ks.iter().copied().filter(|&k| self.chain.get(k) == Some(&g)).collect();
            let resp: Vec<Vec<f32>> =
                members.par_iter().filter_map(|&k| track.get(k).copied().flatten().and_then(|p| blob_response(v, p[0], p[1], radius(k), fh))).collect();
            if let Some(d) = snap(&resp, fh) {
                for k in &members {
                    if let Some(Some(p)) = track.get_mut(*k) {
                        *p = [p[0] + STEP * d[0], p[1] + STEP * d[1]];
                    }
                }
            }
        }
    }

    /// The forward placement of every candidate in frame `index`.
    fn forward(&mut self, index: usize, v: &View, rec: &FrameRecord, pyr: &GrayPyramid) -> Vec<Option<Place>> {
        let fh = f64::from(rec.face_h);
        let facing = self.facing(rec);
        let mut off = std::mem::take(&mut self.off);
        let mesh: Vec<Option<(f64, f64, f64, f64)>> = {
            let mut m = vec![None; self.spots.len()];
            for (k, x, y, r, a) in self.locate(v, rec, 1.0, &mut off) {
                if let Some(e) = m.get_mut(k) {
                    *e = Some((x, y, r, a));
                }
            }
            m
        };
        self.off = off;
        let org = [self.crop[0] as f64, self.crop[1] as f64];
        let mut track = match &self.prev {
            Some(prev) => {
                let local: Vec<Option<[f64; 2]>> = self.pos.iter().map(|p| p.map(|p| [p[0] - org[0], p[1] - org[1]])).collect();
                lk_follow(prev, pyr, &local, fh).into_iter().map(|p| p.map(|p| [p[0] + org[0], p[1] + org[1]])).collect()
            }
            None => vec![None; self.spots.len()],
        };
        if track.iter().any(Option::is_some) && mesh.iter().all(Option::is_none) {
            let rel = self.rel.clone();
            self.pull(v, &mut track, &|k| rel.get(k).copied().unwrap_or(0.0) * fh, fh);
        }
        let tol = (f64::from(SLIDE) * fh).max(2.0);
        // No frame without a mesh within the alpha ramp on either side.
        let steady = self.gain.get(index).is_some_and(|g| *g >= 1.0);
        let mut row = vec![None; self.spots.len()];
        for k in 0..self.spots.len() {
            let (mut p, mut m) = (track.get(k).copied().flatten(), mesh.get(k).copied().flatten());
            if p.is_none() && m.is_none() {
                self.set_pos(k, None);
                continue;
            }
            if let (Some((mx, my, mr, _)), Some(t)) = (m, p) {
                let apart = (mx - t[0]).hypot(my - t[1]);
                // A mesh in every frame around this one, showing the spot's surface squarely, is
                // within its sliding distance of the spot; one coming back from a turn is not.
                let sure = steady && facing.get(k).is_some_and(|f| *f >= 1.0);
                if sure && apart > tol {
                    // The track was left behind or sits on another mark, however clear that one is.
                    p = None;
                } else if apart > tol / 2.0 {
                    // Mesh and track disagree: keep the one on the clearer blob.
                    let (rm, rp) = (Self::evidence(v, rec, [mx, my], mr, fh), Self::evidence(v, rec, t, mr, fh));
                    if rp > rm + 1.0 {
                        m = None;
                    } else if sure && rm > rp + 1.0 {
                        p = None;
                    }
                }
            }
            let (q, r, a) = if let Some((mx, my, mr, ma)) = m {
                let q = p.map_or([mx, my], |p| [p[0] + STEP * (mx - p[0]), p[1] + STEP * (my - p[1])]);
                if let Some(rl) = self.rel.get_mut(k) {
                    *rl = mr / fh;
                }
                (q, mr, ma)
            } else {
                let f = facing.get(k).copied().unwrap_or(0.0);
                let Some(p) = p.filter(|_| f > 0.0) else {
                    self.set_pos(k, None);
                    continue;
                };
                (p, self.rel.get(k).copied().unwrap_or(0.0) * fh, f64::from(smoothstep(0.25, 0.6, rec.skin_at(p[0], p[1])) * f))
            };
            self.set_pos(k, Some(q));
            if let Some(e) = row.get_mut(k) {
                *e = Some([q[0], q[1], r, a * cover(rec, q, r, fh)]);
            }
        }
        for (j, &k) in self.healed.iter().enumerate() {
            if let (Some(rw), Some(g)) = (self.rows.get_mut(j).and_then(|r| r.get_mut(index)), self.geo.get_mut(j).and_then(|g| g.get_mut(index))) {
                *rw = row.get(k).copied().flatten().map(narrow);
                *g = facing.get(k).copied().unwrap_or(1.0);
            }
        }
        row
    }

    fn set_pos(&mut self, k: usize, p: Option<[f64; 2]>) {
        if let Some(e) = self.pos.get_mut(k) {
            *e = p;
        }
    }

    fn measure_edges(&mut self, index: usize, v: &View, rec: &FrameRecord) {
        let mut fresh = vec![None; self.spots.len()];
        let gain = self.gain.get(index).copied().unwrap_or(1.0);
        for (k, x, y, r, _) in self.locate(v, rec, gain, &mut fresh) {
            if !self.healed.contains(&k) {
                continue;
            }
            if let (Some(e), Some(list)) = (edge_strength(v, x, y, r), self.edges.get_mut(k)) {
                list.push(e);
            }
        }
    }

    /// Backward tracking from the newest frame, through the ring, until nothing changes.
    fn backward(&mut self) {
        let mut cache: Option<(usize, GrayPyramid)> = None;
        let [x0, y0, x1, y1] = self.crop;
        let (cw, ch) = ((x1 - x0) / self.ring_scale, (y1 - y0) / self.ring_scale);
        for at in (0..self.ring.len().saturating_sub(1)).rev() {
            let (Some(this), Some(next)) = (self.ring.get(at), self.ring.get(at + 1)) else { break };
            let new = self.back_step(this, next, cw, ch, &mut cache);
            let index = this.index;
            if self.ring.get(at).is_some_and(|f| f.cur == new) {
                break;
            }
            for (j, &k) in self.healed.iter().enumerate() {
                if let Some(rw) = self.rows.get_mut(j).and_then(|r| r.get_mut(index)) {
                    *rw = new.get(k).copied().flatten().map(narrow);
                }
            }
            if let Some(f) = self.ring.get_mut(at) {
                f.cur = new;
            }
        }
    }

    fn back_step(&self, this: &RingFrame, next: &RingFrame, cw: usize, ch: usize, cache: &mut Option<(usize, GrayPyramid)>) -> Vec<Option<Place>> {
        let mut out = this.fwd.clone();
        let (Some(rec), Some(nrec)) = (self.records.get(this.index).cloned().flatten(), self.records.get(next.index).cloned().flatten()) else { return out };
        let todo: Vec<bool> = next.cur.iter().zip(&this.fwd).map(|(n, f)| n.is_some() && f.is_none()).collect();
        if !todo.iter().any(|t| *t) || this.gray.len() != cw * ch || next.gray.len() != cw * ch {
            return out;
        }
        let (fh, nfh) = (f64::from(rec.face_h), f64::from(nrec.face_h));
        // Shrunk crops: pixel i covers full pixels [i·s, i·s + s), centre i·s + (s − 1)/2.
        let s = self.ring_scale as f64;
        let org = [self.crop[0] as f64 + (s - 1.0) / 2.0, self.crop[1] as f64 + (s - 1.0) / 2.0];
        let sfh = fh / s;
        let start: Vec<Option<[f64; 2]>> =
            next.cur.iter().zip(&todo).map(|(p, t)| p.filter(|_| *t).map(|p| [(p[0] - org[0]) / s, (p[1] - org[1]) / s])).collect();
        let pn = match cache.take() {
            Some((i, p)) if i == next.index => p,
            _ => pyramid(&next.gray, cw, ch),
        };
        let pt = pyramid(&this.gray, cw, ch);
        let mut track = lk_follow(&pn, &pt, &start, sfh);
        *cache = Some((this.index, pt));
        let radius = |k: usize| next.cur.get(k).copied().flatten().map_or(0.0, |p| p[2] / nfh * fh);
        if rec.mesh.is_none()
            && let Some(c) = this.colour.as_deref()
        {
            let view = View { pix: Pix::U8(c), w: cw, h: ch };
            self.pull(&view, &mut track, &|k| radius(k) / s, sfh);
        }
        let facing = self.facing(&rec);
        for (k, q) in track.iter().enumerate() {
            let (Some(q), Some(f)) = (q, facing.get(k).copied()) else { continue };
            if f <= 0.0 {
                continue;
            }
            let q = [q[0] * s + org[0], q[1] * s + org[1]];
            let r = radius(k);
            let a = f64::from(smoothstep(0.25, 0.6, rec.skin_at(q[0], q[1])) * f);
            if let Some(e) = out.get_mut(k) {
                *e = Some([q[0], q[1], r, a * cover(&rec, q, r, fh)]);
            }
        }
        out
    }

    /// Every candidate of pass 1 (the input's order), the ones healed by default with `auto` after
    /// the hard-edge test (moles keep `keep`: the test does not apply to them).
    pub fn candidates(&self) -> Vec<Candidate> {
        let mut out: Vec<Candidate> = self.all.clone();
        for &k in &self.healed {
            if let (Some(&i), Some(e)) = (self.index.get(k), self.edges.get(k))
                && let Some(c) = out.get_mut(i)
            {
                c.auto = c.auto && !hard(e);
            }
        }
        out
    }

    /// The healed spots' places in every frame.
    /// `start`, `frame_duration`: the layer time of frame 0 and the frame duration (seconds), as the
    /// caller maps frames to time.
    pub fn finish(self, start: f64, frame_duration: f64) -> HealTracks {
        self.finish_keep(start, frame_duration).0
    }

    /// [`finish`](Self::finish), giving back pass 1's result the tracker was made from, so
    /// hand-made spots can be followed ([`HandFitter`](super::HandFitter)) without pass 1.
    pub fn finish_keep(self, start: f64, frame_duration: f64) -> (HealTracks, ClipSpots) {
        let tracks = self.tracks(start, frame_duration);
        (tracks, self.into_clip())
    }

    /// Pass 1's result the tracker was made from, without tracking (a cancelled pass 2).
    pub fn into_clip(self) -> ClipSpots {
        ClipSpots { candidates: self.all, records: self.records, uv: self.uv, size: self.size }
    }

    fn tracks(&self, start: f64, frame_duration: f64) -> HealTracks {
        let n = self.records.len();
        let mut spots = Vec::new();
        for (j, &k) in self.healed.iter().enumerate() {
            let i = self.index.get(k).copied().unwrap_or(k);
            let c = self.all.get(i).copied();
            let keep = c.is_some_and(|c| c.keep);
            // A mole is kept, not healed, so a hard edge (a big dark mole has one) does not matter.
            if !keep && self.edges.get(k).is_some_and(|e| hard(e)) {
                continue;
            }
            let (Some(row), Some(geo)) = (self.rows.get(j), self.geo.get(j)) else { continue };
            let row: Vec<Option<Place>> = row.iter().map(|p| p.map(|p| p.map(f64::from))).collect();
            let row = &row;
            let alpha = final_alpha(row, geo, &self.has, self.ramp);
            let places: Vec<Option<[f32; 4]>> = (0..n)
                .map(|i| {
                    let p = row.get(i).copied().flatten()?;
                    let a = alpha.get(i).copied().unwrap_or(0.0);
                    (a > 0.02).then_some([p[0] as f32, p[1] as f32, p[2] as f32, a as f32])
                })
                .collect();
            let uv = c.map_or([0.0; 3], |c| [c.u, c.v, c.r]);
            spots.push(HealSpot { keep, ..HealSpot::from_dense(i, &places).on_face(false, uv) });
        }
        let frame_duration = if frame_duration.is_finite() && frame_duration > 0.0 { frame_duration } else { 1.0 / self.fps };
        HealTracks {
            start: if start.is_finite() { start } else { 0.0 },
            frame_duration,
            size: self.size.map(|v| v as u32),
            frames: n,
            spots,
            faces: Default::default(),
        }
    }
}

/// `s × s` box means of a `w × h` image of `ch` channels (the last partial rows and columns
/// dropped); the image itself for `s = 1`.
fn shrink(img: &[u8], w: usize, h: usize, ch: usize, s: usize) -> Vec<u8> {
    if s <= 1 {
        return img.to_vec();
    }
    let (sw, sh) = (w / s, h / s);
    let area = (s * s) as u32;
    (0..sw * sh * ch)
        .map(|i| {
            let (c, p) = (i % ch, i / ch);
            let (x0, y0) = (p % sw * s, p / sw * s);
            let mut sum = 0u32;
            for y in y0..y0 + s {
                for x in x0..x0 + s {
                    sum += u32::from(img.get((y * w + x) * ch + c).copied().unwrap_or(0));
                }
            }
            ((sum + area / 2) / area) as u8
        })
        .collect()
}

/// Per candidate: its neighbours on the face surface (closer than `reach`, itself included) and
/// the label of its chain of neighbours, as the reference labels them.
fn chains(spots: &[Candidate], reach: f64) -> (Vec<Vec<usize>>, Vec<usize>) {
    let d = |a: &Candidate, b: &Candidate| f64::from(a.u - b.u).hypot(f64::from(a.v - b.v));
    let neighbours: Vec<Vec<usize>> = spots.iter().map(|s| spots.iter().enumerate().filter(|(_, o)| d(s, o) < reach).map(|(j, _)| j).collect()).collect();
    let mut chain: Vec<usize> = (0..spots.len()).collect();
    for a in 0..spots.len() {
        for b in 0..a {
            let (Some(sa), Some(sb)) = (spots.get(a), spots.get(b)) else { continue };
            let (ca, cb) = (chain.get(a).copied().unwrap_or(a), chain.get(b).copied().unwrap_or(b));
            if d(sa, sb) < reach && ca != cb {
                for c in chain.iter_mut() {
                    if *c == ca {
                        *c = cb;
                    }
                }
            }
        }
    }
    (neighbours, chain)
}

fn hard(e: &[f32]) -> bool {
    let v: Vec<f64> = e.iter().map(|x| f64::from(*x)).collect();
    median_f64(&v).is_some_and(|m| m >= f64::from(HARD_EDGE))
}

/// The median of the positive triangle scales (1 without any).
pub(super) fn front_of(scale: &[f32]) -> f32 {
    let pos: Vec<f64> = scale.iter().filter(|s| **s > 0.0).map(|s| f64::from(*s)).collect();
    median_f64(&pos).map_or(1.0, |m| m as f32)
}

/// 0..1: a spot carried onto the silhouette has background right next to it.
fn cover(rec: &FrameRecord, q: [f64; 2], r: f64, fh: f64) -> f64 {
    let g = (2.0 * r).max(0.015 * fh);
    let mut s = 0.0;
    for i in 0..5 {
        for j in 0..5 {
            let (dx, dy) = ((i as f64 / 2.0 - 1.0) * g, (j as f64 / 2.0 - 1.0) * g);
            s += f64::from(rec.skin_at(q[0] + dx, q[1] + dy));
        }
    }
    f64::from(smoothstep(0.35, 0.7, (s / 25.0) as f32))
}

/// Most frames whose points [`face_box`] collects: a longer clip is sampled evenly (all of every
/// frame's mesh would take about 480 MB at the longest clip), which the percentiles hardly notice.
pub(super) const FACE_BOX_FRAMES: usize = 2000;

/// The face crop the tracking works on: the 1st..99th percentile box of the mesh points (the middle
/// of the segmenter's square without a mesh), grown by 0.6 of its size on every side, even-sized.
fn face_box(records: &[Option<FrameRecord>], size: [usize; 2]) -> [usize; 4] {
    face_box_of(records, size, FACE_BOX_FRAMES)
}

/// [`face_box`] from at most `most` frames, evenly spaced (every frame of a clip that short).
pub(super) fn face_box_of(records: &[Option<FrameRecord>], size: [usize; 2], most: usize) -> [usize; 4] {
    let [w, h] = size;
    let n = records.len();
    let picked: Vec<usize> = if n <= most { (0..n).collect() } else { (0..most).map(|i| i.saturating_mul(n) / most.max(1)).collect() };
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for r in picked.iter().filter_map(|&i| records.get(i)).flatten() {
        match &r.mesh {
            Some(m) => {
                xs.extend(m.iter().map(|p| f64::from(p[0])));
                ys.extend(m.iter().map(|p| f64::from(p[1])));
            }
            None => {
                let [x0, y0, x1, y1] = r.roi.map(|v| v as f64);
                xs.extend([x0 + 0.3 * (x1 - x0), x0 + 0.7 * (x1 - x0)]);
                ys.extend([y0 + 0.25 * (y1 - y0), y0 + 0.65 * (y1 - y0)]);
            }
        }
    }
    let pct = |v: &mut Vec<f64>, q: f64| -> Option<f64> {
        v.retain(|x| x.is_finite());
        v.sort_by(f64::total_cmp);
        let pos = q * (v.len().checked_sub(1)?) as f64;
        let lo = pos.floor() as usize;
        let a = *v.get(lo)?;
        Some(a + (v.get(lo + 1).copied().unwrap_or(a) - a) * (pos - pos.floor()))
    };
    let (Some(lx), Some(hx), Some(ly), Some(hy)) = (pct(&mut xs, 0.01), pct(&mut xs, 0.99), pct(&mut ys, 0.01), pct(&mut ys, 0.99)) else {
        return [0, 0, w, h];
    };
    let (sx, sy) = ((hx - lx) * 0.6, (hy - ly) * 0.6);
    let x0 = (lx - sx).clamp(0.0, w as f64) as usize;
    let y0 = (ly - sy).clamp(0.0, h as f64) as usize;
    let x1 = ((hx + sx).min(w as f64).max(0.0) as usize).max(x0);
    let y1 = ((hy + sy).min(h as f64).max(0.0) as usize).max(y0);
    let (cw, ch) = ((x1 - x0) / 2 * 2, (y1 - y0) / 2 * 2);
    if cw < 2 || ch < 2 { [0, 0, w, h] } else { [x0, y0, x0 + cw, y0 + ch] }
}

/// The alpha rules of the module doc on one spot's raw places.
pub(super) fn final_alpha(row: &[Option<Place>], geo: &[f32], has: &[bool], ramp: usize) -> Vec<f64> {
    let n = row.len();
    let placed: Vec<bool> = row.iter().map(Option::is_some).collect();
    let hs = |i: usize| has.get(i).copied().unwrap_or(false);
    let mut away: Vec<bool> = (0..n).map(|i| hs(i) && geo.get(i).is_some_and(|g| *g < 0.5)).collect();
    // A mesh gap with away frames on both sides (the landmarker loses a turned-away face).
    let mut i = 0;
    while i < n {
        if hs(i) || placed.get(i).copied().unwrap_or(false) {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n && !hs(j) && !placed.get(j).copied().unwrap_or(false) {
            j += 1;
        }
        if i > 0 && j < n && away.get(i - 1).copied().unwrap_or(false) && away.get(j).copied().unwrap_or(false) {
            for a in away.iter_mut().take(j).skip(i) {
                *a = true;
            }
        }
        i = j;
    }
    let raw: Vec<f64> = row.iter().map(|p| p.map_or(0.0, |p| p[3])).collect();
    let len = ramp | 1;
    let pad = len / 2;
    let boxed = |x: &dyn Fn(usize) -> f64| -> Vec<f64> {
        (0..n).map(|i| (0..len).map(|d| x((i + d).saturating_sub(pad).min(n.saturating_sub(1)))).sum::<f64>() / len as f64).collect()
    };
    let seen = |i: usize| if away.get(i).copied().unwrap_or(false) { 0.0 } else { 1.0 };
    let rv = |i: usize| raw.get(i).copied().unwrap_or(0.0);
    let full = boxed(&rv);
    let num = boxed(&|i| rv(i) * seen(i));
    let den = boxed(&seen);
    let mut alpha: Vec<f64> = (0..n)
        .map(|i| {
            let (f, nu, de) = (full.get(i).copied().unwrap_or(0.0), num.get(i).copied().unwrap_or(0.0), den.get(i).copied().unwrap_or(0.0));
            let part = if de > 0.0 { nu / de.max(1e-6) } else { 0.0 };
            let a = if away.get(i).copied().unwrap_or(false) {
                rv(i)
            } else if de > 1.0 - 1e-4 {
                f
            } else {
                part
            };
            if placed.get(i).copied().unwrap_or(false) { a } else { 0.0 }
        })
        .collect();
    // Fade in and out around the frames where the spot is off (and not away).
    let gap: Vec<bool> = (0..n).map(|i| alpha.get(i).is_none_or(|a| *a <= 0.02) && !away.get(i).copied().unwrap_or(false)).collect();
    if gap.iter().any(|g| *g) {
        let mut dist = vec![usize::MAX; n];
        let mut last: Option<usize> = None;
        for i in 0..n {
            if gap.get(i).copied().unwrap_or(false) {
                last = Some(i);
            }
            if let (Some(l), Some(d)) = (last, dist.get_mut(i)) {
                *d = i - l;
            }
        }
        last = None;
        for i in (0..n).rev() {
            if gap.get(i).copied().unwrap_or(false) {
                last = Some(i);
            }
            if let (Some(l), Some(d)) = (last, dist.get_mut(i)) {
                *d = (*d).min(l - i);
            }
        }
        for (a, d) in alpha.iter_mut().zip(dist) {
            *a *= (d as f64 / ramp as f64).clamp(0.0, 1.0);
        }
    }
    alpha
}
