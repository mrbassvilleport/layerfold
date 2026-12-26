//! Spot healing, pass 3: the fit. The tracker's places (pass 2) are a first guess only. Here every
//! followed spot gets, once for the clip, the exact place of its mark in every frame, one shape,
//! and one decision: healed in every frame that sees it, or left alone in every frame (a patch
//! that shows, flickers, appears or disappears is worse than a mark left alone).
//!
//! Pixels are the frames' bytes (`round(clamp(v)·255)`); "Lab₈" is OpenCV's 8-bit Lab (`L·255/100`,
//! `a + 128`, `b + 128`, rounded), "L" alone the float L (0..100). Windows are `(2·half + 1)²`
//! crops centred on the pixel nearest a point (ties to even), the frame's edges repeated, as
//! OpenCV's `copyMakeBorder` of the whole frame gives them. Blurs are OpenCV's `GaussianBlur` of
//! float planes (`ksize = round(8σ + 1) | 1`, reflect-101), median blurs its `medianBlur` (edges
//! repeated), warps its `warpAffine` (bilinear on the 1/32 grid, outside 0).
//!
//! **The mark's look.** `markness(win, r)`: per pixel `hypot(max(bg.L − L, 0)/2.55, max(a −
//! bg.a, 0))` on Lab₈, `bg` the median blur of size `2·⌊max(2.2r, 4)⌋ + 1` (at most the window's),
//! blurred by σ 0.8. `likeness(win, r, skin, cap)`: the same for matching, blind to deep shadow and
//! dark hair: pixels with `L₈ < skin₀ − 30`, grown by a 3×3 square, weigh 0; `bg` is the weighted
//! Gaussian mean (σ = `max(2.2r, 4)/2`) of the others; the value is zeroed where the weights' blur
//! is ≤ 0.25, capped by `cap`, blurred by σ 0.8. `mark_mask(frame, x, y, r)`: on the window of half
//! `⌈1.6r + 3 + 3r + 6⌉`, the 8-connected parts of `markness > T_MARK` within `1.6r + 3` of the point
//! that reach within `r` of it.
//!
//! **A. The reference frame** (pass 0 over the frames). The candidates are the frames where the
//! track places the spot with alpha ≥ 0.99 and the frame has a mesh; of those with a radius of at
//! least 0.9 of their largest, the one where the mark at its tracked place is clearest (the
//! largest markness on its mask; the first of equals) is the reference. A spot without a candidate,
//! or with no mask there, is left alone ([`LeftAlone::NoMark`]). At the reference: the mark's own
//! centre `cref` (the mask's mean), the [`NEAR`] mesh points nearest it (they carry the patch), the
//! template's half `th = ⌈extent/2 + 4⌉`, the skin (`dark₂` the 2nd percentile of the mask's L₈,
//! and the medians of a₈, b₈ around it where `L₈ > dark₂ − 30`), `cap = 1.5 ×` the largest likeness
//! on the mask, and the template: the capped likeness in a window of half `th` around `cref`.
//!
//! The local change `lin` of the skin from the reference frame to frame k is the least-squares 2×2
//! of the [`NEAR`] points' centred mesh positions; without a mesh, the radius ratio times the
//! identity.
//!
//! **B. The exact place** (pass 1 over the frames). `match`: the template warped by `lin` (to a
//! square of half `s = ⌈th·max(1, ‖lin‖∞)⌉ | 1`) against the likeness of frame k around a centre
//! (normalised cross-correlation), within `search` pixels and within the leash `1.5r + 4` of
//! `home` (the track plus the offset where the mark was last seen surely), the score lowered by
//! `0.25·(d/leash)²` for the distance `d` from the centre (of two places that look alike the nearer
//! wins), refined by a parabola through the peak's neighbours. `follow(k, before)`: a mark seen
//! surely (score ≥ [`FIT_MIN`]) in the neighbour frame is searched at the guess (track + offset,
//! [`SEARCH`] px) and where Lucas–Kanade carries it from there (one point, 21 px window, 3
//! levels, back within 1 px and within the leash; 3 px); a score of [`FIT_LOW`] is enough there
//! (but marks the frame as weak), else a [`WIDE`] search at the guess needs [`FIT_MIN`]. Without a
//! sure neighbour (lost, or after a gap) it is searched anywhere the leash allows and needs
//! [`FIT_NEW`], never where the track's alpha is below a half. Forwards over the clip the offset
//! follows the found places; a frame without one drifts the offset back towards the last sure one
//! (0.7 a frame). A mark just found anew is also followed backwards through up to [`RING`] earlier
//! frames that were not sure, until it is lost or weak. A fast turn back from the profile can also put the
//! template on the shade of the contour, with a score that passes for sure, until the mark stands clear again.
//! So a large mark found clearly (score ≥ [`FIT_CLEAR`]) is followed backwards once more, through every frame
//! since the last time this was done (at most [`RING`]), sure ones and weak ones, and these places replace
//! the others; where it is lost, or [`STRAY`] radii from its track, three frames lead over to the old places.
//!
//! **C. The shape.** Every frame where the track has alpha ≥ 0.99, a radius of at least 0.9 of the
//! reference's and a mesh votes its `mark_mask` at its exact place, carried back to the reference
//! frame by `lin`, on a square of half `⌈1.6r + 11⌉`; pixels with [`VOTE`] of the votes are the
//! shape (the reference's own mask when none are), grown by a disc of [`GROW`] and closed by a 5×5
//! ellipse. An empty shape is [`LeftAlone::NoMark`]. Then the offsets are smoothed: half the median
//! of the frame and its two neighbours, half its own. The grain comes from the direction (of 12, by
//! 30°) where the shape moved by its extent + 5 px covers the least markness at the reference
//! frame; `darkest` is the 2nd percentile of the reference's L on the shape. A frame is good when
//! its score is ≥ [`FIT_MIN`] or it was weak; `conf` is 1 within [`HOLD`] frames of a good one and
//! fades out over [`FADE`] more. A mark whose shape has a radius of [`WIDE_MIN`] or more is stored
//! with its whole hole and its donor instead (see `donor`), which pass 1 looks for on frames where
//! the mark is seen; the decision below still goes by the shape.
//!
//! **D. One decision.** `astray` is the largest smoothed offset, the tether `3r + 10`; with five
//! spots or more, offsets are taken against their per-frame median over the spots (a fast move
//! slides every track the same way) and the tether is `3r + 6`. Per frame the amount is
//! `smoothstep(0.12, 0.3, |det lin|)·smoothstep(0, 0.05, alpha)·smoothstep(0, 1, conf)`, and the
//! clearance the least distance of the warped shape's pixels (> 0.25) from what the frame's skin
//! plane does not call skin (a 5×5 chamfer distance on its cells, ≤ 0.5 not skin, times the cell
//! size; no record: 0). A mark that is next to an edge (clearance < [`WHOLE`]) in fewer than
//! [`WHOLE_FRAMES`] frames keeps its amount there in the good ones only.
//! A spot further astray than the tether is [`LeftAlone::Lost`]; one whose patch is next to an edge
//! in [`WHOLE_FRAMES`] frames or more, good or not, is [`LeftAlone::Edge`] (at a contour the mark is
//! blurred and foreshortened and rarely good: counting good frames only let such a spot through,
//! seen for a few frames at the contour and patched from the next one on); either has no amount in
//! any frame. Every other spot is healed in every frame with an amount.
//!
//! A large mark (one with a hole and a donor) is healed through the whole turn of the head, in profile too: a
//! big pimple that comes back at the contour is seen at once, and its fill keeps to the skin there by itself
//! (see `wide`). Its amount is `smoothstep(0.05, 0.2, alpha)`, whether the mark is recognised or not (in
//! profile it never is), a dip of alpha of a few frames left out. Before the first and after the last frame
//! whose place a chain of matches joins to a clear one, it is healed at the face's contour only. Its local
//! change is no thinner than [`STAND`], and only what lies over the face (the record's `cover`: hair,
//! glasses) counts as an edge: the patch gives way to it ([`eased`]). In a fast turn the mesh slides over the
//! skin, by several radii of the mark: where a large mark is found it is not lost, however far its track is.
//! Where its look is not clear, its redness says where it is and how large the hole has to be (`seen`).
//!
//! # Order of work
//!
//! Frames come in order, twice, after the tracker ([`Fitter::add`]): pass 0 keeps per spot the
//! best reference window so far; pass 1 follows the marks forwards with a ring of recent frames for
//! the way back, cut to one fixed box (every tracked place of the clip grown by what the windows
//! need) and bounded by [`RING_BYTES`] (at least 2 frames, at most the current one and [`RING`]
//! before it). A frame leaving the ring is final and votes for the shape; at the end the rest vote.
//! Then, without frames, [`Fitter::finish`] does the rest. Spots are worked in parallel, each on its
//! own: the result does not depend on the thread count.

use std::collections::VecDeque;

use effectcraft_track::klt::{GrayPyramid, LkOpts, track};
use effectcraft_track::plane::Plane as TPlane;
use rayon::prelude::*;

use super::super::reflect101;
use super::donor::{Cut, Donors, LOOKS, Place, WIDE_MIN, hole_of, radius};
use super::heal::{HealTracks, LeftAlone, MAX_HALF, SpotFit};
use super::seen::{Reach, Seen, covering};
use super::wide::Wide;
use super::{FrameRecord, ellipse, gray_u8, lab, median_f64, percentile};

/// Mesh points that carry a spot's patch: enough that one point's jitter does not tip the 2×2.
pub const NEAR: usize = 14;
/// Pixels the voted shape is grown by: the mark's soft rim is lighter than the vote's threshold.
pub const GROW: usize = 2;
/// Lab units darker or redder than the skin around that count as the mark.
pub const T_MARK: f32 = 2.5;
/// Share of the voting frames a shape pixel needs.
pub const VOTE: f32 = 0.3;
/// Pixels the mark may move against the guess between two frames.
pub const SEARCH: usize = 4;
/// Match score of a sure frame.
pub const FIT_MIN: f64 = 0.45;
/// Enough right next to a sure frame (a blur, a turn).
pub const FIT_LOW: f64 = 0.3;
/// Needed to find a lost mark anew: anything weaker is as likely another mark.
pub const FIT_NEW: f64 = 0.55;
/// Pixels searched next to a sure frame when the narrow search found nothing.
pub const WIDE: usize = 9;
/// Match score that leaves no doubt about the place.
pub const FIT_CLEAR: f64 = 0.75;
/// How much clearer than what is followed a large mark has to be at its track's own place to be taken instead.
const FIT_OTHER: f64 = 0.1;
/// Frames on either side among which a large mark's place is seen (see [`Spot::turned`]).
const DIP: usize = 9;
/// Radii a large mark may be from its track on the way back, where it is not clear.
const STRAY: f64 = 2.5;
/// Frames a mark just found is followed back through.
pub const RING: usize = 30;
/// Frames a patch stays whole past the last good one, and frames it fades over.
pub const HOLD: usize = 1;
pub const FADE: usize = 4;
/// Pixels: a mark whose patch comes this near what is not skin ...
pub const WHOLE: f32 = 12.0;
/// ... in this many frames is healed in no frame (hair flying past in a blur is no edge).
pub const WHOLE_FRAMES: usize = 3;
/// Pixels from an edge at which a large mark's patch is whole again (at [`WHOLE`] there is none: nearer
/// it bites into the hair or the contour), and the frames it takes to come or go.
pub const FREE: f32 = 18.0;
pub const EASE: usize = 6;
/// Largest row sum of the skin's local change a frame may have (see [`wild`]).
const MAX_LIN: f64 = 4.0;
/// Bytes of recent frames (their boxes) kept for the way back.
pub const RING_BYTES: usize = 256 << 20;
/// The tracker's smallest structure eigenvalue (see `track`).
const MIN_EIGEN: f64 = 0.1;

// ------------------------------------------------------------------ planes

/// A row-major plane.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Grid<T> {
    pub(super) w: usize,
    pub(super) h: usize,
    pub(super) d: Vec<T>,
}

impl<T: Copy + Default> Grid<T> {
    pub(super) fn new(w: usize, h: usize) -> Grid<T> {
        Grid { w, h, d: vec![T::default(); w * h] }
    }
    pub(super) fn at(&self, x: usize, y: usize) -> T {
        self.d.get(y * self.w + x).copied().unwrap_or_default()
    }
    /// Edges repeated.
    fn rep(&self, x: isize, y: isize) -> T {
        if self.w == 0 || self.h == 0 {
            return T::default();
        }
        self.at(x.clamp(0, self.w as isize - 1) as usize, y.clamp(0, self.h as isize - 1) as usize)
    }
    pub(super) fn set(&mut self, x: usize, y: usize, v: T) {
        if let Some(p) = self.d.get_mut(y * self.w + x) {
            *p = v;
        }
    }
    fn map<U: Copy + Default>(&self, f: impl Fn(T) -> U) -> Grid<U> {
        Grid { w: self.w, h: self.h, d: self.d.iter().map(|v| f(*v)).collect() }
    }
}

/// The origin of the window of half `half` at `(x, y)` on a `w × h` plane (OpenCV's slicing of the
/// plane padded by `half`); `None` where the slice would come out short.
fn window_origin(w: usize, h: usize, x: f64, y: f64, half: usize) -> Option<[isize; 2]> {
    let hf = isize::try_from(half).ok()?;
    let o = |c: f64, n: usize| -> Option<isize> {
        let c = c.round_ties_even();
        if c.is_nan() || c.abs() >= 1e12 || n == 0 {
            return None;
        }
        let a = (c as isize).clamp(0, n as isize + hf - 1);
        (a < n as isize).then_some(a - hf)
    };
    Some([o(x, w)?, o(y, h)?])
}

/// The window of half `half` at `(x, y)` of a plane, and its origin.
fn window<T: Copy + Default>(g: &Grid<T>, x: f64, y: f64, half: usize) -> Option<(Grid<T>, [isize; 2])> {
    let o = window_origin(g.w, g.h, x, y, half)?;
    let side = 2 * half + 1;
    let d = (0..side * side).map(|i| g.rep(o[0] + (i % side) as isize, o[1] + (i / side) as isize)).collect();
    Some((Grid { w: side, h: side, d }, o))
}

/// A box of a frame, addressed in frame pixels: reads repeat the frame's edges, as the whole
/// frame's windows do (and the box's own edges, which the box is cut wide enough never to need).
#[derive(Clone, Debug, Default)]
pub(super) struct Part {
    pub(super) x0: usize,
    pub(super) y0: usize,
    pub(super) w: usize,
    pub(super) h: usize,
    fw: usize,
    fh: usize,
    lab: Vec<[u8; 3]>,
    pub(super) gray: Vec<u8>,
    /// Float L, only where asked for.
    l: Vec<f32>,
}

fn byte(v: f32) -> u8 {
    (if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 } * 255.0).round() as u8
}

/// OpenCV's fixed-point tables of its 8-bit Lab (`RGB2Lab_b`): the sRGB curve on bytes (3
/// fraction bits), the matrix (12 bits, white point divided in) and the cube root (15 bits).
struct Lab8 {
    gamma: [i64; 256],
    m: [[i64; 3]; 3],
    cbrt: Vec<i64>,
}

fn lab8_tables() -> &'static Lab8 {
    static T: std::sync::OnceLock<Lab8> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let gamma = std::array::from_fn(|i| {
            let x = i as f64 / 255.0;
            let g = if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) };
            (255.0 * 8.0 * g).round_ties_even() as i64
        });
        let xyz: [[f64; 3]; 3] = [[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]];
        let white: [f64; 3] = [0.950456, 1.0, 1.088754];
        let m = std::array::from_fn(|i| std::array::from_fn(|j| (4096.0 * xyz[i][j] / white[i]).round_ties_even() as i64));
        let cbrt = (0..3072)
            .map(|i| {
                let x = i as f64 / (255.0 * 8.0);
                let v = if x < 216.0 / 24389.0 { x * (841.0 / 108.0) + 16.0 / 116.0 } else { x.cbrt() };
                (32768.0 * v).round_ties_even() as i64
            })
            .collect();
        Lab8 { gamma, m, cbrt }
    })
}

/// OpenCV's 8-bit Lab of RGB bytes (bit for bit), and the float L.
pub(super) fn lab8(c: [u8; 3]) -> ([u8; 3], f32) {
    (lab8_only(c), lab(&c.map(|v| f32::from(v) / 255.0))[0])
}

/// OpenCV's 8-bit Lab of RGB bytes (bit for bit).
pub(super) fn lab8_only(c: [u8; 3]) -> [u8; 3] {
    let t = lab8_tables();
    let rgb = c.map(|v| t.gamma[usize::from(v)]);
    let f = |row: &[i64; 3]| {
        let i = (row[0] * rgb[0] + row[1] * rgb[1] + row[2] * rgb[2] + (1 << 11)) >> 12;
        t.cbrt.get(i.clamp(0, 3071) as usize).copied().unwrap_or(0)
    };
    let (fx, fy, fz) = (f(&t.m[0]), f(&t.m[1]), f(&t.m[2]));
    let d = |v: i64| ((v + (1 << 14)) >> 15).clamp(0, 255) as u8;
    let l = d(((116 * 255 + 50) / 100) * fy - (16 * 255 * 32768 + 50) / 100);
    let a = d(500 * (fx - fy) + 128 * 32768);
    let b = d(200 * (fy - fz) + 128 * 32768);
    [l, a, b]
}

impl Part {
    /// The box `[x0, y0, x1, y1)` (clipped to the frame) of a `fw × fh` frame; `None` when empty.
    fn cut(rgb: &[[f32; 3]], fw: usize, fh: usize, b: [isize; 4], with_l: bool) -> Option<Part> {
        Part::cut_with(|x, y| rgb.get(y * fw + x).copied().unwrap_or([0.0; 3]).map(byte), fw, fh, b, with_l)
    }

    /// [`cut`](Self::cut) of a frame given by its pixels' sRGB bytes.
    pub(super) fn cut_with(rgb: impl Fn(usize, usize) -> [u8; 3] + Sync, fw: usize, fh: usize, b: [isize; 4], with_l: bool) -> Option<Part> {
        let x0 = b[0].clamp(0, fw as isize) as usize;
        let y0 = b[1].clamp(0, fh as isize) as usize;
        let x1 = b[2].clamp(0, fw as isize) as usize;
        let y1 = b[3].clamp(0, fh as isize) as usize;
        let (w, h) = (x1.checked_sub(x0)?, y1.checked_sub(y0)?);
        if w == 0 || h == 0 {
            return None;
        }
        let px: Vec<([u8; 3], f32, u8)> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let c = rgb(x0 + i % w, y0 + i / w);
                let (lb, l) = lab8(c);
                (lb, l, gray_u8(&c) as u8)
            })
            .collect();
        let l = if with_l { px.iter().map(|p| p.1).collect() } else { Vec::new() };
        Some(Part { x0, y0, w, h, fw, fh, lab: px.iter().map(|p| p.0).collect(), gray: px.iter().map(|p| p.2).collect(), l })
    }

    fn bytes(&self) -> usize {
        self.lab.len() * 3 + self.gray.len() + self.l.len() * 4
    }

    fn idx(&self, x: isize, y: isize) -> usize {
        let cx = x.clamp(0, self.fw as isize - 1).clamp(self.x0 as isize, (self.x0 + self.w) as isize - 1) as usize - self.x0;
        let cy = y.clamp(0, self.fh as isize - 1).clamp(self.y0 as isize, (self.y0 + self.h) as isize - 1) as usize - self.y0;
        cy * self.w + cx
    }

    fn sub<T: Copy + Default>(&self, src: &[T], x: f64, y: f64, half: usize) -> Option<(Grid<T>, [isize; 2])> {
        let o = window_origin(self.fw, self.fh, x, y, half)?;
        let side = 2 * half + 1;
        let d = (0..side * side).map(|i| src.get(self.idx(o[0] + (i % side) as isize, o[1] + (i / side) as isize)).copied().unwrap_or_default()).collect();
        Some((Grid { w: side, h: side, d }, o))
    }

    pub(super) fn lab_window(&self, x: f64, y: f64, half: usize) -> Option<(Grid<[u8; 3]>, [isize; 2])> {
        self.sub(&self.lab, x, y, half)
    }

    fn pyramid(&self) -> GrayPyramid {
        let base = TPlane { w: self.w, h: self.h, ch: 1, data: self.gray.iter().map(|v| f32::from(*v)).collect() };
        GrayPyramid::from_plane(base, [0.0, 0.0], 1.0, 3)
    }
}

// ------------------------------------------------------------------ OpenCV's filters

pub(super) fn cv_kernel(sigma: f64) -> Vec<f32> {
    let n = (((sigma * 8.0 + 1.0).round_ties_even() as usize) | 1).min(1001);
    let c = (n - 1) as f64 / 2.0;
    let s2 = -0.5 / (sigma * sigma);
    let k: Vec<f64> = (0..n).map(|i| ((i as f64 - c).powi(2) * s2).exp()).collect();
    let sum: f64 = k.iter().sum();
    k.iter().map(|v| (v / sum) as f32).collect()
}

/// OpenCV's `GaussianBlur` of a float plane, reflect-101 borders.
pub(super) fn blur(src: &Grid<f32>, sigma: f64) -> Grid<f32> {
    let (w, h) = (src.w, src.h);
    if w == 0 || h == 0 || !(sigma.is_finite() && sigma > 0.0) {
        return src.clone();
    }
    let k = cv_kernel(sigma);
    let r = (k.len() / 2) as isize;
    let mut tmp = Grid::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut s = 0f32;
            for (t, kt) in k.iter().enumerate() {
                s += kt * src.at(reflect101(x as isize + t as isize - r, w), y);
            }
            tmp.set(x, y, s);
        }
    }
    let mut out = Grid::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut s = 0f32;
            for (t, kt) in k.iter().enumerate() {
                s += kt * tmp.at(x, reflect101(y as isize + t as isize - r, h));
            }
            out.set(x, y, s);
        }
    }
    out
}

/// OpenCV's `medianBlur` (size `k`, edges repeated) of channel `c` of a Lab₈ window.
fn median_blur(win: &Grid<[u8; 3]>, c: usize, k: usize) -> Grid<u8> {
    let (w, h) = (win.w, win.h);
    let mut out = Grid::new(w, h);
    let r = (k / 2) as isize;
    let rank = (k * k / 2) as u32;
    let v = |x: isize, y: isize| usize::from(win.rep(x, y).get(c).copied().unwrap_or(0));
    for y in 0..h as isize {
        let mut hist = [0u32; 256];
        for dy in -r..=r {
            for dx in -r..=r {
                if let Some(b) = hist.get_mut(v(dx, y + dy)) {
                    *b += 1;
                }
            }
        }
        for x in 0..w as isize {
            if x > 0 {
                for dy in -r..=r {
                    if let Some(b) = hist.get_mut(v(x - r - 1, y + dy)) {
                        *b -= 1;
                    }
                    if let Some(b) = hist.get_mut(v(x + r, y + dy)) {
                        *b += 1;
                    }
                }
            }
            let mut acc = 0u32;
            let mut m = 0u8;
            for (i, n) in hist.iter().enumerate() {
                acc += n;
                if acc > rank {
                    m = i as u8;
                    break;
                }
            }
            out.set(x as usize, y as usize, m);
        }
    }
    out
}

/// Binary dilation (`grow`) or erosion by the rows `-R..=R` of an element of half widths `half`;
/// outside the plane takes no part in a dilation and counts as set in an erosion (OpenCV's).
pub(super) fn morph(m: &Grid<bool>, half: &[usize], grow: bool) -> Grid<bool> {
    let r = (half.len() / 2) as isize;
    let mut out = Grid::new(m.w, m.h);
    for y in 0..m.h as isize {
        for x in 0..m.w as isize {
            let mut hit = !grow;
            'el: for (d, hw) in half.iter().enumerate() {
                let yy = y + d as isize - r;
                for xx in x - *hw as isize..=x + *hw as isize {
                    let inside = xx >= 0 && yy >= 0 && (xx as usize) < m.w && (yy as usize) < m.h;
                    let v = if inside { m.at(xx as usize, yy as usize) } else { !grow };
                    if grow && v {
                        hit = true;
                        break 'el;
                    }
                    if !grow && !v {
                        hit = false;
                        break 'el;
                    }
                }
            }
            out.set(x as usize, y as usize, hit);
        }
    }
    out
}

/// OpenCV's `warpAffine` (bilinear, outside 0) of `src` at the destination pixels `rect`
/// (`[x0, y0, x1, y1)`): `m` maps destination to source pixels when `inverse`, source to
/// destination otherwise. Positions on its 1/32 grid through its 10-bit fixed point.
pub(super) fn warp(src: &Grid<f32>, m: [[f64; 3]; 2], rect: [usize; 4], inverse: bool) -> Grid<f32> {
    let m = if inverse {
        m
    } else {
        let [[a, b, c], [d, e, f]] = m;
        let det = a * e - b * d;
        let det = if det != 0.0 { 1.0 / det } else { 0.0 };
        let (a2, b2, d2, e2) = (e * det, -b * det, -d * det, a * det);
        [[a2, b2, -a2 * c - b2 * f], [d2, e2, -d2 * c - e2 * f]]
    };
    let fix = |v: f64| -> i64 { if v.is_finite() { v.round_ties_even().clamp(-1e15, 1e15) as i64 } else { 0 } };
    let (w, h) = (rect[2].saturating_sub(rect[0]), rect[3].saturating_sub(rect[1]));
    let mut out = Grid::new(w, h);
    for j in 0..h {
        let y = (rect[1] + j) as f64;
        let (rx, ry) = (fix((m[0][1] * y + m[0][2]) * 1024.0) + 16, fix((m[1][1] * y + m[1][2]) * 1024.0) + 16);
        for i in 0..w {
            let x = (rect[0] + i) as f64;
            let sx = (rx + fix(m[0][0] * x * 1024.0)) >> 5;
            let sy = (ry + fix(m[1][0] * x * 1024.0)) >> 5;
            let (ix, iy) = (sx >> 5, sy >> 5);
            let (fx, fy) = ((sx & 31) as f32 / 32.0, (sy & 31) as f32 / 32.0);
            let g = |x: i64, y: i64| if x >= 0 && y >= 0 && (x as usize) < src.w && (y as usize) < src.h { src.at(x as usize, y as usize) } else { 0.0 };
            let v =
                g(ix, iy) * ((1.0 - fx) * (1.0 - fy)) + g(ix + 1, iy) * (fx * (1.0 - fy)) + g(ix, iy + 1) * ((1.0 - fx) * fy) + g(ix + 1, iy + 1) * (fx * fy);
            out.set(i, j, v);
        }
    }
    out
}

/// OpenCV's `matchTemplate` with `TM_CCOEFF_NORMED` (its clamping of a vanishing denominator
/// included).
fn ccoeff_normed(img: &Grid<f32>, t: &Grid<f32>) -> Grid<f32> {
    let (rw, rh) = (img.w.saturating_sub(t.w) + 1, img.h.saturating_sub(t.h) + 1);
    let n = (t.w * t.h) as f64;
    let tm = t.d.iter().map(|v| f64::from(*v)).sum::<f64>() / n;
    let tc: Vec<f64> = t.d.iter().map(|v| f64::from(*v) - tm).collect();
    let tn = tc.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut out = Grid::new(rw, rh);
    for y in 0..rh {
        for x in 0..rw {
            let (mut num, mut s, mut s2) = (0f64, 0f64, 0f64);
            for ty in 0..t.h {
                for tx in 0..t.w {
                    let v = f64::from(img.at(x + tx, y + ty));
                    num += tc.get(ty * t.w + tx).copied().unwrap_or(0.0) * v;
                    s += v;
                    s2 += v * v;
                }
            }
            let den = (s2 - s * s / n).max(0.0).sqrt() * tn;
            let r = if num.abs() < den {
                num / den
            } else if num.abs() < den * 1.125 {
                num.signum()
            } else {
                0.0
            };
            out.set(x, y, r as f32);
        }
    }
    out
}

/// OpenCV's 5×5 chamfer `distanceTransform` (`DIST_L2`, mask 5: 1, 1.4, 2.1969 in 1/65536) of
/// `set`: per pixel the distance to the nearest unset one (outside the plane is never nearest).
fn chamfer(set: &[bool], w: usize, h: usize) -> Vec<f32> {
    const FAR: i64 = i64::MAX / 4;
    let fix = |v: f64| (v * 65536.0).round_ties_even() as i64;
    let (a, b, c) = (fix(1.0), fix(1.4), fix(2.1969));
    let (pw, ph) = (w + 4, h + 4);
    let mut t = vec![FAR; pw * ph];
    let at = |t: &[i64], x: usize, y: usize| t.get(y * pw + x).copied().unwrap_or(FAR);
    let fwd = [(-1isize, -2isize, c), (1, -2, c), (-2, -1, c), (-1, -1, b), (0, -1, a), (1, -1, b), (2, -1, c), (-1, 0, a)];
    for y in 0..h {
        for x in 0..w {
            let (px, py) = (x + 2, y + 2);
            let v = if set.get(y * w + x).copied().unwrap_or(false) {
                fwd.iter().map(|&(dx, dy, d)| at(&t, (px as isize + dx) as usize, (py as isize + dy) as usize) + d).min().unwrap_or(FAR).min(FAR)
            } else {
                0
            };
            if let Some(p) = t.get_mut(py * pw + px) {
                *p = v;
            }
        }
    }
    let mut out = vec![0f32; w * h];
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let (px, py) = (x + 2, y + 2);
            let mut v = at(&t, px, py);
            for &(dx, dy, d) in &fwd {
                v = v.min(at(&t, (px as isize - dx) as usize, (py as isize - dy) as usize) + d);
            }
            if let Some(p) = t.get_mut(py * pw + px) {
                *p = v;
            }
            if let Some(o) = out.get_mut(y * w + x) {
                *o = (v.min(FAR) as f64 / 65536.0) as f32;
            }
        }
    }
    out
}

pub(super) fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ------------------------------------------------------------------ the mark's look

/// See the module doc.
pub(super) fn markness(win: &Grid<[u8; 3]>, r: f64) -> Grid<f32> {
    let k = 2 * ((2.2 * r).max(4.0) as usize) + 1;
    let k = k.min((2 * (win.w.min(win.h) / 2)).saturating_sub(1)).max(1);
    let (bl, ba) = (median_blur(win, 0, k), median_blur(win, 1, k));
    let mut e = Grid::new(win.w, win.h);
    for (i, (o, c)) in e.d.iter_mut().zip(&win.d).enumerate() {
        let (gl, ga) = (f32::from(bl.d.get(i).copied().unwrap_or(0)), f32::from(ba.d.get(i).copied().unwrap_or(0)));
        let dl = (gl - f32::from(c[0])).max(0.0) / 2.55;
        let da = (f32::from(c[1]) - ga).max(0.0);
        *o = dl.hypot(da);
    }
    blur(&e, 0.8)
}

/// See the module doc. `skin`: (`dark₂`, a₈, b₈).
fn likeness(win: &Grid<[u8; 3]>, r: f64, skin: [f32; 3], cap: Option<f32>) -> Grid<f32> {
    let dark = win.map(|c| f32::from(c[0]) < skin[0] - 30.0);
    let off = morph(&dark, &[1, 1, 1], true);
    let w = off.map(|o| if o { 0.0f32 } else { 1.0 });
    let sig = (2.2 * r).max(4.0) / 2.0;
    let sup = blur(&w, sig);
    let ch = |c: usize| {
        let g = Grid { w: win.w, h: win.h, d: win.d.iter().zip(&w.d).map(|(p, wv)| f32::from(p.get(c).copied().unwrap_or(0)) * wv).collect() };
        blur(&g, sig)
    };
    let (bl, ba) = (ch(0), ch(1));
    let mut e = Grid::new(win.w, win.h);
    for (i, o) in e.d.iter_mut().enumerate() {
        let su = sup.d.get(i).copied().unwrap_or(0.0);
        let c = win.d.get(i).copied().unwrap_or_default();
        let wv = w.d.get(i).copied().unwrap_or(0.0);
        let den = su.max(1e-3);
        let dl = (bl.d.get(i).copied().unwrap_or(0.0) / den - f32::from(c[0])).max(0.0) / 2.55;
        let da = (f32::from(c[1]) - ba.d.get(i).copied().unwrap_or(0.0) / den).max(0.0);
        let v = dl.hypot(da) * wv * if su > 0.25 { 1.0 } else { 0.0 };
        *o = cap.map_or(v, |c| v.min(c));
    }
    blur(&e, 0.8)
}

/// A mark's mask in its window, the window's origin, its markness, and the window itself.
struct Mask {
    keep: Grid<bool>,
    o: [isize; 2],
    e: Grid<f32>,
    win: Grid<[u8; 3]>,
}

pub(super) fn mark_half(r: f64) -> usize {
    (1.6 * r + 3.0 + 3.0 * r + 6.0).ceil().max(0.0) as usize
}

/// See the module doc.
fn mark_mask(part: &Part, x: f64, y: f64, r: f64) -> Option<Mask> {
    let reach = 1.6 * r + 3.0;
    let half = mark_half(r);
    let (win, o) = part.lab_window(x, y, half)?;
    let e = markness(&win, r);
    let side = 2 * half + 1;
    let d: Vec<f32> = (0..side * side).map(|i| ((i % side) as f32 + o[0] as f32 - x as f32).hypot((i / side) as f32 + o[1] as f32 - y as f32)).collect();
    let on: Vec<bool> = e.d.iter().zip(&d).map(|(v, dv)| *v > T_MARK && *dv <= reach as f32).collect();
    let mut keep = Grid::new(side, side);
    let mut stack: Vec<usize> = (0..side * side).filter(|&i| on.get(i).copied().unwrap_or(false) && d.get(i).is_some_and(|v| *v <= r as f32)).collect();
    for &i in &stack {
        if let Some(k) = keep.d.get_mut(i) {
            *k = true;
        }
    }
    while let Some(i) = stack.pop() {
        let (x, y) = ((i % side) as isize, (i / side) as isize);
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (xx, yy) = (x + dx, y + dy);
                if xx < 0 || yy < 0 || xx as usize >= side || yy as usize >= side {
                    continue;
                }
                let j = yy as usize * side + xx as usize;
                if on.get(j).copied().unwrap_or(false)
                    && let Some(k) = keep.d.get_mut(j)
                    && !*k
                {
                    *k = true;
                    stack.push(j);
                }
            }
        }
    }
    Some(Mask { keep, o, e, win })
}

/// The largest markness on a mask (0 without one).
fn clearness(m: Option<&Mask>) -> f32 {
    m.map_or(0.0, |m| m.keep.d.iter().zip(&m.e.d).filter(|(k, _)| **k).map(|(_, v)| *v).fold(0.0, f32::max))
}

/// The least-squares 2×2 carrying the centred points `a` onto `b`.
pub(super) fn affine(a: &[[f64; 2]], b: &[[f64; 2]]) -> Option<[[f64; 2]; 2]> {
    let n = a.len() as f64;
    if a.is_empty() || a.len() != b.len() {
        return None;
    }
    let mean = |p: &[[f64; 2]]| p.iter().fold([0.0, 0.0], |s, q| [s[0] + q[0] / n, s[1] + q[1] / n]);
    let (ma, mb) = (mean(a), mean(b));
    let (mut s, mut t) = ([[0f64; 2]; 2], [[0f64; 2]; 2]);
    for (p, q) in a.iter().zip(b) {
        let (p, q) = ([p[0] - ma[0], p[1] - ma[1]], [q[0] - mb[0], q[1] - mb[1]]);
        for i in 0..2 {
            for j in 0..2 {
                s[i][j] += p[i] * p[j];
                t[i][j] += p[i] * q[j];
            }
        }
    }
    let det = s[0][0] * s[1][1] - s[0][1] * s[1][0];
    if det.is_nan() || det.abs() <= 1e-12 {
        return None;
    }
    let inv = [[s[1][1] / det, -s[0][1] / det], [-s[1][0] / det, s[0][0] / det]];
    // X = S⁻¹·T solves A·X ≈ B; the change of a column vector is Xᵀ.
    let x = |i: usize, j: usize| inv[i][0] * t[0][j] + inv[i][1] * t[1][j];
    let m = [[x(0, 0), x(1, 0)], [x(0, 1), x(1, 1)]];
    m.iter().flatten().all(|v| v.is_finite()).then_some(m)
}

/// A local change no face makes between two frames of a clip (the reference is among the frames
/// where the mark is largest, so a real one stays near 1): a mesh gone wrong. Such a frame is
/// treated as one that does not show the mark; matching through it would also cost a search over
/// a template enlarged that many times.
pub(super) fn wild(m: &[[f64; 2]; 2]) -> bool {
    (m[0][0].abs() + m[0][1].abs()).max(m[1][0].abs() + m[1][1].abs()) > MAX_LIN
}

/// How far a large mark's patch is squeezed at most: the skin turned away is thin, the pimple on it stands out.
pub(super) const STAND: f64 = 0.5;

/// The skin's local change with its shorter axis at least `least` of the longer.
pub(super) fn stood(m: &[[f64; 2]; 2], least: f64) -> [[f64; 2]; 2] {
    let [[a, b], [c, d]] = *m;
    // The longer axis: the direction `v` of the reference stretched most, to `u` times its length.
    let t = 0.5 * (2.0 * (a * b + c * d)).atan2(a * a + c * c - b * b - d * d);
    let (v, w) = ([t.cos(), t.sin()], [-t.sin(), t.cos()]);
    let (u, q) = (mul(m, v), mul(m, w));
    let (long, short) = (u[0].hypot(u[1]), q[0].hypot(q[1]));
    if !(long > 0.0 && short < least * long) {
        return *m;
    }
    let side = if det(m) < 0.0 { -least } else { least };
    let q = [-u[1] * side, u[0] * side];
    [[u[0] * v[0] + q[0] * w[0], u[0] * v[1] + q[0] * w[1]], [u[1] * v[0] + q[1] * w[0], u[1] * v[1] + q[1] * w[1]]]
}

pub(super) fn det(m: &[[f64; 2]; 2]) -> f64 {
    m[0][0] * m[1][1] - m[0][1] * m[1][0]
}

pub(super) fn mul(m: &[[f64; 2]; 2], v: [f64; 2]) -> [f64; 2] {
    [m[0][0] * v[0] + m[0][1] * v[1], m[1][0] * v[0] + m[1][1] * v[1]]
}

// ------------------------------------------------------------------ one spot

/// The look of a spot's mark at its reference frame (section A).
struct Reference {
    best: usize,
    at: [f64; 4],
    /// The reference frame around the mark (wide enough for the grain's window).
    part: Part,
    keep: Grid<bool>,
    o: [isize; 2],
    cref: [f64; 2],
    idx: Vec<usize>,
    th: usize,
    skin: [f32; 3],
    cap: f32,
    tmpl: Grid<f32>,
    tsub: [f64; 2],
    /// The shape's half side.
    half: usize,
    /// A large mark by its redness (see `seen`).
    seen: Option<Seen>,
}

impl Reference {
    /// The mark's mask on the shape's square, before growing.
    fn own_shape(&self) -> Grid<bool> {
        let (half, side) = (self.half as f64, 2 * self.half + 1);
        let m = [[1.0, 0.0, self.cref[0] - self.o[0] as f64 - half], [0.0, 1.0, self.cref[1] - self.o[1] as f64 - half]];
        let keep = self.keep.map(|k| if k { 1.0f32 } else { 0.0 });
        warp(&keep, m, [0, 0, side, side], true).map(|v| v > 0.5)
    }
}

/// The shape's half side for a reference radius.
pub(super) fn shape_half(r: f64) -> usize {
    (1.6 * r + 3.0 + 8.0).ceil().max(0.0) as usize
}

/// How far around a tracked place of radius `r` the reference frame is kept.
pub(super) fn reference_reach(r: f64) -> usize {
    let hs = shape_half(r);
    mark_half(r).max(3 * hs + 7 + (1.6 * r + 3.0).ceil() as usize + 2)
}

/// What the reference frame's mask gives (section A); `None`: no mark there.
fn reference(part: Part, best: usize, at: [f64; 4], mesh: &[[f32; 2]]) -> Option<Reference> {
    let m = mark_mask(&part, at[0], at[1], at[2])?;
    let pts: Vec<(usize, usize)> = (0..m.keep.d.len()).filter(|&i| m.keep.d.get(i).copied().unwrap_or(false)).map(|i| (i % m.keep.w, i / m.keep.w)).collect();
    if pts.is_empty() {
        return None;
    }
    let np = pts.len() as f64;
    let cref = [pts.iter().map(|p| p.0 as f64).sum::<f64>() / np + m.o[0] as f64, pts.iter().map(|p| p.1 as f64).sum::<f64>() / np + m.o[1] as f64];
    let c32 = [cref[0] as f32, cref[1] as f32];
    let dist: Vec<f32> = mesh.iter().map(|p| (p[0] - c32[0]).hypot(p[1] - c32[1])).collect();
    let mut idx: Vec<usize> = (0..mesh.len()).collect();
    idx.sort_by(|a, b| dist.get(*a).copied().unwrap_or(f32::INFINITY).total_cmp(&dist.get(*b).copied().unwrap_or(f32::INFINITY)));
    idx.truncate(NEAR);
    let ext = |f: fn(&(usize, usize)) -> usize| pts.iter().map(f).max().unwrap_or(0) - pts.iter().map(f).min().unwrap_or(0);
    let th = (ext(|p| p.0).max(ext(|p| p.1)) as f64 / 2.0 + 4.0).ceil() as usize;
    let lv = |c: usize| -> Vec<f32> { m.win.d.iter().map(|p| f32::from(p.get(c).copied().unwrap_or(0))).collect() };
    let (l8, a8, b8) = (lv(0), lv(1), lv(2));
    let on: Vec<f32> = l8.iter().zip(&m.keep.d).filter(|(_, k)| **k).map(|(v, _)| *v).collect();
    let dark2 = percentile(&on, 2.0).unwrap_or(f32::NAN);
    let around: Vec<usize> = (0..l8.len()).filter(|&i| !m.keep.d.get(i).copied().unwrap_or(true) && l8.get(i).is_some_and(|v| *v > dark2 - 30.0)).collect();
    let med = |v: &[f32]| median_f64(&around.iter().filter_map(|&i| v.get(i)).map(|x| f64::from(*x)).collect::<Vec<_>>()).map_or(f32::NAN, |m| m as f32);
    let skin = [dark2, med(&a8), med(&b8)];
    let e = likeness(&m.win, at[2], skin, None);
    let cap = 1.5 * e.d.iter().zip(&m.keep.d).filter(|(_, k)| **k).map(|(v, _)| *v).fold(f32::NEG_INFINITY, f32::max);
    let e = likeness(&m.win, at[2], skin, Some(cap));
    let (tmpl, t0) = window(&e, cref[0] - m.o[0] as f64, cref[1] - m.o[1] as f64, th)?;
    let tsub = [cref[0] - m.o[0] as f64 - (t0[0] + th as isize) as f64, cref[1] - m.o[1] as f64 - (t0[1] + th as isize) as f64];
    Some(Reference { best, at, part, keep: m.keep, o: m.o, cref, idx, th, skin, cap, tmpl, tsub, half: shape_half(at[2]), seen: None })
}

/// One frame of the ring.
struct RingFrame {
    index: usize,
    part: Part,
    /// Kept for the newest frames only (the next frame's way forward).
    pyr: Option<GrayPyramid>,
}

/// What the spots read while a frame is worked.
struct Cx<'a> {
    records: &'a [Option<FrameRecord>],
    ring: &'a VecDeque<RingFrame>,
    n: usize,
}

impl Cx<'_> {
    fn frame(&self, i: usize) -> Option<&RingFrame> {
        let first = self.ring.front()?.index;
        self.ring.get(i.checked_sub(first)?).filter(|f| f.index == i)
    }
    fn mesh(&self, i: usize) -> Option<&[[f32; 2]]> {
        self.records.get(i)?.as_ref()?.mesh.as_deref()
    }
}

/// Lucas–Kanade of one frame point from `a` to `b` (both cut at `org`).
fn lk(a: &GrayPyramid, b: &GrayPyramid, p: [f64; 2], org: [f64; 2]) -> Option<[f64; 2]> {
    let o = LkOpts { radius: 10, iterations: 30, epsilon: 0.01, min_eigen: MIN_EIGEN, fb_max: 0.0 };
    // OpenCV puts pixel centres at integers; the tracker at half-integers.
    let q = track(a, b, &[[p[0] - org[0] + 0.5, p[1] - org[1] + 0.5]], None, &o).into_iter().next().flatten()?;
    Some([q[0] - 0.5 + org[0], q[1] - 0.5 + org[1]])
}

/// A pyramid of a ring frame: its own, or one built for the moment.
fn pyramid_of(f: &RingFrame) -> std::borrow::Cow<'_, GrayPyramid> {
    match &f.pyr {
        Some(p) => std::borrow::Cow::Borrowed(p),
        None => std::borrow::Cow::Owned(f.part.pyramid()),
    }
}

/// One followed spot through the passes.
struct Spot {
    tr: Vec<Option<[f64; 4]>>,
    /// Pass 0's frames (candidates with a radius of 0.9 of the largest), and the best so far.
    eligible: Vec<bool>,
    best: Option<(usize, f32, Part)>,
    rf: Option<Reference>,
    left: Option<LeftAlone>,
    place: Vec<Option<[f64; 2]>>,
    score: Vec<f64>,
    edge: Vec<bool>,
    off: [f64; 2],
    anchor: [f64; 2],
    votes: Grid<f32>,
    seen: usize,
    /// What a large mark's donor is looked for on, and the frames it is still to be looked for on (from each on, the
    /// next one that has a mesh).
    cuts: Vec<Cut>,
    due: VecDeque<usize>,
    /// Whether the mark is a large one by its look at the reference frame (or nearly: the voted shape can
    /// come out larger).
    large: bool,
    /// The last frame its way back was taken from.
    walked: Option<usize>,
    /// Frames whose place a chain of matches joins to a clear one.
    known: Vec<bool>,
    /// How far a large mark reaches from its place, where its redness says so.
    reach: Vec<Option<Reach>>,
}

/// How large another spot's hole may be, in radii of its track.
const OTHER: f64 = 1.7;

type Followed = (Option<[f64; 2]>, f64, bool, bool);

impl Spot {
    fn new(tr: Vec<Option<[f64; 4]>>, records: &[Option<FrameRecord>]) -> Spot {
        let n = tr.len();
        let cand: Vec<usize> = (0..n)
            .filter(|&k| {
                tr.get(k).copied().flatten().is_some_and(|p| p[3] >= 0.99) && records.get(k).is_some_and(|r| r.as_ref().is_some_and(|r| r.mesh.is_some()))
            })
            .collect();
        let rmax = cand.iter().filter_map(|&k| tr.get(k).copied().flatten()).map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max);
        let mut eligible = vec![false; n];
        for &k in &cand {
            if tr.get(k).copied().flatten().is_some_and(|p| p[2] >= 0.9 * rmax)
                && let Some(e) = eligible.get_mut(k)
            {
                *e = true;
            }
        }
        let left = (!eligible.iter().any(|e| *e)).then_some(LeftAlone::NoMark);
        Spot {
            tr,
            eligible,
            best: None,
            rf: None,
            left,
            place: vec![None; n],
            score: vec![0.0; n],
            edge: vec![false; n],
            off: [0.0; 2],
            anchor: [0.0; 2],
            votes: Grid::default(),
            seen: 0,
            cuts: Vec::new(),
            due: VecDeque::new(),
            large: false,
            walked: None,
            known: vec![false; n],
            reach: vec![None; n],
        }
    }

    fn at(&self, k: usize) -> Option<[f64; 4]> {
        self.tr.get(k).copied().flatten()
    }

    /// Pass 0 on frame `k`.
    fn look(&mut self, k: usize, rgb: &[[f32; 3]], w: usize, h: usize) {
        if self.left.is_some() || !self.eligible.get(k).copied().unwrap_or(false) {
            return;
        }
        let Some(p) = self.at(k) else { return };
        let cut = |reach: usize, with_l: bool| {
            let r = reach as isize + 1;
            let (cx, cy) = (p[0].round_ties_even() as isize, p[1].round_ties_even() as isize);
            Part::cut(rgb, w, h, [cx - r, cy - r, cx + r + 1, cy + r + 1], with_l)
        };
        let Some(small) = cut(mark_half(p[2]), false) else { return };
        let c = clearness(mark_mask(&small, p[0], p[1], p[2]).as_ref());
        // The first of equals: only a clearer mark takes the place.
        if self.best.as_ref().is_none_or(|b| c > b.1)
            && let Some(part) = cut(reference_reach(p[2]), true)
        {
            self.best = Some((k, c, part));
        }
    }

    /// From pass 0 to pass 1: the reference.
    fn settle(&mut self, records: &[Option<FrameRecord>]) {
        if self.left.is_some() || self.rf.is_some() {
            return;
        }
        let got = self.best.take().and_then(|(best, _, part)| {
            let at = self.at(best)?;
            let mesh = records.get(best)?.as_ref()?.mesh.as_deref()?;
            reference(part, best, at, mesh)
        });
        match got {
            Some(mut rf) => {
                let off = [rf.cref[0] - rf.at[0], rf.cref[1] - rf.at[1]];
                (self.off, self.anchor) = (off, off);
                let side = 2 * rf.half + 1;
                self.votes = Grid::new(side, side);
                // The voted shape can come out larger than the reference's own.
                let own = radius(&grow_shape(&rf.own_shape()));
                self.large = own >= 0.75 * WIDE_MIN;
                if self.large {
                    rf.seen = Seen::of(&rf.part, rf.cref, own, [rf.skin[1], rf.skin[2]], None);
                }
                if own >= 0.5 * WIDE_MIN {
                    let meshed = |k: usize| records.get(k).and_then(Option::as_ref).is_some_and(|r| r.mesh.is_some());
                    let ks: Vec<usize> = (0..self.tr.len()).filter(|k| meshed(*k) && self.at(*k).is_some_and(|p| p[3] >= 0.9)).collect();
                    self.due = (0..LOOKS).filter_map(|i| ks.get(i * ks.len().saturating_sub(1) / (LOOKS - 1)).copied()).collect();
                    self.due.make_contiguous().sort_unstable();
                }
                self.rf = Some(rf);
            }
            None => self.left = Some(LeftAlone::NoMark),
        }
    }

    fn lin(&self, rf: &Reference, k: usize, cx: &Cx) -> ([[f64; 2]; 2], bool) {
        let carry = || {
            let (a, b) = (cx.mesh(rf.best)?, cx.mesh(k)?);
            let pick = |m: &[[f32; 2]]| -> Option<Vec<[f64; 2]>> { rf.idx.iter().map(|&i| m.get(i).map(|p| [f64::from(p[0]), f64::from(p[1])])).collect() };
            affine(&pick(a)?, &pick(b)?)
        };
        if let Some(m) = carry() {
            return (m, true);
        }
        let s = self.at(k).map_or(1.0, |p| p[2] / rf.at[2]);
        ([[s, 0.0], [0.0, s]], false)
    }

    /// The best likeness of the mark's look in `part` within `search` px of `centre`, no further
    /// from the place it is `tied` to than that leash (section B).
    fn find(rf: &Reference, part: &Part, centre: [f64; 2], search: usize, lin: &[[f64; 2]; 2], tied: ([f64; 2], f64), r: f64) -> (f64, Option<[f64; 2]>) {
        let (home, leash) = tied;
        let th = rf.th as f64;
        let norm = (lin[0][0].abs() + lin[0][1].abs()).max(lin[1][0].abs() + lin[1][1].abs());
        let s = ((th * norm.max(1.0)).ceil() as usize) | 1;
        let c = [th + rf.tsub[0], th + rf.tsub[1]];
        let m = [
            [lin[0][0], lin[0][1], s as f64 - (lin[0][0] * c[0] + lin[0][1] * c[1])],
            [lin[1][0], lin[1][1], s as f64 - (lin[1][0] * c[0] + lin[1][1] * c[1])],
        ];
        let tm = warp(&rf.tmpl, m, [0, 0, 2 * s + 1, 2 * s + 1], false);
        let half = s + search + (3.0 * r).max(0.0) as usize + 6;
        let Some((win, o)) = part.lab_window(centre[0], centre[1], half) else { return (-1.0, None) };
        let e = likeness(&win, r, rf.skin, Some(rf.cap));
        let c0 = half - s - search;
        let side = 2 * (s + search) + 1;
        let area = Grid { w: side, h: side, d: (0..side * side).map(|i| e.at(c0 + i % side, c0 + i / side)).collect() };
        let std = |g: &Grid<f32>| {
            let n = g.d.len().max(1) as f64;
            let mean = g.d.iter().map(|v| f64::from(*v)).sum::<f64>() / n;
            (g.d.iter().map(|v| (f64::from(*v) - mean).powi(2)).sum::<f64>() / n).sqrt()
        };
        if std(&tm) <= 1e-3 || std(&area) <= 1e-3 {
            return (-1.0, None);
        }
        let res = ccoeff_normed(&area, &tm);
        let sf = search as f64;
        let base = [(o[0] + half as isize) as f64 - sf, (o[1] + half as isize) as f64 - sf];
        let mut v = Grid::<f64>::new(res.w, res.h);
        for y in 0..res.h {
            for x in 0..res.w {
                let far = (base[0] + x as f64 - home[0]).hypot(base[1] + y as f64 - home[1]) > leash;
                let r0 = res.at(x, y);
                let r0 = if far || !r0.is_finite() { -1.0 } else { f64::from(r0) };
                let pen = 0.25 * ((x as f64 - sf).hypot(y as f64 - sf) / leash).powi(2);
                v.set(x, y, if r0 > -1.0 { r0 - pen } else { r0 });
            }
        }
        let (mut mx, mut loc) = (f64::NEG_INFINITY, (0usize, 0usize));
        for y in 0..v.h {
            for x in 0..v.w {
                if v.at(x, y) > mx {
                    (mx, loc) = (v.at(x, y), (x, y));
                }
            }
        }
        let mut d = [loc.0 as f64, loc.1 as f64];
        for axis in 0..2 {
            let (j, len) = if axis == 0 { (loc.0, v.w) } else { (loc.1, v.h) };
            if j == 0 || j + 1 >= len {
                continue;
            }
            let (a, c) = if axis == 0 { (v.at(j - 1, loc.1), v.at(j + 1, loc.1)) } else { (v.at(loc.0, j - 1), v.at(loc.0, j + 1)) };
            let den = a - 2.0 * mx + c;
            if den < -1e-6 && a.min(c) > -1.0 {
                d[axis] += 0.5 * (a - c) / den;
            }
        }
        (mx, Some([base[0] + d[0], base[1] + d[1]]))
    }

    /// Frame `k` after its neighbour `before` (either side): (found place, score, weak, whether
    /// `before` was sure). See the module doc.
    fn follow(&self, rf: &Reference, k: usize, before: Option<usize>, off: [f64; 2], anchor: [f64; 2], cx: &Cx) -> Followed {
        let (Some(p), Some(fk)) = (self.at(k), cx.frame(k)) else { return (None, -1.0, false, false) };
        let spot = [p[0], p[1]];
        let home = [spot[0] + anchor[0], spot[1] + anchor[1]];
        let leash = 1.5 * rf.at[2] + 4.0;
        let (lin, _) = self.lin(rf, k, cx);
        let sure = |b: usize| b < cx.n && self.place.get(b).copied().flatten().is_some() && self.score.get(b).is_some_and(|s| *s >= FIT_MIN);
        let sure_before = before.is_some_and(sure);
        if det(&lin).abs() <= 0.05 || wild(&lin) {
            return (None, -1.0, false, sure_before);
        }
        if !sure_before {
            // Never where the tracker has the spot turned away or hidden: what looks like the mark
            // there is the edge it hides behind, and following that leads away.
            if p[3] < 0.5 {
                return (None, -1.0, false, sure_before);
            }
            let (mx, at) = Self::find(rf, &fk.part, home, leash.ceil() as usize, &lin, (home, leash), p[2]);
            return (at.filter(|_| mx >= FIT_NEW), mx, false, sure_before);
        }
        let guess = [spot[0] + off[0], spot[1] + off[1]];
        let mut tries = vec![(guess, SEARCH)];
        let mut carried = None;
        // The mark itself followed from the neighbour frame (the picture's own motion, there and back).
        if let (Some(b), Some(a0)) = (before.and_then(|b| cx.frame(b)), before.and_then(|b| self.place.get(b).copied().flatten())) {
            let org = [b.part.x0 as f64, b.part.y0 as f64];
            let (g0, g1) = (pyramid_of(b), pyramid_of(fk));
            if let Some(a1) = lk(&g0, &g1, a0, org)
                && let Some(b0) = lk(&g1, &g0, a1, org)
                && (b0[0] - a0[0]).hypot(b0[1] - a0[1]) < 1.0
            {
                if (a1[0] - home[0]).hypot(a1[1] - home[1]) < leash {
                    tries.push((a1, 3));
                }
                carried = Some(a1);
            }
        }
        let mut got = (f64::NEG_INFINITY, None);
        for (c, sr) in tries {
            let t = Self::find(rf, &fk.part, c, sr, &lin, (home, leash), p[2]);
            if t.0 > got.0 {
                got = t;
            }
        }
        // In a fast turn the track can jump further than that from one frame to the next. A large mark that is
        // found where the picture's own motion has it, or clear near the track, is there.
        if got.0 < FIT_CLEAR && before.is_some_and(|b| self.clear(b)) {
            let far = 4.0 * rf.at[2];
            let mut there = carried.map_or((-1.0, None), |a| Self::find(rf, &fk.part, a, 3, &lin, (a, leash), p[2]));
            // (the clearer of the two: the mark next to it moves with the skin as well)
            let t = Self::find(rf, &fk.part, guess, far.ceil() as usize, &lin, (guess, 2.0 * far), p[2]);
            if t.0 >= FIT_CLEAR.max(there.0) {
                there = t;
            }
            if there.0 >= if got.0 >= FIT_MIN { FIT_CLEAR } else { FIT_MIN } {
                return (there.1, there.0, false, sure_before);
            }
        }
        // What is followed can be another mark next to it, taken for it in a turn. The mark itself, clear where its
        // track has it, puts an end to that.
        if got.0 < 1.0 - FIT_OTHER && self.large {
            let own = [spot[0] + rf.cref[0] - rf.at[0], spot[1] + rf.cref[1] - rf.at[1]];
            let t = Self::find(rf, &fk.part, own, leash.ceil() as usize, &lin, (own, leash), p[2]);
            if t.0 >= FIT_CLEAR.max(got.0 + FIT_OTHER) {
                return (t.1, t.0, false, sure_before);
            }
        }
        if got.0 >= FIT_LOW {
            return (got.1, got.0, got.0 < FIT_MIN, sure_before);
        }
        let (mx, at) = Self::find(rf, &fk.part, guess, WIDE, &lin, (home, leash), p[2]);
        (at.filter(|_| mx >= FIT_MIN), mx, false, sure_before)
    }

    /// Pass 1 on frame `k` (in the ring): forwards, and backwards when the mark is just found.
    fn step(&mut self, k: usize, cx: &Cx) {
        let Some(rf) = self.rf.take() else { return };
        self.step_with(&rf, k, cx);
        self.rf = Some(rf);
    }

    fn step_with(&mut self, rf: &Reference, k: usize, cx: &Cx) {
        let Some(p) = self.at(k) else { return };
        let spot = [p[0], p[1]];
        let (found, mx, weak, sure_before) = self.follow(rf, k, k.checked_sub(1), self.off, self.anchor, cx);
        if let (Some(s), Some(e)) = (self.score.get_mut(k), self.edge.get_mut(k)) {
            (*s, *e) = (s.max(mx), weak);
        }
        let joined = k.checked_sub(1).and_then(|b| self.known.get(b)).copied().unwrap_or(false);
        if let Some(v) = self.known.get_mut(k) {
            *v = found.is_some() && (joined || mx >= FIT_CLEAR);
        }
        if let Some(f) = found {
            self.off = [f[0] - spot[0], f[1] - spot[1]];
            if mx >= FIT_MIN {
                self.anchor = self.off;
            }
        } else if !sure_before {
            // A patch that lost its mark drifts back to where it was last sure.
            self.off = [self.anchor[0] + 0.7 * (self.off[0] - self.anchor[0]), self.anchor[1] + 0.7 * (self.off[1] - self.anchor[1])];
        }
        if let Some(pl) = self.place.get_mut(k) {
            *pl = Some([spot[0] + self.off[0], spot[1] + self.off[1]]);
        }
        if self.large {
            if found.is_some() && mx >= FIT_CLEAR {
                self.look_back(rf, k, cx);
            } else if let Some((f, reach)) = self.by_redness(rf, k, [spot[0] + self.off[0], spot[1] + self.off[1]], cx) {
                self.off = [f[0] - spot[0], f[1] - spot[1]];
                self.anchor = self.off;
                if let (Some(p), Some(r), Some(v)) = (self.place.get_mut(k), self.reach.get_mut(k), self.known.get_mut(k)) {
                    // (a clip can end in the turn, with the mark in plain sight)
                    (*p, *r, *v) = (Some(f), Some(reach), *v || joined);
                }
            }
        }
        if found.is_none() || mx < FIT_MIN || sure_before {
            return;
        }
        // Just found: the frames before it, as far back as it can be followed (the mark coming out
        // from behind an edge, or out of a blur, shows more weakly there than a lost mark has to).
        let (mut b_off, mut b_anchor) = (self.off, self.anchor);
        let mut j = k;
        while let Some(jj) = j.checked_sub(1) {
            let ok = k - jj <= RING && self.at(jj).is_some() && self.score.get(jj).is_some_and(|s| *s < FIT_MIN) && cx.frame(jj).is_some();
            if !ok {
                break;
            }
            let (f2, m2, w2, _) = self.follow(rf, jj, Some(jj + 1), b_off, b_anchor, cx);
            let (Some(mut f2), Some(q)) = (f2, self.at(jj)) else { break };
            if self.reach.get(jj).is_some_and(Option::is_some) {
                // The reach is measured from the place: both or neither.
                let red = self.by_redness(rf, jj, f2, cx);
                f2 = red.map_or(f2, |(f, _)| f);
                if let Some(r) = self.reach.get_mut(jj) {
                    *r = red.map(|(_, r)| r);
                }
            }
            if let Some(pl) = self.place.get_mut(jj) {
                *pl = Some(f2);
            }
            if let (Some(s), Some(e)) = (self.score.get_mut(jj), self.edge.get_mut(jj)) {
                (*s, *e) = (s.max(m2), w2);
            }
            b_off = [f2[0] - q[0], f2[1] - q[1]];
            if w2 {
                break;
            }
            b_anchor = b_off;
            j = jj;
        }
    }

    /// The way back from frame `k`, where a large mark is clear, through the frames before it, up to the last
    /// one this was done from; and further, where the mark is clearer on the way back than what was
    /// followed there (another mark next to it, until this one came out of the turn).
    fn look_back(&mut self, rf: &Reference, k: usize, cx: &Cx) {
        let from = self.walked.replace(k).map_or(0, |b| b + 1);
        let (mut off, mut anchor) = (self.off, self.anchor);
        for j in (k.saturating_sub(RING)..k).rev() {
            // A frame the ring no longer holds (few fit on a large picture) says nothing about the mark.
            let Some(at) = self.at(j).filter(|_| cx.frame(j).is_some()) else { return };
            let old = self.place.get(j).copied().flatten().unwrap_or([at[0], at[1]]);
            let apart = |f: [f64; 2]| (f[0] - old[0]).hypot(f[1] - old[1]) > rf.at[2];
            if j < from && !apart([at[0] + off[0], at[1] + off[1]]) {
                return;
            }
            let (mut found, mut m, weak, _) = self.follow(rf, j, Some(j + 1), off, anchor, cx);
            if found.is_none() {
                // The mesh slides over the skin in a fast turn: as when a mark is looked for anew.
                (found, m, ..) = self.follow(rf, j, None, off, off, cx);
            }
            let better = m > self.score.get(j).copied().unwrap_or(0.0) || (j + 1 < from && m >= FIT_CLEAR);
            if j < from && !(found.is_some_and(apart) && better) {
                return;
            }
            let mut reach = None;
            if m < FIT_CLEAR
                && let Some((f, r)) = self.by_redness(rf, j, found.unwrap_or([at[0] + off[0], at[1] + off[1]]), cx)
            {
                (found, reach) = (Some(f), Some(r));
            }
            let weak = weak && reach.is_none();
            let Some(f) = found.filter(|f| m >= FIT_CLEAR || (f[0] - at[0]).hypot(f[1] - at[1]) < STRAY * rf.at[2]) else {
                // Lost in the blur of the turn: over to the places of the way forwards.
                for (i, share) in [0.75, 0.5, 0.25].into_iter().enumerate() {
                    // (not where the redness has the mark: its reach is measured from that place)
                    let Some(j) = j.checked_sub(i).filter(|j| *j >= from && self.reach.get(*j).is_some_and(Option::is_none)) else { return };
                    let (Some(at), Some(Some(p))) = (self.at(j), self.place.get_mut(j)) else { return };
                    for c in 0..2 {
                        p[c] += share * (at[c] + off[c] - p[c]);
                    }
                }
                return;
            };
            if let (Some(p), Some(s), Some(e)) = (self.place.get_mut(j), self.score.get_mut(j), self.edge.get_mut(j)) {
                (*p, *s, *e) = (Some(f), m.max(FIT_MIN), weak);
            }
            if let (Some(v), Some(r)) = (self.known.get_mut(j), self.reach.get_mut(j)) {
                (*v, *r) = (true, reach);
            }
            off = [f[0] - at[0], f[1] - at[1]];
            if !weak {
                anchor = off;
            }
        }
    }

    /// Where the redness of a large mark puts it in frame `k`, near `at`, and how far it reaches from there.
    fn by_redness(&self, rf: &Reference, k: usize, at: [f64; 2], cx: &Cx) -> Option<([f64; 2], Reach)> {
        let (like, f) = (rf.seen.as_ref()?, cx.frame(k)?);
        let (lin, _) = self.lin(rf, k, cx);
        if wild(&lin) {
            return None;
        }
        let lin = stood(&lin, STAND);
        let scale = (0..2).map(|c| lin[0][c].hypot(lin[1][c])).fold(0.0, f64::max).clamp(0.3, 3.0);
        let seen = Seen::of(&f.part, at, like.radius() * scale, [rf.skin[1], rf.skin[2]], Some((like, scale)))?;
        // From the middle of the red to the mark's own point, as at the reference frame.
        let by = mul(&lin, [rf.cref[0] - like.at[0], rf.cref[1] - like.at[1]]);
        let c = [seen.at[0] + by[0], seen.at[1] + by[1]];
        Some((c, seen.reach(c)))
    }

    /// The skin's change that a large mark's hole is laid with in frame `k`.
    fn laid(&self, p: &Planned, lin: &[[f64; 2]; 2], k: usize) -> [[f64; 2]; 2] {
        let (s, g) = p.laid.get(k).copied().unwrap_or((STAND, 1.0));
        stood(lin, s).map(|r| r.map(|v| v * g))
    }

    /// Whether a large mark is clear in frame `k`: there it cannot have been lost, however far from its track it is.
    fn clear(&self, k: usize) -> bool {
        self.large && self.score.get(k).is_some_and(|s| *s >= FIT_CLEAR)
    }

    /// Whether a large mark was found in frame `k`: clear, or (`weaker`) followed there or seen by its redness.
    fn found(&self, k: usize, weaker: bool) -> bool {
        let known = self.known.get(k).copied().unwrap_or(false) && self.score.get(k).is_some_and(|s| *s >= FIT_MIN);
        self.clear(k) || (self.large && weaker && (known || self.reach.get(k).is_some_and(Option::is_some)))
    }

    /// The frames that show a large mark: from the first where its place is known to the last.
    fn shown(&self) -> Vec<bool> {
        (0..self.known.len()).map(|k| self.known.contains(&true) && !self.unknown(k)).collect()
    }

    /// How far a large mark's place in frame `k` faces the camera (the track's alpha), a dip of a few frames
    /// between two that see it left out: in the depth of a turn the mesh has the place turned away while the
    /// pimple still stands out at the contour. Before the first frame that sees it, or next to one that does
    /// not, the place is hidden: what is there is a strand of hair or the nose.
    fn turned(&self, k: usize) -> f64 {
        let alpha = |j: usize| self.at(j).map(|p| p[3]).filter(|a| *a > 0.0);
        let most = |v: f64, a: f64| v.max(a);
        let before = (0..DIP).map_while(|i| alpha(k.checked_sub(i)?)).fold(0.0, most);
        let after = (0..DIP).map_while(|i| alpha(k + i)).fold(0.0, most);
        before.min(after)
    }

    /// The places before the first known one are known too as far back as the mark was found surely in every
    /// frame, without a jump (the frames kept for the way back are few on a large picture).
    fn know_the_start(&mut self) {
        let Some(first) = self.known.iter().position(|v| *v) else { return };
        let off = |s: &Spot, j: usize| s.place.get(j).copied().flatten().zip(s.at(j)).map(|(c, p)| [c[0] - p[0], c[1] - p[1]]);
        for j in (0..first).rev() {
            let sure = self.score.get(j).is_some_and(|s| *s >= FIT_MIN);
            let (Some(a), Some(b), Some(p)) = (off(self, j), off(self, j + 1), self.at(j)) else { return };
            if !sure || (a[0] - b[0]).hypot(a[1] - b[1]) > 0.5 * p[2] {
                return;
            }
            self.known[j] = true;
        }
    }

    /// Whether frame `k` lies outside the frames where the mark's place is known: before the first or after the
    /// last of them the track alone says where it is, and that can be on a strand of hair.
    fn unknown(&self, k: usize) -> bool {
        self.known.contains(&true) && !(self.known.iter().take(k + 1).any(|v| *v) && self.known.iter().skip(k).any(|v| *v))
    }

    /// Keeps frame `k` for the choice of a large mark's donor. The track's place will do where the mark itself was not found
    /// surely (a turned head, a blur): those are the frames that show the lips or a wall where the
    /// others show skin, and a few pixels change nothing in the skin around. `others`: the
    /// frame's spots by their place in the list (`mine` is this one's).
    fn look_around(&mut self, k: usize, rgb: &[[f32; 3]], size: [usize; 2], others: &[(usize, [f64; 3])], mine: usize, cx: &Cx) {
        if self.due.front().is_none_or(|d| *d > k) {
            return;
        }
        let (Some(rf), Some(at)) = (self.rf.as_ref(), self.place.get(k).copied().flatten()) else { return };
        let (lin, has) = self.lin(rf, k, cx);
        if !has || wild(&lin) {
            return;
        }
        while self.due.front().is_some_and(|d| *d <= k) {
            self.due.pop_front();
        }
        let rec = cx.records.get(k).and_then(Option::as_ref);
        let others: Vec<[f64; 3]> = others.iter().filter(|(j, _)| *j != mine).map(|(_, o)| *o).collect();
        let place = Place {
            rgb: &|x, y| rgb.get(y * size[0] + x).map_or([0.0; 3], |c| c.map(|v| if v.is_finite() { v.clamp(0.0, 1.0) * 255.0 } else { 0.0 })),
            size,
            at,
            lin,
            others: &others,
            skin: &|x, y| rec.is_none_or(|r| r.skin_at(x, y) >= 0.5),
        };
        self.cuts.extend(Cut::of(&place, Cut::reach(1.05 * rf.half as f64)));
    }

    /// A final frame's vote for the shape (section C).
    fn vote(&mut self, f: &RingFrame, cx: &Cx) {
        let Some(rf) = self.rf.as_ref() else { return };
        let k = f.index;
        let (Some(p), Some(c)) = (self.at(k), self.place.get(k).copied().flatten()) else { return };
        if p[3] < 0.99 || p[2] < 0.9 * rf.at[2] {
            return;
        }
        let Some(m) = mark_mask(&f.part, c[0], c[1], p[2]) else { return };
        let (lin, has) = self.lin(rf, k, cx);
        if !has {
            return;
        }
        let hf = rf.half as f64;
        let t = mul(&lin, [hf, hf]);
        let mm = [[lin[0][0], lin[0][1], c[0] - m.o[0] as f64 - t[0]], [lin[1][0], lin[1][1], c[1] - m.o[1] as f64 - t[1]]];
        let keep = m.keep.map(|k| if k { 1.0f32 } else { 0.0 });
        let side = 2 * rf.half + 1;
        let got = warp(&keep, mm, [0, 0, side, side], true);
        for (v, g) in self.votes.d.iter_mut().zip(&got.d) {
            *v += g;
        }
        self.seen += 1;
    }
}

// ------------------------------------------------------------------ the fitter

/// What the fit saw of one spot, for checks against the reference (not stored).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FitFacts {
    pub left: Option<LeftAlone>,
    /// The reference frame (`None`: no candidate, or no mark there).
    pub reference: Option<usize>,
    /// Per frame: the exact place (smoothed), the match score, the clearance (99 where no patch
    /// was measured), the amount after the decision.
    pub place: Vec<Option<[f64; 2]>>,
    pub score: Vec<f64>,
    pub clear: Vec<f32>,
    pub amount: Vec<f32>,
    /// The shape's pixels and the grain's direction.
    pub shape_px: usize,
    pub grain: [f64; 2],
    /// How far the mark went from its track, and how far it may.
    pub astray: f64,
    pub tether: f64,
}

/// What section C leaves for the decision.
struct Planned {
    shape: Grid<bool>,
    place: Vec<Option<[f64; 2]>>,
    offs: Vec<Option<[f64; 2]>>,
    good: Vec<bool>,
    conf: Vec<f32>,
    grain: [f64; 2],
    /// A large mark's hole, its half side, where its donor lies and its limits.
    wide: Option<(Grid<bool>, usize, [f64; 2], Wide)>,
    /// How that hole is laid in every frame (see `seen::covering`), smoothed in time.
    laid: Vec<(f64, f64)>,
    darkest: f32,
    /// How far every frame's place is from the track (or from what the other tracks do).
    dev: Vec<Option<f64>>,
    tether: f64,
}

/// Pass 3 (see the module doc).
pub struct Fitter<'a> {
    records: &'a [Option<FrameRecord>],
    size: [usize; 2],
    n: usize,
    spots: Vec<Spot>,
    /// The box pass 1 keeps of every frame, `[x0, y0, x1, y1)`.
    area: [isize; 4],
    ring: VecDeque<RingFrame>,
    ring_frames: usize,
    pass: usize,
    next: usize,
    peak: usize,
}

impl<'a> Fitter<'a> {
    pub const PASSES: usize = 2;

    /// `tracks`: the tracker's result in analysed-frame pixels; `records`: pass 1's per-frame
    /// records (mesh, skin plane), borrowed until [`finish`](Self::finish) for the clearances;
    /// `size`: the analysed frame.
    pub fn new(tracks: &HealTracks, records: &'a [Option<FrameRecord>], size: [usize; 2]) -> Fitter<'a> {
        let n = tracks.frames.min(records.len());
        let spots: Vec<Spot> = tracks
            .spots
            .iter()
            .map(|s| {
                let tr = (0..n).map(|k| s.at(k).map(|p| p.map(f64::from)).filter(|p| p.iter().all(|v| v.is_finite()) && p[2] > 0.0)).collect();
                Spot::new(tr, records)
            })
            .collect();
        let (mut lo, mut hi, mut rmax) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2], 0f64);
        for p in spots.iter().filter(|s| s.left.is_none()).flat_map(|s| s.tr.iter().flatten()) {
            lo = [lo[0].min(p[0]), lo[1].min(p[1])];
            hi = [hi[0].max(p[0]), hi[1].max(p[1])];
            rmax = rmax.max(p[2]);
        }
        // Room for a mark as far from its track as the tether allows, the match's window there,
        // and Lucas–Kanade's coarsest level.
        let margin = (3.0 * rmax + 10.0) + (7.7 * rmax + 26.0) + 48.0;
        let area = if lo[0].is_finite() && hi[0].is_finite() && margin.is_finite() && margin < 1e6 {
            let c = |v: f64| v.clamp(-1e9, 1e9) as isize;
            [c(lo[0] - margin).max(0), c(lo[1] - margin).max(0), c(hi[0] + margin).min(size[0] as isize), c(hi[1] + margin).min(size[1] as isize)]
        } else {
            [0, 0, 0, 0]
        };
        let per = ((area[2] - area[0]).max(1) * (area[3] - area[1]).max(1)) as usize * 4;
        let ring_frames = (RING_BYTES / per.max(1)).clamp(2, RING + 1);
        Fitter { records, size, n, spots, area, ring: VecDeque::new(), ring_frames, pass: 0, next: 0, peak: 0 }
    }

    /// Whether the fit needs the clip's frames at all (false: nothing to fit).
    pub fn needs_frames(&self) -> bool {
        self.spots.iter().any(|s| s.left.is_none()) && self.area[2] > self.area[0] && self.area[3] > self.area[1]
    }

    /// A shorter ring, so a test can reach past it.
    #[cfg(test)]
    pub(super) fn with_ring(mut self, frames: usize) -> Fitter<'a> {
        self.ring_frames = frames.clamp(2, RING + 1);
        self
    }

    /// Frames the ring holds at most (the current one included).
    pub fn ring_frames(&self) -> usize {
        self.ring_frames
    }

    /// What the ring and the kept windows held at most, in bytes.
    pub fn peak_bytes(&self) -> usize {
        self.peak
    }

    fn held(&self) -> usize {
        let ring: usize = self.ring.iter().map(|f| f.part.bytes() + f.pyr.as_ref().map_or(0, |p| p.levels.iter().map(|l| l.data.len() * 12).sum())).sum();
        let kept: usize = self
            .spots
            .iter()
            .map(|s| s.best.as_ref().map_or(0, |b| b.2.bytes()) + s.rf.as_ref().map_or(0, |r| r.part.bytes()) + s.cuts.iter().map(Cut::bytes).sum::<usize>())
            .sum();
        ring + kept
    }

    /// Frame `index` of pass `pass` (straight sRGB-encoded 0..1, row-major `w × h`, the analysed
    /// size). Every frame, in order, pass 0 then pass 1; anything else is ignored, and a frame
    /// skipped in pass 1 cuts the way back.
    pub fn add(&mut self, pass: usize, index: usize, rgb: &[[f32; 3]], w: usize, h: usize) {
        if pass >= Self::PASSES || pass < self.pass || index >= self.n {
            return;
        }
        if pass > self.pass {
            self.settle();
            (self.pass, self.next) = (pass, 0);
        }
        if index < self.next {
            return;
        }
        let ok = [w, h] == self.size && w.checked_mul(h).is_some_and(|n| n > 0 && rgb.len() >= n);
        if !ok {
            return;
        }
        if pass == 0 {
            self.next = index + 1;
            self.spots.par_iter_mut().for_each(|s| s.look(index, rgb, w, h));
            self.peak = self.peak.max(self.held());
            return;
        }
        if index > self.next {
            self.flush();
        }
        self.next = index + 1;
        while self.ring.len() >= self.ring_frames {
            self.evict();
        }
        let Some(part) = Part::cut(rgb, w, h, self.area, false) else { return };
        let pyr = Some(part.pyramid());
        self.ring.push_back(RingFrame { index, part, pyr });
        self.peak = self.peak.max(self.held());
        let cx = Cx { records: self.records, ring: &self.ring, n: self.n };
        self.spots.par_iter_mut().for_each(|s| s.step(index, &cx));
        if self.spots.iter().any(|s| s.due.front().is_some_and(|d| *d <= index)) {
            let near = |s: &Spot| s.at(index).filter(|p| p[3] > 0.3).map(|p| [p[0], p[1], OTHER * p[2] + 2.0]);
            let others: Vec<(usize, [f64; 3])> = self.spots.iter().enumerate().filter_map(|(j, s)| Some((j, near(s)?))).collect();
            self.spots.par_iter_mut().enumerate().for_each(|(j, s)| s.look_around(index, rgb, [w, h], &others, j, &cx));
        }
        // Only the newest frame's pyramid is needed again (the next frame's way forward).
        let len = self.ring.len();
        for f in self.ring.iter_mut().take(len.saturating_sub(1)) {
            f.pyr = None;
        }
    }

    fn settle(&mut self) {
        let records = self.records;
        self.spots.par_iter_mut().for_each(|s| s.settle(records));
    }

    fn evict(&mut self) {
        let Some(f) = self.ring.pop_front() else { return };
        let cx = Cx { records: self.records, ring: &self.ring, n: self.n };
        self.spots.par_iter_mut().for_each(|s| s.vote(&f, &cx));
    }

    fn flush(&mut self) {
        while !self.ring.is_empty() {
            self.evict();
        }
    }

    /// One [`SpotFit`] per spot of the tracks, in their order.
    pub fn finish(self) -> Vec<SpotFit> {
        self.finish_facts().0
    }

    /// [`finish`](Self::finish), with what the fit saw of every spot.
    pub fn finish_facts(mut self) -> (Vec<SpotFit>, Vec<FitFacts>) {
        if self.pass == 0 {
            self.settle();
        }
        self.flush();
        let cx = Cx { records: self.records, ring: &self.ring, n: self.n };
        let mut planned: Vec<Option<Planned>> = self.spots.par_iter_mut().map(|s| plan(s, &cx)).collect();
        let n = self.n;
        // A fast move slides every track the same way: that slide is the tracker's, and a mark is
        // lost only by how far it goes from what the others do.
        if planned.iter().flatten().count() >= 5 {
            let common: Vec<[f64; 2]> = (0..n)
                .map(|k| {
                    let at =
                        |c: usize| median_f64(&planned.iter().flatten().filter_map(|p| p.offs.get(k).copied().flatten()).map(|o| o[c]).collect::<Vec<_>>());
                    [at(0).unwrap_or(f64::NAN), at(1).unwrap_or(f64::NAN)]
                })
                .collect();
            for (p, s) in planned.iter_mut().zip(&self.spots) {
                let (Some(p), Some(rf)) = (p.as_mut(), s.rf.as_ref()) else { continue };
                let dev = |k: usize| Some((p.offs.get(k).copied().flatten()?, common.get(k)?)).map(|(o, c)| (o[0] - c[0]).hypot(o[1] - c[1]));
                p.dev = (0..n).map(dev).collect();
                p.tether = 3.0 * rf.at[2] + 6.0;
            }
        }
        let mut amount = vec![vec![0f32; n]; self.spots.len()];
        let mut clear = vec![vec![99f32; n]; self.spots.len()];
        for k in 0..n {
            let rec = self.records.get(k).and_then(Option::as_ref);
            let (mut dist, mut over): (Option<Vec<f32>>, Option<Vec<f32>>) = (None, None);
            for (j, (s, p)) in self.spots.iter().zip(&planned).enumerate() {
                let (Some(p), Some(rf)) = (p.as_ref(), s.rf.as_ref()) else { continue };
                let Some((a, px)) = patch_pixels(s, rf, p, k, &cx, self.size) else { continue };
                let d = match rec {
                    Some(r) => {
                        // A large mark's patch keeps to the skin at the face's contour by itself (`wide`): only
                        // what lies over the face matters.
                        let (res, dt) = if p.wide.is_none() {
                            let res = r.skin_res.max(1);
                            (res, dist.get_or_insert_with(|| chamfer(&r.skin.iter().map(|v| *v >= 128).collect::<Vec<_>>(), res, res)))
                        } else if r.cover.is_empty() {
                            (1, over.get_or_insert_with(|| vec![f32::MAX]))
                        } else {
                            let res = r.cover_res().max(1);
                            (res, over.get_or_insert_with(|| chamfer(&r.cover.iter().map(|v| *v < 128).collect::<Vec<_>>(), res, res)))
                        };
                        let cell = (r.roi[2] as f64 - r.roi[0] as f64) / res as f64;
                        let cell_of = |v: f64, o: usize| -> usize { ((v - o as f64) / cell).trunc().clamp(0.0, (res - 1) as f64) as usize };
                        px.iter()
                            .map(|q| f64::from(dt.get(cell_of(q[1], r.roi[1]) * res + cell_of(q[0], r.roi[0])).copied().unwrap_or(0.0)) * cell)
                            .fold(f64::INFINITY, f64::min)
                    }
                    None => 0.0,
                };
                let c = d as f32;
                if let (Some(cl), Some(am)) = (clear.get_mut(j).and_then(|v| v.get_mut(k)), amount.get_mut(j).and_then(|v| v.get_mut(k))) {
                    (*cl, *am) = (c, a as f32);
                }
            }
        }
        let mut fits = Vec::with_capacity(self.spots.len());
        let mut facts = Vec::with_capacity(self.spots.len());
        for (j, (s, p)) in self.spots.iter().zip(&planned).enumerate() {
            let (am, cl) = (amount.get(j).cloned().unwrap_or_default(), clear.get(j).cloned().unwrap_or_default());
            let mut fact =
                FitFacts { left: s.left, reference: s.rf.as_ref().map(|r| r.best), score: s.score.clone(), clear: cl.clone(), ..FitFacts::default() };
            let (Some(p), Some(rf)) = (p.as_ref(), s.rf.as_ref()) else {
                let why = s.left.unwrap_or(LeftAlone::NoMark);
                fact.left = Some(why);
                fact.place = s.place.clone();
                fact.amount = vec![0.0; n];
                fits.push(SpotFit::left_alone(why));
                facts.push(fact);
                continue;
            };
            // A large mark is not lost where it was found, however far its track has slid over the skin; where it was
            // not, that far away, the patch may be on anything.
            let mut am = am;
            let astray = |k: usize| p.dev.get(k).copied().flatten().filter(|d| d.is_finite() && !s.found(k, p.wide.is_some())).unwrap_or(0.0);
            let astray = (0..n).map(|k| (k, astray(k)));
            let (mut most, mut gone) = (0.0f64, 0);
            for (k, d) in astray {
                match am.get_mut(k) {
                    Some(a) if p.wide.is_some() && d > p.tether => {
                        gone += usize::from(*a > 0.0);
                        *a = 0.0;
                    }
                    _ => most = most.max(d),
                }
            }
            let most = if 3 * gone > am.iter().filter(|a| **a > 0.0).count() { f64::INFINITY } else { most };
            // Every frame with a patch counts (unmeasured ones keep the clearance they started with, far).
            let near = cl.iter().filter(|c| **c < WHOLE).count();
            let decided = if most > p.tether {
                Err(LeftAlone::Lost)
            } else if near < WHOLE_FRAMES && p.wide.is_none() {
                // Near an edge a patch works only on a mark that is seen there: nothing lingers next to hair.
                Ok(am.iter().zip(&cl).zip(&p.good).map(|((a, c), good)| if *c >= WHOLE || *good { *a } else { 0.0 }).collect())
            } else {
                p.wide.as_ref().and_then(|_| eased(&am, &cl, &s.shown())).ok_or(LeftAlone::Edge)
            };
            let why = decided.as_ref().err().copied();
            let am: Vec<f32> = decided.unwrap_or_else(|_| vec![0.0; n]);
            fact.left = why;
            fact.place = p.place.clone();
            fact.amount = am.clone();
            fact.shape_px = p.shape.d.iter().filter(|v| **v).count();
            fact.grain = p.grain;
            (fact.astray, fact.tether) = (most, p.tether);
            let fit = match why {
                Some(w) => SpotFit::left_alone(w),
                None => {
                    let places: Vec<Option<[f32; 7]>> = (0..n)
                        .map(|k| {
                            let a = am.get(k).copied().unwrap_or(0.0);
                            let c = p.place.get(k).copied().flatten()?;
                            let (lin, _) = s.lin(rf, k, &cx);
                            let lin = if p.wide.is_some() { s.laid(p, &lin, k) } else { lin };
                            (a > 0.0).then_some([c[0] as f32, c[1] as f32, lin[0][0] as f32, lin[0][1] as f32, lin[1][0] as f32, lin[1][1] as f32, a])
                        })
                        .collect();
                    let skin = [p.darkest, rf.skin[1], rf.skin[2]];
                    let healed = match &p.wide {
                        Some((hole, half, to, w)) => SpotFit::healed(*half, hole.d.clone(), to.map(|v| v as f32), skin, &places).map(|f| f.widened(Some(*w))),
                        None => SpotFit::healed(rf.half, p.shape.d.clone(), p.grain.map(|v| v as f32), skin, &places),
                    };
                    healed.unwrap_or_else(|| {
                        fact.left = Some(LeftAlone::NoMark);
                        SpotFit::left_alone(LeftAlone::NoMark)
                    })
                }
            };
            fits.push(fit);
            facts.push(fact);
        }
        (fits, facts)
    }
}

/// The amounts of a large mark: gone where what lies over the face (hair) is [`WHOLE`] or nearer, whole
/// from [`FREE`] on, and never changing faster than over [`EASE`] frames; next to frames that do not show
/// the place at all (behind the nose) over half as many. `None` when hair leaves it whole, and that for
/// [`EASE`] frames on end or far from any hair, in less than a third of the frames that show it.
///
/// Easing leaves a mark half healed in plain sight, so where the frame shows it for certain (`shown`) and nothing
/// is near, the amount is whole at once, and goes from there to the frames next to it.
pub(super) fn eased(amount: &[f32], clear: &[f32], shown: &[bool]) -> Option<Vec<f32>> {
    let slow = |mut e: Vec<f32>, frames: f32| {
        for _ in 0..2 {
            let mut before = 1.0f32;
            for v in e.iter_mut() {
                *v = v.min(before + 1.0 / frames);
                before = *v;
            }
            e.reverse();
        }
        e
    };
    let free: Vec<f32> = amount.iter().zip(clear).map(|(a, c)| if *a > 0.0 { ((c - WHOLE) / (FREE - WHOLE)).clamp(0.0, 1.0) } else { 1.0 }).collect();
    let e = slow(free.clone(), EASE as f32);
    let there = slow(amount.iter().map(|a| if *a > 0.05 { 1.0 } else { 0.0 }).collect(), 0.5 * EASE as f32);
    // (one less what is held: as far from every such frame as easing goes)
    let held = amount.iter().zip(&free).zip(shown).map(|((a, f), s)| if *s && *a > 0.05 && *f >= 1.0 { 0.0 } else { 1.0 }).collect();
    let held = slow(held, 0.5 * EASE as f32);
    let plain = |k: usize| (1.0 - held[k]).min(free[k]);
    let seen = amount.iter().filter(|a| **a > 0.0).count();
    // As it comes out: a strand that passes now and then leaves the frames between whole. Not a frame here and
    // there, though: a patch that blinks is worse than the mark.
    let full: Vec<usize> = (0..amount.len()).filter(|&k| amount[k] > 0.0 && e[k].max(plain(k)) >= 1.0).collect();
    let runs = full.chunk_by(|a, b| a + 1 == *b);
    let whole: usize = runs.map(|run| if run.len() >= EASE { run.len() } else { run.iter().filter(|&&k| e[k] >= 1.0).count() }).sum();
    (3 * whole >= seen).then(|| (0..amount.len()).map(|k| if there[k] > 0.0 { amount[k] * e[k].min(there[k]).max(plain(k)) } else { 0.0 }).collect())
}

/// A mark's pixels grown over its soft rim and closed (section C).
pub(super) fn grow_shape(shape: &Grid<bool>) -> Grid<bool> {
    let shape = morph(&morph(shape, &ellipse(GROW), true), &ellipse(2), true);
    morph(&shape, &ellipse(2), false)
}

/// The whole hole of a mark (see `donor`) and its half side, when its shape has a radius of `least`
/// or more. `r`: the spot's own radius, `part`: the frame the shape is of, with its float L.
pub(super) fn whole(part: &Part, cref: [f64; 2], shape: &Grid<bool>, half: usize, r: f64, least: f64) -> Option<(Grid<bool>, usize)> {
    if radius(shape) < least {
        return None;
    }
    let (l, _) = part.sub(&part.l, cref[0], cref[1], reference_reach(r))?;
    hole_of(&l, shape, half)
}

/// Where the grain comes from: the cleanest skin next to the mark, at the reference frame.
pub(super) fn grain_of(part: &Part, cref: [f64; 2], shape: &Grid<bool>, half: usize, r: f64) -> [f64; 2] {
    let side = 2 * half + 1;
    let px: Vec<(f64, f64)> = (0..side * side).filter(|&i| shape.d.get(i).copied().unwrap_or(false)).map(|i| ((i % side) as f64, (i / side) as f64)).collect();
    let ext = |f: fn(&(f64, f64)) -> f64| px.iter().map(f).fold(f64::NEG_INFINITY, f64::max) - px.iter().map(f).fold(f64::INFINITY, f64::min);
    let reach = (ext(|p| p.0).max(ext(|p| p.1)) + 5.0) as usize;
    let mut grain = [0.0; 2];
    if let Some((big, bo)) = part.lab_window(cref[0], cref[1], half + reach + 2) {
        let e = markness(&big, r);
        let mut best = f64::INFINITY;
        for a in 0..12 {
            let ang = f64::from(a * 30).to_radians();
            let d = [reach as f64 * ang.cos(), reach as f64 * ang.sin()];
            let mut sum = 0f64;
            for &(x, y) in &px {
                let sx = x - half as f64 + cref[0] - bo[0] as f64 + d[0];
                let sy = y - half as f64 + cref[1] - bo[1] as f64 + d[1];
                let ix = sx.round_ties_even().clamp(0.0, (e.w - 1) as f64) as usize;
                let iy = sy.round_ties_even().clamp(0.0, (e.h - 1) as f64) as usize;
                sum += f64::from(e.at(ix, iy));
            }
            let val = sum / px.len().max(1) as f64;
            if val < best {
                (grain, best) = (d, val);
            }
        }
    }
    grain
}

/// The darkest float L of the mark (its 2nd percentile), at the reference frame.
pub(super) fn darkest_of(part: &Part, cref: [f64; 2], shape: &Grid<bool>, half: usize) -> f32 {
    part.sub(&part.l, cref[0], cref[1], half)
        .and_then(|(l, _)| percentile(&l.d.iter().zip(&shape.d).filter(|(_, s)| **s).map(|(v, _)| *v).collect::<Vec<_>>(), 2.0))
        .unwrap_or(f32::NAN)
}

/// Section C and what D needs per spot; `None`: left alone (`NoMark` set on the spot).
fn plan(s: &mut Spot, cx: &Cx) -> Option<Planned> {
    let cuts = std::mem::take(&mut s.cuts);
    s.know_the_start();
    let rf = s.rf.as_ref()?;
    let n = cx.n;
    let (half, side) = (rf.half, 2 * rf.half + 1);
    let mut shape = Grid::<bool>::new(side, side);
    if s.seen > 0 {
        let seen = s.seen as f32;
        shape.d = s.votes.d.iter().map(|v| v / seen >= VOTE).collect();
    }
    if !shape.d.iter().any(|v| *v) {
        // The frames disagree about the mark (a faint one): its look at the reference frame alone.
        shape = rf.own_shape();
    }
    let shape = grow_shape(&shape);
    if !shape.d.iter().any(|v| *v) || half > MAX_HALF {
        s.left = Some(LeftAlone::NoMark);
        return None;
    }
    // A light smoothing of the offsets in time: the match's own jitter, not the motion (after the
    // votes, which were cast at the places as they were found).
    let offs: Vec<Option<[f64; 2]>> = (0..n).map(|k| Some((s.place.get(k).copied().flatten()?, s.at(k)?)).map(|(c, p)| [c[0] - p[0], c[1] - p[1]])).collect();
    let sm: Vec<Option<[f64; 2]>> = (0..n)
        .map(|k| {
            let o = offs.get(k).copied().flatten()?;
            let near: Vec<[f64; 2]> = (k.saturating_sub(1)..(k + 2).min(n)).filter_map(|j| offs.get(j).copied().flatten()).collect();
            let med = |c: usize| median_f64(&near.iter().map(|v| v[c]).collect::<Vec<_>>()).unwrap_or(o[c]);
            let m = [med(0) * 0.5 + o[0] * 0.5, med(1) * 0.5 + o[1] * 0.5];
            // (more than jitter is the track's own jump, where the mark is clear)
            Some(if s.clear(k) && (m[0] - o[0]).hypot(m[1] - o[1]) > 1.0 { o } else { m })
        })
        .collect();
    let place: Vec<Option<[f64; 2]>> = (0..n).map(|k| Some((sm.get(k).copied().flatten()?, s.at(k)?)).map(|(o, p)| [p[0] + o[0], p[1] + o[1]])).collect();
    let grain = grain_of(&rf.part, rf.cref, &shape, half, rf.at[2]);
    let wide = whole(&rf.part, rf.cref, &shape, half, rf.at[2], WIDE_MIN).and_then(|(hole, half)| {
        let mut d = Donors::new(hole.clone(), half)?;
        cuts.iter().for_each(|c| d.look(c));
        let (to, w) = d.choose()?;
        Some((hole, half, to, w))
    });
    let darkest = darkest_of(&rf.part, rf.cref, &shape, half);
    // How sure the place is, smoothed in time: a patch that lost its mark fades over a few frames.
    let good: Vec<bool> = (0..n).map(|k| s.score.get(k).is_some_and(|v| *v >= FIT_MIN) || s.edge.get(k).copied().unwrap_or(false)).collect();
    let conf: Vec<f32> = (0..n)
        .map(|k| {
            let lo = k.saturating_sub(HOLD + FADE);
            let gap = (lo..(k + HOLD + FADE + 1).min(n)).filter(|&j| good.get(j).copied().unwrap_or(false)).map(|j| j.abs_diff(k)).min();
            gap.map_or(0.0, |g| (1.0 - (g as f32 - HOLD as f32) / FADE as f32).clamp(0.0, 1.0))
        })
        .collect();
    let dev = sm.iter().map(|o| o.map(|o| o[0].hypot(o[1]))).collect();
    let mut laid = vec![(STAND, 1.0); n];
    if let Some((hole, half, _, _)) = &wide {
        for (k, l) in laid.iter_mut().enumerate() {
            if let Some(Some(to)) = s.reach.get(k) {
                *l = covering(hole, *half, &s.lin(rf, k, cx).0, to, STAND);
            }
        }
        // The largest of the frames next to it, then their mean: a hole does not jump.
        let near = |v: &[(f64, f64)], k: usize| v.get(k.saturating_sub(1)..(k + 2).min(n)).unwrap_or_default().to_vec();
        let most: Vec<(f64, f64)> = (0..n).map(|k| near(&laid, k).iter().fold((STAND, 1.0_f64), |a, b| (a.0.max(b.0), a.1.max(b.1)))).collect();
        laid = (0..n)
            .map(|k| {
                let v = near(&most, k);
                (v.iter().map(|a| a.0).sum::<f64>() / v.len() as f64, v.iter().map(|a| a.1).sum::<f64>() / v.len() as f64)
            })
            .collect();
    }
    Some(Planned { shape, place, offs: sm, good, conf, grain, wide, laid, darkest, dev, tether: 3.0 * rf.at[2] + 10.0 })
}

/// Whether the background (neither skin nor what lies over it) comes within `reach` pixels of `at`.
fn by_background(r: &FrameRecord, at: [f64; 2], reach: f64) -> bool {
    let cell = (r.roi[2].saturating_sub(r.roi[0])) as f64 / r.skin_res.max(1) as f64;
    let n = (reach / cell.max(1.0)).ceil() as i32;
    (-n..=n)
        .flat_map(|j| (-n..=n).map(move |i| (f64::from(i) * cell, f64::from(j) * cell)))
        .any(|(x, y)| x.hypot(y) <= reach && r.skin_at(at[0] + x, at[1] + y) < 0.2 && r.cover_at(at[0] + x, at[1] + y) < 0.2)
}

/// Spot `s`'s patch in frame `k`: its amount before the decision and the frame pixels (centres)
/// its warped shape covers above 0.25; `None` where it has none.
fn patch_pixels(s: &Spot, rf: &Reference, p: &Planned, k: usize, cx: &Cx, size: [usize; 2]) -> Option<(f64, Vec<[f64; 2]>)> {
    let (t, c) = (s.at(k)?, p.place.get(k).copied().flatten()?);
    let (lin, _) = s.lin(rf, k, cx);
    // At the contour a mark is seldom recognised, but there it is in plain sight and nothing covers it.
    if p.wide.is_some() && s.unknown(k) && !cx.records.get(k).and_then(Option::as_ref).is_some_and(|r| by_background(r, c, 2.0 * rf.at[2])) {
        return None;
    }
    let amount = if p.wide.is_some() {
        smoothstep(0.05, 0.2, s.turned(k))
    } else {
        smoothstep(0.12, 0.3, det(&lin).abs()) * smoothstep(0.0, 0.05, t[3]) * smoothstep(0.0, 1.0, f64::from(p.conf.get(k).copied().unwrap_or(0.0)))
    };
    if amount.is_nan() || amount <= 0.0 || wild(&lin) {
        return None;
    }
    let lin = if p.wide.is_some() { s.laid(p, &lin, k) } else { lin };
    let hf = rf.half as f64;
    let o = mul(&lin, [hf, hf]);
    let m = [[lin[0][0], lin[0][1], c[0] - o[0]], [lin[1][0], lin[1][1], c[1] - o[1]]];
    // Only the box the shape's square lands in can be covered.
    let side = (2 * rf.half + 1) as f64;
    let corners =
        [[0.0, 0.0], [side, 0.0], [0.0, side], [side, side]].map(|q| [m[0][0] * q[0] + m[0][1] * q[1] + m[0][2], m[1][0] * q[0] + m[1][1] * q[1] + m[1][2]]);
    let (lo, hi) =
        corners.iter().fold(([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]), |(l, h), q| ([l[0].min(q[0]), l[1].min(q[1])], [h[0].max(q[0]), h[1].max(q[1])]));
    if !(lo[0].is_finite() && lo[1].is_finite() && hi[0].is_finite() && hi[1].is_finite()) {
        return None;
    }
    let b = |v: f64, most: usize| (v.clamp(0.0, most as f64)) as usize;
    let rect = [b(lo[0] - 2.0, size[0]), b(lo[1] - 2.0, size[1]), b(hi[0] + 3.0, size[0]), b(hi[1] + 3.0, size[1])];
    let src = p.shape.map(|v| if v { 1.0f32 } else { 0.0 });
    let got = warp(&src, m, rect, false);
    let px: Vec<[f64; 2]> = (0..got.d.len())
        .filter(|&i| got.d.get(i).is_some_and(|v| *v > 0.25))
        .map(|i| [(rect[0] + i % got.w) as f64 + 0.5, (rect[1] + i / got.w) as f64 + 0.5])
        .collect();
    (!px.is_empty()).then_some((amount, px))
}
