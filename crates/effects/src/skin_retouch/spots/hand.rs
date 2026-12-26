//! Spots made by hand: the user pointed at a place, so there is nothing to find or to doubt. The
//! passes of the automatic spots (`track`, `fit`) look for the clearest mark near a track and
//! leave a spot alone in the whole clip when they are not sure; for a click that healed the shadow
//! next to a faint mark, or nothing. Here the click is the truth: the patch covers the clicked
//! place, on the clicked frame exactly there, and goes with the skin from there.
//!
//! **The anchor.** The clicked frame (a spot without a stored click: the frame whose mesh shows its
//! place largest) and the point on it. The shape is the mark there ([`shape_at`]): the part of
//! `markness` above a threshold that lies at the click and ends within reach, the thresholds
//! [`LEVELS`] tried in turn (a mark touching a shadow comes apart from it at a higher one, a faint
//! one shows at the last). A part that runs out of reach is a fold or a shadow, not the mark; with
//! none left the shape is a disc of [`PLAIN`] radii: what was clicked is covered whatever it is.
//! A click has one size and a large pimple may not fit it, whole or with its red rim; a rim left outside
//! the hole shines through as a pink trace. So a large round mark is also looked for in wider circles
//! ([`WIDER`]) and then measured once more by its own size ([`ROOM`]).
//!
//! **Every frame.** The mesh carries the anchor's point: `p_k = c_k + lin_k·(p − c)`, `c` the mean
//! of the [`NEAR`] mesh points nearest the anchor and `lin_k` their least-squares change. The mesh
//! slides on the skin by a few pixels, in profile by tens, so the picture corrects it ([`follow`]):
//! outwards from the anchor, how the skin around the place moved since the frame before. Then the
//! skin's own detail around the anchor (a band of the gray, weighted towards the middle), carried
//! by `lin_k`, is matched (normalised correlation) at every place around, and the smooth way
//! through all the frames with the best sum of matches is taken ([`way_through`]). Frame by frame
//! the patch would hop onto the next mark behind a strand of hair and stay there. It is always the
//! anchor's picture that is matched, so nothing drifts. The same is done along the mesh's own way,
//! and each stretch of frames takes the surer of the two ([`better`]). Where the match is not sure the correction
//! is the mean of the sure ones around, by distance in time. Frames whose mesh the model does not
//! vouch for are carried by its best guess ([`late_mesh`](super::late_mesh)) and healed only near a
//! sure match.
//!
//! **How much.** Per frame, not for the clip: the patch fades where the place turns away from the
//! camera or something covers it (both judged against the anchor, where the user saw it), and where
//! there is no mesh unless the match is sure. A frame that does not show the place is no reason to
//! leave the others. A large mark's patch keeps to the skin at the face's contour by itself (`wide`), so in
//! profile it stays, and only what lies over the face (the record's `cover`) takes it away.
//!
//! **A large mark** (its shape's radius is [`WIDE_MIN`] or more) gets its whole hole and a donor, as the
//! automatic spots do (see `donor`), looked for where the mesh carries it: a few pixels off the
//! exact place change nothing in the skin around.

use rayon::prelude::*;

use super::donor::{Cut, Donors, LOOKS, Place, WIDE_MIN};
use super::fit::{
    GROW, Grid, NEAR, Part, STAND, affine, blur, darkest_of, det, grain_of, grow_shape, mark_half, markness, mul, reference_reach, shape_half, smoothstep,
    stood, whole, wild,
};
use super::heal::{HealSpot, LeftAlone, SpotFit};
use super::track::front_of;
use super::{FrameRecord, ManualSpot, UvMap, gray_u8, median_f64};
use crate::util::unpremul;
use effectcraft_color::linear_to_srgb;
use effectcraft_raster::Image;

/// Markness (Lab units) a shape is cut at, in this order.
const LEVELS: [f32; 4] = [2.5, 4.0, 6.0, 1.6];
/// The mark lies within this many radii of the click (its nearest pixel), and is no wider.
const AT_CLICK: f64 = 0.7;
const WIDEST: f64 = 2.6;
/// Where no mark fits the spot, a large one is looked for in circles this many times wider. It is about
/// as wide each way (its area's diameter to its longer side): a fold or a shadow is not.
const WIDER: [f64; 2] = [1.4, 1.9];
const ROUND: f64 = 0.7;
/// A large mark is measured again with this many of its own radii (at most so many of the spot's), and
/// what is found then is taken up to this many times larger: more is a shadow around it.
const ROOM: (f64, f64, f64) = (1.6, 2.5, 1.5);
/// Radius of the shape where no mark is seen, in spot radii.
const PLAIN: f64 = 0.8;
/// Match score of a sure place, and the one below which a match says nothing.
const SURE: f64 = 0.4;
const VAGUE: f64 = 0.3;
/// Match score of the mark alone that settles its exact place.
const EXACT: f64 = 0.7;
/// What a step (see [`step_of`]) between two frames costs the way, squared, and the most of them.
const STIFF: f64 = 0.03;
const STRIDE: usize = 6;
/// What changing between the two ways costs ([`better`]), in matches.
const CHANGE: f64 = 1.0;
/// Gray levels above the skin around that still are skin.
const SHINE: f32 = 2.0;
/// Match score of the skin around between two neighbouring frames, and how far (in double steps)
/// it is looked for.
const ALIKE: f64 = 0.8;
const MOVE: i32 = 6;
/// How far the mesh may be from the place, in face heights: its model vouches for it, or not.
const VOUCHED: f64 = 0.06;
const UNSURE: f64 = 0.3;
/// Frames a patch takes to come and go.
const RAMP: usize = 4;
/// Longest stretch without a mesh (frames, each way) places are carried through.
const GAP: usize = 30;
/// Bytes of kept crops; spots past it are followed in further passes.
const CROP_BYTES: usize = 256 << 20;

/// A hand-made spot to follow.
#[derive(Clone, Copy, Debug)]
pub struct HandMark {
    /// Its place in the instance's list.
    pub index: usize,
    pub spot: ManualSpot,
    /// The clicked frame and layer pixel.
    pub click: Option<(usize, [f64; 2])>,
}

/// A frame's pixels as bytes, straight sRGB-encoded.
struct Pixels<'a> {
    img: &'a Image,
    linear: bool,
}

impl Pixels<'_> {
    fn rgb(&self, x: usize, y: usize) -> [u8; 3] {
        let Some(px) = self.img.data.get(y * self.img.width as usize + x) else { return [0; 3] };
        let (c, _) = unpremul(*px);
        let c = if self.linear { c.map(linear_to_srgb) } else { c };
        c.map(|v| (if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 } * 255.0).round() as u8)
    }

    fn part(&self, at: [f64; 2], reach: usize, with_l: bool) -> Option<Part> {
        if !(at[0].is_finite() && at[1].is_finite() && at[0].abs() < 1e7 && at[1].abs() < 1e7) {
            return None;
        }
        let r = reach as isize + 1;
        let (cx, cy) = (at[0].round() as isize, at[1].round() as isize);
        Part::cut_with(|x, y| self.rgb(x, y), self.img.width as usize, self.img.height as usize, [cx - r, cy - r, cx + r + 1, cy + r + 1], with_l)
    }
}

/// A frame's gray around the carried place, and the frame pixel of its first one.
struct Kept {
    org: [f64; 2],
    g: Grid<u8>,
}

impl Kept {
    fn of(px: &Pixels, at: [f64; 2], reach: usize) -> Option<Kept> {
        if !(at[0].is_finite() && at[1].is_finite() && at[0].abs() < 1e7 && at[1].abs() < 1e7) {
            return None;
        }
        let n = reach as isize;
        let [w, h] = [px.img.width as isize, px.img.height as isize];
        let (cx, cy) = (at[0].round() as isize, at[1].round() as isize);
        let (x0, x1, y0, y1) = ((cx - n).clamp(0, w), (cx + n + 1).clamp(0, w), (cy - n).clamp(0, h), (cy + n + 1).clamp(0, h));
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        let (gw, gh) = ((x1 - x0) as usize, (y1 - y0) as usize);
        let d = (0..gw * gh).into_par_iter().map(|i| gray_u8(&px.rgb(x0 as usize + i % gw, y0 as usize + i / gw)) as u8).collect();
        Some(Kept { org: [x0 as f64, y0 as f64], g: Grid { w: gw, h: gh, d } })
    }

    /// Bilinear at a frame point; `None` outside.
    fn at(&self, p: [f64; 2]) -> Option<f64> {
        let (x, y) = (p[0] - self.org[0], p[1] - self.org[1]);
        if !(x >= 0.0 && y >= 0.0 && x < (self.g.w.saturating_sub(1)) as f64 && y < (self.g.h.saturating_sub(1)) as f64) {
            return None;
        }
        let (ix, iy) = (x as usize, y as usize);
        let (fx, fy) = (x - ix as f64, y - iy as f64);
        let g = |x: usize, y: usize| f64::from(self.g.at(x, y));
        Some((g(ix, iy) * (1.0 - fx) + g(ix + 1, iy) * fx) * (1.0 - fy) + (g(ix, iy + 1) * (1.0 - fx) + g(ix + 1, iy + 1) * fx) * fy)
    }
}

/// How far the skin around `p` moved from frame `a` to `b`, near one of `guesses`: the best weighted
/// normalised correlation of the gray there (`None`: nothing alike enough).
fn moved(a: &Kept, b: &Kept, p: [f64; 2], r: f64, guesses: &[[f64; 2]]) -> Option<[f64; 2]> {
    let step = step_of(r);
    let n = ((2.5 * r + 6.0) / (2.0 * step)).ceil() as i32;
    let s2 = 2.0 * (f64::from(n) * 2.0 * step / 1.8).powi(2);
    let mut pts: Vec<([f64; 2], f64, f64)> = Vec::new();
    for y in -n..=n {
        for x in -n..=n {
            let q = [p[0] + f64::from(x) * 2.0 * step, p[1] + f64::from(y) * 2.0 * step];
            if let Some(v) = a.at(q) {
                pts.push((q, (-((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)) / s2).exp(), v));
            }
        }
    }
    let score = |d: [f64; 2]| -> f64 {
        let (mut w, mut u, mut v, mut uu, mut vv, mut uv) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for (q, k, x) in &pts {
            let Some(y) = b.at([q[0] + d[0], q[1] + d[1]]) else { continue };
            (w, u, v, uu, vv, uv) = (w + k, u + k * x, v + k * y, uu + k * x * x, vv + k * y * y, uv + k * x * y);
        }
        // Most of the patch has to be in the picture.
        if w < 0.6 * pts.iter().map(|p| p.1).sum::<f64>() || w <= 0.0 {
            return -1.0;
        }
        let (a, b) = (uu - u * u / w, vv - v * v / w);
        if a <= 0.02 * w || b <= 0.02 * w { -1.0 } else { (uv - u * v / w) / (a * b).sqrt() }
    };
    let mut best = (-1.0, [0.0; 2]);
    for g in guesses {
        for y in -MOVE..=MOVE {
            for x in -MOVE..=MOVE {
                let d = [g[0] + f64::from(x) * 2.0 * step, g[1] + f64::from(y) * 2.0 * step];
                let v = score(d);
                if v > best.0 {
                    best = (v, d);
                }
            }
        }
    }
    let mut size = step;
    while size > 0.2 {
        let mid = best.1;
        for (x, y) in [(-1.0, -1.0), (0.0, -1.0), (1.0, -1.0), (-1.0, 0.0), (1.0, 0.0), (-1.0, 1.0), (0.0, 1.0), (1.0, 1.0)] {
            let d = [mid[0] + x * size, mid[1] + y * size];
            let v = score(d);
            if v > best.0 {
                best = (v, d);
            }
        }
        if best.1 == mid {
            size /= 2.0;
        }
    }
    (best.0 >= ALIKE).then_some(best.1)
}

/// The gray's detail around a place in one frame, and the frame pixel of its first one.
struct Detail {
    org: [f64; 2],
    d: Grid<f32>,
}

impl Detail {
    /// The kept gray within `reach` of `at`, as [`of`](Self::of).
    fn cut(k: &Kept, at: [f64; 2], reach: usize, r: f64) -> Option<Detail> {
        let (x, y) = ((at[0].round() - k.org[0]) as isize, (at[1].round() - k.org[1]) as isize);
        let n = reach as isize;
        let (x0, x1) = ((x - n).clamp(0, k.g.w as isize) as usize, (x + n + 1).clamp(0, k.g.w as isize) as usize);
        let (y0, y1) = ((y - n).clamp(0, k.g.h as isize) as usize, (y + n + 1).clamp(0, k.g.h as isize) as usize);
        let (w, h) = (x1.checked_sub(x0)?, y1.checked_sub(y0)?);
        if w == 0 || h == 0 {
            return None;
        }
        let d = (0..w * h).map(|i| f32::from(k.g.at(x0 + i % w, y0 + i / w))).collect();
        Some(Detail::band([k.org[0] + x0 as f64, k.org[1] + y0 as f64], Grid { w, h, d }, r))
    }

    fn of(part: &Part, r: f64) -> Detail {
        let g = Grid { w: part.w, h: part.h, d: part.gray.iter().map(|v| f32::from(*v)).collect() };
        Detail::band([part.x0 as f64, part.y0 as f64], g, r)
    }

    /// The band of the gray between pixel noise and the skin's shading, without what shines above
    /// the skin: a strand of hair by the mark on the clicked frame would else be what is matched.
    fn band(org: [f64; 2], mut g: Grid<f32>, r: f64) -> Detail {
        let mut wide = blur(&g, 1.2 * r + 2.0);
        for _ in 0..3 {
            g.d.iter_mut().zip(&wide.d).for_each(|(v, w)| *v = v.min(w + SHINE));
            wide = blur(&g, 1.2 * r + 2.0);
        }
        let fine = blur(&g, (0.1 * r).max(0.8));
        let d = fine.d.iter().zip(&wide.d).map(|(a, b)| a - b).collect();
        Detail { org, d: Grid { w: g.w, h: g.h, d } }
    }

    /// Bilinear at a frame point; `None` outside.
    fn at(&self, p: [f64; 2]) -> Option<f64> {
        let (x, y) = (p[0] - self.org[0], p[1] - self.org[1]);
        if !(x >= 0.0 && y >= 0.0 && x < (self.d.w.saturating_sub(1)) as f64 && y < (self.d.h.saturating_sub(1)) as f64) {
            return None;
        }
        let (ix, iy) = (x as usize, y as usize);
        let (fx, fy) = (x - ix as f64, y - iy as f64);
        let g = |x: usize, y: usize| f64::from(self.d.at(x, y));
        Some((g(ix, iy) * (1.0 - fx) + g(ix + 1, iy) * fx) * (1.0 - fy) + (g(ix, iy + 1) * (1.0 - fx) + g(ix + 1, iy + 1) * fx) * fy)
    }
}

/// The anchor's detail: offsets from the place, weights and values (their weighted mean taken off).
struct Look {
    pts: Vec<([f64; 2], f64, f64)>,
    norm: f64,
}

impl Look {
    /// Weighted by a Gaussian of `sigma` pixels.
    fn of(d: &Detail, at: [f64; 2], r: f64, sigma: f64) -> Look {
        let n = template_half(r) as isize;
        let step = ((r / 8.0) as usize).max(1);
        let s2 = 2.0 * sigma * sigma;
        let mut pts: Vec<([f64; 2], f64, f64)> = Vec::new();
        for y in (-n..=n).step_by(step) {
            for x in (-n..=n).step_by(step) {
                let q = [x as f64, y as f64];
                if let Some(v) = d.at([at[0] + q[0], at[1] + q[1]]) {
                    pts.push((q, (-(q[0] * q[0] + q[1] * q[1]) / s2).exp(), v));
                }
            }
        }
        let w: f64 = pts.iter().map(|p| p.1).sum::<f64>().max(1e-9);
        let mean = pts.iter().map(|p| p.1 * p.2).sum::<f64>() / w;
        pts.iter_mut().for_each(|p| p.2 -= mean);
        let norm = pts.iter().map(|p| p.1 * p.2 * p.2).sum::<f64>().sqrt();
        Look { pts, norm }
    }

    /// The weighted normalised correlation of the look carried by `lin` to `q`.
    fn score(&self, d: &Detail, lin: &[[f64; 2]; 2], q: [f64; 2]) -> f64 {
        let (mut sw, mut s, mut s2, mut sv) = (0.0, 0.0, 0.0, 0.0);
        for (o, w, v) in &self.pts {
            let m = mul(lin, *o);
            let Some(x) = d.at([q[0] + m[0], q[1] + m[1]]) else { return -1.0 };
            sw += w;
            s += w * x;
            s2 += w * x * x;
            sv += w * v * x;
        }
        let var = s2 - s * s / sw.max(1e-9);
        // Less detail than a level's rounding is no picture to match.
        if var <= 0.02 * sw || self.norm * self.norm <= 0.02 * sw {
            return -1.0;
        }
        sv / (var.sqrt() * self.norm)
    }
}

fn template_half(r: f64) -> usize {
    (1.6 * r + 4.0).ceil() as usize
}

/// How far the place may lie from where the mesh carries it.
fn leash(r: f64) -> f64 {
    1.5 * r + 4.0
}

/// The grid places are compared on, in pixels.
fn step_of(r: f64) -> f64 {
    (r / 8.0).max(1.0)
}

/// How far around the carried place a frame is kept.
fn crop_reach(r: f64) -> usize {
    (leash(r) + 1.5 * template_half(r) as f64).ceil() as usize + 6
}

/// Where the mesh carries the anchor in a frame.
#[derive(Clone, Copy)]
struct Carried {
    at: [f64; 2],
    lin: [[f64; 2]; 2],
    /// How far off the mesh may be ([`VOUCHED`], [`UNSURE`]), pixels, and whether its model
    /// vouches for it.
    off: f64,
    vouched: bool,
    /// The frame has a mesh of its own.
    own: bool,
}

struct Anchor {
    frame: usize,
    /// The radius it is followed by, and the one its circle has.
    r: f64,
    shown: f64,
    half: usize,
    shape: Vec<bool>,
    grain: [f64; 2],
    /// A large mark's hole, its half side, the search for its donor and the frames of it.
    wide: Option<(Vec<bool>, usize, Donors, Vec<usize>)>,
    skin: [f32; 3],
    look: Look,
    /// The same of the mark alone, for its exact place.
    mark: Look,
    /// How squarely the mesh shows the place there, and how much skin the segmenter sees.
    facing: f64,
    seen: f64,
    tri: usize,
    way: Vec<Option<Carried>>,
}

struct Hand {
    mark: HandMark,
    frame: Option<usize>,
    anchor: Option<Anchor>,
    crops: Vec<Option<Kept>>,
    pass: usize,
    done: Option<HealSpot>,
}

/// Follows spots made by hand (see the module doc): [`new`](Self::new), [`anchor`](Self::anchor)
/// with every frame of [`anchors`](Self::anchors), then [`passes`](Self::passes) times every frame
/// in any order ([`add`](Self::add), [`end_pass`](Self::end_pass)), then [`finish`](Self::finish).
pub struct HandFitter<'a> {
    records: &'a [Option<FrameRecord>],
    uv: &'a UvMap,
    size: [usize; 2],
    spots: Vec<Hand>,
    passes: usize,
}

impl<'a> HandFitter<'a> {
    pub fn new(records: &'a [Option<FrameRecord>], uv: &'a UvMap, size: [usize; 2], marks: &[HandMark]) -> HandFitter<'a> {
        let mesh = |k: usize| records.get(k).and_then(Option::as_ref).and_then(FrameRecord::any_mesh);
        let spots = marks
            .par_iter()
            .map(|m| {
                let on = |k: usize| mesh(k).and_then(|p| uv.locate(p, f64::from(m.spot.u), f64::from(m.spot.v)).map(|(_, t)| (p, t)));
                let frame = m.click.map(|c| c.0).filter(|k| on(*k).is_some()).or_else(|| {
                    let show = |k: usize| on(k).and_then(|(p, t)| uv.tri_scale(p).get(t).copied()).filter(|s| *s > 0.0);
                    // The first of equals.
                    (0..records.len())
                        .filter_map(|k| show(k).map(|s| (k, s)))
                        .fold(None, |b: Option<(usize, f32)>, c| b.filter(|b| b.1 >= c.1).or(Some(c)))
                        .map(|b| b.0)
                });
                Hand { mark: *m, frame, anchor: None, crops: Vec::new(), pass: 0, done: None }
            })
            .collect();
        HandFitter { records, uv, size, spots, passes: 0 }
    }

    /// The frames [`anchor`](Self::anchor) wants, each once.
    pub fn anchors(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.spots.iter().filter_map(|s| s.frame).collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Frame `k` for the spots anchored on it; `offset`: the buffer's, added to layer pixels.
    pub fn anchor(&mut self, k: usize, img: &Image, linear: bool, offset: [f64; 2]) {
        if [img.width as usize, img.height as usize] != self.size {
            return;
        }
        let (records, uv) = (self.records, self.uv);
        let px = Pixels { img, linear };
        self.spots.par_iter_mut().filter(|s| s.frame == Some(k)).for_each(|s| s.anchor = anchor_of(records, uv, &s.mark, k, &px, offset));
        // Which pass keeps whose crops.
        let (mut pass, mut held) = (0, 0);
        for s in &mut self.spots {
            let Some(a) = &s.anchor else { continue };
            let bytes = a.way.iter().flatten().map(|c| (2 * crop_reach(a.r) + 2 * c.off as usize + 1).pow(2)).sum::<usize>();
            if held > 0 && held + bytes > CROP_BYTES {
                (pass, held) = (pass + 1, 0);
            }
            held += bytes;
            s.pass = pass;
            self.passes = pass + 1;
        }
    }

    /// How often every frame is wanted (0: no spot has a place on any frame).
    pub fn passes(&self) -> usize {
        self.passes
    }

    pub fn add(&mut self, pass: usize, k: usize, img: &Image, linear: bool) {
        if [img.width as usize, img.height as usize] != self.size || k >= self.records.len() {
            return;
        }
        let n = self.records.len();
        let px = Pixels { img, linear };
        let rec = self.records.get(k).and_then(Option::as_ref);
        self.spots.par_iter_mut().filter(|s| s.pass == pass).for_each(|s| {
            let Some(a) = &mut s.anchor else { return };
            if let (Some((.., donors, on)), Some(c)) = (&mut a.wide, a.way.get(k).copied().flatten())
                && on.contains(&k)
            {
                let place = Place {
                    rgb: &|x, y| px.rgb(x, y).map(f32::from),
                    size: [img.width as usize, img.height as usize],
                    at: c.at,
                    lin: c.lin,
                    others: &[],
                    skin: &|x, y| rec.is_none_or(|r| r.skin_at(x, y) >= 0.5),
                };
                if let Some(cut) = Cut::of(&place, donors.half()) {
                    donors.look(&cut);
                }
            }
            s.crops.resize_with(n, || None);
            let got = a.way.get(k).copied().flatten().and_then(|c| Kept::of(&px, c.at, crop_reach(a.r) + c.off as usize));
            if let Some(c) = s.crops.get_mut(k) {
                *c = got;
            }
        });
    }

    /// Every frame of `pass` was added: its spots are placed and their crops let go.
    pub fn end_pass(&mut self, pass: usize) {
        let (records, uv) = (self.records, self.uv);
        self.spots.par_iter_mut().filter(|s| s.pass == pass && s.anchor.is_some()).for_each(|s| {
            s.done = s.anchor.as_ref().map(|a| place(records, uv, &s.mark, a, &s.crops));
            s.crops = Vec::new();
        });
    }

    /// One spot per mark, in their order: one no frame shows is left alone.
    pub fn finish(self) -> Vec<HealSpot> {
        self.spots
            .into_iter()
            .map(|s| {
                s.done.unwrap_or_else(|| HealSpot {
                    fit: Some(SpotFit::left_alone(LeftAlone::NoMark)),
                    ..HealSpot::from_dense(s.mark.index, &[]).on_face(true, s.mark.spot.uv())
                })
            })
            .collect()
    }
}

fn anchor_of(records: &[Option<FrameRecord>], uv: &UvMap, m: &HandMark, k: usize, px: &Pixels, offset: [f64; 2]) -> Option<Anchor> {
    let rec = records.get(k)?.as_ref()?;
    let mesh = rec.any_mesh()?;
    let (on, tri) = uv.locate(mesh, f64::from(m.spot.u), f64::from(m.spot.v))?;
    // The click, unless the clip changed under it (the face was somewhere else then).
    let clicked = m.click.filter(|c| c.0 == k).map(|c| [c.1[0] + offset[0], c.1[1] + offset[1]]);
    let scale = uv.tri_scale(mesh);
    let sc = f64::from(scale.get(tri).copied().unwrap_or(0.0));
    let r = (f64::from(m.spot.r) * sc).clamp(1.5, (0.09 * f64::from(rec.face_h)).max(1.5));
    // (two looks at one frame place an unsure mesh a little apart)
    let near = leash(r).max(0.08 * f64::from(rec.face_h));
    let at = clicked.filter(|c| (c[0] - on[0]).hypot(c[1] - on[1]) <= near).unwrap_or(on);
    // (with room for a large mark's own size)
    let part = px.part(at, reference_reach(r) + 5 * r.ceil() as usize, true)?;
    let (at, shape, half, own) = shape_at(&part, at, r)?;
    // A large mark is followed by a picture of all of it: the click's circle holds a bit of its glossy core,
    // which looks different in every light, and the patch would stay behind in a turn.
    let by = own.map_or(r, |s| (ROOM.0 * s).max(r));
    let grid = Grid { w: 2 * half + 1, h: 2 * half + 1, d: shape };
    let grain = grain_of(&part, at, &grid, half, r);
    let (win, _) = part.lab_window(at[0], at[1], mark_half(r))?;
    let dark = darkest_of(&part, at, &grid, half);
    let hw = mark_half(r) as isize - half as isize;
    let around = |c: usize| {
        let v: Vec<f64> = (0..win.d.len())
            .filter(|i| {
                let (x, y) = ((i % win.w) as isize - hw, (i / win.w) as isize - hw);
                !(x >= 0 && y >= 0 && (x as usize) < grid.w && (y as usize) < grid.h && grid.at(x as usize, y as usize))
            })
            .filter_map(|i| win.d.get(i).and_then(|p| p.get(c)).map(|v| f64::from(*v)))
            .collect();
        median_f64(&v).map_or(128.0, |m| m as f32)
    };
    let skin = [dark, around(1), around(2)];
    let detail = Detail::of(&part, by);
    let (look, mark) = (Look::of(&detail, at, by, 0.6 * by + 2.0), Look::of(&detail, at, by, 0.25 * by + 1.0));
    let mut idx: Vec<usize> = (0..mesh.len()).collect();
    let far = |i: usize| mesh.get(i).map_or(f64::INFINITY, |p| (f64::from(p[0]) - at[0]).hypot(f64::from(p[1]) - at[1]));
    idx.sort_by(|a, b| far(*a).total_cmp(&far(*b)));
    idx.truncate(NEAR);
    let way = carry(records, k, at, &idx);
    let facing = sc / f64::from(front_of(&scale)).max(1e-6);
    let wide = whole(&part, at, &grid, half, r, WIDE_MIN).and_then(|(hole, half)| {
        // The clicked frame and frames spread over where the place is seen.
        let seen = |j: &usize| {
            let c = way.get(*j).copied().flatten().filter(|c| c.own && c.vouched && !wild(&c.lin));
            c.is_some_and(|c| records.get(*j).and_then(Option::as_ref).is_some_and(|r| r.skin_at(c.at[0], c.at[1]) >= 0.5))
        };
        let ks: Vec<usize> = (0..way.len()).filter(seen).collect();
        let mut on: Vec<usize> = (1..LOOKS).filter_map(|i| ks.get((2 * i - 1) * ks.len() / (2 * (LOOKS - 1))).copied()).chain([k]).collect();
        on.sort_unstable();
        on.dedup();
        Some((hole.d.clone(), half, Donors::new(hole, half)?, on))
    });
    Some(Anchor {
        frame: k,
        r: by,
        shown: own.map_or(r, |s| s.max(r)),
        half,
        shape: grid.d,
        grain,
        wide,
        skin,
        look,
        mark,
        facing,
        seen: f64::from(rec.skin_at(at[0], at[1])),
        tri,
        way,
    })
}

/// Where the mesh carries the point `at` of frame `k0` in every frame. A frame without a mesh
/// between two with one, at most [`GAP`] away each, lies between them.
fn carry(records: &[Option<FrameRecord>], k0: usize, at: [f64; 2], idx: &[usize]) -> Vec<Option<Carried>> {
    let pick = |k: usize| -> Option<Vec<[f64; 2]>> {
        let m = records.get(k)?.as_ref()?.any_mesh()?;
        idx.iter().map(|&i| m.get(i).map(|p| [f64::from(p[0]), f64::from(p[1])])).collect()
    };
    let mean = |p: &[[f64; 2]]| p.iter().fold([0.0; 2], |s, q| [s[0] + q[0] / p.len() as f64, s[1] + q[1] / p.len() as f64]);
    let Some(a) = pick(k0) else { return vec![None; records.len()] };
    let ca = mean(&a);
    let own: Vec<Option<Carried>> = (0..records.len())
        .map(|k| {
            let b = pick(k)?;
            let lin = affine(&a, &b).filter(|m| !wild(m) && det(m) > 0.05)?;
            let (cb, d) = (mean(&b), mul(&lin, [at[0] - ca[0], at[1] - ca[1]]));
            let rec = records.get(k)?.as_ref()?;
            let vouched = rec.mesh.is_some();
            let off = f64::from(rec.face_h) * if vouched { VOUCHED } else { UNSURE };
            Some(Carried { at: [cb[0] + d[0], cb[1] + d[1]], lin, off, vouched, own: true })
        })
        .collect();
    let near = |k: usize, back: bool| -> Option<(usize, Carried)> {
        (1..=GAP).find_map(|d| {
            let j = if back { k.checked_sub(d)? } else { k + d };
            own.get(j).copied().flatten().map(|c| (d, c))
        })
    };
    (0..records.len())
        .map(|k| {
            own.get(k).copied().flatten().or_else(|| {
                records.get(k)?.as_ref()?;
                let ((d0, a), (d1, b)) = (near(k, true)?, near(k, false)?);
                let t = d0 as f64 / (d0 + d1) as f64;
                let mix = |x: f64, y: f64| x + t * (y - x);
                let lin = [0, 1].map(|i| [0, 1].map(|j| mix(a.lin[i][j], b.lin[i][j])));
                Some(Carried { at: [mix(a.at[0], b.at[0]), mix(a.at[1], b.at[1])], lin, off: a.off.max(b.off), vouched: false, own: false })
            })
        })
        .collect()
}

/// The anchor's place (a mark's middle, or the click) and shape (see the module doc).
fn shape_at(part: &Part, at: [f64; 2], r: f64) -> Option<Shape> {
    let find = |r: f64, levels: &[f32]| {
        let (win, o) = part.lab_window(at[0], at[1], mark_half(r))?;
        let e = markness(&win, r);
        levels.iter().find_map(|t| component(&e, o, at, r, *t))
    };
    let size = |m: &([f64; 2], Pts)| (m.1.len() as f64 / std::f64::consts::PI).sqrt();
    let large = |m: &([f64; 2], Pts)| size(m) + GROW as f64 >= WIDE_MIN;
    let round = |m: &([f64; 2], Pts)| 2.0 * size(m) >= ROUND * extent(&m.1);
    let (mut mark, mut half) = (find(r, &LEVELS), shape_half(r));
    if mark.is_none()
        && let Some((m, own)) = WIDER.iter().find_map(|g| find(g * r, &LEVELS[..3]).filter(|m| large(m) && round(m)).map(|m| (m, g * r)))
    {
        (mark, half) = (Some(m), shape_half(own));
    }
    if let Some(s) = mark.as_ref().filter(|m| large(m)).map(size) {
        let own = (ROOM.0 * s).min(ROOM.1 * r);
        if let Some(m) = find(own, &LEVELS[..1]).filter(|m| own > r && (s..=ROOM.2 * s).contains(&size(m))) {
            (mark, half) = (Some(m), shape_half(own));
        }
    }
    let side = 2 * half + 1;
    let own = mark.as_ref().filter(|m| large(m)).map(size);
    let (c, pts) = mark.unwrap_or_else(|| {
        let d = (PLAIN * r).max(1.5);
        let q = d.ceil() as isize;
        let (cx, cy) = (at[0].round() as isize, at[1].round() as isize);
        (at, (-q..=q).flat_map(|y| (-q..=q).map(move |x| (cx + x, cy + y))).filter(|p| (p.0 as f64 - at[0]).hypot(p.1 as f64 - at[1]) <= d).collect())
    });
    let mut g = Grid::<bool>::new(side, side);
    let hf = half as isize;
    let (cx, cy) = (c[0].round() as isize, c[1].round() as isize);
    for (x, y) in pts {
        let (x, y) = (x - cx + hf, y - cy + hf);
        if x >= 0 && y >= 0 && (x as usize) < side && (y as usize) < side {
            g.set(x as usize, y as usize, true);
        }
    }
    let g = grow_shape(&g);
    // The shape is on whole pixels: so is the place it belongs to.
    g.d.iter().any(|v| *v).then_some(([cx as f64, cy as f64], g.d, half, own))
}

type Pts = Vec<(isize, isize)>;

/// The place, the shape around it, its half side, and a large mark's own radius.
type Shape = ([f64; 2], Vec<bool>, usize, Option<f64>);

/// The longer side of the box around.
fn extent(pts: &Pts) -> f64 {
    let ext = |f: fn(&(isize, isize)) -> isize| pts.iter().map(f).max().unwrap_or(0) - pts.iter().map(f).min().unwrap_or(0) + 1;
    ext(|p| p.0).max(ext(|p| p.1)) as f64
}

/// The mark at the click: the 8-connected part of `e > t` nearest it, when it ends within reach.
fn component(e: &Grid<f32>, o: [isize; 2], at: [f64; 2], r: f64, t: f32) -> Option<([f64; 2], Pts)> {
    let (w, h) = (e.w, e.h);
    let far = |i: usize| ((i % w) as f64 + o[0] as f64 - at[0]).hypot((i / w) as f64 + o[1] as f64 - at[1]);
    let reach = 1.6 * r + 3.0;
    let start =
        (0..w * h).filter(|&i| e.d.get(i).is_some_and(|v| *v > t)).min_by(|a, b| far(*a).total_cmp(&far(*b))).filter(|&i| far(i) <= AT_CLICK * r + 1.0)?;
    let mut seen = vec![false; w * h];
    let mut stack = vec![start];
    let mut pts: Pts = Vec::new();
    seen[start] = true;
    while let Some(i) = stack.pop() {
        if far(i) > reach {
            return None;
        }
        let (x, y) = ((i % w) as isize, (i / w) as isize);
        pts.push((x + o[0], y + o[1]));
        for (dx, dy) in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
            let (xx, yy) = (x + dx, y + dy);
            if xx < 0 || yy < 0 || xx as usize >= w || yy as usize >= h {
                continue;
            }
            let j = yy as usize * w + xx as usize;
            if !seen[j] && e.d.get(j).is_some_and(|v| *v > t) {
                seen[j] = true;
                stack.push(j);
            }
        }
    }
    if pts.len() < 4 || extent(&pts) > (WIDEST * r).max(5.0) {
        return None;
    }
    let n = pts.len() as f64;
    Some(([pts.iter().map(|p| p.0 as f64).sum::<f64>() / n, pts.iter().map(|p| p.1 as f64).sum::<f64>() / n], pts))
}

/// The place followed through the picture: the mesh's way (`a.way`) corrected frame by frame by how
/// the skin around moved and by the anchor's look near there, and the detail around it. A mesh of a
/// face in profile is off by a lot, and differently in every frame, while the picture moves
/// little between two frames; where the picture is lost (hair, a hand), the mesh's own motion goes on.
fn follow(a: &Anchor, crops: &[Option<Kept>]) -> (Vec<Option<Carried>>, Vec<Option<Detail>>) {
    let n = a.way.len();
    let mut way = a.way.clone();
    let mut detail: Vec<Option<Detail>> = Vec::new();
    detail.resize_with(n, || None);
    for back in [true, false] {
        let Some(mut prev) = a.way.get(a.frame).copied().flatten() else { continue };
        let (mut j, mut place) = (a.frame, prev.at);
        while let Some(k) = if back { j.checked_sub(1) } else { Some(j + 1).filter(|k| *k < n) } {
            let was = j;
            j = k;
            let Some(c) = a.way.get(k).copied().flatten() else { continue };
            let mesh = [c.at[0] - prev.at[0], c.at[1] - prev.at[1]];
            let (from, to) = (crops.get(was).and_then(Option::as_ref), crops.get(k).and_then(Option::as_ref));
            let seen = from.zip(to).and_then(|(f, t)| moved(f, t, place, a.r, &[[0.0; 2], mesh]));
            let d = seen.unwrap_or(mesh);
            prev = c;
            // Small steps add up: the anchor's own look takes them back.
            let settle = |at: [f64; 2]| {
                let here = Carried { at, ..c };
                let cut = to.and_then(|t| Detail::cut(t, at, crop_reach(a.r), a.r));
                let mut best: Option<(f64, [f64; 2])> = None;
                for (x, y) in (-6..=6).flat_map(|y| (-6..=6).map(move |x| (x, y))).filter(|_| cut.is_some()) {
                    let o = [f64::from(x) * 0.5 * step_of(a.r), f64::from(y) * 0.5 * step_of(a.r)];
                    let v = cut.as_ref().map_or(-1.0, |d| value(a, d, &here, o));
                    if v >= SURE && best.is_none_or(|b| v > b.0) {
                        best = Some((v, o));
                    }
                }
                (best.map(|b| [at[0] + b.1[0], at[1] + b.1[1]]), cut)
            };
            let at = [place[0] + d[0], place[1] + d[1]];
            let (found, mut cut) = settle(at);
            place = found.unwrap_or(at);
            // Carried away by a strand of hair, or not followed at all: from the mesh again.
            let far = (place[0] - c.at[0]).hypot(place[1] - c.at[1]) > c.off + leash(a.r);
            if far && found.is_none() && (c.vouched || seen.is_none()) {
                let again = settle(c.at);
                (place, cut) = (again.0.unwrap_or(c.at), again.1);
            }
            let here = Carried { at: place, ..c };
            if let (Some(w), Some(d)) = (way.get_mut(k), detail.get_mut(k)) {
                (*w, *d) = (Some(here), cut);
            }
        }
    }
    (way, detail)
}

/// The match of a place `o` off the carried one; of two that look alike, the nearer to it.
fn value(a: &Anchor, d: &Detail, c: &Carried, o: [f64; 2]) -> f64 {
    let far = o[0].hypot(o[1]) / leash(a.r);
    if far > 1.0 { -1.0 } else { a.look.score(d, &c.lin, [c.at[0] + o[0], c.at[1] + o[1]]) - 0.1 * far * far }
}

/// The corrections of the frames that show the place surely, and their matches: the smooth way through the clip, held
/// at the anchor, with the best sum of matches (dynamic programming over a grid of corrections).
fn way_through(a: &Anchor, way: &[Option<Carried>], crops: &[Option<Detail>]) -> Vec<Option<([f64; 2], f64)>> {
    let step = step_of(a.r);
    let half = (leash(a.r) / step).floor() as usize;
    let side = 2 * half + 1;
    let place_of = |i: usize| [((i % side) as f64 - half as f64) * step, ((i / side) as f64 - half as f64) * step];
    let gain: Vec<Option<Vec<f32>>> = (0..crops.len())
        .into_par_iter()
        .map(|k| {
            let (c, d) = (way.get(k).copied().flatten()?, crops.get(k)?.as_ref()?);
            Some((0..side * side).map(|i| (value(a, d, &c, place_of(i)) - VAGUE).max(0.0) as f32).collect())
        })
        .collect();
    let mut sure: Vec<Option<([f64; 2], f64)>> = vec![None; crops.len()];
    let ahead: Vec<usize> = (a.frame + 1..crops.len()).collect();
    let behind: Vec<usize> = (0..a.frame).rev().collect();
    for frames in [ahead, behind] {
        let mut sum = vec![f32::NEG_INFINITY; side * side];
        if let Some(s) = sum.get_mut(half * side + half) {
            *s = 0.0;
        }
        let mut from: Vec<Vec<u32>> = Vec::with_capacity(frames.len());
        for &k in &frames {
            let (across, x_from) = best_step(&sum, side, 1);
            let (mut both, y_from) = best_step(&across, side, side);
            from.push(y_from.iter().map(|&j| x_from.get(j as usize).copied().unwrap_or(j)).collect());
            if let Some(g) = gain.get(k).and_then(Option::as_ref) {
                both.iter_mut().zip(g).for_each(|(s, g)| *s += g);
            }
            sum = both;
        }
        let mut at = (0..sum.len()).fold(half * side + half, |b, i| if sum.get(i) > sum.get(b) { i } else { b });
        for (&k, from) in frames.iter().zip(&from).rev() {
            if let (Some(c), Some(d)) = (way.get(k).copied().flatten(), crops.get(k).and_then(Option::as_ref)) {
                // Below a pixel.
                let (mut o, mut size) = (place_of(at), step);
                let mut best = value(a, d, &c, o);
                while size > 0.3 {
                    size /= 2.0;
                    let mid = o;
                    for (x, y) in [(-1.0, -1.0), (0.0, -1.0), (1.0, -1.0), (-1.0, 0.0), (1.0, 0.0), (-1.0, 1.0), (0.0, 1.0), (1.0, 1.0)] {
                        let q = [mid[0] + x * size, mid[1] + y * size];
                        let v = value(a, d, &c, q);
                        if v > best {
                            (best, o) = (v, q);
                        }
                    }
                }
                // The skin around leads there; a tiny mark's exact place is its own.
                let mut near: Option<(f64, [f64; 2])> = None;
                for (x, y) in (-6..=6).flat_map(|y| (-6..=6).map(move |x| (f64::from(x) * 0.5 * step, f64::from(y) * 0.5 * step))) {
                    let q = [o[0] + x, o[1] + y];
                    let v = a.mark.score(d, &c.lin, [c.at[0] + q[0], c.at[1] + q[1]]) - 0.02 * (x * x + y * y) / (step * step);
                    if v >= EXACT && near.is_none_or(|b| v > b.0) {
                        near = Some((v, q));
                    }
                }
                if let Some(m) = near {
                    (best, o) = (best.max(SURE), m.1);
                }
                if let Some(s) = sure.get_mut(k).filter(|_| best >= SURE) {
                    *s = Some((o, best));
                }
            }
            at = from.get(at).map_or(at, |f| *f as usize);
        }
    }
    if let Some(s) = sure.get_mut(a.frame) {
        *s = Some(([0.0; 2], 1.0));
    }
    sure
}

/// A way the place may have gone, and the frames it is surely seen on along it.
struct Way {
    way: Vec<Option<Carried>>,
    sure: Vec<Option<([f64; 2], f64)>>,
}

/// Which of the two ways to take in each frame: the one that shows the place more surely, changed
/// ([`CHANGE`]) only where that lasts. The mesh's holds along an edge (the jaw), where the picture
/// slides, and behind hair; the picture's holds in profile, where the mesh is off.
fn better(ways: &[Way; 2], n: usize) -> Vec<usize> {
    let gain = |w: usize, k: usize| ways[w].sure.get(k).copied().flatten().map_or(0.0, |s| s.1 - VAGUE);
    let mut sum = [0.0f64; 2];
    let mut from: Vec<[usize; 2]> = Vec::with_capacity(n);
    for k in 0..n {
        let stay = |w: usize| if sum[w] >= sum[1 - w] - CHANGE { (sum[w], w) } else { (sum[1 - w] - CHANGE, 1 - w) };
        let (a, b) = (stay(0), stay(1));
        from.push([a.1, b.1]);
        sum = [a.0 + gain(0, k), b.0 + gain(1, k)];
    }
    let mut w = usize::from(sum[1] > sum[0]);
    let mut out = vec![0; n];
    for (o, f) in out.iter_mut().zip(&from).rev() {
        *o = w;
        w = f[w];
    }
    out
}

/// One axis (`stride` apart) of a frame's step: the best sum that reaches each place, and from where.
fn best_step(sum: &[f32], side: usize, stride: usize) -> (Vec<f32>, Vec<u32>) {
    (0..sum.len())
        .map(|i| {
            let x = (i / stride) % side;
            (x.saturating_sub(STRIDE)..=(x + STRIDE).min(side - 1)).fold((f32::NEG_INFINITY, i as u32), |b, y| {
                let j = i + y * stride - x * stride;
                let v = sum.get(j).copied().unwrap_or(f32::NEG_INFINITY) - STIFF as f32 * (y.abs_diff(x) as f32).powi(2);
                if v > b.0 { (v, j as u32) } else { b }
            })
        })
        .unzip()
}

fn place(records: &[Option<FrameRecord>], uv: &UvMap, m: &HandMark, a: &Anchor, crops: &[Option<Kept>]) -> HealSpot {
    let n = records.len();
    let by_mesh = || {
        let cut = |k: usize| Detail::cut(crops.get(k)?.as_ref()?, a.way.get(k).copied().flatten()?.at, crop_reach(a.r), a.r);
        let detail: Vec<Option<Detail>> = (0..n).into_par_iter().map(cut).collect();
        Way { sure: way_through(a, &a.way, &detail), way: a.way.clone() }
    };
    let by_picture = || {
        let (way, detail) = follow(a, crops);
        Way { sure: way_through(a, &way, &detail), way }
    };
    let (m0, m1) = rayon::join(by_mesh, by_picture);
    let ways = [m0, m1];
    let which = better(&ways, n);
    let of = |k: usize| which.get(k).and_then(|w| ways.get(*w));
    let way: Vec<Option<Carried>> = (0..n).map(|k| of(k)?.way.get(k).copied().flatten()).collect();
    let sure: Vec<Option<[f64; 2]>> = (0..n).map(|k| of(k)?.sure.get(k).copied().flatten().map(|s| s.0)).collect();
    // Corrections are to a way: only those of the same one lie between each other.
    let known: [Vec<(usize, [f64; 2])>; 2] = [0, 1].map(|w| ways[w].sure.iter().enumerate().filter_map(|(k, s)| s.map(|s| (k, s.0))).collect());
    let between = |k: usize| -> [f64; 2] {
        let known = &known[which.get(k).copied().unwrap_or(0)];
        let i = known.partition_point(|p| p.0 <= k);
        match (i.checked_sub(1).and_then(|i| known.get(i)), known.get(i)) {
            (Some(p), Some(q)) => {
                let t = (k - p.0) as f64 / (q.0 - p.0) as f64;
                [p.1[0] + t * (q.1[0] - p.1[0]), p.1[1] + t * (q.1[1] - p.1[1])]
            }
            (Some(p), None) | (None, Some(p)) => p.1,
            (None, None) => [0.0; 2],
        }
    };
    let off: Vec<[f64; 2]> = (0..n).map(between).collect();
    let off: Vec<[f64; 2]> = (0..n)
        .map(|k| {
            let o = off.get(k).copied().unwrap_or([0.0; 2]);
            // The match's own jitter, not the motion; the clicked frame stays exact.
            if k == a.frame {
                return o;
            }
            if (k.saturating_sub(1)..(k + 2).min(n)).any(|j| which.get(j) != which.get(k)) {
                return o;
            }
            let near = off.get(k.saturating_sub(1)..(k + 2).min(n)).unwrap_or(&[]);
            [0, 1].map(|c| 0.5 * o[c] + 0.5 * median_f64(&near.iter().map(|v| v[c]).collect::<Vec<_>>()).unwrap_or(o[c]))
        })
        .collect();
    // What the user saw on the clicked frame is enough on the others.
    let part = |lo: f64, hi: f64, at_anchor: f64, v: f64| {
        let hi = hi.min(at_anchor).max(0.05);
        smoothstep(lo.min(0.5 * hi), hi, v)
    };
    let large = a.wide.is_some();
    let raw: Vec<f64> = (0..n)
        .map(|k| {
            let (Some(c), Some(rec), Some(o)) = (way.get(k).copied().flatten(), records.get(k).and_then(Option::as_ref), off.get(k)) else { return 0.0 };
            let at = [c.at[0] + o[0], c.at[1] + o[1]];
            let faces = match rec.any_mesh().filter(|_| c.own) {
                Some(mesh) => {
                    let s = uv.tri_scale(mesh);
                    let (lo, hi) = if large { (0.1, 0.3) } else { (0.25, 0.5) };
                    part(lo, hi, a.facing, f64::from(s.get(a.tri).copied().unwrap_or(0.0)) / f64::from(front_of(&s)).max(1e-6))
                }
                None if sure.get(k).is_some_and(Option::is_some) => 1.0,
                None => 0.0,
            };
            // A mesh the model does not vouch for only carries: the picture says whether the place is there.
            let near = sure.get(k.saturating_sub(RAMP)..(k + RAMP + 1).min(n)).is_some_and(|s| s.iter().any(Option::is_some));
            if !c.vouched && !near {
                return 0.0;
            }
            if large {
                // Its patch keeps to the skin at the face's contour by itself.
                return faces * (1.0 - smoothstep(0.3, 0.6, f64::from(rec.cover_at(at[0], at[1]))));
            }
            faces * part(0.25, 0.6, a.seen, f64::from(rec.skin_at(at[0], at[1])))
        })
        .collect();
    let amount = |k: usize| -> f64 {
        if k == a.frame {
            return 1.0;
        }
        // One frame's slip of the segmenter is no reason to blink; a longer gap is faded into.
        let near = raw.get(k.saturating_sub(2)..(k + 3).min(n)).unwrap_or(&[]);
        let mid = median_f64(near).unwrap_or(0.0);
        let gap = (1..=RAMP).find(|d| [k.checked_sub(*d), Some(k + d)].into_iter().flatten().any(|j| raw.get(j).is_some_and(|v| *v < 0.05)));
        let here = raw.get(k).copied().unwrap_or(0.0);
        if here < 0.05 && mid < 0.05 { 0.0 } else { mid * gap.map_or(1.0, |d| (d as f64 / RAMP as f64).max(if mid >= 0.5 && here >= 0.5 { 0.5 } else { 0.0 })) }
    };
    let mut places = vec![None; n];
    let mut fits = vec![None; n];
    for k in 0..n {
        let (Some(c), Some(o)) = (way.get(k).copied().flatten(), off.get(k)) else { continue };
        let v = amount(k);
        if v <= 0.02 {
            continue;
        }
        let at = [(c.at[0] + o[0]) as f32, (c.at[1] + o[1]) as f32];
        let r = a.shown * det(&c.lin).abs().sqrt();
        if let (Some(p), Some(f)) = (places.get_mut(k), fits.get_mut(k)) {
            *p = Some([at[0], at[1], r as f32, v as f32]);
            let lin = if large { stood(&c.lin, STAND) } else { c.lin };
            *f = Some([at[0], at[1], lin[0][0] as f32, lin[0][1] as f32, lin[1][0] as f32, lin[1][1] as f32, v as f32]);
        }
    }
    let wide = a.wide.as_ref().and_then(|(hole, half, donors, _)| Some((hole, *half, donors.choose()?)));
    let fit = match wide {
        Some((hole, half, (to, w))) => SpotFit::healed(half, hole.clone(), to.map(|v| v as f32), a.skin, &fits).map(|f| f.widened(Some(w))),
        None => SpotFit::healed(a.half, a.shape.clone(), a.grain.map(|v| v as f32), a.skin, &fits),
    };
    let fit = fit.filter(|f| f.frames() > 0).unwrap_or_else(|| SpotFit::left_alone(LeftAlone::NoMark));
    HealSpot { fit: Some(fit), ..HealSpot::from_dense(m.index, &places).on_face(true, m.spot.uv()) }
}
