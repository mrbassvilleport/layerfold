//! Spot healing, pass 3, large marks: the mark itself in a frame, by its redness.
//!
//! The fit finds a mark by the picture of it at its reference frame (`fit`, section B). A large pimple is a
//! dome: in a turn of the head its highlight goes, its shade falls elsewhere and its outline changes, and
//! the picture settles beside it, so a rim of red comes out from under the patch for a few frames. The
//! redness stays. Where the picture is not clear, the red patch of skin nearest the place that the fit has
//! says where the mark is ([`Seen::of`]), and how far it reaches says how large its hole has to be there
//! ([`covering`]).
//!
//! Everything is worked out on cells of an eighth of the mark's radius `r`: the redness is Lab's a less
//! the skin's own around the mark (its smooth mean over the skin further than `1.7 r`). What is grey beside
//! the skin (the background past the contour, hair, a ring) takes no part.

use super::fit::{Grid, Part, mul, stood};
use super::wide::reduce;

/// Directions a mark's reach is measured in.
const WAYS: usize = 16;
/// Lab units a mark is redder than its skin by, at least, and the share of its redness at the reference frame.
const LEAST: (f32, f32) = (2.5, 0.3);
/// The share of its own peak that belongs to the mark.
const RIM: f32 = 0.35;
/// Radii from the place: where the mark's peak may be, and what the mark ends within.
const NEAR: f64 = 1.5;
const END: f64 = 2.4;
/// How much smaller and larger than at the reference frame it may be (areas).
const SIZE: (f64, f64) = (0.12, 2.2);
/// Times its hole may grow in a frame.
const MOST: f64 = 1.6;

/// A mark as one frame shows it.
#[derive(Clone, Debug)]
pub(super) struct Seen {
    /// Its middle, frame pixels.
    pub(super) at: [f64; 2],
    peak: f32,
    area: f64,
    r: f64,
    /// The middles of its cells.
    cells: Vec<[f64; 2]>,
}

/// The direction `i` of [`WAYS`].
fn way(i: usize) -> [f64; 2] {
    let (s, c) = (std::f64::consts::TAU * i as f64 / WAYS as f64).sin_cos();
    [c, s]
}

/// How far the points `p` reach from `c` in every direction.
fn reach(p: impl Iterator<Item = [f64; 2]> + Clone, c: [f64; 2]) -> [f64; WAYS] {
    std::array::from_fn(|i| {
        let u = way(i);
        p.clone().map(|q| (q[0] - c[0]) * u[0] + (q[1] - c[1]) * u[1]).fold(0.0, f64::max)
    })
}

/// A plane's box-free Gaussian mean over what `keep` weighs, and the weight.
fn mean(v: &[f32], keep: &[f32], w: usize, h: usize, s: f64) -> (Vec<f32>, Vec<f32>) {
    let held = Grid { w, h, d: v.iter().zip(keep).map(|(v, k)| v * k).collect() };
    let den = super::fit::blur(&Grid { w, h, d: keep.to_vec() }, s).d;
    let num = super::fit::blur(&held, s).d;
    (num.iter().zip(&den).map(|(n, d)| n / d.max(1e-4)).collect(), den)
}

impl Seen {
    /// The mark of radius `r` near `at`, on skin of the colour `skin` (Lab₈ a, b). `like`: the same mark at its
    /// reference frame, and how much larger the face is now.
    pub(super) fn of(part: &Part, at: [f64; 2], r: f64, skin: [f32; 2], like: Option<(&Seen, f64)>) -> Option<Seen> {
        let z = ((r / 8.0).round() as usize).max(1);
        let half = (4.0 * r).ceil() as usize + z;
        let (win, o) = part.lab_window(at[0], at[1], half)?;
        let col: Vec<f32> = win.d.iter().flat_map(|c| [f32::from(c[1]) - 128.0, f32::from(c[2]) - 128.0]).collect();
        let (col, w, h) = reduce(&col, 2, win.w, win.h, z);
        let own = (skin[0] - 128.0).hypot(skin[1] - 128.0);
        let grey: Vec<bool> = col.chunks(2).map(|c| c[0].hypot(c[1]) < 0.55 * own).collect();
        // (the cells next to it are mixed with it)
        let grey = super::patch::dilate(&grey, w, h, if z == 1 { 2 } else { 1 });
        let place = |i: usize| [o[0] as f64 + ((i % w) as f64 + 0.5) * z as f64 - 0.5, o[1] as f64 + ((i / w) as f64 + 0.5) * z as f64 - 0.5];
        let far: Vec<f64> = (0..w * h).map(|i| (place(i)[0] - at[0]).hypot(place(i)[1] - at[1]) / r).collect();
        let on: Vec<f32> = grey.iter().map(|g| f32::from(u8::from(!g))).collect();
        let ring: Vec<f32> = on.iter().zip(&far).map(|(o, d)| if *d > 1.7 { *o } else { 0.0 }).collect();
        let a: Vec<f32> = col.chunks(2).map(|c| c[0]).collect();
        let (base, sure) = mean(&a, &ring, w, h, 1.2 * r / z as f64);
        let (soft, _) = mean(&a, &on, w, h, (0.12 * r / z as f64).max(0.5));
        let red: Vec<f32> = (0..w * h).map(|i| if grey[i] || sure[i] < 0.02 { f32::MIN } else { soft[i] - base[i] }).collect();
        // Of two marks the nearer.
        let worth = |i: &usize| red[*i] * (1.0 - 0.4 * (far[*i] / NEAR) as f32);
        let top = (0..w * h).filter(|&i| far[i] <= NEAR && red[i] > 0.0).max_by(|a, b| worth(a).total_cmp(&worth(b)))?;
        let peak = red[top];
        if peak < LEAST.0.max(like.map_or(0.0, |(l, _)| LEAST.1 * l.peak)) {
            return None;
        }
        let level = (RIM * peak).max(1.2);
        let (mut got, mut stack) = (vec![false; w * h], vec![top]);
        got[top] = true;
        while let Some(i) = stack.pop() {
            // A blush, a lip: no mark.
            if far[i] > END {
                return None;
            }
            let (x, y) = (i % w, i / w);
            let sides = [(x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1), (y > 0).then(|| i - w), (y + 1 < h).then(|| i + w)];
            for j in sides.into_iter().flatten().filter(|&j| red[j] > level) {
                if !std::mem::replace(&mut got[j], true) {
                    stack.push(j);
                }
            }
        }
        let cells: Vec<[f64; 2]> = (0..w * h).filter(|&i| got[i]).map(place).collect();
        let area = (cells.len() * z * z) as f64;
        if let Some((l, scale)) = like
            && !(SIZE.0..=SIZE.1).contains(&(area / (l.area * scale * scale)))
        {
            return None;
        }
        let n = cells.len() as f64;
        let at = [cells.iter().map(|c| c[0]).sum::<f64>() / n, cells.iter().map(|c| c[1]).sum::<f64>() / n];
        Some(Seen { at, peak, area, r, cells })
    }

    /// The radius it was looked for with.
    pub(super) fn radius(&self) -> f64 {
        self.r
    }

    /// How far it reaches from `c`.
    pub(super) fn reach(&self, c: [f64; 2]) -> [f64; WAYS] {
        reach(self.cells.iter().copied(), c)
    }
}

/// How far a mark reaches from its place in a frame.
pub(super) type Reach = [f64; WAYS];

/// How the hole `hole` (its half side `half`) has to lie on a frame where the skin's change is `lin` to cover a mark
/// that reaches `to`: the least its shorter axis may be of the longer one, and how many times larger it is.
pub(super) fn covering(hole: &Grid<bool>, half: usize, lin: &[[f64; 2]; 2], to: &Reach, least: f64) -> (f64, f64) {
    let side = 2 * half + 1;
    let pts: Vec<[f64; 2]> =
        hole.d.iter().enumerate().filter(|(_, v)| **v).map(|(i, _)| [(i % side) as f64 - half as f64, (i / side) as f64 - half as f64]).collect();
    let mut last = (1.0, MOST);
    for step in 0..=4 {
        let s = least + (1.0 - least) * f64::from(step) / 4.0;
        let m = stood(lin, s);
        let has = reach(pts.iter().map(|p| mul(&m, *p)), [0.0; 2]);
        // (the rim of a hole fills less than its middle)
        let g = to.iter().zip(&has).map(|(t, h)| (1.12 * t + 1.0) / h.max(1.0)).fold(1.0, f64::max).min(MOST);
        if g <= 1.0 {
            return (s, 1.0);
        }
        if g < last.1 - 1e-6 {
            last = (s, g);
        }
    }
    last
}
