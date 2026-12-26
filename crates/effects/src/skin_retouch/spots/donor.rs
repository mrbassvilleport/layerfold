//! Large marks, once for the clip: the whole hole (the voted shape is only what is darker or redder
//! than the skin) and the donor, the clean skin beside the mark whose pattern the fill of `wide`
//! carries over. Every distance is a share of the mark's radius `r = √(area/π)`, in pixels of the
//! reference frame.
//!
//! **The hole** ([`hole_of`]). A glossy pimple's highlight is lighter than the skin, so no frame votes
//! for it, and left outside the hole it stays as a light dot that the fill spreads into a wedge. A
//! highlight: `gauss(L, 0.08 r) − gauss(L, 1.2 r) > 3` within `0.35 r` of the shape (farther out the same
//! brightness is only a lit bit of skin, and following it wipes out folds), joined to the shape. The
//! whole is grown by `0.22 r`: a large mark's soft rim is as wide as the mark is large.
//!
//! **The donor** ([`Donors`]). One direction for the whole clip: a donor chosen per frame would
//! make the pattern swim. [`LOOKS`] frames spread over the clip ([`Cut`]) each give a price to the hole
//! moved by 2.3, 2.9 and 3.5 `r` in 24 directions; the lowest `worst + mean` wins. One frame is not enough:
//! what is clean skin on it may lie on hair or on the lips in another. The price is 99 where the
//! place touches the mark itself, another spot or what is not skin, else
//! `0.5·|Δ mean Lab|₁ + Σ std Lab + 12·Σ|ln((std + 0.15)/(ring's + 0.15))|` over the pattern's three
//! bands (finer than 0.06, 0.14 and 0.3 `r`) `+ 2·dip + 5·max(0, 98th percentile of the blotches −
//! the ring's 80th)`. `dip` is how far the light on the way from the mark leaves a straight line: a
//! fold lies between, and beyond it the skin is another. The ring is the clean skin from 0.3 to
//! 1.4 `r` around the hole; it also gives the limits ([`Wide::calm`], [`Wide::fine`], medians over
//! the frames). A donor whose worst price is above 24 is trusted less, down to a fifth at 38.

use super::super::reflect101;
use super::fit::{Grid, morph};
use super::heal::MAX_HALF;
use super::patch::{dilate, gblur};
use super::wide::{Around, Wide, cell_at, reduce, soft_lab, tone};
use super::{ellipse, lab, median_f64, percentile};

/// Radius of a voted shape from which the mark gets the fill of `wide`, pixels of the analysed frame.
pub(super) const WIDE_MIN: f64 = 8.0;
/// Frames a donor is chosen over.
pub(super) const LOOKS: usize = 5;
const SHINE: (f64, f64, f32, f64) = (0.08, 1.2, 3.0, 0.35);
const GROW: f64 = 0.22;
const AWAY: [f64; 3] = [2.3, 2.9, 3.5];
const TURNS: usize = 24;
/// Price of a place that cannot be a donor.
const NEVER: f64 = 99.0;

/// The radius of a shape's area.
pub(super) fn radius(shape: &Grid<bool>) -> f64 {
    (shape.d.iter().filter(|v| **v).count() as f64 / std::f64::consts::PI).sqrt()
}

/// The hole of a large mark (see the module doc) and its half side. `l`: float L around the mark,
/// a square of odd side with the mark's centre in the middle. `None`: too large to store.
pub(super) fn hole_of(l: &Grid<f32>, shape: &Grid<bool>, half: usize) -> Option<(Grid<bool>, usize)> {
    let r = radius(shape);
    let (near, grow) = (((SHINE.3 * r).round() as usize).max(1), ((GROW * r).round() as usize).max(1));
    if r < 1.0 || l.w == 0 || l.h == 0 {
        return None;
    }
    let h2 = half + near + grow + 1;
    let side = 2 * h2 + 1;
    let mut wide = Grid::<bool>::new(side, side);
    for (i, _) in shape.d.iter().enumerate().filter(|(_, v)| **v) {
        wide.set(i % shape.w + h2 - half, i / shape.w + h2 - half, true);
    }
    let z = ((r / 16.0) as usize).max(1);
    let (cells, cw, ch) = reduce(&l.d, 1, l.w, l.h, z);
    let (a, b) = (gblur(&cells, cw, ch, 1, (SHINE.0 * r / z as f64).max(0.3)), gblur(&cells, cw, ch, 1, SHINE.1 * r / z as f64));
    let up: Vec<f32> = a.iter().zip(&b).map(|(a, b)| a - b).collect();
    let zone = morph(&wide, &ellipse(near), true);
    let shine = |x: usize, y: usize| -> bool {
        let at = |v: usize, n: usize| (n / 2 + v).checked_sub(h2).filter(|v| *v < n);
        let (Some(lx), Some(ly)) = (at(x, l.w), at(y, l.h)) else { return false };
        zone.at(x, y) && cell_at::<1>(&up, cw, ch, z, lx, ly)[0] > SHINE.2
    };
    let mut stack: Vec<usize> = (0..side * side).filter(|&i| wide.d[i]).collect();
    while let Some(i) = stack.pop() {
        let (x, y) = (i % side, i / side);
        for yy in y.saturating_sub(1)..(y + 2).min(side) {
            for xx in x.saturating_sub(1)..(x + 2).min(side) {
                if !wide.at(xx, yy) && shine(xx, yy) {
                    wide.set(xx, yy, true);
                    stack.push(yy * side + xx);
                }
            }
        }
    }
    let wide = morph(&wide, &ellipse(grow), true);
    // The square cut to what it holds.
    let far = |i: usize| (i % side).abs_diff(h2).max((i / side).abs_diff(h2));
    let h = (0..side * side).filter(|&i| wide.d[i]).map(far).max()? + 1;
    if h > MAX_HALF {
        return None;
    }
    let cut = 2 * h + 1;
    let d =
        (0..cut * cut).map(|i| (i % cut + h2).checked_sub(h).zip((i / cut + h2).checked_sub(h)).is_some_and(|(x, y)| x < side && y < side && wide.at(x, y)));
    Some((Grid { w: cut, h: cut, d: d.collect() }, h))
}

/// A frame as a donor is looked for on it.
pub(super) struct Place<'a> {
    /// The straight sRGB-encoded colour of a frame pixel, 0..255.
    pub(super) rgb: &'a (dyn Fn(usize, usize) -> [f32; 3] + Sync),
    pub(super) size: [usize; 2],
    /// The mark's place and the skin's change from the reference frame.
    pub(super) at: [f64; 2],
    pub(super) lin: [[f64; 2]; 2],
    /// The other spots of the frame: `x, y`, radius of the hole.
    pub(super) others: &'a [[f64; 3]],
    /// Whether a frame point is skin.
    pub(super) skin: &'a (dyn Fn(f64, f64) -> bool + Sync),
}

/// A frame around a mark laid back onto the reference frame: what a donor is looked for on once the
/// mark's hole is known. (The hole must be the final one: a place that is clean skin for a smaller hole can
/// lie on the lips when both are scaled up.)
pub(super) struct Cut {
    /// The square's half side, the mark in the middle.
    half: usize,
    col: Vec<[u8; 3]>,
    /// Skin that no other spot lies on.
    free: Vec<bool>,
}

impl Cut {
    /// Half side for a hole of radius `r`: the farthest donor and the skin its tone is taken from.
    pub(super) fn reach(r: f64) -> usize {
        ((AWAY[2] + 1.7) * r).ceil() as usize + 2
    }

    pub(super) fn of(p: &Place, half: usize) -> Option<Cut> {
        let sane = p.at.iter().chain(p.lin.iter().flatten()).all(|v| v.is_finite() && v.abs() < 1e7);
        if !sane || p.size.contains(&0) {
            return None;
        }
        let (h, side) = (half as f64, 2 * half + 1);
        let at = |i: usize| {
            let (x, y) = ((i % side) as f64 - h, (i / side) as f64 - h);
            [p.at[0] + p.lin[0][0] * x + p.lin[0][1] * y, p.at[1] + p.lin[1][0] * x + p.lin[1][1] * y]
        };
        let col = (0..side * side).map(|i| {
            let q = at(i);
            let (x, y) = (q[0].floor(), q[1].floor());
            let (fx, fy) = ((q[0] - x) as f32, (q[1] - y) as f32);
            let g = |dx: isize, dy: isize| (p.rgb)(reflect101(x as isize + dx, p.size[0]), reflect101(y as isize + dy, p.size[1]));
            let (a, b, c, d) = (g(0, 0), g(1, 0), g(0, 1), g(1, 1));
            std::array::from_fn(|k| ((a[k] * (1.0 - fx) + b[k] * fx) * (1.0 - fy) + (c[k] * (1.0 - fx) + d[k] * fx) * fy).round() as u8)
        });
        let free = (0..side * side).map(|i| {
            let q = at(i);
            !p.others.iter().any(|o| (o[0] - q[0]).hypot(o[1] - q[1]) <= o[2]) && (p.skin)(q[0], q[1])
        });
        Some(Cut { half, col: col.collect(), free: free.collect() })
    }

    pub(super) fn bytes(&self) -> usize {
        self.col.len() * 4
    }
}

/// The search for a mark's donor.
pub(super) struct Donors {
    hole: Vec<bool>,
    r: f64,
    /// The searched window's half side.
    half: usize,
    to: Vec<[isize; 2]>,
    prices: Vec<Vec<f64>>,
    calm: Vec<f64>,
    fine: Vec<f64>,
}

impl Donors {
    /// For a hole of half side `half`; `None` for an empty one.
    pub(super) fn new(hole: Grid<bool>, half: usize) -> Option<Donors> {
        let r = radius(&hole);
        if r < 1.0 {
            return None;
        }
        let h = Cut::reach(r);
        let side = 2 * h + 1;
        let mut wide = vec![false; side * side];
        for (i, _) in hole.d.iter().enumerate().filter(|(_, v)| **v) {
            let at = |v: usize| (v + h).checked_sub(half).filter(|v| *v < side);
            if let (Some(x), Some(y)) = (at(i % hole.w), at(i / hole.w)) {
                wide[y * side + x] = true;
            }
        }
        let to: Vec<[isize; 2]> = AWAY
            .iter()
            .flat_map(|d| (0..TURNS).map(move |t| (d * r, (t as f64 * 360.0 / TURNS as f64).to_radians())))
            .map(|(d, t)| [(d * t.cos()).round() as isize, (d * t.sin()).round() as isize])
            .collect();
        Some(Donors { hole: wide, r, half: h, prices: vec![Vec::new(); to.len()], to, calm: Vec::new(), fine: Vec::new() })
    }

    /// The half side a [`Cut`] must have to be looked at whole.
    pub(super) fn half(&self) -> usize {
        self.half
    }

    /// Looks at one frame. What the cut does not reach is no place for a donor.
    pub(super) fn look(&mut self, cut: &Cut) {
        let (h, side, r) = (self.half as f64, 2 * self.half + 1, self.r);
        let n = side * side;
        let from = |i: usize| -> Option<usize> {
            let at = |v: usize| (v + cut.half).checked_sub(self.half).filter(|v| *v <= 2 * cut.half);
            Some(at(i / side)? * (2 * cut.half + 1) + at(i % side)?)
        };
        let col: Vec<f32> = (0..n).flat_map(|i| from(i).and_then(|j| cut.col.get(j)).copied().unwrap_or_default().map(f32::from)).collect();
        let mut keep: Vec<f32> =
            (0..n).map(|i| f32::from(u8::from(!self.hole[i] && from(i).and_then(|j| cut.free.get(j)).copied().unwrap_or(false)))).collect();
        let grown = |share: f64| dilate(&self.hole, side, side, ((share * r) as usize).max(1));
        let soft = soft_lab(&col, side, side);
        let near: Vec<bool> = grown(0.35).iter().zip(&keep).map(|(g, k)| *g && *k > 0.0).collect();
        if let Some(a) = Around::of(&soft, &near) {
            a.drop(&soft, &mut keep, side, side);
        }
        let ring: Vec<usize> = grown(1.4).iter().zip(grown(0.3)).enumerate().filter(|(i, (a, b))| **a && !*b && keep[*i] > 0.0).map(|(i, _)| i).collect();
        if ring.len() < 30 {
            return;
        }
        // The colour, the pattern in three bands, its blotches, and the light under everything.
        let labs: Vec<f32> = col.chunks(3).flat_map(|c| lab(&[c[0] / 255.0, c[1] / 255.0, c[2] / 255.0])).collect();
        let own = tone::<3>(&col, &keep, side, side, r);
        let det: Vec<f32> = col.iter().zip(&own).map(|(c, t)| c - t).collect();
        let mid = gblur(&det, side, side, 3, (0.1 * r).max(0.3));
        let grey: Vec<f32> = det.chunks(3).map(|c| (c[0] + c[1] + c[2]) / 3.0).collect();
        let steps: Vec<Vec<f32>> = [0.06, 0.14, 0.3].iter().map(|q| gblur(&grey, side, side, 1, (q * r).max(0.3))).collect();
        let bands: Vec<[f32; 3]> = (0..n).map(|i| [grey[i] - steps[0][i], steps[0][i] - steps[1][i], steps[1][i] - steps[2][i]]).collect();
        let mean_grey = lab(&[128.0 / 255.0; 3]);
        let blot: Vec<f32> = det
            .chunks(3)
            .flat_map(|c| {
                let l = lab(&std::array::from_fn::<f32, 3, _>(|k| ((c[k] + 128.0) / 255.0).clamp(0.0, 1.0)));
                std::array::from_fn::<f32, 3, _>(|k| l[k] - mean_grey[k])
            })
            .collect();
        let blot: Vec<f32> = gblur(&blot, side, side, 3, (0.1 * r).max(0.3)).chunks(3).map(|c| c[0].abs().max(c[1].abs()).max(c[2].abs())).collect();
        let free: Vec<f32> = self.hole.iter().map(|v| f32::from(u8::from(!v))).collect();
        let light = tone::<3>(&labs, &free, side, side, 0.35 * r);
        let of = |v: &[f32], q: f64| f64::from(percentile(v, q).unwrap_or(0.0));
        let on = |f: &dyn Fn(usize) -> f32| ring.iter().map(|&i| f(i)).collect::<Vec<f32>>();
        let three = |f: &dyn Fn(usize) -> f32| ring.iter().flat_map(|&i| [f(3 * i), f(3 * i + 1), f(3 * i + 2)]).collect::<Vec<f32>>();
        let skin: [f64; 3] = std::array::from_fn(|c| of(&on(&|i| labs[3 * i + c]), 50.0));
        let calm = of(&on(&|i| blot[i]), 80.0);
        let rough: [f64; 3] = std::array::from_fn(|c| spread(ring.iter().map(|&i| bands[i][c])).1 + 0.15);
        self.calm.push(of(&three(&|i| mid[i].abs()), 90.0));
        self.fine.push(of(&three(&|i| (det[i] - mid[i]).abs()), 90.0));
        let hole: Vec<[isize; 2]> = (0..n).filter(|&i| self.hole[i]).map(|i| [(i % side) as isize, (i / side) as isize]).collect();
        for (to, prices) in self.to.iter().zip(&mut self.prices) {
            let inside = |v: isize| (0..side as isize).contains(&v);
            let spots: Option<Vec<usize>> = hole
                .iter()
                .map(|q| [q[0] + to[0], q[1] + to[1]])
                .map(|q| (inside(q[0]) && inside(q[1])).then(|| q[1] as usize * side + q[0] as usize).filter(|&i| keep[i] > 0.0))
                .collect();
            prices.push(spots.map_or(NEVER, |z| {
                let mut price = 5.0 * (of(&z.iter().map(|&i| blot[i]).collect::<Vec<_>>(), 98.0) - calm).max(0.0);
                for c in 0..3 {
                    let (mean, std) = spread(z.iter().map(|&i| labs[3 * i + c]));
                    price += 0.5 * (mean - skin[c]).abs() + std;
                    price += 12.0 * ((spread(z.iter().map(|&i| bands[i][c])).1 + 0.15) / rough[c]).ln().abs();
                }
                const WAY: usize = 24;
                let way: Vec<f64> = (0..WAY)
                    .map(|t| t as f64 / (WAY - 1) as f64)
                    .map(|t| ((h + t * to[1] as f64) as usize) * side + (h + t * to[0] as f64) as usize)
                    .map(|i| f64::from(light[3 * i]))
                    .collect();
                let (a, b) = (way[0], way[WAY - 1]);
                let dip = way.iter().enumerate().map(|(t, v)| (v - a - (b - a) * t as f64 / (WAY - 1) as f64).abs()).fold(0.0, f64::max);
                (price + 2.0 * dip).min(NEVER)
            }));
        }
    }

    /// Where the donor lies from the mark, and the limits; `None` when no frame showed enough skin.
    pub(super) fn choose(&self) -> Option<([f64; 2], Wide)> {
        let price = |v: &[f64]| (v.iter().copied().fold(0.0, f64::max), v.iter().sum::<f64>() / v.len().max(1) as f64);
        let (to, worst) = self
            .to
            .iter()
            .zip(&self.prices)
            .filter(|(_, v)| !v.is_empty())
            .map(|(to, v)| (to, price(v)))
            .min_by(|a, b| (a.1.0 + a.1.1).total_cmp(&(b.1.0 + b.1.1)))
            .map(|(to, p)| (to, p.0))?;
        // A poor donor gives its grain only: a plain spot of skin shows less than a pattern of
        // another place.
        let trust = ((42.0 - worst) / 18.0).clamp(0.2, 1.0);
        let wide = Wide { calm: median_f64(&self.calm)? as f32, fine: median_f64(&self.fine)? as f32, trust: trust as f32 };
        Some((to.map(|v| v as f64), wide.sane()?))
    }
}

/// Mean and standard deviation.
fn spread(v: impl Iterator<Item = f32> + Clone) -> (f64, f64) {
    let (s, n) = v.clone().fold((0f64, 0f64), |(s, n), x| (s + f64::from(x), n + 1.0));
    let mean = s / n.max(1.0);
    (mean, (v.map(|x| (f64::from(x) - mean).powi(2)).sum::<f64>() / n.max(1.0)).sqrt())
}
