//! The fill of large marks on synthetic skin: the light under a mark, its highlight, the edge of
//! the face, a fold beside it, the donor's pattern, and marks that share a window.

use effectcraft_segment::selfie;

use super::super::donor::{Cut, Donors, Place, hole_of};
use super::super::fit::Grid;
use super::super::patch::{Patch, apply_heal, plan_heal};
use super::*;

const W: usize = 420;
const H: usize = 360;
const AT: [f32; 2] = [200.0, 180.0];
/// Radius of the painted mark.
const R: f32 = 20.0;

fn hash(x: i64, y: i64) -> f32 {
    let mut v = (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
    v ^= v >> 31;
    v = v.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    v ^= v >> 29;
    (v % 20001) as f32 / 10000.0 - 1.0
}

/// Skin whose light falls off steeply to the right and bends, without pores.
fn light(x: usize, y: usize) -> [f32; 3] {
    let (u, v) = ((x as f32 - AT[0]) / 100.0, (y as f32 - AT[1]) / 100.0);
    let g = -0.10 * u + 0.04 * v - 0.05 * u * u;
    [0.76 + g, 0.58 + 0.9 * g, 0.48 + 0.8 * g]
}

/// The same with pores about 5 pixels wide.
fn skin(x: usize, y: usize) -> [f32; 3] {
    let (gx, gy) = (x as f32 / 5.0, y as f32 / 5.0);
    let (ix, iy) = (gx.floor(), gy.floor());
    let (fx, fy) = (gx - ix, gy - iy);
    let n = |dx: i64, dy: i64| hash(ix as i64 + dx, iy as i64 + dy);
    let t = (n(0, 0) * (1.0 - fx) + n(1, 0) * fx) * (1.0 - fy) + (n(0, 1) * (1.0 - fx) + n(1, 1) * fx) * fy;
    light(x, y).map(|v| v + 0.012 * t)
}

/// A pimple: red and darker, with a highlight at its upper rim.
fn pimple(c: [f32; 3], x: usize, y: usize, at: [f32; 2]) -> [f32; 3] {
    let d = (x as f32 - at[0]).hypot(y as f32 - at[1]) / R;
    let g = (1.0 - (d / 1.15).powi(4)).clamp(0.0, 1.0);
    let s = (-((x as f32 - at[0] + 4.0).powi(2) + (y as f32 - at[1] + 0.85 * R).powi(2)) / (2.0 * 4.0 * 4.0)).exp();
    [c[0] - 0.03 * g + 0.25 * s, c[1] - 0.13 * g + 0.30 * s, c[2] - 0.10 * g + 0.32 * s]
}

fn frame(f: impl Fn(usize, usize) -> [f32; 3]) -> Image {
    let mut img = Image::new(W as u32, H as u32);
    for y in 0..H {
        for x in 0..W {
            let c = f(x, y);
            img.set(x as u32, y as u32, [c[0], c[1], c[2], 1.0]);
        }
    }
    img
}

/// A patch as the fit stores one: a disc over the mark, its donor `to` pixels aside.
fn patch(at: [f32; 2], to: [f32; 2]) -> Patch {
    let r = 1.25 * R;
    let p = Patch::disc(at[0], at[1], r, [0.76, 0.58, 0.48]);
    Patch { grain: to, wide: Some(Wide { calm: 2.0, fine: 2.0, trust: 1.0 }), ..p }
}

fn healed(img: &Image, patches: &[Patch], skin: Option<&Portrait>) -> Image {
    let mut out = img.clone();
    apply_heal(&mut out, &plan_heal(img, patches, skin, false), false);
    out
}

/// The mean colour difference of a small square around `(x, y)` in 0..255.
fn off(a: &Image, x: usize, y: usize, want: impl Fn(usize, usize) -> [f32; 3]) -> f32 {
    let mut s = [0f32; 3];
    for j in y - 3..=y + 3 {
        for i in x - 3..=x + 3 {
            let (p, q) = (a.get(i as i64, j as i64), want(i, j));
            for c in 0..3 {
                s[c] += (p[c] - q[c]) * 255.0 / 49.0;
            }
        }
    }
    s.iter().fold(0.0, |m, v| m.max(v.abs()))
}

/// The worst such difference over the mark.
fn worst(a: &Image, at: [f32; 2], want: impl Fn(usize, usize) -> [f32; 3] + Copy) -> f32 {
    let mut m = 0f32;
    for y in (at[1] as usize - 24..=at[1] as usize + 24).step_by(4) {
        for x in (at[0] as usize - 24..=at[0] as usize + 24).step_by(4) {
            m = m.max(off(a, x, y, want));
        }
    }
    m
}

#[test]
fn a_large_mark_leaves_no_wedge_in_the_light() {
    let img = frame(|x, y| pimple(skin(x, y), x, y, AT));
    let out = healed(&img, &[patch(AT, [70.0, 0.0])], None);
    let (before, after) = (worst(&img, AT, light), worst(&out, AT, light));
    assert!(before > 30.0 && after < 3.5, "{before} -> {after}");
    // The pores are there: about as strong as beside the mark.
    let rough = |a: &Image, cx: usize| {
        let mut s = 0f32;
        for y in AT[1] as usize - 14..AT[1] as usize + 14 {
            for x in cx - 14..cx + 14 {
                s += ((a.get(x as i64, y as i64)[1] - light(x, y)[1]) * 255.0).powi(2);
            }
        }
        (s / 784.0).sqrt()
    };
    let ratio = rough(&out, AT[0] as usize) / rough(&img, AT[0] as usize + 90);
    assert!((0.7..1.35).contains(&ratio), "pores {ratio}");
}

#[test]
fn what_is_not_skin_gives_the_fill_nothing_and_stays() {
    // A dark background from x = 232, a few pixels from the mark's rim, that the skin plane knows.
    let wall = |x: usize, y: usize| if x >= 232 { [0.10, 0.12, 0.16] } else { skin(x, y) };
    let img = frame(|x, y| if x >= 232 { wall(x, y) } else { pimple(wall(x, y), x, y, AT) });
    let side = W;
    let n = selfie::SIZE;
    let plane: Vec<u8> = (0..n * n).map(|i| if ((i % n) as f32 + 0.5) * side as f32 / n as f32 >= 232.0 { 0 } else { 255 }).collect();
    let p = Portrait { x0: 0, y0: 0, side, face_h: 300.0, mask: Vec::new(), skin: plane, zones: Vec::new() };
    let out = healed(&img, &[patch(AT, [-70.0, 0.0])], Some(&p));
    // Up to the edge the patch has the skin's light, not the background's darkness.
    for x in [196usize, 206, 214] {
        let e = off(&out, x, AT[1] as usize, light);
        assert!(e < 6.0, "x {x}: {e}");
    }
    let moved =
        (236..W).flat_map(|x| (100..260).map(move |y| (x as i64, y as i64))).map(|(x, y)| (out.get(x, y)[0] - img.get(x, y)[0]).abs()).fold(0f32, f32::max);
    assert!(moved < 0.004, "the background changed by {moved}");
}

#[test]
fn a_mark_on_the_contour_goes_and_the_contour_stays() {
    // A bright background past a contour three pixels soft that cuts the mark; no skin plane knows it. The
    // mark's highlight is as bright and as grey as the background.
    let back = [0.62, 0.60, 0.58];
    let past = |x: usize| ((x as f32 - 208.0) / 3.0 + 0.5).clamp(0.0, 1.0);
    let over = |c: [f32; 3], x: usize| -> [f32; 3] { std::array::from_fn(|i| c[i] + (back[i] - c[i]) * past(x)) };
    let glint = |c: [f32; 3], x: usize, y: usize| {
        let g = (1.0 - ((x as f32 - 192.0).hypot(y as f32 - 180.0) / 5.0).powi(4)).clamp(0.0, 1.0);
        std::array::from_fn(|i| c[i] + (back[i] - c[i]) * g)
    };
    let img = frame(|x, y| over(glint(pimple(skin(x, y), x, y, AT), x, y), x));
    let out = healed(&img, &[patch(AT, [-70.0, 0.0])], None);
    let want = |x: usize, y: usize| over(light(x, y), x);
    for y in [165usize, 180, 195] {
        for x in [184usize, 192, 200, 206, 210, 216, 222] {
            let e = off(&out, x, y, want);
            assert!(e < 9.0, "({x}, {y}): {e}");
        }
    }
    // The background is not touched, and the contour is as soft as it was.
    let moved =
        (213..W).flat_map(|x| (120..240).map(move |y| (x as i64, y as i64))).map(|(x, y)| (out.get(x, y)[1] - img.get(x, y)[1]).abs()).fold(0f32, f32::max);
    assert!(moved < 0.01, "the background changed by {moved}");
}

#[test]
fn a_thin_strand_over_a_mark_on_the_contour_stays() {
    // The background past a contour that cuts the mark, and a dark hair two pixels wide across the mark; the
    // skin plane knows both, and (coarse as it is) takes a part of the skin beside them.
    let back = [0.10, 0.12, 0.16];
    let hair = |x: usize| (195..197).contains(&x);
    let img = frame(|x, y| {
        if x >= 214 {
            back
        } else if hair(x) {
            [0.16, 0.13, 0.12]
        } else {
            pimple(skin(x, y), x, y, AT)
        }
    });
    let n = selfie::SIZE;
    let plane: Vec<u8> =
        (0..n * n).map(|i| ((i % n) as f32 + 0.5) * W as f32 / n as f32).map(|x| if x >= 210.0 || (192.0..200.0).contains(&x) { 0 } else { 255 }).collect();
    let p = Portrait { x0: 0, y0: 0, side: W, face_h: 300.0, mask: Vec::new(), skin: plane, zones: Vec::new() };
    let out = healed(&img, &[patch(AT, [-70.0, 0.0])], Some(&p));
    for y in 160..200 {
        for x in [195, 196] {
            let d = (out.get(x, y)[0] - img.get(x, y)[0]).abs();
            assert!(d < 0.01, "the hair at ({x}, {y}) changed by {d}");
        }
    }
    // The mark itself goes, up to the contour.
    for x in [186usize, 204, 209] {
        let e = off(&out, x, AT[1] as usize, light);
        assert!(e < 9.0, "x {x}: {e}");
    }
}

#[test]
fn a_fold_beside_the_mark_stays() {
    let fold = |x: usize| 0.16 * (-(x as f32 - 238.0).powi(2) / (2.0 * 3.0 * 3.0)).exp();
    let base = |x: usize, y: usize| skin(x, y).map(|v| v - fold(x));
    let img = frame(|x, y| pimple(base(x, y), x, y, AT));
    let out = healed(&img, &[patch(AT, [-70.0, 0.0])], None);
    let y = AT[1] as i64;
    assert!((out.get(238, y)[1] - img.get(238, y)[1]).abs() < 0.01);
    assert!(off(&out, 200, y as usize, light) < 5.0);
}

#[test]
fn neighbours_do_not_shine_through_each_other() {
    // Two marks whose holes touch: neither takes the other's red as its skin.
    let (a, b) = (AT, [AT[0] + 46.0, AT[1] + 8.0]);
    let img = frame(|x, y| pimple(pimple(skin(x, y), x, y, a), x, y, b));
    let out = healed(&img, &[patch(a, [-70.0, 0.0]), Patch { index: 1, ..patch(b, [70.0, 0.0]) }], None);
    for at in [a, b] {
        let e = worst(&out, at, light);
        assert!(e < 5.0, "{at:?}: {e}");
    }
}

#[test]
fn a_bad_donor_is_held_to_the_skin_around() {
    // The donor sits on a dark freckle: only a trace of it may come over.
    let spot = |x: usize, y: usize| 0.35 * (-((x as f32 - 270.0).powi(2) + (y as f32 - 180.0).powi(2)) / (2.0 * 6.0 * 6.0)).exp();
    let img = frame(|x, y| pimple(skin(x, y), x, y, AT).map(|v| v - spot(x, y)));
    let out = healed(&img, &[patch(AT, [70.0, 0.0])], None);
    assert!(off(&out, AT[0] as usize, AT[1] as usize, light) < 7.0);
}

#[test]
fn hostile_numbers_never_panic() {
    let img = frame(|x, y| pimple(skin(x, y), x, y, AT));
    let ok = patch(AT, [70.0, 0.0]);
    let wide = |calm, fine, trust| Some(Wide { calm, fine, trust });
    for p in [
        Patch { wide: wide(f32::NAN, 1.0, 1.0), ..ok.clone() },
        Patch { wide: wide(1e30, 1e30, -5.0), ..ok.clone() },
        Patch { grain: [9e3, -9e3], ..ok.clone() },
        Patch { m: [0.01, 0.0, 0.0, 0.01], ..ok.clone() },
        Patch { m: [1.0, 1.0, 1.0, 1.0], ..ok.clone() },
        Patch { m: [8.0, 0.0, 0.0, 8.0], ..ok.clone() },
        Patch { x: 2.0, y: 3.0, ..ok.clone() },
        Patch { x: W as f32 + 20.0, ..ok.clone() },
    ] {
        let out = healed(&img, &[p], None);
        assert!(out.data.iter().flatten().all(|v| v.is_finite()));
    }
    // Everything a hole: nothing to take the skin from.
    let mut small = Image::new(30, 30);
    small.data.iter_mut().for_each(|p| *p = [0.5, 0.4, 0.3, 1.0]);
    let out = healed(&small, &[Patch { x: 15.0, y: 15.0, ..ok }], None);
    assert!(out.data.iter().flatten().all(|v| v.is_finite()));
}

#[test]
fn the_highlight_joins_the_hole_but_lit_skin_does_not() {
    // The voted shape holds the red alone; a glint sits on its rim, a lit ridge runs 30 px away.
    let half = 45usize;
    let side = 2 * half + 1;
    let shape = Grid { w: side, h: side, d: (0..side * side).map(|i| ((i % side) as f32 - 45.0).hypot((i / side) as f32 - 45.0) <= 15.0).collect() };
    let reach = 200usize;
    let n = 2 * reach + 1;
    let l = Grid {
        w: n,
        h: n,
        d: (0..n * n)
            .map(|i| {
                let (x, y) = ((i % n) as f32 - 200.0, (i / n) as f32 - 200.0);
                let glint = 20.0 * (-(x * x + (y + 17.0).powi(2)) / (2.0 * 3.0 * 3.0)).exp();
                60.0 + glint + 14.0 * (-(x - 34.0).powi(2) / (2.0 * 3.0 * 3.0)).exp()
            })
            .collect(),
    };
    let (hole, h2) = hole_of(&l, &shape, half).expect("a hole");
    let at = |x: isize, y: isize| x.unsigned_abs() <= h2 && y.unsigned_abs() <= h2 && hole.at((h2 as isize + x) as usize, (h2 as isize + y) as usize);
    assert!(at(0, 0) && at(0, -17) && at(0, -21), "the glint is in the hole");
    assert!(at(17, 0) && !at(24, 0) && !at(34, 0), "the ridge is not");
    assert!(!at(0, 24));
}

#[test]
fn the_donor_is_clean_skin() {
    // To the right another mark, above a dark band that is not skin, on the left a freckle.
    let other = [AT[0] + 74.0, AT[1]];
    let freckle = |x: usize, y: usize| 0.3 * (-((x as f32 - 125.0).powi(2) + (y as f32 - 180.0).powi(2)) / (2.0 * 5.0 * 5.0)).exp();
    let img = |x: usize, y: usize| pimple(pimple(skin(x, y), x, y, AT), x, y, other).map(|v| v - freckle(x, y));
    let half = 40usize;
    let side = 2 * half + 1;
    let hole = Grid { w: side, h: side, d: (0..side * side).map(|i| ((i % side) as f32 - 40.0).hypot((i / side) as f32 - 40.0) <= 25.0).collect() };
    let mut d = Donors::new(hole, half).expect("large enough");
    for _ in 0..2 {
        let place = Place {
            rgb: &|x, y| img(x, y).map(|v| v * 255.0),
            size: [W, H],
            at: AT.map(f64::from),
            lin: [[1.0, 0.0], [0.0, 1.0]],
            others: &[[f64::from(other[0]), f64::from(other[1]), 28.0]],
            skin: &|_, y| y > 130.0,
        };
        d.look(&Cut::of(&place, d.half()).expect("a cut"));
    }
    let (to, wide) = d.choose().expect("a donor");
    let c = [AT[0] + to[0] as f32, AT[1] + to[1] as f32];
    let far = |p: [f32; 2]| (c[0] - p[0]).hypot(c[1] - p[1]);
    assert!(far(other) > 50.0 && far([125.0, 180.0]) > 28.0 && c[1] > 150.0, "{to:?}");
    assert!(to[0].hypot(to[1]) > 50.0, "beside the hole");
    assert!(wide.trust > 0.5 && wide.fine > 0.0 && wide.calm > 0.0, "{wide:?}");
}
