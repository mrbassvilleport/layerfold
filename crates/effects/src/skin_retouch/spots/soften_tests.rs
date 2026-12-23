//! The soft blemish filter on synthetic skin: dips and bumps go, lines, edges, moles, kept places
//! and grain stay, and it is a continuous function of the frame.

use super::super::apply_heal;
use super::*;

const SKIN: [f32; 3] = [0.74, 0.56, 0.46];
const SIZE: usize = 240;
/// Face height of the scenes: `ell = 15` at scale 1.
const FACE: f32 = 400.0;

fn hash(x: usize, y: usize) -> f32 {
    let mut v = (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
    v ^= v >> 31;
    v = v.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    v ^= v >> 29;
    (v % 20001) as f32 / 10000.0 - 1.0
}

/// A frame from a Lab function (straight sRGB, opaque).
fn frame(w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 3]) -> Image {
    let mut img = Image::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let c = rgb_of_lab(f(x, y));
            img.set(x as u32, y as u32, [c[0], c[1], c[2], 1.0]);
        }
    }
    img
}

fn skin_lab() -> [f32; 3] {
    cv_lab(SKIN)
}

/// A round mark: 1 at `(cx, cy)`, a Gaussian of sigma `s`.
fn blob(x: usize, y: usize, cx: f32, cy: f32, s: f32) -> f32 {
    let d2 = (x as f32 - cx).powi(2) + (y as f32 - cy).powi(2);
    (-d2 / (2.0 * s * s)).exp()
}

/// A dip of `depth` (Lab L) and a bump of `red` (Lab a) at the centre.
fn mark(depth: f32, red: f32) -> Image {
    let s = skin_lab();
    let c = SIZE as f32 / 2.0;
    frame(SIZE, SIZE, |x, y| {
        let g = blob(x, y, c, c, 2.0);
        [s[0] - depth * g, s[1] + red * g, s[2]]
    })
}

/// The whole frame as the square, skin everywhere but a 10 px rim.
fn portrait(face_h: f32) -> Portrait {
    let mask = (0..SIZE * SIZE).map(|i| if (10..SIZE - 10).contains(&(i % SIZE)) && (10..SIZE - 10).contains(&(i / SIZE)) { 255 } else { 0 }).collect();
    Portrait { x0: 0, y0: 0, side: SIZE, face_h, mask, skin: Vec::new(), zones: Vec::new() }
}

fn run(img: &Image, p: &Portrait, amount: f32, keep: &[KeepPlace]) -> Image {
    let mut out = img.clone();
    if let Some(h) = plan_soften(img, p, amount, keep, false) {
        apply_heal(&mut out, &[h], false);
    }
    out
}

fn lab_at(img: &Image, x: usize, y: usize) -> [f32; 3] {
    let p = img.get(x as i64, y as i64);
    cv_lab([p[0], p[1], p[2]])
}

/// The largest change of any channel (straight 0..1).
fn max_change(a: &Image, b: &Image) -> f32 {
    a.data.iter().zip(&b.data).flat_map(|(p, q)| (0..3).map(move |k| (p[k] - q[k]).abs())).fold(0.0, f32::max)
}

#[test]
fn segments_match_numpy() {
    // numpy's rint of `j·cos t`, `j·sin t` for ell 27 (π/6 and π/3 give the half cases).
    let s = segments(27);
    let half: Vec<[isize; 2]> = s[2].iter().skip(14).copied().collect();
    assert_eq!(half, vec![[1, 0], [2, 1], [3, 1], [3, 2], [4, 2], [5, 3], [6, 3], [7, 4], [8, 4], [9, 5], [10, 5], [10, 6], [11, 6]]);
    let half: Vec<[isize; 2]> = s[4].iter().skip(14).copied().collect();
    assert_eq!(half, vec![[1, 1], [1, 2], [2, 3], [2, 3], [3, 4], [3, 5], [4, 6], [4, 7], [5, 8], [5, 9], [6, 10], [6, 10], [7, 11]]);
    let half: Vec<[isize; 2]> = s[8].iter().skip(14).copied().collect();
    assert_eq!(half, vec![[0, 1], [-1, 2], [-1, 3], [-2, 3], [-2, 4], [-3, 5], [-3, 6], [-4, 7], [-4, 8], [-5, 9], [-5, 10], [-6, 10], [-6, 11]]);
    let half: Vec<[isize; 2]> = s[9].iter().skip(14).copied().collect();
    assert_eq!(half, vec![[-1, 1], [-1, 1], [-2, 2], [-3, 3], [-4, 4], [-4, 4], [-5, 5], [-6, 6], [-6, 6], [-7, 7], [-8, 8], [-8, 8], [-9, 9]]);
}

#[test]
fn dilation_equals_the_flat_definition() {
    for (w, h) in [(37, 23), (5, 40), (1, 1), (3, 2)] {
        let p: Vec<f32> = (0..w * h).map(|i| hash(i % w, i / w)).collect();
        for r in [0, 1, 2, 3, 7, 12, 13] {
            let half = ellipse(r);
            assert_eq!(dilate(&p, w, h, &half), super::super::dilate(&p, w, h, &half), "{w}x{h} r {r}");
        }
        // The closings' rows against a pixel-by-pixel maximum over the offsets.
        for seg in segments(13) {
            let mut row_out = vec![0f32; w * h];
            for (y, row) in row_out.chunks_mut(w).enumerate() {
                row.fill(f32::NEG_INFINITY);
                morph_row::<true>(&p, w, h, &seg, y, [0, w], row);
            }
            for y in 0..h {
                for x in 0..w {
                    let want = seg
                        .iter()
                        .filter_map(|&[dx, dy]| {
                            let (xx, yy) = (x as isize + dx, y as isize + dy);
                            (xx >= 0 && yy >= 0 && xx < w as isize && yy < h as isize).then(|| p[yy as usize * w + xx as usize])
                        })
                        .fold(f32::NEG_INFINITY, f32::max);
                    assert_eq!(row_out[y * w + x], want);
                }
            }
        }
    }
}

#[test]
fn lab_is_opencvs() {
    // cv2.cvtColor(float32 RGB, COLOR_RGB2Lab) of OpenCV 5.0.
    let cases = [
        ([0.74, 0.56, 0.46], [62.927246, 13.921875, 20.265625]),
        ([0.1, 0.5, 0.9], [53.149414, 9.96875, -59.046875]),
        ([0.31, 0.2, 0.18], [24.328613, 11.90625, 8.3125]),
        ([0.9, 0.85, 0.8], [87.231445, 2.125, 7.90625]),
        ([0.03, 0.02, 0.01], [1.4587402, 0.296875, 1.171875]),
        ([1.0, 0.0, 0.0], [53.240967, 80.09375, 67.203125]),
        ([1.0, 1.0, 1.0], [100.0, 0.0, 0.0]),
    ];
    for (c, want) in cases {
        let got = cv_lab(c);
        for k in 0..3 {
            assert!((got[k] - want[k]).abs() < 0.02, "{c:?}: {got:?} vs {want:?}");
        }
    }
}

#[test]
fn lab_round_trip() {
    for c in [SKIN, [0.1, 0.5, 0.9], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.02, 0.01, 0.03]] {
        let back = rgb_of_lab(cv_lab(c));
        for k in 0..3 {
            assert!((back[k] - c[k]).abs() < 2e-3, "{c:?} -> {back:?}");
        }
    }
}

#[test]
fn area_and_linear_tables() {
    // 5 to 2: cells of 2.5 source pixels.
    let t = area_tab(5, 2);
    assert_eq!(t[0], vec![(0, 0.4), (1, 0.4), (2, 0.2)]);
    assert_eq!(t[1], vec![(2, 0.2), (3, 0.4), (4, 0.4)]);
    // 2 to 4: OpenCV's half-pixel centres, the edges clamped.
    let l = linear_tab(0..4, 2, 4, 0, 2);
    assert_eq!(l[0], (0, 1, 0.0));
    assert_eq!(l[1], (0, 1, 0.25));
    assert_eq!(l[2], (0, 1, 0.75));
    assert_eq!(l[3], (1, 1, 0.0));
}

#[test]
fn a_small_dip_is_lifted() {
    let depth = 6.0;
    let img = mark(depth, 0.0);
    let out = run(&img, &portrait(FACE), 1.0, &[]);
    let c = SIZE / 2;
    let before = skin_lab()[0] - lab_at(&img, c, c)[0];
    let after = skin_lab()[0] - lab_at(&out, c, c)[0];
    assert!(before > 5.5, "{before}");
    assert!(after < 0.3 * before, "dip {before} left {after}");
    // Far from the mark nothing changes.
    assert!(max_change(&crop(&img, 20, 20, 60, 60), &crop(&out, 20, 20, 60, 60)) == 0.0);
}

fn crop(img: &Image, x: usize, y: usize, w: usize, h: usize) -> Image {
    frame_of(w, h, |i, j| img.get((x + i) as i64, (y + j) as i64))
}

fn frame_of(w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 4]) -> Image {
    let mut img = Image::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            img.set(x as u32, y as u32, f(x, y));
        }
    }
    img
}

#[test]
fn a_small_red_bump_is_flattened() {
    let red = 8.0;
    let img = mark(0.0, red);
    let out = run(&img, &portrait(FACE), 1.0, &[]);
    let c = SIZE / 2;
    let before = lab_at(&img, c, c)[1] - skin_lab()[1];
    let after = lab_at(&out, c, c)[1] - skin_lab()[1];
    assert!(before > 7.5, "{before}");
    assert!(after < 0.25 * before, "bump {before} left {after}");
}

#[test]
fn a_crease_and_an_edge_stay() {
    let s = skin_lab();
    let c = SIZE as f32 / 2.0;
    // A long dark line through the centre (the dip's profile across it).
    let line = frame(SIZE, SIZE, |x, y| {
        let along = if (40..SIZE - 40).contains(&x) { 1.0 } else { 0.0 };
        [s[0] - 6.0 * along * (-(y as f32 - c).powi(2) / 8.0).exp(), s[1], s[2]]
    });
    let out = run(&line, &portrait(FACE), 1.0, &[]);
    assert!(max_change(&crop(&line, 50, 50, SIZE - 100, SIZE - 100), &crop(&out, 50, 50, SIZE - 100, SIZE - 100)) < 0.5 / 255.0);
    // A slanted crease (not along a segment's direction).
    let slant = frame(SIZE, SIZE, |x, y| {
        let d = (x as f32 - c) * 0.5f32.sin() - (y as f32 - c) * 0.5f32.cos();
        [s[0] - 6.0 * (-d * d / 8.0).exp(), s[1], s[2]]
    });
    let out = run(&slant, &portrait(FACE), 1.0, &[]);
    assert!(max_change(&crop(&slant, 50, 50, SIZE - 100, SIZE - 100), &crop(&out, 50, 50, SIZE - 100, SIZE - 100)) < 0.5 / 255.0);
    // A step edge.
    let step = frame(SIZE, SIZE, |x, _| [s[0] - if x > SIZE / 2 { 10.0 } else { 0.0 }, s[1], s[2]]);
    assert!(plan_soften(&step, &portrait(FACE), 1.0, &[], false).is_none());
}

#[test]
fn a_mole_is_kept() {
    let img = mark(20.0, 0.0);
    let out = run(&img, &portrait(FACE), 1.0, &[]);
    let c = SIZE / 2;
    let before = skin_lab()[0] - lab_at(&img, c, c)[0];
    let after = skin_lab()[0] - lab_at(&out, c, c)[0];
    assert!((before - after).abs() < 0.05 * before, "mole {before} became {after}");
}

#[test]
fn a_kept_place_is_kept() {
    let img = mark(4.0, 0.0);
    let c = SIZE as f32 / 2.0;
    let keep = [KeepPlace { x: c, y: c, r: 3.0, a: 1.0 }];
    let out = run(&img, &portrait(FACE), 1.0, &keep);
    assert!(max_change(&img, &out) < 0.5 / 255.0);
    // A kept place elsewhere does not matter.
    let away = [KeepPlace { x: 30.0, y: 30.0, r: 3.0, a: 1.0 }];
    assert!(max_change(&img, &run(&img, &portrait(FACE), 1.0, &away)) > 2.0 / 255.0);
}

#[test]
fn a_kept_place_fades_with_its_strength() {
    let img = mark(4.0, 0.0);
    let c = SIZE as f32 / 2.0;
    let free = max_change(&img, &run(&img, &portrait(FACE), 1.0, &[]));
    let at = |a: f32| max_change(&img, &run(&img, &portrait(FACE), 1.0, &[KeepPlace { x: c, y: c, r: 3.0, a }]));
    assert_eq!(at(0.0), free);
    assert!(at(1.0) < 0.5 / 255.0);
    assert!((at(0.5) / free - 0.5).abs() < 0.1, "{} of {free}", at(0.5));
}

#[test]
fn a_zone_keeps_its_margin() {
    let img = mark(4.0, 0.0);
    let c = SIZE as f32 / 2.0;
    // A 4 px square `dx` to the right of the mark.
    let zone =
        |dx: f32| Zone { hull: vec![[c + dx - 2.0, c - 2.0], [c + dx + 2.0, c - 2.0], [c + dx + 2.0, c + 2.0], [c + dx - 2.0, c + 2.0]], grow: EYE_ZONE };
    let with = |z: Zone| max_change(&img, &run(&img, &Portrait { zones: vec![z], ..portrait(FACE) }, 1.0, &[]));
    let free = max_change(&img, &run(&img, &portrait(FACE), 1.0, &[]));
    // EYE_ZONE·FACE = 10 px past the hull: the mark 4 px off it is left alone, one 78 px off is not
    // touched by the zone at all.
    assert!(free > 2.0 / 255.0);
    assert!(with(zone(6.0)) < 0.5 / 255.0, "{}", with(zone(6.0)) * 255.0);
    assert_eq!(with(zone(80.0)), free);
    // Inside the hull too; a hull of one point is a disc.
    assert!(with(zone(0.0)) < 0.5 / 255.0);
    assert!(with(Zone { hull: vec![[c + 4.0, c]], grow: EYE_ZONE }) < 0.5 / 255.0);
    assert_eq!(poly_dist(&[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]], [7.0, 8.0]), 5.0);
    assert_eq!(poly_dist(&[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0]], [3.0, 1.0]), 0.0);
}

#[test]
fn fine_grain_stays() {
    let s = skin_lab();
    let img = frame(SIZE, SIZE, |x, y| [s[0] + 1.2 * hash(x, y), s[1] + 0.6 * hash(y, x), s[2]]);
    let out = run(&img, &portrait(FACE), 1.0, &[]);
    assert!(max_change(&img, &out) < 0.5 / 255.0, "{}", max_change(&img, &out) * 255.0);
}

#[test]
fn no_mask_no_change_and_amount_scales() {
    let img = mark(5.0, 0.0);
    let mut p = portrait(FACE);
    p.mask.iter_mut().for_each(|v| *v = 0);
    assert!(plan_soften(&img, &p, 1.0, &[], false).is_none());
    assert!(plan_soften(&img, &portrait(FACE), 0.0, &[], false).is_none());
    let full = max_change(&img, &run(&img, &portrait(FACE), 1.0, &[]));
    let half = max_change(&img, &run(&img, &portrait(FACE), 0.5, &[]));
    assert!(full > 3.0 / 255.0);
    assert!((half / full - 0.5).abs() < 0.08, "{half} of {full}");
}

#[test]
fn linear_and_transparent_frames() {
    let img = mark(6.0, 0.0);
    let srgb = run(&img, &portrait(FACE), 1.0, &[]);
    // The same frame in a linear working space, half transparent: the same straight sRGB result.
    let lin = frame_of(SIZE, SIZE, |x, y| {
        let p = img.get(x as i64, y as i64);
        let c = [p[0], p[1], p[2]].map(effectcraft_color::srgb_to_linear);
        [c[0] * 0.5, c[1] * 0.5, c[2] * 0.5, 0.5]
    });
    let mut out = lin.clone();
    let h = plan_soften(&lin, &portrait(FACE), 1.0, &[], true).expect("a change");
    apply_heal(&mut out, &[h], true);
    let back = frame_of(SIZE, SIZE, |x, y| {
        let p = out.get(x as i64, y as i64);
        let c = [p[0] / p[3], p[1] / p[3], p[2] / p[3]].map(linear_to_srgb);
        [c[0], c[1], c[2], 1.0]
    });
    assert!(max_change(&srgb, &back) < 0.5 / 255.0);
    // A transparent pixel in the mark is untouched; the rest still heals.
    let mut holed = img.clone();
    let c = (SIZE / 2) as u32;
    holed.set(c, c, [0.0; 4]);
    let out = run(&holed, &portrait(FACE), 1.0, &[]);
    assert_eq!(out.get(i64::from(c), i64::from(c)), [0.0; 4]);
    assert!(max_change(&holed, &out) > 2.0 / 255.0);
}

#[test]
fn a_scaled_frame_lifts_too() {
    // A face of 1440 px works at half scale; the mark is twice as large.
    let s = skin_lab();
    let c = SIZE as f32 / 2.0;
    let img = frame(SIZE, SIZE, |x, y| [s[0] - 6.0 * blob(x, y, c, c, 4.0), s[1], s[2]]);
    let out = run(&img, &portrait(1440.0), 1.0, &[]);
    let at = SIZE / 2;
    let before = s[0] - lab_at(&img, at, at)[0];
    let after = s[0] - lab_at(&out, at, at)[0];
    assert!(after < 0.3 * before, "dip {before} left {after}");
}

#[test]
fn the_change_is_continuous_in_the_depth() {
    // Across the gate (`T_DARK·GATE.0` to `T_DARK·GATE.1` after the pre-blur) the change grows
    // smoothly: no step between neighbouring depths.
    let mut last: Option<f32> = None;
    let mut most = 0f32;
    for i in 0..=240 {
        let depth = 0.025 * i as f32;
        let img = mark(depth, 0.0);
        let ch = max_change(&img, &run(&img, &portrait(FACE), 1.0, &[]));
        if let Some(l) = last {
            // Nearly monotone: the Lab table's steps wiggle it by a few hundredths of a level.
            assert!(ch >= l - 0.1 / 255.0, "depth {depth}: {ch} after {l}");
            most = most.max(ch - l);
        }
        last = Some(ch);
    }
    // A 0.025 L step of the depth moves the change by under half a level: what is left are the
    // steps of OpenCV's Lab table (its cells are cut in 16, about half a level of the colour); a
    // threshold would move it by the whole correction at that depth, levels.
    assert!(most < 0.5 / 255.0, "largest step {}", most * 255.0);
    assert!(last.is_some_and(|l| l > 8.0 / 255.0), "{last:?}");
}

#[test]
fn garbage_does_not_panic() {
    let img = mark(5.0, 3.0);
    let p = portrait(FACE);
    for face_h in [f32::NAN, f32::INFINITY, -5.0, 0.0, 1e-6, 0.5, 3.0, 1e30] {
        let _ = plan_soften(&img, &Portrait { face_h, ..p.clone() }, 1.0, &[], false);
    }
    for amount in [f32::NAN, f32::INFINITY, -1.0, 7.0] {
        let _ = plan_soften(&img, &p, amount, &[], false);
    }
    let bad_keep = [
        KeepPlace { x: f32::NAN, y: 1.0, r: 1.0, a: 1.0 },
        KeepPlace { x: 1e30, y: -1e30, r: f32::INFINITY, a: f32::NAN },
        KeepPlace { x: 5.0, y: 5.0, r: 1e9, a: 7.0 },
    ];
    let _ = plan_soften(&img, &p, 1.0, &bad_keep, false);
    let bad_zones = vec![
        Zone { hull: vec![], grow: EYE_ZONE },
        Zone { hull: vec![[f32::NAN, 1.0], [3.0, 4.0]], grow: EYE_ZONE },
        Zone { hull: vec![[1e30, -1e30], [5.0, 5.0], [7.0, 1.0]], grow: 1e30 },
        Zone { hull: vec![[50.0, 50.0], [50.0, 50.0]], grow: f32::NAN },
        Zone { hull: vec![[60.0, 60.0]], grow: -1.0 },
    ];
    let _ = plan_soften(&img, &Portrait { zones: bad_zones, ..p.clone() }, 1.0, &[], false);
    assert!(plan_soften(&img, &Portrait { mask: vec![255; 7], ..p.clone() }, 1.0, &[], false).is_none());
    assert!(plan_soften(&img, &Portrait { side: usize::MAX, ..p.clone() }, 1.0, &[], false).is_none());
    // Squares partly or wholly outside the frame.
    for (x0, y0) in [(200, 200), (usize::MAX - 5, 0), (0, SIZE)] {
        let _ = plan_soften(&img, &Portrait { x0, y0, ..p.clone() }, 1.0, &[], false);
    }
    // Non-finite and hostile pixels.
    let mut wild = img.clone();
    for (i, px) in wild.data.iter_mut().enumerate() {
        match i % 7 {
            0 => *px = [f32::NAN; 4],
            1 => *px = [f32::INFINITY, 0.0, 0.0, 1.0],
            2 => *px = [5.0, -3.0, 0.2, 1.0],
            3 => *px = [0.3, 0.3, 0.3, 0.0],
            _ => {}
        }
    }
    for face_h in [FACE, 1440.0] {
        if let Some(h) = plan_soften(&wild, &Portrait { face_h, ..p.clone() }, 1.0, &[], false) {
            assert!(h.add.iter().flatten().all(|v| v.is_finite()));
            let mut out = wild.clone();
            apply_heal(&mut out, &[h], false);
        }
    }
    // Every pixel unusable; an empty frame; a frame whose data is short.
    let none = frame_of(SIZE, SIZE, |_, _| [f32::NAN; 4]);
    assert!(plan_soften(&none, &p, 1.0, &[], false).is_none());
    assert!(plan_soften(&Image::new(0, 0), &p, 1.0, &[], false).is_none());
    let mut short = img.clone();
    short.data.truncate(10);
    assert!(plan_soften(&short, &p, 1.0, &[], false).is_none());
    // A tiny frame and a one-pixel square.
    let tiny = mark(5.0, 0.0);
    let tiny = crop(&tiny, 118, 118, 3, 3);
    let _ = plan_soften(&tiny, &Portrait { x0: 0, y0: 0, side: 1, face_h: FACE, mask: vec![255], skin: Vec::new(), zones: Vec::new() }, 1.0, &[], false);
    let _ = plan_soften(&tiny, &Portrait { x0: 0, y0: 0, side: 3, face_h: 1e4, mask: vec![255; 9], skin: Vec::new(), zones: Vec::new() }, 1.0, &[], false);
}
