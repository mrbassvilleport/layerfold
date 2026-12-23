//! Spot healing's render on synthetic skin: marks, a line through a patch, what is not skin,
//! scaled buffers, windows, and hostile patches.

use super::super::telea::inpaint;
use super::*;

fn hash(x: usize, y: usize) -> f32 {
    let mut v = (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
    v ^= v >> 31;
    v = v.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    v ^= v >> 29;
    (v % 20001) as f32 / 10000.0 - 1.0
}

const SKIN: [f32; 3] = [0.74, 0.56, 0.46];

/// Skin with a gentle gradient and a little pore noise (straight sRGB).
fn skin(x: usize, y: usize) -> [f32; 3] {
    let g = 0.0015 * x as f32 - 0.001 * y as f32;
    let n = 0.004 * hash(x, y);
    [SKIN[0] + g + n, SKIN[1] + 0.8 * g + n, SKIN[2] + 0.6 * g + n]
}

/// A red mark of strength `g` 0..1: redder and darker.
fn redden(c: [f32; 3], g: f32) -> [f32; 3] {
    [c[0] - 0.01 * g, c[1] - 0.12 * g, c[2] - 0.07 * g]
}

fn frame(w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 3]) -> Image {
    let mut img = Image::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let c = f(x, y);
            img.set(x as u32, y as u32, [c[0], c[1], c[2], 1.0]);
        }
    }
    img
}

fn bump(x: usize, y: usize, cx: f32, cy: f32, s: f32) -> f32 {
    let d2 = (x as f32 - cx).powi(2) + (y as f32 - cy).powi(2);
    (-d2 / (2.0 * s * s)).exp()
}

fn healed(img: &Image, patches: &[Patch], skin: Option<&Portrait>, linear: bool) -> Image {
    let mut out = img.clone();
    apply_heal(&mut out, &plan_heal(img, patches, skin, linear), linear);
    out
}

/// Largest colour difference to `clean` within `rad` of `(cx, cy)`.
fn max_diff(a: &Image, clean: &Image, cx: f32, cy: f32, rad: f32) -> f32 {
    let w = a.width as usize;
    let mut m = 0f32;
    for (i, (p, q)) in a.data.iter().zip(&clean.data).enumerate() {
        if ((i % w) as f32 - cx).hypot((i / w) as f32 - cy) <= rad {
            m = (0..3).map(|k| (p[k] - q[k]).abs()).fold(m, f32::max);
        }
    }
    m
}

fn bits_equal(a: [f32; 4], b: [f32; 4]) -> bool {
    a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits())
}

/// Whether a plan heals frame pixel `(x, y)`.
fn flagged(heals: &[Heal], x: usize, y: usize) -> bool {
    heals.iter().any(|h| h.at(x, y).is_some())
}

#[test]
fn telea_is_opencvs() {
    // `cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)` of this image and hole (8-bit, OpenCV 5.0).
    let (w, h) = (14usize, 12usize);
    let mut img: Vec<[f32; 3]> = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            [((37 * x + 11 * y * y) % 256) as f32, ((5 * x * y + 60) % 256) as f32, ((200 + 7 * y - 9 * x).rem_euclid(256)) as f32]
        })
        .collect();
    let mut hole = vec![false; w * h];
    for y in 4..8 {
        for x in 5..9 {
            hole[y * w + x] = true;
        }
    }
    for i in [12, 13, w + 12, w + 13, 10 * w + 1] {
        hole[i] = true;
    }
    let want: [[f32; 3]; 21] = [
        [146., 160., 110.],
        [153., 152., 110.],
        [165., 151., 112.],
        [166., 150., 112.],
        [106., 129., 185.],
        [89., 140., 171.],
        [98., 147., 157.],
        [141., 163., 150.],
        [119., 144., 190.],
        [115., 130., 181.],
        [124., 138., 170.],
        [136., 117., 155.],
        [109., 160., 203.],
        [124., 135., 186.],
        [130., 129., 178.],
        [151., 101., 164.],
        [124., 143., 212.],
        [129., 102., 198.],
        [152., 109., 184.],
        [141., 129., 172.],
        [123., 113., 126.],
    ];
    let before = img.clone();
    inpaint(&mut img, &hole, w, h, 3);
    let got: Vec<[f32; 3]> = (0..w * h).filter(|&i| hole[i]).map(|i| img[i]).collect();
    assert_eq!(got, want.to_vec());
    assert!((0..w * h).filter(|&i| !hole[i]).all(|i| img[i] == before[i]), "known pixels never change");
}

#[test]
fn a_mark_is_filled_with_the_skin_around() {
    let (w, h) = (96usize, 80usize);
    let (cx, cy) = (40.3f32, 37.6f32);
    let clean = frame(w, h, skin);
    let img = frame(w, h, |x, y| redden(skin(x, y), bump(x, y, cx, cy, 2.2)));
    let heals = plan_heal(&img, &[Patch::disc(cx, cy, 4.0, SKIN)], None, false);
    assert_eq!(heals.len(), 1);
    let out = healed(&img, &[Patch::disc(cx, cy, 4.0, SKIN)], None, false);
    let (before, after) = (max_diff(&img, &clean, cx, cy, 3.0), max_diff(&out, &clean, cx, cy, 3.0));
    assert!(before > 0.1 && after < 0.03, "{before} -> {after}");
    // Only the patch and its soft rim change; everything else is bit for bit the input.
    for (i, (a, b)) in img.data.iter().zip(&out.data).enumerate() {
        let (x, y) = (i % w, i / w);
        if !flagged(&heals, x, y) {
            assert!(bits_equal(*a, *b), "pixel ({x}, {y}) changed");
        } else {
            assert!((x as f32 - cx).hypot(y as f32 - cy) < 4.0 + 2.0 + 5.0, "({x}, {y}) is far from the patch");
        }
    }
    // The same plan again: deterministic.
    assert_eq!(plan_heal(&img, &[Patch::disc(cx, cy, 4.0, SKIN)], None, false), heals);
    // Half the amount moves half way.
    let half = Patch { amount: 0.5, ..Patch::disc(cx, cy, 4.0, SKIN) };
    let mid = healed(&img, &[half], None, false);
    let (x, y) = (cx.round() as i64, cy.round() as i64);
    let (a, b, c) = (img.get(x, y)[1], mid.get(x, y)[1], out.get(x, y)[1]);
    assert!((b - (a + c) / 2.0).abs() < 0.01, "{a} {b} {c}");
    // Below the smallest amount nothing heals.
    assert!(plan_heal(&img, &[Patch { amount: MIN_AMOUNT, ..Patch::disc(cx, cy, 4.0, SKIN) }], None, false).is_empty());
}

#[test]
fn what_is_not_skin_stays_and_gives_nothing() {
    // Dark hair on the right half from x = 50; a mark just left of it.
    let (w, h) = (100usize, 80usize);
    let hair = |x: usize, y: usize| [0.15 + 0.02 * hash(x, y), 0.11, 0.09];
    let base = |x: usize, y: usize| if x >= 50 { hair(x, y) } else { skin(x, y) };
    let (cx, cy) = (44.0f32, 40.0f32);
    let img = frame(w, h, |x, y| if x >= 50 { base(x, y) } else { redden(base(x, y), bump(x, y, cx, cy, 2.0)) });
    // The skin plane over the whole frame (a 256-cell square of side 100): hair is not skin.
    let side = 100usize;
    let plane: Vec<u8> = (0..256 * 256).map(|i| if ((i % 256) as f32 + 0.5) * side as f32 / 256.0 >= 50.0 { 0 } else { 255 }).collect();
    let p = Portrait { x0: 0, y0: 0, side, face_h: 40.0, mask: Vec::new(), skin: plane, zones: Vec::new() };
    let patch = Patch::disc(cx, cy, 3.0, SKIN);
    let guarded = healed(&img, std::slice::from_ref(&patch), Some(&p), false);
    let open = healed(&img, std::slice::from_ref(&patch), None, false);
    let hair_change = |out: &Image| {
        (50..w)
            .flat_map(|x| (0..h).map(move |y| (x, y)))
            .map(|(x, y)| (out.get(x as i64, y as i64)[0] - img.get(x as i64, y as i64)[0]).abs())
            .fold(0f32, f32::max)
    };
    assert!(hair_change(&guarded) < 0.02, "hair changed by {}", hair_change(&guarded));
    // The mark itself is still healed, with skin colour, not hair's.
    let at = guarded.get(cx as i64, cy as i64);
    let want = skin(cx as usize, cy as usize);
    assert!((at[1] - want[1]).abs() < 0.04 && (at[0] - want[0]).abs() < 0.04, "{at:?} vs {want:?}");
    assert!(hair_change(&open) >= hair_change(&guarded));
}

#[test]
fn a_line_through_the_patch_is_continued() {
    // A soft crease (darker) running diagonally through a mark.
    let (w, h) = (110usize, 100usize);
    let (cx, cy) = (52.0f32, 49.0f32);
    let crease = |x: usize, y: usize| {
        let d = ((x as f32 - cx) - 0.6 * (y as f32 - cy)) / 1.166;
        0.12 * (-(d * d) / (2.0 * 1.6 * 1.6)).exp()
    };
    let lined = |x: usize, y: usize| skin(x, y).map(|v| v - crease(x, y));
    let img = frame(w, h, |x, y| redden(lined(x, y), bump(x, y, cx, cy, 2.0)));
    let out = healed(&img, &[Patch::disc(cx, cy, 3.5, SKIN)], None, false);
    // On the line inside the patch it stays dark; beside it, it is skin again.
    let on = out.get(cx as i64, cy as i64);
    let off = out.get(cx as i64 + 5, cy as i64);
    let want_on = lined(cx as usize, cy as usize);
    assert!(off[0] - on[0] > 0.05, "the crease is gone: on {on:?} off {off:?}");
    assert!((on[0] - want_on[0]).abs() < 0.04, "{on:?} vs {want_on:?}");
}

#[test]
fn transparent_and_broken_pixels_never_change() {
    let (w, h) = (80usize, 70usize);
    let (cx, cy) = (36.0f32, 33.0f32);
    let mut img = frame(w, h, |x, y| redden(skin(x, y), bump(x, y, cx, cy, 2.2)));
    for (i, px) in img.data.iter_mut().enumerate() {
        let (x, y) = (i % w, i / w);
        if x == 37 && y < 34 {
            *px = [0.0; 4];
        }
        if x == 35 && y == 35 {
            *px = [f32::NAN, 0.5, 0.5, 1.0];
        }
        if x == 38 && y == 36 {
            *px = [0.2, 0.1, 0.1, 0.4];
        }
    }
    for linear in [false, true] {
        let out = healed(&img, &[Patch::disc(cx, cy, 4.0, SKIN)], None, linear);
        assert!(bits_equal(out.get(37, 20), [0.0; 4]) && bits_equal(out.get(37, 33), [0.0; 4]));
        assert!(out.get(35, 35)[0].is_nan());
        let semi = out.get(38, 36);
        assert_eq!(semi[3], 0.4, "alpha never changes");
        assert!(out.data.iter().all(|p| p[3].is_finite()));
    }
}

#[test]
fn a_linear_working_space_heals_the_same_colours() {
    let (w, h) = (80usize, 70usize);
    let (cx, cy) = (36.0f32, 33.0f32);
    let img = frame(w, h, |x, y| redden(skin(x, y), bump(x, y, cx, cy, 2.2)));
    let lin = |im: &Image| {
        let mut o = im.clone();
        for px in &mut o.data {
            for v in &mut px[..3] {
                *v = effectcraft_color::srgb_to_linear(*v);
            }
        }
        o
    };
    let a = lin(&healed(&img, &[Patch::disc(cx, cy, 4.0, SKIN)], None, false));
    let b = healed(&lin(&img), &[Patch::disc(cx, cy, 4.0, SKIN)], None, true);
    let d = a.data.iter().zip(&b.data).flat_map(|(p, q)| (0..3).map(move |k| (p[k] - q[k]).abs())).fold(0f32, f32::max);
    assert!(d < 1e-4, "{d}");
}

#[test]
fn a_smaller_buffer_heals_the_same_mark() {
    let (w, h) = (160usize, 120usize);
    let (cx, cy) = (70.3f32, 55.6f32);
    let clean = frame(w, h, skin);
    let img = frame(w, h, |x, y| redden(skin(x, y), bump(x, y, cx, cy, 2.4)));
    let shrink = |im: &Image| {
        let mut o = Image::new(w as u32 / 2, h as u32 / 2);
        for y in 0..h / 2 {
            for x in 0..w / 2 {
                let mut acc = [0f32; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let p = im.get((2 * x + dx) as i64, (2 * y + dy) as i64);
                    for k in 0..4 {
                        acc[k] += p[k] / 4.0;
                    }
                }
                o.set(x as u32, y as u32, acc);
            }
        }
        o
    };
    let full = Patch::disc(cx, cy, 4.0, SKIN);
    let k = 0.5f32;
    let half = Patch { x: (cx + 0.5) * k - 0.5, y: (cy + 0.5) * k - 0.5, m: [k, 0.0, 0.0, k], k, ..full.clone() };
    let (small, clean_small) = (shrink(&img), shrink(&clean));
    let out = healed(&small, &[half], None, false);
    let (x, y) = ((cx + 0.5) * k - 0.5, (cy + 0.5) * k - 0.5);
    let (before, after) = (max_diff(&small, &clean_small, x, y, 2.0), max_diff(&out, &clean_small, x, y, 2.0));
    assert!(after < 0.4 * before && after < 0.03, "{before} -> {after}");
    assert!(max_diff(&healed(&img, &[full], None, false), &clean, cx, cy, 3.0) < 0.03);
}

#[test]
fn windows_are_the_whole_frame() {
    // The same marks with more frame around them (far away) heal the same.
    let (w, h) = (300usize, 120usize);
    let marks = [(60.0f32, 55.0f32), (67.0, 59.0), (240.0, 50.0)];
    let marked = |x: usize, y: usize| redden(skin(x, y), marks.iter().map(|&(mx, my)| bump(x, y, mx, my, 2.0)).sum());
    let img = frame(w, h, marked);
    let big = frame(w + 200, h + 150, marked);
    let patches: Vec<Patch> = marks.iter().enumerate().map(|(i, &(x, y))| Patch { index: i, ..Patch::disc(x, y, 3.0, SKIN) }).collect();
    let heals = plan_heal(&img, &patches, None, false);
    // The two close marks share one window, the far one has its own.
    assert_eq!(heals.iter().map(|h| h.index).collect::<Vec<_>>(), vec![0, 2]);
    let a = healed(&img, &patches, None, false);
    let b = healed(&big, &patches, None, false);
    for y in 0..h {
        for x in 0..w {
            assert!(bits_equal(a.get(x as i64, y as i64), b.get(x as i64, y as i64)), "({x}, {y})");
        }
    }
}

#[test]
fn hostile_patches_heal_nothing_and_never_panic() {
    let (w, h) = (64usize, 48usize);
    let img = frame(w, h, |x, y| redden(skin(x, y), bump(x, y, 30.0, 20.0, 2.0)));
    let ok = Patch::disc(30.0, 20.0, 3.0, SKIN);
    let bad = [
        Patch { x: f32::NAN, ..ok.clone() },
        Patch { m: [1e6, 0.0, 0.0, 1.0], ..ok.clone() },
        Patch { m: [0.0; 4], ..ok.clone() },
        Patch { shape: vec![true; 3], ..ok.clone() },
        Patch { half: 100_000, ..ok.clone() },
        Patch { x: 1e9, ..ok.clone() },
        Patch { x: -500.0, ..ok.clone() },
        Patch { amount: f32::NAN, ..ok.clone() },
        Patch { amount: -1.0, ..ok.clone() },
        Patch { grain: [f32::INFINITY, 0.0], ..ok.clone() },
        Patch { k: 0.0, ..ok.clone() },
        Patch { shape: vec![false; ok.shape.len()], ..ok.clone() },
    ];
    for p in &bad {
        assert!(plan_heal(&img, std::slice::from_ref(p), None, false).is_empty(), "{:?}", (p.x, p.m, p.amount, p.k, p.half));
    }
    // Amounts above 1 heal as 1; at most MAX_PLACES patches are planned.
    let big = Patch { amount: 7.0, ..ok.clone() };
    assert_eq!(plan_heal(&img, &[big], None, false), plan_heal(&img, std::slice::from_ref(&ok), None, false));
    let many: Vec<Patch> = (0..3000).map(|i| Patch { index: i, x: (i % 64) as f32, y: (i / 64 % 48) as f32, ..ok.clone() }).collect();
    let heals = plan_heal(&img, &many, None, false);
    let mut out = img.clone();
    apply_heal(&mut out, &heals, false);
    assert!(out.data.iter().all(|p| p.iter().all(|v| v.is_finite())));
    // A short image and patches that lie are ignored.
    let mut short = Image::new(64, 48);
    short.data.truncate(10);
    assert!(plan_heal(&short, std::slice::from_ref(&ok), None, false).is_empty());
    apply_heal(&mut short, &heals, false);
    let lying = Heal { index: 0, x0: 60, y0: 40, w: 10, h: 10, add: vec![[0.1, 0.0, 0.0, 1.0]; 3] };
    let mut copy = img.clone();
    apply_heal(&mut copy, &[lying], false);
    // A portrait that does not fit the frame is no guard and no panic.
    let odd = Portrait { x0: 1000, y0: 0, side: 3, face_h: 1.0, mask: Vec::new(), skin: vec![0; 5], zones: Vec::new() };
    assert!(!plan_heal(&img, std::slice::from_ref(&ok), Some(&odd), false).is_empty());
}
