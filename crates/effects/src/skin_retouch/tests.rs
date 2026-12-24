use super::*;
use crate::{EffectEnv, run_fx};
use effectcraft_segment::selfie::{BACKGROUND, CLASSES, SIZE};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const SKIN: [f32; 3] = [0.80, 0.60, 0.50];
const BG: [f32; 3] = [0.20, 0.30, 0.60];

/// Unique cache keys: tests run in parallel and share the process-wide analysis cache.
static NEXT: AtomicU64 = AtomicU64::new(1);

/// Fake networks: a mesh given up front, and a segmenter that calls reddish pixels face skin.
struct Fake {
    key: u64,
    mesh: Option<Vec<[f32; 3]>>,
    unsure: Option<Vec<[f32; 3]>>,
    fail: bool,
    mesh_calls: AtomicUsize,
    seg_calls: AtomicUsize,
}

impl Fake {
    fn new(mesh: Option<Vec<[f32; 3]>>) -> Fake {
        Fake {
            key: NEXT.fetch_add(1, Ordering::Relaxed) << 20,
            mesh,
            unsure: None,
            fail: false,
            mesh_calls: AtomicUsize::new(0),
            seg_calls: AtomicUsize::new(0),
        }
    }
    fn calls(&self) -> (usize, usize) {
        (self.mesh_calls.load(Ordering::Relaxed), self.seg_calls.load(Ordering::Relaxed))
    }
}

impl Eyes for Fake {
    fn key(&self) -> u64 {
        self.key
    }
    fn mesh(&self, _: &[[f32; 3]], _: usize, _: usize) -> Option<Vec<[f32; 3]>> {
        self.mesh_calls.fetch_add(1, Ordering::Relaxed);
        if self.fail { None } else { self.mesh.clone() }
    }
    fn unsure_mesh_in(&self, _: &[[f32; 3]], _: usize, _: usize, _: [f32; 4]) -> Option<Vec<[f32; 3]>> {
        self.unsure.clone()
    }
    fn classes(&self, rgb: &[[f32; 3]], w: usize, _: usize, roi: [usize; 4]) -> Option<SkinClasses> {
        self.seg_calls.fetch_add(1, Ordering::Relaxed);
        if self.fail {
            return None;
        }
        Some(fake_classes(rgb, w, roi))
    }
}

fn fake_classes(rgb: &[[f32; 3]], w: usize, roi: [usize; 4]) -> SkinClasses {
    let side = (roi[2] - roi[0]) as f64;
    let mut data = vec![0u8; CLASSES * SIZE * SIZE];
    for j in 0..SIZE {
        for i in 0..SIZE {
            let x = roi[0] + ((i as f64 + 0.5) * side / SIZE as f64) as usize;
            let y = roi[1] + ((j as f64 + 0.5) * side / SIZE as f64) as usize;
            let c = rgb[y * w + x];
            let class = if c[0] > c[2] + 0.1 { FACE_SKIN } else { BACKGROUND };
            data[class * SIZE * SIZE + j * SIZE + i] = 255;
        }
    }
    SkinClasses { data }
}

fn all_face() -> SkinClasses {
    let mut data = vec![0u8; CLASSES * SIZE * SIZE];
    data[FACE_SKIN * SIZE * SIZE..(FACE_SKIN + 1) * SIZE * SIZE].fill(255);
    SkinClasses { data }
}

fn image(w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 3]) -> Image {
    let mut img = Image::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let c = f(x, y);
            img.set(x as u32, y as u32, [c[0], c[1], c[2], 1.0]);
        }
    }
    img
}

fn buf(img: Image) -> Buf {
    Buf { img, offset: [0.0; 2], scale: 1.0 }
}

/// A mesh with face height `hh` around `(cx, cy)`: every point at the centre but the forehead
/// top (10) and the chin (152).
fn mesh(cx: f32, cy: f32, hh: f32) -> Vec<[f32; 3]> {
    let mut m = vec![[cx, cy, 0.0]; MESH_POINTS];
    m[10] = [cx, cy - hh / 2.0, 0.0];
    m[152] = [cx, cy + hh / 2.0, 0.0];
    m
}

/// A face-sized skin disc with fine relief and a colour blotch on a blue background.
fn portrait_frame(w: usize, h: usize, s: f32) -> Image {
    let (cx, cy, r) = (w as f32 / 2.0, h as f32 / 2.0, 0.4 * w as f32);
    image(w, h, |x, y| {
        let (xf, yf) = (x as f32 / s, y as f32 / s);
        let (dx, dy) = (x as f32 - cx, y as f32 - cy);
        if dx.hypot(dy) > r {
            return BG;
        }
        let relief = 0.02 * (xf * std::f32::consts::TAU / 12.0).sin() * (yf * std::f32::consts::TAU / 14.0).sin();
        let blotch = 0.05 * (-((dx + 0.15 * w as f32).powi(2) + dy.powi(2)) / (2.0 * (0.05 * w as f32).powi(2))).exp();
        [SKIN[0] + relief + blotch, SKIN[1] + relief - blotch * KR / KG, SKIN[2] + relief]
    })
}

fn full_portrait(side: usize, face_h: f32) -> Portrait {
    Portrait { x0: 0, y0: 0, side, face_h, mask: vec![255; side * side], skin: Vec::new(), zones: Vec::new() }
}

fn straight(px: [f32; 4]) -> [f32; 3] {
    [px[0] / px[3], px[1] / px[3], px[2] / px[3]]
}

#[test]
fn passes_through_without_models_or_strength() {
    let img = portrait_frame(96, 128, 1.0);
    // No model is installed in the test process.
    let out = run_fx(ID, &[], img.clone(), 0.0, EffectEnv::default());
    assert_eq!(out.img.data, img.data);
    let fake = Fake::new(Some(mesh(48.0, 64.0, 50.0)));
    for k in [0.0, -1.0, f32::NAN] {
        assert_eq!(render_with(&fake, buf(img.clone()), k, false).img.data, img.data);
    }
    let small = portrait_frame(31, 64, 1.0);
    assert_eq!(render_with(&fake, buf(small.clone()), 1.0, false).img.data, small.data);
    assert_eq!(fake.calls(), (0, 0), "nothing to do: the networks are not asked");
}

#[test]
fn untouched_pixels_are_bit_exact() {
    let img = portrait_frame(160, 200, 1.0);
    let fake = Fake::new(None);
    let out = render_with(&fake, buf(img.clone()), 1.0, false).img;
    let p = portrait_with(&fake, &img, false).unwrap();
    let mut changed = 0;
    for y in 0..200 {
        for x in 0..160 {
            let i = y * 160 + x;
            let inside = x >= p.x0 && x < p.x0 + p.side && y >= p.y0 && y < p.y0 + p.side;
            let m = if inside { p.mask[(y - p.y0) * p.side + x - p.x0] } else { 0 };
            if m == 0 {
                assert_eq!(out.data[i].map(f32::to_bits), img.data[i].map(f32::to_bits), "({x}, {y})");
            } else if out.data[i] != img.data[i] {
                changed += 1;
            }
        }
    }
    assert!(changed > 1000, "{changed}");
}

#[test]
fn flat_skin_stays_flat() {
    for linear in [false, true] {
        let img = image(128, 128, |_, _| SKIN);
        let fake = Fake::new(Some(mesh(64.0, 60.0, 50.0)));
        let out = render_with(&fake, buf(img.clone()), 1.0, linear).img;
        let worst = out.data.iter().zip(&img.data).flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs())).fold(0.0, f32::max);
        assert!(worst <= if linear { 1e-5 } else { 1e-6 }, "linear {linear}: {worst}");
    }
}

/// Response of the normalised discrete Gaussian to a sinusoid of `period` pixels.
fn response(sigma: f32, period: f32) -> f32 {
    let k = kernel(sigma.max(MIN_SIGMA));
    let r = (k.len() / 2) as f32;
    k.iter().enumerate().map(|(i, v)| v * ((i as f32 - r) * std::f32::consts::TAU / period).cos()).sum()
}

#[test]
fn fine_relief_is_reduced_and_deep_marks_keep_their_depth() {
    let (side, fh, period) = (256usize, 200.0f32, 16.0f32);
    let wave = |x: usize| 0.01 * (x as f32 * std::f32::consts::TAU / period).sin();
    let mut img = image(side, side, |x, _| [0.5 + wave(x); 3]);
    let src = img.clone();
    smooth(&mut img, &full_portrait(side, fh), 1.0, false);
    let (mut num, mut den) = (0.0, 0.0);
    for y in 64..192 {
        for x in 64..192 {
            num += (img.data[y * side + x][1] - 0.5) * wave(x);
            den += (src.data[y * side + x][1] - 0.5) * wave(x);
        }
    }
    // Band 1 removed, band 2 by 0.4; band 3 (σ = 8 px) passes almost nothing of a 16 px wave.
    let (g1, g2) = (response(S_FINE * fh, period), response(S_MID * fh, period));
    let want = 1.0 - ((g1 - g2) + BLOTCH * g2);
    let got = num / den;
    assert!((got - want).abs() < 0.03, "relief kept {got}, expected {want}");
    assert!(got < 0.6);

    // A 0.35-deep dark dot (a nostril, a pore cluster) loses at most RELIEF of it.
    let c = side / 2;
    let mut img = image(side, side, |x, y| if (x as f32 - c as f32).hypot(y as f32 - c as f32) <= 2.0 { [0.25; 3] } else { [0.6; 3] });
    smooth(&mut img, &full_portrait(side, fh), 1.0, false);
    let depth = 0.6 - img.data[c * side + c][1];
    assert!((0.35 - RELIEF - 1e-4..0.35).contains(&depth), "{depth}");
}

#[test]
fn colour_blotch_is_evened_and_luma_kept() {
    let (side, fh) = (256usize, 200.0f32);
    let c = side as f32 / 2.0;
    let bump = |x: usize, y: usize| 0.06 * (-((x as f32 - c).powi(2) + (y as f32 - c).powi(2)) / (2.0 * 36.0)).exp();
    // Redder without changing luma.
    let mut img = image(side, side, |x, y| [SKIN[0] + bump(x, y), SKIN[1] - bump(x, y) * KR / KG, SKIN[2]]);
    let src = img.clone();
    smooth(&mut img, &full_portrait(side, fh), 1.0, false);
    let cr = |p: [f32; 4]| {
        let s = straight(p);
        (s[0] - luma3(&s)) * CR
    };
    let base = (SKIN[0] - luma3(&SKIN)) * CR;
    let at = (side / 2) * side + side / 2;
    let (before, after) = (cr(src.data[at]) - base, cr(img.data[at]) - base);
    assert!(after.abs() < 0.6 * before.abs(), "blotch {before} → {after}");
    let dy: Vec<f32> = img.data.iter().zip(&src.data).map(|(a, b)| (luma3(&straight(*a)) - luma3(&straight(*b))).abs()).collect();
    let mean = dy.iter().sum::<f32>() / dy.len() as f32;
    let worst = dy.iter().copied().fold(0.0, f32::max);
    assert!(mean < 1e-4 && worst < 3e-4, "luma moved: mean {mean}, worst {worst}");
}

#[test]
fn hair_gate_takes_the_mask_off_strong_fine_texture() {
    let side = 256;
    let rgb: Vec<[f32; 3]> = (0..side * side)
        .map(|i| {
            let (x, y) = (i % side, i / side);
            let t = if x < side / 2 { if (x + y) % 2 == 0 { 0.15 } else { -0.15 } } else { 0.0 };
            SKIN.map(|v| v + t)
        })
        .collect();
    let m = skin_mask(&rgb, side, side, [0, 0, side, side], 100.0, None, &all_face()).unwrap();
    let m = &m;
    let mean = |xs: std::ops::Range<usize>| {
        let v: Vec<f32> = (40..216).flat_map(|y| xs.clone().map(move |x| f32::from(m[y * side + x]))).collect();
        v.iter().sum::<f32>() / v.len() as f32
    };
    let (hairy, smooth_skin) = (mean(30..100), mean(160..226));
    assert!(hairy < 5.0 && smooth_skin > 250.0, "hairy {hairy}, skin {smooth_skin}");
}

#[test]
fn features_take_the_mask_off_eyes_brows_and_lips() {
    let side = 256;
    let rgb = vec![SKIN; side * side];
    // Every point at (40, 40) but the left eye: a ring of radius 10 around (128, 100).
    let mut pts = vec![[40.0f32, 40.0, 0.0]; MESH_POINTS];
    for (j, &i) in FEATURES[0].0.iter().enumerate() {
        let a = j as f32 * std::f32::consts::TAU / FEATURES[0].0.len() as f32;
        pts[i] = [128.0 + 10.0 * a.cos(), 100.0 + 10.0 * a.sin(), 0.0];
    }
    let m = skin_mask(&rgb, side, side, [0, 0, side, side], 100.0, Some(&pts), &all_face()).unwrap();
    let at = |x: usize, y: usize| m[y * side + x];
    assert_eq!(at(128, 100), 0);
    assert_eq!(at(136, 100), 0, "inside the ring");
    assert!(at(40, 40) < 30, "the other features, collapsed to one point: {}", at(40, 40));
    assert!(at(128, 180) > 250 && at(200, 100) > 250, "{} {}", at(128, 180), at(200, 100));
    // Without the mesh nothing is protected.
    let m = skin_mask(&rgb, side, side, [0, 0, side, side], 100.0, None, &all_face()).unwrap();
    assert!(m[100 * side + 128] > 250);
}

/// Glasses and hair over the face: the landmarker places the features but does not vouch for the
/// face. The eye must not be evened out as skin in those frames, or it changes colour and flickers.
#[test]
fn an_unsure_mesh_still_keeps_the_eyes_out() {
    let (w, h) = (200usize, 200usize);
    let img = portrait_frame(w, h, 1.0);
    let blob_h = portrait_with(&Fake::new(None), &img, false).unwrap().face_h;
    let eye = (130.0f32, 90.0f32);
    let with_eye = |hh: f32| {
        let mut m = mesh(100.0, 100.0, hh);
        for (k, i) in FEATURES[0].0.iter().enumerate() {
            let a = k as f32 / FEATURES[0].0.len() as f32 * std::f32::consts::TAU;
            m[*i] = [eye.0 + 10.0 * a.cos(), eye.1 + 5.0 * a.sin(), 0.0];
        }
        m
    };
    let at_eye = |p: &Portrait| p.mask[(eye.1 as usize - p.y0) * p.side + eye.0 as usize - p.x0];
    let see = |unsure: Option<Vec<[f32; 3]>>| {
        let f = Fake { unsure, ..Fake::new(None) };
        // The clip analysis follows blemishes by the mesh, so it never gets an unsure one.
        assert!(look_with(&f, &network_rgb(&img, false, w * h), w, h, None).unwrap().mesh.is_none());
        portrait_with(&f, &img, false).unwrap()
    };
    let none = see(None);
    assert!(at_eye(&none) > 200 && none.zones.is_empty());
    let kept = see(Some(with_eye(blob_h)));
    assert_eq!(at_eye(&kept), 0);
    assert!(!kept.zones.is_empty());
    // Only the features change: the square, the scale and the far skin stay.
    assert_eq!((kept.x0, kept.y0, kept.side, kept.face_h), (none.x0, none.y0, none.side, none.face_h));
    // Hair over half of the face: the skin left is small for the face's height.
    assert_eq!(at_eye(&see(Some(with_eye(1.6 * blob_h)))), 0);
    // A profile: the guess puts the features somewhere else in every frame.
    let mut profile = with_eye(blob_h);
    profile[263][2] = 2.0 * (profile[263][0] - profile[33][0]);
    assert_eq!(see(Some(profile)), none);
    // A mesh of something else (another size than the skin's) protects nothing.
    assert_eq!(see(Some(with_eye(3.0 * blob_h))), none);
}

#[test]
fn the_look_scales_with_the_picture() {
    let mut changes = vec![];
    for s in [1usize, 2] {
        let (w, h) = (320 * s, 400 * s);
        let img = portrait_frame(w, h, s as f32);
        let fake = Fake::new(Some(mesh(160.0 * s as f32, 190.0 * s as f32, 300.0 * s as f32)));
        let out = render_with(&fake, buf(img.clone()), 1.0, false).img;
        let p = portrait_with(&fake, &img, false).unwrap();
        // The change of the skin disc's inner part, in 1× pixels.
        let (cx, cy, r) = (w as f32 / 2.0, h as f32 / 2.0, 0.3 * w as f32);
        let (mut sum, mut n) = (0.0f64, 0usize);
        for y in 0..h {
            for x in 0..w {
                if (x as f32 - cx).hypot(y as f32 - cy) < r {
                    let (a, b) = (out.data[y * w + x], img.data[y * w + x]);
                    sum += (0..3).map(|c| f64::from((a[c] - b[c]).abs())).sum::<f64>();
                    n += 1;
                }
            }
        }
        changes.push((sum / n as f64, p.side, p.face_h));
    }
    let (a, b) = (changes[0], changes[1]);
    assert_eq!(b.2, 2.0 * a.2);
    assert!(b.1.abs_diff(2 * a.1) <= 1, "{changes:?}");
    assert!(a.0 > 1e-3 && (b.0 / a.0 - 1.0).abs() < 0.15, "{changes:?}");
}

#[test]
fn every_face_of_a_frame_is_retouched_and_only_those() {
    // Two faces side by side: each retouched alone changes its own half, both together both.
    let one = portrait_frame(120, 120, 1.0);
    let dot = |x: usize, y: usize| gauss_at((x % 120) as f32, y as f32, 45.0, 55.0, 1.8);
    let img = image(240, 120, |x, y| spot_on(straight(one.get((x % 120) as i64, y as i64)), dot(x, y)));
    let f = |x: f32| Face { x, y: 60.0, h: 70.0 };
    let scene = |mine: f32, other: f32| Scene { chosen: f(mine), seen: true, others: vec![f(other)] };
    let changed = |scenes: Vec<Scene>, k: f32| {
        let fake = Fake::new(None);
        let out = render_heal(&fake, buf(img.clone()), k, false, &FrameHealing { amount: 1.0, scenes, ..FrameHealing::default() }).img;
        let half = |from: i64| (0..120i64).flat_map(|y| (from..from + 120).map(move |x| (x, y))).filter(|(x, y)| out.get(*x, *y) != img.get(*x, *y)).count();
        ([half(0), half(120)], out)
    };
    for k in [0.0, 1.0] {
        let (left, a) = changed(vec![scene(60.0, 180.0)], k);
        let (right, b) = changed(vec![scene(180.0, 60.0)], k);
        let (both, c) = changed(vec![scene(60.0, 180.0), scene(180.0, 60.0)], k);
        assert!(left[0] > 9 && left[1] == 0 && right[0] == 0 && right[1] > 9, "k {k}: {left:?} {right:?}");
        assert_eq!(both, [left[0], right[1]]);
        for (x, y) in [(45, 55), (60, 60), (165, 55), (180, 60)] {
            assert_eq!(c.get(x, y), if x < 120 { a.get(x, y) } else { b.get(x, y) }, "k {k} ({x}, {y})");
        }
    }
}

#[test]
fn hostile_inputs_do_not_panic() {
    // Non-finite pixels: they stay as they are, and their neighbours stay finite.
    let mut img = portrait_frame(128, 160, 1.0);
    for (i, v) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY].into_iter().enumerate() {
        img.data[(70 + 3 * i) * 128 + 64] = [v, 0.5, v, 1.0];
        img.data[(90 + i) * 128 + 50] = [0.5, 0.5, 0.5, v];
    }
    let fake = Fake::new(Some(mesh(64.0, 76.0, 60.0)));
    for linear in [false, true] {
        let out = render_with(&fake, buf(img.clone()), 1.0, linear).img;
        for (o, i) in out.data.iter().zip(&img.data) {
            if i.iter().all(|v| v.is_finite()) {
                assert!(o.iter().all(|v| v.is_finite()), "{i:?} → {o:?}");
            }
        }
    }
    // Tiny buffers.
    for (w, h) in [(1, 1), (33, 33), (32, 2000), (2000, 32)] {
        let img = image(w, h, |_, _| SKIN);
        let _ = render_with(&Fake::new(Some(mesh(16.0, 16.0, 10.0))), buf(img.clone()), 1.0, false);
        let _ = render_with(&Fake::new(None), buf(img), 1.0, false);
    }
    // Absurd landmarks.
    let frame = portrait_frame(96, 128, 1.0);
    let mut nan = mesh(48.0, 64.0, 50.0);
    nan[200] = [f32::NAN, 0.0, 0.0];
    let huge = vec![[1e30f32, -1e30, 1e30]; MESH_POINTS];
    let mut tall = mesh(48.0, 64.0, 50.0);
    tall[152] = [48.0, 1e9, 0.0];
    let mut far = mesh(1e7, -1e7, 50.0);
    far[33] = [-1e8, 1e8, 0.0];
    for m in [nan, huge, tall, far, vec![[1.0, 2.0, 3.0]; 3], vec![[0.0; 3]; MESH_POINTS], vec![]] {
        let out = render_with(&Fake::new(Some(m)), buf(frame.clone()), 1.0, false).img;
        assert!(out.data.iter().all(|p| p.iter().all(|v| v.is_finite())));
    }
    // A failing model passes the frame through.
    let mut failing = Fake::new(Some(mesh(48.0, 64.0, 50.0)));
    failing.fail = true;
    assert_eq!(render_with(&failing, buf(frame.clone()), 1.0, false).img.data, frame.data);
    // Analyses that do not fit the image, and bad regions.
    let mut img = frame.clone();
    for p in [
        Portrait { x0: 90, ..full_portrait(16, 10.0) },
        Portrait { mask: vec![255; 3], ..full_portrait(32, 10.0) },
        Portrait { x0: usize::MAX, ..full_portrait(32, 10.0) },
        full_portrait(32, f32::NAN),
        full_portrait(32, 1e30),
        full_portrait(8, 10.0),
    ] {
        smooth(&mut img, &p, 1.0, false);
    }
    assert!(img.data.iter().all(|p| p.iter().all(|v| v.is_finite())));
    let rgb = vec![SKIN; 96 * 128];
    for roi in [[0, 0, 0, 0], [10, 0, 5, 5], [0, 0, 97, 97], [0, 0, 40, 41], [usize::MAX, 0, 1, 1], [0, 0, 8, 8]] {
        assert!(skin_mask(&rgb, 96, 128, roi, 50.0, None, &all_face()).is_none(), "{roi:?}");
    }
    assert!(skin_mask(&rgb, 96, 128, [0, 0, 64, 64], 50.0, None, &SkinClasses::default()).is_none());
    assert!(skin_mask(&rgb, 96, 128, [0, 0, 64, 64], f32::INFINITY, None, &all_face()).is_none());
    assert!(skin_mask(&rgb, 96, 128, [0, 0, 64, 64], 1e30, Some(&mesh(1.0, 1.0, 1.0)), &all_face()).is_some());
}

/// A pixel whose colour is not finite is left out of the smoothing exactly as if the mask were 0
/// there, in both working spaces (the sRGB transfer maps NaN to a finite value, so the test must
/// come before it).
#[test]
fn non_finite_pixels_count_as_masked_out() {
    let (side, fh) = (96usize, 80.0f32);
    let base = portrait_frame(side, side, 1.0);
    let bad: [(usize, [f32; 4]); 5] = [
        (40 * side + 40, [f32::NAN, 0.5, 0.5, 1.0]),
        (41 * side + 44, [0.5, f32::INFINITY, 0.5, 1.0]),
        (50 * side + 50, [0.4, 0.5, f32::NEG_INFINITY, 1.0]),
        (52 * side + 47, [f32::NAN; 4]),
        (46 * side + 52, [0.4, 0.5, 0.6, f32::INFINITY]),
    ];
    for linear in [false, true] {
        let mut img = base.clone();
        let mut masked = full_portrait(side, fh);
        for (i, px) in bad {
            img.data[i] = px;
            masked.mask[i] = 0;
        }
        let mut got = img.clone();
        smooth(&mut got, &full_portrait(side, fh), 1.0, linear);
        let mut want = base.clone();
        smooth(&mut want, &masked, 1.0, linear);
        for (i, (g, w)) in got.data.iter().zip(&want.data).enumerate() {
            let expect = if bad.iter().any(|(at, _)| *at == i) { img.data[i] } else { *w };
            assert_eq!(g.map(f32::to_bits), expect.map(f32::to_bits), "linear {linear}, pixel {i}");
        }
        assert_ne!(got.data, base.data, "the rest is smoothed");
    }
}

#[test]
fn the_analysis_runs_once_per_picture() {
    let img = portrait_frame(128, 160, 1.0);
    let fake = Fake::new(Some(mesh(64.0, 76.0, 60.0)));
    let a = render_with(&fake, buf(img.clone()), 0.5, false).img;
    let calls = fake.calls();
    assert_eq!(calls.0, 1);
    assert!(calls.1 >= 1);
    assert_eq!(render_with(&fake, buf(img.clone()), 0.5, false).img.data, a.data);
    let b = render_with(&fake, buf(img.clone()), 0.8, false).img;
    assert_ne!(a.data, b.data);
    assert_eq!(fake.calls(), calls, "the same picture at another strength is not analysed again");
    let mut other = img.clone();
    other.data[5] = [0.1, 0.2, 0.3, 1.0];
    let _ = render_with(&fake, buf(other), 0.5, false);
    assert_eq!(fake.calls().0, 2, "different content is analysed again");
    let _ = render_with(&fake, buf(img), 0.5, true);
    assert_eq!(fake.calls().0, 3, "so is the same content in a linear working space");
}

#[test]
fn no_face_is_remembered_too() {
    let img = image(96, 128, |_, _| BG);
    let fake = Fake::new(None);
    assert_eq!(render_with(&fake, buf(img.clone()), 1.0, false).img.data, img.data);
    let calls = fake.calls();
    assert_eq!(calls.0, 1);
    assert_eq!(render_with(&fake, buf(img.clone()), 1.0, false).img.data, img.data);
    assert_eq!(fake.calls(), calls);
}

#[test]
fn the_guided_filter_matches_the_shared_one() {
    use crate::util::{Plane, guided_filter};
    let (w, h) = (37, 23);
    let g: Vec<f32> = (0..w * h).map(|i| ((i * 7919) % 101) as f32 / 100.0).collect();
    let p: Vec<f32> = (0..w * h).map(|i| ((i * 104_729) % 97) as f32 / 96.0).collect();
    for r in [1, 2, 5, 30] {
        let want = guided_filter(&Plane { w, h, data: g.clone() }, &Plane { w, h, data: p.clone() }, r, 1e-3);
        let got = guided(&g, &p, w, h, r, 1e-3);
        let worst = got.iter().zip(&want.data).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(worst < 1e-5, "r {r}: {worst}");
    }
}

#[test]
fn helpers_follow_opencv_conventions() {
    assert_eq!((0..8).map(|i| reflect101(i - 3, 4)).collect::<Vec<_>>(), [3, 2, 1, 0, 1, 2, 3, 2]);
    assert_eq!(reflect101(-100, 1), 0);
    assert_eq!(reflect101(13, 3), 1);
    let k = kernel(1.0);
    assert_eq!(k.len(), 7);
    assert!((k.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    // 3σ = 4.5 rounds to even, as the reference's Python does.
    assert_eq!(kernel(1.5).len(), 9);
    // 2 → 4: OpenCV's half-pixel centres with clamped edges.
    assert_eq!(linear_taps(2, 4), vec![(0, 1, 0.0), (0, 1, 0.25), (0, 1, 0.75), (1, 1, 0.0)]);
    assert_eq!(roi_around(50.0, 50.0, 100.0, 120, 200), Some([0, 0, 120, 120]));
    assert_eq!(roi_around(100.0, 100.0, 20.0, 400, 400), Some([76, 78, 124, 126]));
    assert_eq!(roi_around(f64::NAN, 0.0, 20.0, 400, 400), None);
    assert_eq!(roi_around(0.0, 0.0, 5.0, 400, 400), None);
}

// ------------------------------------------------------------------ healing in the effect

/// A red mark of strength `g` on skin colour `c`: redder and darker.
fn spot_on(c: [f32; 3], g: f32) -> [f32; 3] {
    [c[0] - 0.01 * g, c[1] - 0.12 * g, c[2] - 0.07 * g]
}

fn gauss_at(x: f32, y: f32, cx: f32, cy: f32, s: f32) -> f32 {
    (-((x - cx).powi(2) + (y - cy).powi(2)) / (2.0 * s * s)).exp()
}

/// `s` with a fit that heals a disc of radius `r` at `(x, y)` with `amount` in every frame.
fn fitted(s: spots::HealSpot, x: f32, y: f32, r: f32, amount: f32, frames: usize) -> spots::HealSpot {
    let d = spots::Patch::disc(x, y, if r.is_finite() { r.clamp(0.5, 20.0) } else { 3.0 }, SKIN);
    let places = vec![Some([x, y, 1.0, 0.0, 0.0, 1.0, amount]); frames];
    spots::HealSpot { fit: spots::SpotFit::healed(d.half, d.shape, d.grain, d.skin, &places), ..s }
}

/// Tracks of one fitted spot held at `(x, y, r)` for `frames` frames of a `w × h` clip at 30 fps.
fn tracks(w: u32, h: u32, frames: usize, x: f32, y: f32, r: f32) -> String {
    let spot = spots::HealSpot { index: 2, runs: vec![(0, vec![[x, y, r, 1.0]; frames])], ..Default::default() };
    spots::HealTracks {
        faces: Default::default(),
        start: 0.0,
        frame_duration: 1.0 / 30.0,
        size: [w, h],
        frames,
        spots: vec![fitted(spot, x, y, r, 1.0, frames)],
    }
    .encode()
}

fn heal_params(strength: f64, blemishes: Option<f64>, spots: &str) -> Params {
    let mut values: HashMap<String, Value> =
        [("strength".to_string(), Value::Scalar(strength)), (SPOTS.to_string(), Value::Str(spots.to_string()))].into_iter().collect();
    if let Some(b) = blemishes {
        values.insert(BLEMISHES.to_string(), Value::Scalar(b));
    }
    Params { values }
}

fn healing_for(params: &Params, layer: [f64; 2], b: &Buf, time: f64) -> FrameHealing {
    let ctx = EffectCtx { params, time, layer_size: layer, seed: 0, adjustment: false, env: EffectEnv::default() };
    frame_healing(&ctx, b.offset, b.scale)
}

fn places_for(params: &Params, layer: [f64; 2], b: &Buf, time: f64) -> Vec<Patch> {
    healing_for(params, layer, b, time).patches
}

/// The portrait frame with a red mark at `(cx, cy)` (straight colour: the frame is opaque).
fn marked(w: usize, h: usize, cx: f32, cy: f32) -> Image {
    let clean = portrait_frame(w, h, 1.0);
    let mut img = clean.clone();
    for (i, px) in img.data.iter_mut().enumerate() {
        let c = spot_on([px[0], px[1], px[2]], gauss_at((i % w) as f32, (i / w) as f32, cx, cy, 2.2));
        *px = [c[0], c[1], c[2], 1.0];
    }
    img
}

#[test]
fn blemishes_off_smooths_alone_and_no_tracks_only_soften() {
    let (w, h) = (160usize, 200usize);
    let img = marked(w, h, 70.3, 90.6);
    let fake = Fake::new(Some(mesh(80.0, 100.0, 90.0)));
    let good = tracks(w as u32, h as u32, 5, 70.3, 90.6, 4.0);
    let same = |a: &Image, b: &Image| a.data.iter().zip(&b.data).all(|(a, b)| a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits()));
    for k in [0.0f32, 0.7] {
        // Blemishes 0 (or unreadable): exactly the smoothing, which at 0 is the input itself.
        let want = render_with(&fake, buf(img.clone()), k, false).img;
        for params in [heal_params(70.0, Some(0.0), &good), heal_params(70.0, Some(f64::NAN), &good), heal_params(70.0, Some(-5.0), &good)] {
            let healing = healing_for(&params, [w as f64, h as f64], &buf(img.clone()), 0.0);
            assert!(healing.is_idle() && healing.keep.is_empty(), "{healing:?}");
            assert!(same(&render_heal(&fake, buf(img.clone()), k, false, &healing).img, &want), "k {k}");
        }
        // No tracks: no patch, the soft filter alone (then the smoothing).
        let soft = FrameHealing { amount: 1.0, ..FrameHealing::default() };
        let want = render_heal(&fake, buf(img.clone()), k, false, &soft).img;
        assert!(!same(&want, &render_with(&fake, buf(img.clone()), k, false).img), "k {k}: the filter changed the mark");
        for params in [heal_params(70.0, Some(100.0), ""), heal_params(70.0, Some(100.0), "not tracks"), heal_params(70.0, Some(100.0), "U1JIAQ==")] {
            let healing = healing_for(&params, [w as f64, h as f64], &buf(img.clone()), 0.0);
            assert_eq!(healing, soft);
            assert!(same(&render_heal(&fake, buf(img.clone()), k, false, &healing).img, &want), "k {k}");
        }
    }
    // Without models the effect passes its input through, tracks or not.
    let out = run_fx(ID, &[(SPOTS, Value::Str(good)), ("strength", Value::Scalar(0.0))], img.clone(), 0.0, EffectEnv::default());
    assert_eq!(out.img.data, img.data);
}

#[test]
fn switched_off_and_removed_spots_are_not_healed() {
    let (w, h) = (160usize, 200usize);
    let b = buf(marked(w, h, 70.3, 90.6));
    let auto = tracks(w as u32, h as u32, 5, 70.3, 90.6, 4.0);
    let with = |spots: &str, manual: &str, off: &str| {
        let mut p = heal_params(0.0, Some(100.0), spots);
        p.values.insert(SPOTS_MANUAL.to_string(), Value::Str(manual.to_string()));
        p.values.insert(SPOTS_OFF.to_string(), Value::Str(off.to_string()));
        places_for(&p, [w as f64, h as f64], &b, 0.0)
    };
    assert_eq!(with(&auto, "", "").len(), 1);
    // `tracks` puts its spot at face place (0, 0, 0).
    assert!(with(&auto, "", "0,0,1").is_empty() && with(&auto, "", "100,100,1").len() == 1);
    // A hand-made spot's tracks heal only while it is in the list and switched on, whatever the
    // Blemishes slider says about the rest (it scales them all).
    let hand = spots::HealTracks {
        faces: Default::default(),
        start: 0.0,
        frame_duration: 1.0 / 30.0,
        size: [w as u32, h as u32],
        frames: 5,
        spots: vec![fitted(spots::HealSpot::from_dense(0, &[Some([70.3, 90.6, 4.0, 0.8]); 5]).on_face(true, [500.0, 400.0, 6.0]), 70.3, 90.6, 4.0, 0.8, 5)],
    }
    .encode();
    let got = with(&hand, "500,400,6", "");
    assert!(got.len() == 1 && (got[0].amount - 0.8).abs() < 0.01, "{got:?}");
    assert!(with(&hand, "500,400,6,off", "").is_empty() && with(&hand, "", "").is_empty() && with(&hand, "520,400,6", "").is_empty());
    let mut half = heal_params(0.0, Some(50.0), &hand);
    half.values.insert(SPOTS_MANUAL.to_string(), Value::Str("500,400,6".into()));
    assert!((places_for(&half, [w as f64, h as f64], &b, 0.0)[0].amount - 0.4).abs() < 0.01);
    // A followed spot without a fit, or left alone, heals nothing.
    let bare = spots::HealSpot { index: 2, runs: vec![(0, vec![[70.3, 90.6, 4.0, 1.0]; 5])], ..Default::default() };
    for fit in [None, Some(spots::SpotFit::left_alone(spots::LeftAlone::Edge))] {
        let t = spots::HealTracks {
            faces: Default::default(),
            start: 0.0,
            frame_duration: 1.0 / 30.0,
            size: [w as u32, h as u32],
            frames: 5,
            spots: vec![spots::HealSpot { fit, ..bare.clone() }],
        };
        assert!(with(&t.encode(), "", "").is_empty());
    }
}

#[test]
fn the_effect_heals_then_smooths() {
    let (w, h) = (160usize, 200usize);
    let (cx, cy) = (70.375, 90.625);
    let img = marked(w, h, cx, cy);
    let clean = portrait_frame(w, h, 1.0);
    let fake = Fake::new(Some(mesh(80.0, 100.0, 90.0)));
    // Missing Blemishes heals at its default.
    let params = heal_params(0.0, None, &tracks(w as u32, h as u32, 5, cx, cy, 4.0));
    let healing = healing_for(&params, [w as f64, h as f64], &buf(img.clone()), 2.0 / 30.0);
    assert_eq!(healing.patches.len(), 1);
    let healed = render_heal(&fake, buf(img.clone()), 0.0, false, &healing).img;
    let near = |a: &Image, b: &Image| {
        a.data
            .iter()
            .zip(&b.data)
            .enumerate()
            .filter(|(i, _)| ((i % w) as f32 - cx).hypot((i / w) as f32 - cy) < 5.0)
            .map(|(_, (p, q))| (0..3).map(|k| (p[k] - q[k]).abs()).fold(0f32, f32::max))
            .fold(0f32, f32::max)
    };
    assert!(near(&img, &clean) > 0.1 && near(&healed, &clean) < 0.035, "{} -> {}", near(&img, &clean), near(&healed, &clean));
    // With smoothing: the healed frame smoothed by the mask of the untouched frame.
    let both = render_heal(&fake, buf(img.clone()), 0.8, false, &healing).img;
    let mut want = healed.clone();
    smooth(&mut want, &portrait_with(&fake, &img, false).unwrap(), 0.8, false);
    assert_eq!(both.data, want.data);
}

/// A box-filtered copy at `1/f` of the size.
fn shrink(img: &Image, f: usize) -> Image {
    let (w, h) = (img.width as usize / f, img.height as usize / f);
    let mut out = Image::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0f32; 4];
            for j in 0..f {
                for i in 0..f {
                    let p = img.data[(y * f + j) * img.width as usize + x * f + i];
                    for k in 0..4 {
                        acc[k] += p[k] / (f * f) as f32;
                    }
                }
            }
            out.set(x as u32, y as u32, acc);
        }
    }
    out
}

#[test]
fn a_smaller_or_shifted_buffer_heals_the_scaled_place() {
    let (w, h) = (160usize, 200usize);
    let (cx, cy) = (70.375, 90.625);
    let (img, clean) = (marked(w, h, cx, cy), portrait_frame(w, h, 1.0));
    let params = heal_params(0.0, Some(100.0), &tracks(w as u32, h as u32, 3, cx, cy, 4.0));
    let fake = Fake::new(None);
    let near = |a: &Image, b: &Image, x: f32, y: f32, rad: f32| {
        let bw = a.width as usize;
        a.data
            .iter()
            .zip(&b.data)
            .enumerate()
            .filter(|(i, _)| ((i % bw) as f32 - x).hypot((i / bw) as f32 - y) <= rad)
            .map(|(_, (p, q))| (0..3).map(|k| (p[k] - q[k]).abs()).fold(0f32, f32::max))
            .fold(0f32, f32::max)
    };
    for f in [2usize, 4] {
        let (small, clean_small) = (shrink(&img, f), shrink(&clean, f));
        let b = Buf { img: small.clone(), offset: [0.0; 2], scale: 1.0 / f as f64 };
        let healing = healing_for(&params, [w as f64, h as f64], &b, 0.0);
        let places = &healing.patches;
        let s = 1.0 / f as f32;
        let (x, y) = ((cx + 0.5) * s - 0.5, (cy + 0.5) * s - 0.5);
        assert!((places[0].x - x).abs() < 1e-4 && (places[0].y - y).abs() < 1e-4 && places[0].m == [s, 0.0, 0.0, s] && places[0].k == s);
        let out = render_heal(&fake, b, 0.0, false, &healing).img;
        let rad = 4.0 / f as f32;
        let (before, after) = (near(&small, &clean_small, x, y, rad), near(&out, &clean_small, x, y, rad));
        assert!(after < 0.4 * before && after < 0.03, "1/{f}: {before} -> {after}");
    }
    // A buffer grown by an earlier effect (offset) heals the same layer place.
    let mut grown = Image::new(w as u32 + 12, h as u32 + 8);
    for y in 0..h {
        for x in 0..w {
            grown.set(x as u32 + 6, y as u32 + 4, img.get(x as i64, y as i64));
        }
    }
    let b = Buf { img: grown, offset: [6.0, 4.0], scale: 1.0 };
    let places = places_for(&params, [w as f64, h as f64], &b, 0.0);
    assert!((places[0].x - (cx + 6.0)).abs() < 1e-4 && (places[0].y - (cy + 4.0)).abs() < 1e-4);
    // The same grown buffer at half resolution: layer pixels scale, then the offset adds.
    let b = Buf { img: shrink(&img, 2), offset: [3.0, 2.0], scale: 0.5 };
    let places = places_for(&params, [w as f64, h as f64], &b, 0.0);
    let (x, y) = ((cx + 0.5) * 0.5 - 0.5 + 3.0, (cy + 0.5) * 0.5 - 0.5 + 2.0);
    assert!((places[0].x - x).abs() < 1e-4 && (places[0].y - y).abs() < 1e-4 && places[0].m == [0.5, 0.0, 0.0, 0.5]);
    // A layer of another shape than the analysed frame: nothing.
    let b = buf(img.clone());
    assert!(places_for(&params, [w as f64, h as f64 + 10.0], &b, 0.0).is_empty());
    assert!(!places_for(&params, [w as f64 * 2.0, h as f64 * 2.0 + 1.5], &b, 0.0).is_empty());
}

#[test]
fn absurd_tracks_do_not_panic() {
    let img = marked(64, 64, 30.0, 30.0);
    let fake = Fake::new(None);
    let many = spots::HealTracks {
        faces: Default::default(),
        start: 0.0,
        frame_duration: 1.0 / 30.0,
        size: [64, 64],
        frames: 2,
        spots: (0..3000)
            .map(|i| {
                let (x, y) = ((i % 64) as f32, (i / 64) as f32);
                fitted(spots::HealSpot { index: i, runs: vec![(0, vec![[x, y, 3.0, 1.0]; 2])], ..Default::default() }, x, y, 3.0, 1.0, 2)
            })
            .collect(),
    };
    let weird = |size: [u32; 2], p: [f32; 4], fd: f64| spots::HealTracks {
        faces: Default::default(),
        start: 0.0,
        frame_duration: fd,
        size,
        frames: 1,
        spots: vec![fitted(spots::HealSpot { index: 0, runs: vec![(0, vec![p])], ..Default::default() }, p[0], p[1], p[2], 1.0, 1)],
    };
    let cases = [
        many,
        weird([64, 64], [1e6, -1e6, 3.0, 1.0], 0.1),
        weird([64, 64], [30.0, 30.0, 1e5, 1.0], 0.1),
        weird([0, 0], [30.0, 30.0, 3.0, 1.0], 0.1),
        weird([1 << 20, 1 << 20], [30.0, 30.0, 3.0, 1.0], 0.1),
        weird([64, 64], [30.0, 30.0, 3.0, 1.0], 0.0),
        weird([1, 1], [0.0, 0.0, 3.0, 1.0], 0.1),
    ];
    for t in cases {
        for (layer, scale, time) in
            [([64.0, 64.0], 1.0, 0.0), ([0.0, 0.0], 1.0, 0.0), ([f64::NAN, 64.0], 1.0, 0.0), ([64.0, 64.0], 0.0, 1e300), ([64.0, 64.0], f64::NAN, f64::NAN)]
        {
            let params = heal_params(50.0, Some(100.0), &t.encode());
            let b = Buf { img: img.clone(), offset: [0.0; 2], scale };
            let healing = healing_for(&params, layer, &b, time);
            assert!(healing.patches.len() <= spots::MAX_PLACES);
            let out = render_heal(&fake, b, 0.5, false, &healing).img;
            assert_eq!(out.data.len(), img.data.len());
        }
    }
}

// ------------------------------------------------------------------ the soft blemish filter in the effect

/// Flat skin, `256 × 256`, with small dark dots (σ 2, 0.05 darker) at `dots` and a long dark crease
/// along row 60.
fn dotted(dots: &[(f32, f32)]) -> Image {
    image(256, 256, |x, y| {
        let g: f32 = dots.iter().map(|(cx, cy)| gauss_at(x as f32, y as f32, *cx, *cy, 2.0)).sum();
        let crease = if (40..216).contains(&x) { gauss_at(0.0, y as f32, 0.0, 60.0, 1.5) } else { 0.0 };
        SKIN.map(|v| v - 0.05 * g - 0.05 * crease)
    })
}

/// A mesh of face height 300 whose points (the features and the zones too) sit at (128, 215), below
/// the dots of the scenes.
fn low_mesh() -> Vec<[f32; 3]> {
    mesh(128.0, 215.0, 300.0)
}

/// The largest change of any channel within `r` pixels of `at`.
fn change_near(a: &Image, b: &Image, at: (f32, f32), r: f32) -> f32 {
    let w = a.width as usize;
    a.data
        .iter()
        .zip(&b.data)
        .enumerate()
        .filter(|(i, _)| ((i % w) as f32 - at.0).hypot((i / w) as f32 - at.1) <= r)
        .map(|(_, (p, q))| (0..3).map(|k| (p[k] - q[k]).abs()).fold(0f32, f32::max))
        .fold(0f32, f32::max)
}

fn soft(amount: f32) -> FrameHealing {
    FrameHealing { amount, ..FrameHealing::default() }
}

#[test]
fn the_filter_softens_a_small_dot_and_keeps_a_crease() {
    let dot = (80.0f32, 130.0f32);
    let img = dotted(&[dot]);
    let fake = Fake::new(Some(low_mesh()));
    // Blemishes without tracks, Strength 0: the filter alone runs.
    let healing = healing_for(&heal_params(0.0, Some(100.0), ""), [256.0, 256.0], &buf(img.clone()), 0.0);
    assert_eq!(healing, soft(1.0));
    let out = render_heal(&fake, buf(img.clone()), 0.0, false, &healing).img;
    let depth = |im: &Image| luma3(&SKIN) - luma3(&straight(im.data[130 * 256 + 80]));
    assert!(depth(&img) > 0.04 && depth(&out) < 0.4 * depth(&img), "dot {} -> {}", depth(&img), depth(&out));
    let crease = (55..66).flat_map(|y| (60..196).map(move |x| (x as f32, y as f32))).map(|p| change_near(&img, &out, p, 0.0)).fold(0f32, f32::max);
    assert!(crease < 1.0 / 255.0, "the crease moved by {} levels", crease * 255.0);
    // With smoothing: the softened frame smoothed by the mask of the untouched frame.
    let both = render_heal(&fake, buf(img.clone()), 0.6, false, &healing).img;
    let mut want = out.clone();
    smooth(&mut want, &portrait_with(&fake, &img, false).unwrap(), 0.6, false);
    assert_eq!(both.data, want.data);
    // Half the Blemishes, about half the lift.
    let half = render_heal(&fake, buf(img.clone()), 0.0, false, &soft(0.5)).img;
    let (full, part) = (depth(&img) - depth(&out), depth(&img) - depth(&half));
    assert!((part / full - 0.5).abs() < 0.1, "{part} of {full}");
}

#[test]
fn a_strength_drag_does_not_plan_the_filter_again() {
    let img = dotted(&[(80.0, 130.0)]);
    let fake = Fake::new(Some(low_mesh()));
    let planned = || SOFTENED.with(std::cell::Cell::get);
    let first = planned();
    let a = render_heal(&fake, buf(img.clone()), 0.3, false, &soft(1.0)).img;
    assert_eq!(planned(), first + 1);
    for k in [0.8, 0.0, 0.3] {
        let out = render_heal(&fake, buf(img.clone()), k, false, &soft(1.0)).img;
        if k == 0.3 {
            assert_eq!(out.data, a.data);
        }
    }
    assert_eq!(planned(), first + 1, "the same frame, amount and kept places: from the cache");
    let _ = render_heal(&fake, buf(img.clone()), 0.3, false, &soft(0.5));
    assert_eq!(planned(), first + 2, "another amount");
    let keep = FrameHealing { keep: vec![KeepPlace { x: 30.0, y: 30.0, r: 3.0, a: 1.0 }], ..soft(1.0) };
    let _ = render_heal(&fake, buf(img.clone()), 0.3, false, &keep);
    assert_eq!(planned(), first + 3, "another kept place");
    let mut other = img.clone();
    other.data[5][0] += 0.01;
    let _ = render_heal(&fake, buf(other), 0.3, false, &soft(1.0));
    assert_eq!(planned(), first + 4, "another frame");
}

#[test]
fn kept_spots_keep_their_mark() {
    let (a, b) = ((80.0f32, 130.0f32), (180.0f32, 130.0f32));
    let img = dotted(&[a, b]);
    let fake = Fake::new(Some(low_mesh()));
    let run = |spots: &str, manual: &str, off: &str| {
        let mut p = heal_params(0.0, Some(100.0), spots);
        p.values.insert(SPOTS_MANUAL.to_string(), Value::Str(manual.to_string()));
        p.values.insert(SPOTS_OFF.to_string(), Value::Str(off.to_string()));
        let h = healing_for(&p, [256.0, 256.0], &buf(img.clone()), 0.0);
        let out = render_heal(&fake, buf(img.clone()), 0.0, false, &h).img;
        (h, out)
    };
    let kept = |out: &Image| change_near(&img, out, a, 5.0) < 0.5 / 255.0;
    let softened = |out: &Image, at| change_near(&img, out, at, 5.0) > 0.02;
    // An automatic spot switched off (`tracks` puts it at face place (0, 0, 0)): its dot stays, the
    // other is softened.
    let auto = tracks(256, 256, 5, a.0, a.1, 3.0);
    let (h, out) = run(&auto, "", "0,0,1");
    assert!(h.patches.is_empty() && h.keep == [KeepPlace { x: a.0, y: a.1, r: 3.0, a: 1.0 }], "{h:?}");
    assert!(kept(&out) && softened(&out, b), "{} {}", change_near(&img, &out, a, 5.0), change_near(&img, &out, b, 5.0));
    // Switched on it is patched, and nothing keeps it.
    let (h, _) = run(&auto, "", "");
    assert!(h.keep.is_empty() && h.patches.len() == 1);
    // A hand-made spot switched off is kept too; removed from the list, it is skin like any other.
    let spot = spots::HealSpot::from_dense(0, &[Some([a.0, a.1, 3.0, 1.0]); 5]).on_face(true, [500.0, 400.0, 6.0]);
    let hand = spots::HealTracks {
        faces: Default::default(),
        start: 0.0,
        frame_duration: 1.0 / 30.0,
        size: [256, 256],
        frames: 5,
        spots: vec![fitted(spot, a.0, a.1, 3.0, 1.0, 5)],
    }
    .encode();
    let (h, out) = run(&hand, "500,400,6,off", "");
    assert!(h.patches.is_empty() && h.keep.len() == 1 && kept(&out) && softened(&out, b), "{h:?}");
    let (h, out) = run(&hand, "", "");
    assert!(h.patches.is_empty() && h.keep.is_empty() && softened(&out, a), "{h:?}");
}

#[test]
fn a_mole_is_kept_until_the_user_heals_it() {
    let (a, b) = ((80.0f32, 130.0f32), (180.0f32, 130.0f32));
    let img = dotted(&[a, b]);
    let fake = Fake::new(Some(low_mesh()));
    let mole = spots::HealSpot { keep: true, ..spots::HealSpot::from_dense(1, &[Some([a.0, a.1, 3.0, 1.0]); 5]).on_face(false, [300.0, 200.0, 6.0]) };
    let text = spots::HealTracks {
        faces: Default::default(),
        start: 0.0,
        frame_duration: 1.0 / 30.0,
        size: [256, 256],
        frames: 5,
        spots: vec![fitted(mole, a.0, a.1, 3.0, 1.0, 5)],
    }
    .encode();
    let run = |off: &str| {
        let mut p = heal_params(0.0, Some(100.0), &text);
        p.values.insert(SPOTS_OFF.to_string(), Value::Str(off.to_string()));
        let h = healing_for(&p, [256.0, 256.0], &buf(img.clone()), 0.0);
        let out = render_heal(&fake, buf(img.clone()), 0.0, false, &h).img;
        (h, out)
    };
    // By default: no patch, a keep disc on its track; its dot stays, the other is softened.
    let (h, out) = run("");
    assert!(h.patches.is_empty() && h.keep == [KeepPlace { x: a.0, y: a.1, r: 3.0, a: 1.0 }], "{h:?}");
    assert!(change_near(&img, &out, a, 5.0) < 0.5 / 255.0 && change_near(&img, &out, b, 5.0) > 0.02);
    // A track fading as the mark turns away keeps it whole down to KEEP_FULL, then fades with it.
    for (alpha, want) in [(0.45f32, 1.0f32), (KEEP_FULL / 2.0, 0.5)] {
        let s = spots::HealSpot { keep: true, ..spots::HealSpot::from_dense(1, &[Some([a.0, a.1, 3.0, alpha]); 5]).on_face(false, [300.0, 200.0, 6.0]) };
        let t = spots::HealTracks { faces: Default::default(), start: 0.0, frame_duration: 1.0 / 30.0, size: [256, 256], frames: 5, spots: vec![s] }.encode();
        let h = healing_for(&heal_params(0.0, Some(100.0), &t), [256.0, 256.0], &buf(img.clone()), 0.0);
        assert!(h.keep.len() == 1 && (h.keep[0].a - want).abs() < 0.02, "{alpha}: {h:?}");
    }
    // Healed by the user (its place in Spots Off, ending in `heal`): patched by its fit, and
    // nothing keeps it.
    let (h, out) = run("300,200,6,heal");
    assert!(h.keep.is_empty() && h.patches.len() == 1, "{h:?}");
    assert!(change_near(&img, &out, a, 5.0) > 0.02);
    // Kept by the user (a plain entry, as a project of a build without moles has for a spot
    // switched off): kept all the same, and so whichever way both entries are read.
    for off in ["300,200,6", "300,200,6,heal;301,200,6", "301,200,6;300,200,6,heal"] {
        let (h, _) = run(off);
        assert!(h.patches.is_empty() && h.keep.len() == 1, "{off}: {h:?}");
    }
}

#[test]
fn the_filter_stays_out_of_the_eyes() {
    // The left eye a ring of radius 6 around (90, 100); a dot 5 px off its hull, inside the
    // filter's margin (EYE_ZONE·H = 7.5 px), and one far from every feature.
    let eye = (90.0f32, 100.0f32);
    let mut pts = low_mesh();
    for (j, &i) in FEATURES[0].0.iter().enumerate() {
        let t = j as f32 * std::f32::consts::TAU / FEATURES[0].0.len() as f32;
        pts[i] = [eye.0 + 6.0 * t.cos(), eye.1 + 6.0 * t.sin(), 0.0];
    }
    let (near, far) = ((eye.0 + 11.0, eye.1), (180.0f32, 130.0f32));
    let img = dotted(&[near, far]);
    let fake = Fake::new(Some(pts));
    let p = portrait_with(&fake, &img, false).unwrap();
    assert_eq!(p.zones.len(), 3, "both eyes and the nose base");
    let out = render_heal(&fake, buf(img.clone()), 0.0, false, &soft(1.0)).img;
    assert!(change_near(&img, &out, near, 0.0) < 1.0 / 255.0, "{}", change_near(&img, &out, near, 0.0) * 255.0);
    assert!(change_near(&img, &out, far, 0.0) > 0.02);
    // The skin mask fades out there too (its 0.030 margin): the zone's own work shows on a mask
    // that is skin everywhere. With the zones the dot stays; without them it is lifted.
    let side = p.side;
    let skin_all = Portrait { mask: vec![255; side * side], ..(*p).clone() };
    let lifted = |q: &Portrait| {
        let mut o = img.clone();
        spots::apply_heal(&mut o, spots::plan_soften(&img, q, 1.0, &[], false).as_slice(), false);
        change_near(&img, &o, near, 0.0)
    };
    assert!(lifted(&skin_all) < 1.0 / 255.0, "{}", lifted(&skin_all) * 255.0);
    assert!(lifted(&Portrait { zones: Vec::new(), ..skin_all.clone() }) > 0.02);
}
