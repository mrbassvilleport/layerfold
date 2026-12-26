//! GPU Skin Retouch vs the CPU effect (the oracle). Without installed models the effect passes
//! its input through, which proves nothing about the kernels, so most cases run the smoothing
//! for real: on synthetic analyses directly (`fx_skin::smooth` vs `skin_retouch::smooth`), and
//! end to end with a fake segmenter installed (the analysis then finds the face from the fake's
//! class planes). Every such case checks that the kernels ran and changed the skin, and that
//! the untouched pixels came out bit for bit.
//!
//! The model slot is process-wide. The cases that fill it hold the GPU test lock (`gpu()`) for
//! their whole run, as every test that renders does, and empty it again when they end.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use effectcraft_color::Label;
use effectcraft_effects::skin_retouch::segment::selfie::{CLASSES, FACE_SKIN, SIZE, SkinClasses, SkinModel};
use effectcraft_effects::skin_retouch::segment::{self, ModelInfo};
use effectcraft_effects::skin_retouch::{self, Portrait};
use effectcraft_effects::{Buf, EffectCtx, EffectEnv, EffectHost, LayerPixels, Params};
use effectcraft_keyframe::Value;
use effectcraft_project::{BitDepth, Comp, ItemId, ItemKind, Project};
use effectcraft_raster::Image;
use effectcraft_render::{Accelerator, Backend, FootageSource, FxStep, RenderOpts, Renderer};
use effectcraft_time::{FrameRate, Tick};

use crate::context::Enc;
use crate::effects::GBuf;
use crate::fx_skin::{self, RUNS};
use crate::tests::{Scene, check, diff, effect_case, gpu, opts, set, tolerance};

fn hash(x: usize, y: usize, seed: usize) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9e37_79b1) ^ (y as u32).wrapping_mul(0x85eb_ca77) ^ (seed as u32).wrapping_mul(0xc2b2_ae3d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    (h & 0xffff) as f32 / 65535.0
}

/// Skin-like colour with pores, bumps and blotches at a few scales (straight sRGB).
fn skin(x: f32, y: f32, seed: usize) -> [f32; 3] {
    let n = hash(x as usize, y as usize, seed) - 0.5;
    let bump = 0.02 * (x * 0.9).sin() * (y * 0.7).cos() + 0.012 * n;
    let blotch = 0.03 * (x / 11.0).sin() * (y / 13.0).cos();
    [0.78 + bump + blotch, 0.58 + bump - 0.5 * blotch, 0.48 + bump + 0.2 * blotch]
}

/// A premultiplied frame of skin; `transparent` adds soft alpha, holes and non-finite pixels.
fn frame(w: usize, h: usize, transparent: bool) -> Image {
    let mut img = Image::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let c = skin(x as f32, y as f32, 3);
            let a = if !transparent {
                1.0
            } else if (x + 2 * y) % 17 == 0 {
                0.0
            } else {
                0.35 + 0.65 * hash(x, y, 9)
            };
            let mut px = [c[0] * a, c[1] * a, c[2] * a, a];
            if transparent && (x * 7 + y) % 41 == 0 {
                px[(x + y) % 3] = if y % 2 == 0 { f32::NAN } else { f32::INFINITY };
            }
            img.set(x as u32, y as u32, px);
        }
    }
    img
}

/// A soft skin mask on the crop with a hole of zeros and scattered low values.
fn mask(side: usize) -> Vec<u8> {
    let c = side as f32 / 2.0;
    let mut m = Vec::with_capacity(side * side);
    for y in 0..side {
        for x in 0..side {
            let d = ((x as f32 - c).powi(2) + (y as f32 - c * 1.1).powi(2)).sqrt() / c;
            let mut v = ((1.0 - d) * 2.2).clamp(0.0, 1.0) * 255.0;
            if x > side / 3 && x < side / 2 && y > side / 4 && y < side / 3 {
                v = 0.0;
            }
            if (x * 3 + y * 5) % 23 == 0 {
                v = v.min(3.0);
            }
            m.push(v.round() as u8);
        }
    }
    m
}

fn bits_equal(a: [f32; 4], b: [f32; 4]) -> bool {
    a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

/// Pixels the smoothing must leave bit for bit (outside the crop, mask 0, transparent, not
/// finite) did; the GPU agrees with the CPU within 1e-3; the skin changed.
fn verify(label: &str, input: &Image, p: &Portrait, cpu: &Image, gpu: &Image) {
    let d = diff(cpu, gpu, 1e-3);
    assert_eq!(d.over, 0, "{label}: {} of {} pixels over 1e-3 (max {}); worst {:?}", d.over, d.total, d.max, d.worst);
    let (w, mut changed) = (input.width as usize, 0usize);
    for (i, ((a, g), c)) in input.data.iter().zip(&gpu.data).zip(&cpu.data).enumerate() {
        let (x, y) = (i % w, i / w);
        let inside = x >= p.x0 && y >= p.y0 && x < p.x0 + p.side && y < p.y0 + p.side;
        let m = if inside { p.mask[(y - p.y0) * p.side + x - p.x0] } else { 0 };
        // Finiteness of the straight colour, before the sRGB transfer (which maps NaN to a finite value).
        let s = [a[0] / a[3], a[1] / a[3], a[2] / a[3]];
        let kept = m == 0 || a[3] <= 1e-6 || !a[3].is_finite() || !s.iter().all(|v| v.is_finite());
        if kept {
            assert!(bits_equal(*a, *g), "{label}: untouched pixel ({x}, {y}) changed: {a:?} -> {g:?}");
            assert!(bits_equal(*a, *c), "{label}: the CPU changed pixel ({x}, {y})");
        } else if (0..3).any(|k| (g[k] - a[k]).abs() > 1e-4) {
            changed += 1;
        }
    }
    assert!(changed * 20 > p.side * p.side, "{label}: the smoothing changed only {changed} pixels");
}

/// The GPU smoothing of `img` by `p` (on the buffer's own grid).
fn gpu_smooth(img: &Image, p: &Portrait, k: f32, linear: bool) -> Option<Image> {
    let g = gpu()?;
    let mut e = Enc::new(&g.ctx);
    let b = GBuf { img: g.ctx.upload_image(img).expect("upload"), offset: [0.0; 2], scale: 1.0 };
    let runs = RUNS.load(Ordering::Relaxed);
    let out = fx_skin::smooth(&mut e, b, p, k, linear).expect("the GPU smooths");
    assert_eq!(RUNS.load(Ordering::Relaxed), runs + 1, "the kernels ran");
    Some(e.download(&out.img).expect("readback"))
}

/// Synthetic analysis: a `side` crop at (`x0`, `y0`) of a `w` × `h` frame, face height `face_h`.
fn direct(label: &str, (w, h): (usize, usize), (x0, y0, side): (usize, usize, usize), face_h: f32, linear: bool, transparent: bool) {
    if gpu().is_none() {
        return;
    }
    let img = frame(w, h, transparent);
    let p = Portrait { x0, y0, side, face_h, mask: mask(side), skin: Vec::new(), zones: Vec::new() };
    for k in [0.5, 1.0, 1.4] {
        let mut cpu = img.clone();
        skin_retouch::smooth(&mut cpu, &p, k, linear);
        let Some(out) = gpu_smooth(&img, &p, k, linear) else { return };
        verify(&format!("{label} k {k}"), &img, &p, &cpu, &out);
    }
}

#[test]
fn small_face_blurs_at_full_size() {
    // σ = 0.8, 0.8, 1.6, 4.0: every blur at full size.
    direct("small face", (96, 80), (10, 8, 64), 40.0, false, false);
}

#[test]
fn wide_blurs_use_the_quarter_grid() {
    // σ = 0.8, 1.5, 6.0 (the quarter grid's threshold), 15; a side of 150 (not a multiple of 4).
    direct("quarter", (180, 170), (7, 5, 150), 150.0, false, false);
    // The reference frames' proportions: σ = 1.86, 6.2, 24.8, 62 (three on the quarter grid).
    direct("portrait", (230, 220), (13, 9, 202), 620.0, false, false);
    // At the frame's origin, as wide as the frame.
    direct("origin", (120, 120), (0, 0, 120), 300.0, false, false);
}

#[test]
fn linear_working_space() {
    direct("linear", (180, 170), (7, 5, 150), 150.0, true, false);
    direct("linear small", (96, 80), (10, 8, 64), 40.0, true, true);
}

#[test]
fn transparent_and_non_finite_pixels() {
    direct("transparent", (96, 80), (10, 8, 64), 40.0, false, true);
    direct("transparent quarter", (180, 170), (20, 3, 147), 260.0, false, true);
}

/// A pixel whose colour (or alpha) is not finite comes out bit for bit, and its neighbours come
/// out exactly as with that pixel masked out, in both working spaces.
#[test]
fn non_finite_pixels_count_as_masked_out() {
    if gpu().is_none() {
        return;
    }
    let (w, h, side) = (96usize, 80usize, 64usize);
    let (x0, y0) = (10usize, 8usize);
    let base = frame(w, h, false);
    let p = Portrait { x0, y0, side, face_h: 40.0, mask: vec![255; side * side], skin: Vec::new(), zones: Vec::new() };
    let bad: [((usize, usize), [f32; 4]); 6] = [
        ((30, 30), [f32::NAN, 0.5, 0.5, 1.0]),
        ((34, 31), [0.5, f32::INFINITY, 0.5, 1.0]),
        ((40, 40), [0.4, 0.5, f32::NEG_INFINITY, 1.0]),
        ((37, 42), [f32::NAN; 4]),
        ((42, 36), [0.4, 0.5, 0.6, f32::INFINITY]),
        // Finite, but its colour over that alpha overflows when un-premultiplied.
        ((46, 44), [1e34, 0.5, 0.5, 2e-6]),
    ];
    for linear in [false, true] {
        let (mut img, mut masked) = (base.clone(), p.clone());
        for ((x, y), px) in bad {
            img.data[y * w + x] = px;
            masked.mask[(y - y0) * side + x - x0] = 0;
        }
        let Some(got) = gpu_smooth(&img, &p, 1.0, linear) else { return };
        let Some(want) = gpu_smooth(&base, &masked, 1.0, linear) else { return };
        let mut cpu = img.clone();
        skin_retouch::smooth(&mut cpu, &p, 1.0, linear);
        verify(&format!("non-finite, linear {linear}"), &img, &p, &cpu, &got);
        for (i, (g, m)) in got.data.iter().zip(&want.data).enumerate() {
            let expect = if bad.iter().any(|((x, y), _)| y * w + x == i) { img.data[i] } else { *m };
            assert!(bits_equal(*g, expect), "linear {linear}, pixel ({}, {}): {g:?} vs {expect:?}", i % w, i / w);
        }
    }
}

#[test]
fn analyses_that_do_not_fit_fall_back() {
    let Some(g) = gpu() else { return };
    let img = frame(64, 48, false);
    let ok = Portrait { x0: 4, y0: 2, side: 40, face_h: 30.0, mask: mask(40), skin: Vec::new(), zones: Vec::new() };
    let bad = [
        Portrait { x0: 30, ..ok.clone() },
        Portrait { y0: 9, ..ok.clone() },
        Portrait { x0: usize::MAX, ..ok.clone() },
        Portrait { mask: vec![255; 39 * 40], ..ok.clone() },
        Portrait { side: 8, mask: vec![255; 64], ..ok.clone() },
        Portrait { face_h: f32::NAN, ..ok.clone() },
        Portrait { face_h: 0.0, ..ok.clone() },
        Portrait { face_h: f32::INFINITY, ..ok.clone() },
    ];
    for p in bad {
        let mut e = Enc::new(&g.ctx);
        let b = GBuf { img: g.ctx.upload_image(&img).expect("upload"), offset: [0.0; 2], scale: 1.0 };
        assert!(fx_skin::smooth(&mut e, b, &p, 0.5, false).is_none(), "{:?}", (p.x0, p.y0, p.side, p.face_h, p.mask.len()));
    }
    // A huge face height only widens the blurs (their taps are capped).
    let p = Portrait { face_h: 1e9, ..ok };
    let mut cpu = img.clone();
    skin_retouch::smooth(&mut cpu, &p, 1.0, false);
    let out = gpu_smooth(&img, &p, 1.0, false).expect("gpu");
    let d = diff(&cpu, &out, 1e-3);
    assert_eq!(d.over, 0, "huge face: max {}; worst {:?}", d.max, d.worst);
}

// ---------------------------------------------------------------- end to end, fake segmenter

/// Calls reddish pixels face skin (everything else background).
struct FakeSkin;

impl SkinModel for FakeSkin {
    fn info(&self) -> &'static ModelInfo {
        &segment::SELFIE_MULTICLASS
    }
    fn classes(&self, rgb: &[[f32; 3]], w: usize, _: usize, roi: [usize; 4]) -> segment::Result<SkinClasses> {
        let side = (roi[2] - roi[0]) as f64;
        let mut data = vec![0u8; CLASSES * SIZE * SIZE];
        for j in 0..SIZE {
            for i in 0..SIZE {
                let x = roi[0] + ((i as f64 + 0.5) * side / SIZE as f64) as usize;
                let y = roi[1] + ((j as f64 + 0.5) * side / SIZE as f64) as usize;
                let c = rgb[y * w + x];
                if c[0] > c[2] + 0.1 {
                    data[FACE_SKIN * SIZE * SIZE + j * SIZE + i] = 255;
                }
            }
        }
        Ok(SkinClasses { data })
    }
}

/// Installs [`FakeSkin`] (no face mesh) until dropped.
struct Installed;

impl Installed {
    fn new() -> Installed {
        skin_retouch::set_models(None, Some(Arc::new(FakeSkin)));
        Installed
    }
}

impl Drop for Installed {
    fn drop(&mut self) {
        skin_retouch::set_models(None, None);
    }
}

/// A face: an ellipse of skin on a blue background, `w` × `h` (premultiplied, opaque).
fn face(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h);
    let k = 160.0 / w as f32;
    for y in 0..h {
        for x in 0..w {
            let (u, v) = (x as f32 * k, y as f32 * k);
            let d = ((u - 80.0) / 42.0).powi(2) + ((v - 62.0) / 52.0).powi(2);
            let c = if d < 1.0 { skin(u, v, 5) } else { [0.2, 0.3, 0.6] };
            img.set(x, y, [c[0], c[1], c[2], 1.0]);
        }
    }
    img
}

/// Hands the effect its own input back as the layer at any time.
struct Host(Buf);

impl EffectHost for Host {
    fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
        None
    }
    fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
        None
    }
    fn self_at(&self, _: f64, _: usize) -> Option<Buf> {
        Some(self.0.clone())
    }
}

fn params(strength: f64) -> Params {
    Params { values: [("strength".to_string(), Value::Scalar(strength))].into_iter().collect() }
}

/// The effect through the accelerator on `buf`, with `host` (None: no host).
fn run(params: &Params, buf: &Buf, host: Option<&dyn EffectHost>, linear: bool) -> (Buf, Option<Buf>) {
    let spec = effectcraft_effects::find(skin_retouch::ID).expect("registered");
    let size = [160.0, 120.0];
    let ctx =
        || EffectCtx { params, time: 0.0, layer_size: size, seed: 0, adjustment: false, env: EffectEnv { host, working_linear: linear, ..Default::default() } };
    let cpu = (spec.render)(&ctx(), buf.clone());
    let g = gpu().expect("gpu");
    (cpu, Accelerator::effects(g, &[FxStep { spec, ctx: ctx() }], buf, None))
}

fn changed(a: &Image, b: &Image) -> usize {
    a.data.iter().zip(&b.data).filter(|(p, q)| (0..3).any(|k| (p[k] - q[k]).abs() > 1e-4)).count()
}

#[test]
fn the_effect_with_a_fake_segmenter_matches_the_cpu() {
    if gpu().is_none() {
        return;
    }
    let _models = Installed::new();
    for (scale, linear, strength) in [(1.0, false, 50.0), (1.0, false, 100.0), (1.0, true, 70.0), (0.5, false, 50.0), (0.5, true, 100.0)] {
        let label = format!("scale {scale} linear {linear} strength {strength}");
        let img = face((160.0 * scale) as u32, (120.0 * scale) as u32);
        let buf = Buf { img: img.clone(), offset: [0.0; 2], scale };
        let host = Host(buf.clone());
        assert!(skin_retouch::portrait(&img, linear).is_some(), "{label}: the fake finds the face");
        let runs = RUNS.load(Ordering::Relaxed);
        let (cpu, out) = run(&params(strength), &buf, Some(&host), linear);
        let out = out.unwrap_or_else(|| panic!("{label}: the GPU runs the effect"));
        assert_eq!(RUNS.load(Ordering::Relaxed), runs + 1, "{label}: the kernels ran");
        assert_eq!((out.offset, out.scale), (cpu.offset, cpu.scale), "{label}: geometry");
        let d = diff(&cpu.img, &out.img, 1e-3);
        assert_eq!(d.over, 0, "{label}: {} pixels over 1e-3 (max {}); worst {:?}", d.over, d.max, d.worst);
        assert!(changed(&img, &out.img) > 100, "{label}: the skin changed");
    }
}

#[test]
fn a_frame_on_another_grid_is_smoothed_on_its_own_grid() {
    if gpu().is_none() {
        return;
    }
    let _models = Installed::new();
    let buf = Buf { img: face(160, 120), offset: [0.0; 2], scale: 1.0 };
    // The host's frame is larger and placed differently (as a whole-layer read can be).
    let mut big = Image::new(166, 124);
    for y in 0..120 {
        for x in 0..160 {
            big.set(x + 3, y + 2, buf.img.get(x as i64, y as i64));
        }
    }
    let frame = Buf { img: big, offset: [3.0, 2.0], scale: 1.0 };
    let host = Host(frame.clone());
    let (_, out) = run(&params(80.0), &buf, Some(&host), false);
    let out = out.expect("the GPU runs the effect");
    let (cpu, _) = run(&params(80.0), &frame, None, false);
    assert_eq!((out.offset, out.scale, out.img.width, out.img.height), (frame.offset, frame.scale, 166, 124), "the frame's grid");
    let d = diff(&cpu.img, &out.img, 1e-3);
    assert_eq!(d.over, 0, "{} pixels over 1e-3 (max {}); worst {:?}", d.over, d.max, d.worst);
    assert!(changed(&frame.img, &out.img) > 100, "the skin changed");
}

#[test]
fn without_a_host_or_strength() {
    if gpu().is_none() {
        return;
    }
    let _models = Installed::new();
    let buf = Buf { img: face(160, 120), offset: [0.0; 2], scale: 1.0 };
    let host = Host(buf.clone());
    // No host: the CPU effect renders.
    assert!(run(&params(50.0), &buf, None, false).1.is_none());
    // Strength 0 and Blemishes 0: a pass-through without kernels.
    let (runs, heals) = (RUNS.load(Ordering::Relaxed), fx_skin::HEALS.load(Ordering::Relaxed));
    let (cpu, out) = run(&blemishes(params(0.0), 0.0), &buf, Some(&host), false);
    let out = out.expect("a pass-through");
    assert_eq!((RUNS.load(Ordering::Relaxed), fx_skin::HEALS.load(Ordering::Relaxed)), (runs, heals));
    assert!(diff(&cpu.img, &out.img, 0.0).max == 0.0 && changed(&buf.img, &out.img) == 0);
    // Strength 0 at the default Blemishes: the soft blemish filter alone, as on the CPU.
    let (cpu, out) = run(&params(0.0), &buf, Some(&host), false);
    let out = out.expect("the GPU runs the effect");
    assert_eq!((RUNS.load(Ordering::Relaxed), fx_skin::HEALS.load(Ordering::Relaxed)), (runs, heals + 1));
    let d = diff(&cpu.img, &out.img, 1e-3);
    assert_eq!(d.over, 0, "the filter alone: {} pixels over 1e-3 (max {}); worst {:?}", d.over, d.max, d.worst);
    assert!(changed(&buf.img, &out.img) > 0, "the filter changed the skin");
    // No face in the frame: a pass-through too.
    let blue = Buf { img: Image::filled(160, 120, [0.2, 0.3, 0.6, 1.0]), offset: [0.0; 2], scale: 1.0 };
    let host = Host(blue.clone());
    let out = run(&params(50.0), &blue, Some(&host), false).1.expect("a pass-through");
    assert_eq!((RUNS.load(Ordering::Relaxed), fx_skin::HEALS.load(Ordering::Relaxed)), (runs, heals + 1));
    assert_eq!(changed(&blue.img, &out.img), 0);
}

/// `p` with Blemishes at `v`.
fn blemishes(mut p: Params, v: f64) -> Params {
    p.values.insert(skin_retouch::BLEMISHES.to_string(), Value::Scalar(v));
    p
}

#[test]
fn without_models_the_effect_passes_through() {
    effect_case(skin_retouch::ID, &[]);
    effect_case(skin_retouch::ID, &[("strength", Value::Scalar(100.0))]);
}

/// Footage of [`face`].
struct Faces;

impl FootageSource for Faces {
    fn frame(&self, _: ItemId, f: &effectcraft_project::Footage, _: Tick) -> Option<Arc<Image>> {
        Some(Arc::new(face(f.width, f.height)))
    }
}

#[test]
fn composited_with_a_fake_segmenter() {
    let Some(g) = gpu() else { return };
    let _models = Installed::new();
    for depth in [BitDepth::Bpc8, BitDepth::Bpc32] {
        let mut p = Project::default();
        p.settings.bit_depth = depth;
        let comp = Comp::new(200, 150, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
        let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
        let mut s = Scene { p, cid, comp };
        let bg = s.solid([0.15, 0.1, 0.2], 200, 150);
        s.push(bg);
        let mut l = s.footage(160, 120);
        s.effect(&mut l, skin_retouch::ID, &[("strength", Value::Scalar(80.0))]);
        set(&mut l, "transform/rotation", Value::Scalar(8.0));
        s.push(l);
        for scale in [1.0, 0.5] {
            let o = RenderOpts { scale, ..opts() };
            let runs = RUNS.load(Ordering::Relaxed);
            let cpu = Renderer::new(&s.p, &Faces, RenderOpts { backend: Backend::Cpu, ..o }).comp_frame_cpu(s.cid, Tick::ZERO);
            let mut r = Renderer::new(&s.p, &Faces, RenderOpts { backend: Backend::Gpu, ..o });
            r.accel = Some(g);
            let img = g.render(&r, s.cid, Tick::ZERO).expect("the GPU renders the frame");
            assert!(RUNS.load(Ordering::Relaxed) > runs, "{depth:?} scale {scale}: the GPU smoothing ran");
            let mut d = diff(&cpu, &img, tolerance(depth));
            d.quantized = depth != BitDepth::Bpc32;
            check(&format!("composited {depth:?} scale {scale}"), Some(d), 0.0);
        }
    }
}

// ---------------------------------------------------------------- real frames (local only)

/// The smoothing on a real frame with the real models, GPU vs CPU: max and mean |GPU − CPU|
/// (0..255) and the time of the smoothing alone. Local only (needs the models and a frame):
///
/// ```text
/// SKIN_FACE=<face_landmarker.task> SKIN_SEG=<selfie_multiclass_256x256.tflite> \
/// SKIN_FRAME=<frame.rgb> SKIN_SIZE=1080x1920 SKIN_OUT=<prefix> [SKIN_PLACES=x,y,r;…] \
/// cargo test --release -p effectcraft-gpu --lib real_frame -- --ignored --nocapture
/// ```
///
/// With `SKIN_PLACES` (frame pixels: round patches of radius `r`) the spots are healed first, on
/// both sides, and the healing alone is compared and timed as well.
/// Writes `<prefix>_<strength>.rgb` (raw rgb24 of the GPU result) per strength.
#[test]
#[ignore = "needs the models and a frame (environment variables)"]
fn real_frame() {
    use segment::mediapipe::{FaceLandmarker, Thresholds};
    use segment::selfie::SelfieSegmenter;
    use std::time::Instant;
    let Some(g) = gpu() else { return };
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let read = |k: &str| std::fs::read(var(k)).unwrap_or_else(|e| panic!("{k}: {e}"));
    let (w, h) = var("SKIN_SIZE").split_once('x').map(|(a, b)| (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap())).unwrap();
    let face = FaceLandmarker::from_task(&read("SKIN_FACE")).unwrap().with_thresholds(Thresholds { detection: 0.3, presence: 0.3, tracking: 0.3 });
    let seg = SelfieSegmenter::from_tflite(&read("SKIN_SEG")).unwrap();
    skin_retouch::set_models(Some(Arc::new(face)), Some(Arc::new(seg)));
    let _restore = Installed;
    let raw = read("SKIN_FRAME");
    let mut img = Image::new(w as u32, h as u32);
    for (d, c) in img.data.iter_mut().zip(raw.chunks_exact(3)) {
        *d = [f32::from(c[0]) / 255.0, f32::from(c[1]) / 255.0, f32::from(c[2]) / 255.0, 1.0];
    }
    let p = skin_retouch::portrait(&img, false).expect("a face");
    let t = Instant::now();
    let _ = skin_retouch::portrait(&img, false);
    println!("roi ({}, {}) side {} H {:.3}; cached analysis {:.1} ms", p.x0, p.y0, p.side, p.face_h, t.elapsed().as_secs_f64() * 1e3);
    let treated: Vec<usize> = (0..p.side * p.side).filter(|i| p.mask[*i] > 0).map(|i| (p.y0 + i / p.side) * w + p.x0 + i % p.side).collect();
    let input = g.ctx.upload_image(&img).unwrap();
    // SKIN_PLACES (optional): spots to heal first, `x,y,r;…` in frame pixels.
    let places: Vec<skin_retouch::spots::Patch> = std::env::var("SKIN_PLACES")
        .unwrap_or_default()
        .split(';')
        .filter_map(|s| {
            let v: Vec<f32> = s.split(',').filter_map(|x| x.parse().ok()).collect();
            (v.len() == 3).then(|| {
                let at = (v[1].max(0.0) as usize).min(h - 1) * w + (v[0].max(0.0) as usize).min(w - 1);
                let c = img.data[at];
                disc(v[0], v[1], v[2], 1.0, [c[0], c[1], c[2]])
            })
        })
        .collect();
    let mut plan_ms = f64::MAX;
    let mut heals = Vec::new();
    for _ in 0..5 {
        let t = Instant::now();
        heals = skin_retouch::spots::plan_heal(&img, &places, Some(&p), false);
        plan_ms = plan_ms.min(t.elapsed().as_secs_f64() * 1e3);
    }
    let mut healed = img.clone();
    skin_retouch::spots::apply_heal(&mut healed, &heals, false);
    if !heals.is_empty() {
        let mut heal_ms = f64::MAX;
        let mut out = None;
        for _ in 0..5 {
            let mut e = Enc::new(&g.ctx);
            let t = Instant::now();
            let b = fx_skin::heal(&mut e, GBuf { img: input.clone(), offset: [0.0; 2], scale: 1.0 }, &heals, false).unwrap();
            e.read_rect(&b.img.texture, 0, 0, 1, 1, 16).unwrap();
            heal_ms = heal_ms.min(t.elapsed().as_secs_f64() * 1e3);
            out = Some(e.download(&b.img).unwrap());
        }
        let out = out.unwrap();
        let max = out.data.iter().zip(&healed.data).flat_map(|(a, b)| (0..3).map(move |c| ((a[c] - b[c]) * 255.0).abs())).fold(0.0f32, f32::max);
        let bytes: usize = heals.iter().map(|h| (5 + 4 * h.w * h.h) * 4).sum::<usize>() + 4;
        println!("healing {} spots: |GPU - CPU| max {max:.5} /255; CPU plan {plan_ms:.2} ms, GPU pass {heal_ms:.2} ms; upload {bytes} bytes", heals.len());
    }
    for strength in [50.0f32, 100.0] {
        let k = strength / 100.0;
        let mut cpu = healed.clone();
        let mut cpu_ms = f64::MAX;
        for _ in 0..3 {
            cpu = healed.clone();
            let t = Instant::now();
            skin_retouch::smooth(&mut cpu, &p, k, false);
            cpu_ms = cpu_ms.min(t.elapsed().as_secs_f64() * 1e3);
        }
        let mut gpu_ms = f64::MAX;
        let mut out = None;
        for _ in 0..5 {
            let mut e = Enc::new(&g.ctx);
            let t = Instant::now();
            let b = fx_skin::heal(&mut e, GBuf { img: input.clone(), offset: [0.0; 2], scale: 1.0 }, &heals, false).unwrap();
            let b = fx_skin::smooth(&mut e, b, &p, k, false).unwrap();
            // A one-pixel readback waits for the work to finish.
            e.read_rect(&b.img.texture, 0, 0, 1, 1, 16).unwrap();
            gpu_ms = gpu_ms.min(t.elapsed().as_secs_f64() * 1e3);
            out = Some(e.download(&b.img).unwrap());
        }
        let out = out.unwrap();
        let (od, cd) = (&out.data, &cpu.data);
        let delta = |i: usize| (0..3).map(move |c| ((od[i][c] - cd[i][c]) * 255.0).abs());
        let max = (0..out.data.len()).flat_map(delta).fold(0.0f32, f32::max);
        let mean = treated.iter().flat_map(|&i| delta(i)).map(f64::from).sum::<f64>() / (treated.len() * 3).max(1) as f64;
        let to8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as i32;
        let max8 =
            (0..out.data.len()).flat_map(|i| (0..3).map(move |c| (i, c))).map(|(i, c)| (to8(out.data[i][c]) - to8(cpu.data[i][c])).abs()).max().unwrap_or(0);
        let off8 = (0..out.data.len()).flat_map(|i| (0..3).map(move |c| (i, c))).filter(|&(i, c)| to8(out.data[i][c]) != to8(cpu.data[i][c])).count();
        println!(
            "strength {strength}: |GPU - CPU| max {max:.4} mean {mean:.5} /255 over {} treated px; rgb24 max {max8}, {off8} channels differ; CPU {cpu_ms:.1} ms, GPU {gpu_ms:.1} ms",
            treated.len()
        );
        let bytes: Vec<u8> = out.data.iter().flat_map(|q| [q[0], q[1], q[2]]).map(|v| to8(v) as u8).collect();
        std::fs::write(format!("{}_{strength}.rgb", var("SKIN_OUT")), bytes).unwrap();
    }
}

// ---------------------------------------------------------------- spot healing

/// Red, darker marks of strength `g` 0..1 at `spots` (frame pixels, σ 2) on [`frame`]'s skin.
fn marked(w: usize, h: usize, transparent: bool, spots: &[(f32, f32)]) -> Image {
    let mut img = frame(w, h, transparent);
    for (i, px) in img.data.iter_mut().enumerate() {
        let (x, y) = ((i % w) as f32, (i / w) as f32);
        let g: f32 = spots.iter().map(|(cx, cy)| (-((x - cx).powi(2) + (y - cy).powi(2)) / 8.0).exp()).sum();
        px[1] -= 0.12 * g * px[3];
        px[2] -= 0.07 * g * px[3];
    }
    img
}

/// A round patch of radius `r` at `(x, y)` on skin of colour `skin` (straight sRGB), its grain
/// from beside it, as a fit makes them.
fn disc(x: f32, y: f32, r: f32, amount: f32, skin: [f32; 3]) -> skin_retouch::spots::Patch {
    let half = (1.6 * r + 11.0).ceil() as usize;
    let side = 2 * half + 1;
    let shape = (0..side * side).map(|i| ((i % side) as f32 - half as f32).hypot((i / side) as f32 - half as f32) <= r + 2.0).collect();
    let l = skin_retouch::spots::lab(&skin);
    let skin = [l[0] - 5.0, l[1] + 128.0, l[2] + 128.0];
    skin_retouch::spots::Patch { index: 0, x, y, m: [1.0, 0.0, 0.0, 1.0], amount, half, shape, grain: [2.0 * r + 5.0, 0.0], skin, k: 1.0, wide: None }
}

/// The GPU healing of `img` by `heals` (on the buffer's own grid).
fn gpu_heal(img: &Image, heals: &[skin_retouch::spots::Heal], linear: bool) -> Option<Image> {
    let g = gpu()?;
    let mut e = Enc::new(&g.ctx);
    let b = GBuf { img: g.ctx.upload_image(img).expect("upload"), offset: [0.0; 2], scale: 1.0 };
    let runs = fx_skin::HEALS.load(Ordering::Relaxed);
    let out = fx_skin::heal(&mut e, b, heals, linear).expect("the GPU heals");
    assert_eq!(fx_skin::HEALS.load(Ordering::Relaxed), runs + 1, "the kernel ran");
    Some(e.download(&out.img).expect("readback"))
}

#[test]
fn healing_matches_the_cpu() {
    if gpu().is_none() {
        return;
    }
    // Two close spots, one at the frame's edge, one faded.
    let spots = [(30.4, 28.7), (43.2, 31.0), (3.0, 60.5), (70.0, 50.0)];
    for (linear, transparent) in [(false, false), (true, false), (false, true), (true, true)] {
        let label = format!("linear {linear} transparent {transparent}");
        let mut img = marked(96, 80, transparent, &spots);
        if linear {
            for px in &mut img.data {
                for v in &mut px[..3] {
                    *v = effectcraft_color::srgb_to_linear(*v);
                }
            }
        }
        let c = skin(40.0, 40.0, 3);
        let places = [disc(30.4, 28.7, 4.0, 1.0, c), disc(43.2, 31.0, 4.0, 1.0, c), disc(3.0, 60.5, 3.0, 1.0, c), disc(70.0, 50.0, 4.0, 0.4, c)];
        // No analysis: every pixel counts as skin.
        let mut heals = skin_retouch::spots::plan_heal(&img, &places, None, linear);
        // A frame this small is one window (the patches' zones overlap).
        assert!(!heals.is_empty(), "{label}: nothing healed");
        // Then the soft blemish filter's window over the patched frame, as the effect plans it.
        let mut patched = img.clone();
        skin_retouch::spots::apply_heal(&mut patched, &heals, linear);
        let p = Portrait { x0: 4, y0: 2, side: 76, face_h: 200.0, mask: mask(76), skin: Vec::new(), zones: Vec::new() };
        let soft = skin_retouch::spots::plan_soften(&patched, &p, 1.0, &[], linear);
        assert!(transparent || soft.is_some(), "{label}: the filter changed nothing");
        heals.extend(soft);
        let mut cpu = img.clone();
        skin_retouch::spots::apply_heal(&mut cpu, &heals, linear);
        let Some(out) = gpu_heal(&img, &heals, linear) else { return };
        let d = diff(&cpu, &out, 1e-5);
        assert_eq!(d.over, 0, "{label}: {} pixels over 1e-5 (max {}); worst {:?}", d.over, d.max, d.worst);
        let w = 96;
        let mut changed = 0;
        for (i, (a, g)) in img.data.iter().zip(&out.data).enumerate() {
            if heals.iter().all(|h| {
                let (x, y) = (i % w, i / w);
                x < h.x0 || y < h.y0 || x >= h.x0 + h.w || y >= h.y0 + h.h || h.add[(y - h.y0) * h.w + x - h.x0][3] == 0.0
            }) {
                assert!(bits_equal(*a, *g), "{label}: unhealed pixel {i} changed: {a:?} -> {g:?}");
            } else if (0..3).any(|k| (a[k] - g[k]).abs() > 1e-4) {
                changed += 1;
            }
        }
        assert!(changed > 50, "{label}: only {changed} pixels healed");
    }
}

#[test]
fn heals_that_do_not_fit_fall_back() {
    let Some(g) = gpu() else { return };
    let img = frame(40, 30, false);
    let bad = [
        skin_retouch::spots::Heal { index: 0, x0: 2, y0: 2, w: 3, h: 3, add: vec![[0.1, 0.0, 0.0, 1.0]; 8] },
        skin_retouch::spots::Heal { index: 0, x0: 1 << 24, y0: 2, w: 1, h: 1, add: vec![[0.1, 0.0, 0.0, 1.0]] },
        skin_retouch::spots::Heal { index: 0, x0: 2, y0: 2, w: usize::MAX, h: 2, add: vec![] },
    ];
    for h in bad {
        let mut e = Enc::new(&g.ctx);
        let b = GBuf { img: g.ctx.upload_image(&img).expect("upload"), offset: [0.0; 2], scale: 1.0 };
        assert!(fx_skin::heal(&mut e, b, &[h], false).is_none());
    }
    // A patch partly outside the buffer heals only the pixels inside it.
    let edge = skin_retouch::spots::Heal { index: 0, x0: 38, y0: 28, w: 4, h: 4, add: vec![[0.1, 0.0, 0.0, 1.0]; 16] };
    let mut cpu = img.clone();
    skin_retouch::spots::apply_heal(&mut cpu, std::slice::from_ref(&edge), false);
    let out = gpu_heal(&img, &[edge], false).expect("gpu");
    assert_eq!(diff(&cpu, &out, 1e-6).over, 0);
}

fn heal_params(strength: f64, tracks: &str) -> Params {
    Params {
        values: [
            ("strength".to_string(), Value::Scalar(strength)),
            (skin_retouch::BLEMISHES.to_string(), Value::Scalar(100.0)),
            (skin_retouch::SPOTS.to_string(), Value::Str(tracks.to_string())),
        ]
        .into_iter()
        .collect(),
    }
}

/// Spots on [`face`]'s skin, in layer pixels of a 160 × 120 layer.
const FACE_SPOTS: [(f32, f32, f32); 2] = [(70.375, 55.5, 3.5), (92.0, 70.25, 3.0)];

fn face_tracks() -> String {
    skin_retouch::spots::HealTracks {
        faces: Default::default(),
        start: 0.0,
        frame_duration: 1.0 / 30.0,
        size: [160, 120],
        frames: 4,
        spots: FACE_SPOTS
            .iter()
            .enumerate()
            .map(|(i, (x, y, r))| {
                let d = disc(*x, *y, *r, 1.0, skin(*x, *y, 5));
                let fit = skin_retouch::spots::SpotFit::healed(d.half, d.shape, d.grain, d.skin, &[Some([*x, *y, 1.0, 0.0, 0.0, 1.0, 1.0]); 4]);
                skin_retouch::spots::HealSpot { index: i, runs: vec![(0, vec![[*x, *y, *r, 1.0]; 4])], fit, ..Default::default() }
            })
            .collect(),
    }
    .encode()
}

/// [`face`] with red marks at [`FACE_SPOTS`].
fn spotted_face(w: u32, h: u32) -> Image {
    let mut img = face(w, h);
    let k = w as f32 / 160.0;
    for y in 0..h {
        for x in 0..w {
            let (u, v) = ((x as f32 + 0.5) / k - 0.5, (y as f32 + 0.5) / k - 0.5);
            let g: f32 = FACE_SPOTS.iter().map(|(cx, cy, _)| (-((u - cx).powi(2) + (v - cy).powi(2)) / 6.0).exp()).sum();
            let mut px = img.get(x as i64, y as i64);
            px[1] -= 0.12 * g;
            px[2] -= 0.07 * g;
            img.set(x, y, px);
        }
    }
    img
}

#[test]
fn the_effect_heals_like_the_cpu() {
    if gpu().is_none() {
        return;
    }
    let _models = Installed::new();
    let tracks = face_tracks();
    for (scale, linear, strength) in [(1.0, false, 0.0), (1.0, false, 60.0), (1.0, true, 0.0), (1.0, true, 100.0), (0.5, false, 50.0), (0.5, true, 0.0)] {
        let label = format!("scale {scale} linear {linear} strength {strength}");
        let img = spotted_face((160.0 * scale) as u32, (120.0 * scale) as u32);
        let buf = Buf { img: img.clone(), offset: [0.0; 2], scale };
        let host = Host(buf.clone());
        let heals = fx_skin::HEALS.load(Ordering::Relaxed);
        let (cpu, out) = run(&heal_params(strength, &tracks), &buf, Some(&host), linear);
        let out = out.unwrap_or_else(|| panic!("{label}: the GPU runs the effect"));
        assert_eq!(fx_skin::HEALS.load(Ordering::Relaxed), heals + 1, "{label}: the healing ran");
        let d = diff(&cpu.img, &out.img, 1e-3);
        assert_eq!(d.over, 0, "{label}: {} pixels over 1e-3 (max {}); worst {:?}", d.over, d.max, d.worst);
        assert!(changed(&img, &out.img) > 10, "{label}: the spots changed");
    }
    // Two faces in the frame: each smoothed in its own run, the spots of both healed.
    let two = {
        use skin_retouch::faces::{ClipFaces, Face, Scene};
        let f = |x: f32| Face { x, y: 62.0, h: 60.0 };
        let person = |mine: f32, other: f32| ClipFaces { frames: vec![Some(Scene { chosen: f(mine), seen: true, others: vec![f(other)] }); 4] };
        let t = skin_retouch::spots::HealTracks::decode(&tracks).expect("tracks");
        skin_retouch::spots::HealTracks { faces: vec![person(60.0, 100.0), person(100.0, 60.0)], ..t }.encode()
    };
    let buf = Buf { img: spotted_face(160, 120), offset: [0.0; 2], scale: 1.0 };
    let host = Host(buf.clone());
    let runs = RUNS.load(Ordering::Relaxed);
    let (cpu, out) = run(&heal_params(80.0, &two), &buf, Some(&host), false);
    assert_eq!(RUNS.load(Ordering::Relaxed), runs + 2, "two faces: the kernels ran for both");
    let d = diff(&cpu.img, &out.expect("the GPU runs the effect").img, 1e-3);
    assert_eq!(d.over, 0, "two faces: {} pixels over 1e-3 (max {}); worst {:?}", d.over, d.max, d.worst);
    // Strength 0 and Blemishes 0: a pass-through without kernels, tracks or not.
    let buf = Buf { img: spotted_face(160, 120), offset: [0.0; 2], scale: 1.0 };
    let host = Host(buf.clone());
    let (heals, runs) = (fx_skin::HEALS.load(Ordering::Relaxed), RUNS.load(Ordering::Relaxed));
    let out = run(&blemishes(heal_params(0.0, &tracks), 0.0), &buf, Some(&host), false).1.expect("a pass-through");
    assert_eq!((fx_skin::HEALS.load(Ordering::Relaxed), RUNS.load(Ordering::Relaxed)), (heals, runs));
    assert_eq!(changed(&buf.img, &out.img), 0);
    // No tracks: the soft blemish filter alone, which softens the marks too.
    let (cpu, out) = run(&heal_params(0.0, ""), &buf, Some(&host), false);
    let out = out.expect("the GPU runs the effect");
    assert_eq!((fx_skin::HEALS.load(Ordering::Relaxed), RUNS.load(Ordering::Relaxed)), (heals + 1, runs));
    let d = diff(&cpu.img, &out.img, 1e-3);
    assert_eq!(d.over, 0, "no tracks: {} pixels over 1e-3 (max {}); worst {:?}", d.over, d.max, d.worst);
    assert!(changed(&buf.img, &out.img) > 10, "the marks changed");
    // An automatic spot switched off is kept out of the filter, on both sides alike.
    let mut off = heal_params(0.0, &tracks);
    off.values.insert(skin_retouch::SPOTS_OFF.to_string(), Value::Str("0,0,1".into()));
    let (cpu, out) = run(&off, &buf, Some(&host), false);
    let d = diff(&cpu.img, &out.expect("the GPU runs the effect").img, 1e-3);
    assert_eq!(d.over, 0, "kept spots: {} pixels over 1e-3 (max {}); worst {:?}", d.over, d.max, d.worst);
}

/// Footage of [`spotted_face`].
struct SpottedFaces;

impl FootageSource for SpottedFaces {
    fn frame(&self, _: ItemId, f: &effectcraft_project::Footage, _: Tick) -> Option<Arc<Image>> {
        Some(Arc::new(spotted_face(f.width, f.height)))
    }
}

#[test]
fn composited_healing_with_a_fake_segmenter() {
    let Some(g) = gpu() else { return };
    let _models = Installed::new();
    for depth in [BitDepth::Bpc8, BitDepth::Bpc32] {
        let mut p = Project::default();
        p.settings.bit_depth = depth;
        let comp = Comp::new(200, 150, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
        let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
        let mut s = Scene { p, cid, comp };
        let bg = s.solid([0.15, 0.1, 0.2], 200, 150);
        s.push(bg);
        let mut l = s.footage(160, 120);
        s.effect(&mut l, skin_retouch::ID, &[("strength", Value::Scalar(40.0)), (skin_retouch::SPOTS, Value::Str(face_tracks()))]);
        set(&mut l, "transform/rotation", Value::Scalar(8.0));
        s.push(l);
        for scale in [1.0, 0.5] {
            let o = RenderOpts { scale, ..opts() };
            let heals = fx_skin::HEALS.load(Ordering::Relaxed);
            let cpu = Renderer::new(&s.p, &SpottedFaces, RenderOpts { backend: Backend::Cpu, ..o }).comp_frame_cpu(s.cid, Tick::ZERO);
            let mut r = Renderer::new(&s.p, &SpottedFaces, RenderOpts { backend: Backend::Gpu, ..o });
            r.accel = Some(g);
            let img = g.render(&r, s.cid, Tick::ZERO).expect("the GPU renders the frame");
            assert!(fx_skin::HEALS.load(Ordering::Relaxed) > heals, "{depth:?} scale {scale}: the GPU healing ran");
            let mut d = diff(&cpu, &img, tolerance(depth));
            d.quantized = depth != BitDepth::Bpc32;
            check(&format!("composited healing {depth:?} scale {scale}"), Some(d), 0.0);
        }
    }
}
