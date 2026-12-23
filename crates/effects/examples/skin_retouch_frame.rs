//! Run Skin Retouch on one raw frame, for comparisons with a reference implementation.
//!
//! ```text
//! cargo run --release -p effectcraft-effects --example skin_retouch_frame -- \
//!     <face_landmarker.task> <selfie_multiclass_256x256.tflite> <frame.rgb> <width> <height> \
//!     <out prefix> <strength>[,<strength>...] [<landmarks.f32> <classes.u8>]
//! ```
//!
//! `frame.rgb` is raw rgb24. Writes `<out prefix>_<strength>.rgb` (raw rgb24) per strength and
//! `<out prefix>_mask.u8` (the skin mask on the crop, raw bytes), and prints the region, the face
//! height and the timings. With the two optional files (478×3 little-endian f32 landmarks in frame
//! pixels and 6×256×256 class bytes of the region around them) the mask is built from those
//! instead of from the networks, and the frames are smoothed from that mask.

use std::sync::Arc;
use std::time::Instant;

use effectcraft_effects::skin_retouch::{self, Portrait};
use effectcraft_effects::{Buf, EffectCtx, Params, apply, find};
use effectcraft_keyframe::Value;
use effectcraft_raster::Image;
use effectcraft_segment::mediapipe::{FaceLandmarker, Thresholds};
use effectcraft_segment::selfie::{SelfieSegmenter, SkinClasses, SkinModel};

type Res<T> = Result<T, String>;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn face_height(pts: &[[f32; 3]]) -> Res<f64> {
    let (a, b) = (pts.get(10).ok_or("short mesh")?, pts.get(152).ok_or("short mesh")?);
    Ok((0..3).map(|i| f64::from(a[i] - b[i]).powi(2)).sum::<f64>().sqrt())
}

fn centre(pts: &[[f32; 3]]) -> (f64, f64) {
    let n = pts.len() as f64;
    (pts.iter().map(|p| f64::from(p[0])).sum::<f64>() / n, pts.iter().map(|p| f64::from(p[1])).sum::<f64>() / n)
}

fn to_rgb24(img: &Image) -> Vec<u8> {
    img.data.iter().flat_map(|p| [p[0], p[1], p[2]]).map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect()
}

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 8 {
        return Err("usage: <face.task> <selfie.tflite> <frame.rgb> <w> <h> <out prefix> <strengths> [<lm.f32> <seg.u8>]".into());
    }
    let read = |p: &str| std::fs::read(p).map_err(|e| format!("{p}: {e}"));
    let (w, h): (usize, usize) = (a[4].parse().map_err(|_| "width")?, a[5].parse().map_err(|_| "height")?);
    let out = &a[6];
    let strengths: Vec<f64> = a[7].split(',').map(|s| s.parse::<f64>().map_err(|_| format!("strength {s}"))).collect::<Res<_>>()?;

    let t = Instant::now();
    let face = Arc::new(FaceLandmarker::from_task(&read(&a[1])?)?.with_thresholds(Thresholds { detection: 0.3, presence: 0.3, tracking: 0.3 }));
    let skin: Arc<dyn SkinModel> = Arc::new(SelfieSegmenter::from_tflite(&read(&a[2])?)?);
    println!("models loaded: {:.0} ms", ms(t));
    skin_retouch::set_models(Some(face.clone()), Some(skin.clone()));

    let raw = read(&a[3])?;
    if raw.len() < w * h * 3 {
        return Err("frame shorter than its size".into());
    }
    let rgb: Vec<[f32; 3]> = raw.chunks_exact(3).take(w * h).map(|p| [p[0], p[1], p[2]].map(|v| f32::from(v) / 255.0)).collect();
    let mut img = Image::new(w as u32, h as u32);
    for (d, c) in img.data.iter_mut().zip(&rgb) {
        *d = [c[0], c[1], c[2], 1.0];
    }

    // The networks alone (the same calls the analysis makes).
    let t = Instant::now();
    let mesh = face.find_3d(&rgb, w, h, [0.0, 0.0, w as f32, h as f32])?.map(|m| m.points);
    let t_mesh = ms(t);
    let injected = a.len() >= 10;
    let (pts, seg, roi, fh, t_seg) = if injected {
        let lm: Vec<[f32; 3]> = read(&a[8])?.chunks_exact(12).map(|c| [0, 4, 8].map(|o| f32::from_le_bytes([c[o], c[o + 1], c[o + 2], c[o + 3]]))).collect();
        let seg = SkinClasses { data: read(&a[9])? };
        let fh = face_height(&lm)?;
        let (cx, cy) = centre(&lm);
        let roi = skin_retouch::roi_around(cx, cy, fh, w, h).ok_or("no region")?;
        (lm, seg, roi, fh, 0.0)
    } else {
        let pts = mesh.clone().ok_or("no face found")?;
        let fh = face_height(&pts)?;
        let (cx, cy) = centre(&pts);
        let roi = skin_retouch::roi_around(cx, cy, fh, w, h).ok_or("no region")?;
        let t = Instant::now();
        let seg = skin.classes(&rgb, w, h, roi)?;
        (pts, seg, roi, fh, ms(t))
    };
    println!("roi {roi:?} side {} H {fh:.3}{}", roi[2] - roi[0], if injected { " (injected landmarks and classes)" } else { "" });
    if let Some(m) = &mesh {
        let (cx, cy) = centre(m);
        println!("own mesh: H {:.3} centre ({cx:.2}, {cy:.2})", face_height(m)?);
    }
    println!("nets: mesh {t_mesh:.1} ms, segmentation {t_seg:.1} ms");

    let t = Instant::now();
    let mask = skin_retouch::skin_mask(&rgb, w, h, roi, fh as f32, Some(&pts), &seg).ok_or("mask")?;
    println!("mask build: {:.1} ms", ms(t));

    let portrait = if injected {
        let skin = skin_retouch::spots::skin_plane(&seg, 256).unwrap_or_default();
        Arc::new(Portrait { x0: roi[0], y0: roi[1], side: roi[2] - roi[0], face_h: fh as f32, mask, skin, zones: Vec::new() })
    } else {
        let t = Instant::now();
        let p = skin_retouch::portrait(&img, false).ok_or("the analysis found no face")?;
        println!("analysis (hash + nets + mask, cold): {:.1} ms", ms(t));
        let t = Instant::now();
        let _ = skin_retouch::portrait(&img, false);
        println!("analysis (cached): {:.1} ms", ms(t));
        p
    };
    std::fs::write(format!("{out}_mask.u8"), &portrait.mask).map_err(|e| e.to_string())?;

    let spec = find(skin_retouch::ID).ok_or("effect not registered")?;
    for k in strengths {
        let t = Instant::now();
        let result = if injected {
            let mut o = img.clone();
            skin_retouch::smooth(&mut o, &portrait, (k / 100.0) as f32, false);
            o
        } else {
            let params = Params { values: [("strength".to_string(), Value::Scalar(k))].into_iter().collect() };
            let ctx = EffectCtx { params: &params, time: 0.0, layer_size: [w as f64, h as f64], seed: 0, adjustment: false, env: Default::default() };
            apply(spec, &ctx, Buf { img: img.clone(), offset: [0.0; 2], scale: 1.0 }).img
        };
        let t_all = ms(t);
        let mut o = img.clone();
        let t = Instant::now();
        skin_retouch::smooth(&mut o, &portrait, (k / 100.0) as f32, false);
        println!("strength {k}: render {t_all:.1} ms, smoothing alone {:.1} ms", ms(t));
        std::fs::write(format!("{out}_{k}.rgb"), to_rgb24(&result)).map_err(|e| e.to_string())?;
    }
    Ok(())
}
