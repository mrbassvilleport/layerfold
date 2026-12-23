//! Time face finding, face following and skin segmentation on one frame, and optionally compare the
//! segmentation and the 3D face mesh with a reference run.
//!
//! ```text
//! cargo run --release -p effectcraft-segment --example skin_check -- \
//!     FRAME.rgb W H X0 Y0 X1 Y1 face_landmarker.task selfie_multiclass_256x256.tflite [SEG.u8 [LANDMARKS.f32]]
//! ```
//!
//! `FRAME.rgb`: raw RGB bytes, `W×H`. `X0 Y0 X1 Y1`: the segmentation region. `SEG.u8`: the
//! reference classes (`6×256×256` bytes, class-major). `LANDMARKS.f32`: the reference mesh
//! (`478×3` little-endian floats, frame pixels).

use effectcraft_segment::face::FaceModel;
use effectcraft_segment::mediapipe::{FaceLandmarker, Thresholds};
use effectcraft_segment::selfie::{CLASSES, SelfieSegmenter, SkinModel};
use std::time::Instant;

const RUNS: usize = 20;

fn median_ms(mut f: impl FnMut()) -> f64 {
    let mut t: Vec<f64> = (0..RUNS)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[RUNS / 2]
}

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 9 {
        return Err("usage: FRAME.rgb W H X0 Y0 X1 Y1 face_landmarker.task selfie.tflite [SEG.u8 [LANDMARKS.f32]]".into());
    }
    let read = |p: &str| std::fs::read(p).map_err(|e| format!("{p}: {e}"));
    let num = |s: &str| s.parse::<usize>().map_err(|e| format!("{s}: {e}"));
    let (w, h) = (num(&a[1])?, num(&a[2])?);
    let roi = [num(&a[3])?, num(&a[4])?, num(&a[5])?, num(&a[6])?];
    let bytes = read(&a[0])?;
    if bytes.len() != w * h * 3 {
        return Err(format!("{}: expected {} bytes", a[0], w * h * 3));
    }
    println!("threads: {}", rayon::current_num_threads());
    let convert = || -> Vec<[f32; 3]> { bytes.chunks_exact(3).map(|p| [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0]).collect() };
    println!("frame -> rgb f32: {:.2} ms", median_ms(|| drop(convert())));
    let rgb = convert();

    let face = FaceLandmarker::from_task(&read(&a[7])?)?.with_thresholds(Thresholds { detection: 0.3, presence: 0.3, tracking: 0.3 });
    let whole = [0.0, 0.0, w as f32, h as f32];
    let mesh = face.find_3d(&rgb, w, h, whole)?.ok_or("no face found")?;
    println!("find: {:.2} ms", median_ms(|| drop(face.find(&rgb, w, h, whole))));
    let prev = mesh.face();
    println!("follow: {:.2} ms", median_ms(|| drop(face.follow(&rgb, w, h, &prev))));
    println!("follow_3d: {:.2} ms", median_ms(|| drop(face.follow_3d(&rgb, w, h, &mesh))));
    let dist = |p: &[[f32; 3]], i: usize, j: usize| ((p[i][0] - p[j][0]).powi(2) + (p[i][1] - p[j][1]).powi(2) + (p[i][2] - p[j][2]).powi(2)).sqrt();
    println!("face height (3D, points 10-152): {:.3} px, score {:.3}", dist(&mesh.points, 10, 152), mesh.score);

    let seg = SelfieSegmenter::from_tflite(&read(&a[8])?)?;
    let classes = seg.classes(&rgb, w, h, roi)?;
    println!("segment: {:.2} ms", median_ms(|| drop(seg.classes(&rgb, w, h, roi))));

    if let Some(p) = a.get(9) {
        let r = read(p)?;
        for c in 0..CLASSES {
            let (Some(ours), Some(theirs)) = (classes.plane(c), r.get(c * 65536..(c + 1) * 65536)) else { return Err(format!("{p}: too short")) };
            let d: Vec<u32> = ours.iter().zip(theirs).map(|(x, y)| x.abs_diff(*y) as u32).collect();
            let over = |t: u32| d.iter().filter(|v| **v > t).count();
            println!(
                "class {c}: max |diff| {} mean {:.4} (pixels over 1: {}, over 8: {})",
                d.iter().max().unwrap_or(&0),
                d.iter().sum::<u32>() as f64 / d.len() as f64,
                over(1),
                over(8)
            );
        }
    }
    if let Some(p) = a.get(10) {
        let r: Vec<f32> = read(p)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let theirs: Vec<[f32; 3]> = r.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        if theirs.len() != mesh.points.len() {
            return Err(format!("{p}: {} points", theirs.len()));
        }
        let (mut xy, mut z, mut xy_max, mut z_max) = (0.0f64, 0.0f64, 0.0f32, 0.0f32);
        for (o, t) in mesh.points.iter().zip(&theirs) {
            let d = ((o[0] - t[0]).powi(2) + (o[1] - t[1]).powi(2)).sqrt();
            let dz = (o[2] - t[2]).abs();
            (xy, z, xy_max, z_max) = (xy + d as f64, z + dz as f64, xy_max.max(d), z_max.max(dz));
        }
        let n = theirs.len() as f64;
        println!("mesh vs reference: xy mean {:.2} max {:.2} px, z mean {:.2} max {:.2} px", xy / n, xy_max, z / n, z_max);
        println!("reference face height: {:.3} px", dist(&theirs, 10, 152));
    }
    Ok(())
}
