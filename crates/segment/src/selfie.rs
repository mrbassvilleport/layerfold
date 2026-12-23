//! MediaPipe multiclass selfie segmentation (Google LLC, Apache-2.0) in plain Rust: the official
//! `selfie_multiclass_256x256.tflite` run on the [`tflite`](crate::tflite) interpreter.
//!
//! The model sees a 256×256 RGB crop (−1…1) and scores six classes per pixel: background, hair,
//! body skin, face skin, clothes and others (accessories). The pipeline matches MediaPipe's
//! `ImageSegmenter` fed a crop resized by area averaging: the crop is resampled to 256×256 the way
//! OpenCV's `INTER_AREA` does (each output pixel the area-weighted mean of the source pixels it
//! covers, rounded to whole 0–255 values), the scores become probabilities by a softmax over the
//! classes, and each probability is stored as `⌊p·255⌋`.

use crate::tflite::Model;
use crate::{ModelInfo, Result, SELFIE_MULTICLASS};
use rayon::prelude::*;

/// The side of the square the model sees, and of every class plane.
pub const SIZE: usize = 256;
/// The classes, in the model's order.
pub const CLASSES: usize = 6;
pub const BACKGROUND: usize = 0;
pub const HAIR: usize = 1;
pub const BODY_SKIN: usize = 2;
pub const FACE_SKIN: usize = 3;
pub const CLOTHES: usize = 4;
/// Accessories and anything else on the person.
pub const OTHERS: usize = 5;

/// The model's input for black and for white (what MediaPipe's segmenter feeds it; 0…1 gives
/// visibly different classes).
const INPUT_RANGE: [f32; 2] = [-1.0, 1.0];

/// Per-class confidences of a 256×256 crop: [`CLASSES`] planes of `SIZE×SIZE` values, class-major
/// then row-major (the layout of the reference pipeline's `6×256×256` array). Each value is the
/// class probability as `⌊p·255⌋`, so the planes of a pixel add up to about 255.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SkinClasses {
    pub data: Vec<u8>,
}

impl SkinClasses {
    /// The `SIZE×SIZE` plane of `class` (`None` for a class past [`OTHERS`]).
    pub fn plane(&self, class: usize) -> Option<&[u8]> {
        self.data.get(class.checked_mul(SIZE * SIZE)?..(class + 1).checked_mul(SIZE * SIZE)?)
    }
}

/// A skin / hair / body segmenter (swappable: callers only use this interface, so tests can inject
/// a fake).
pub trait SkinModel: Send + Sync {
    fn info(&self) -> &'static ModelInfo;
    /// Class confidences for the frame region `roi` = `[x0, y0, x1, y1]` (pixels, `x0 < x1 ≤ w`,
    /// `y0 < y1 ≤ h`; a square in practice), resampled to `SIZE×SIZE` by area averaging. `rgb`:
    /// straight sRGB-encoded 0–1, row-major `w×h`.
    fn classes(&self, rgb: &[[f32; 3]], w: usize, h: usize, roi: [usize; 4]) -> Result<SkinClasses>;
}

pub struct SelfieSegmenter {
    model: Model,
}

impl SelfieSegmenter {
    /// From the official `selfie_multiclass_256x256.tflite`.
    pub fn from_tflite(bytes: &[u8]) -> Result<SelfieSegmenter> {
        let model = Model::read(bytes)?;
        if model.input_shape(0) != Some(&[1, SIZE, SIZE, 3]) || model.output(0).map(|o| o.0) != Some(&[1, SIZE, SIZE, CLASSES]) {
            return Err("unexpected selfie segmentation model".into());
        }
        Ok(SelfieSegmenter { model })
    }

    /// Class probabilities (pixel-major, `SIZE×SIZE×CLASSES`) of a `SIZE×SIZE` RGB crop (bytes).
    fn probabilities(&self, crop: &[u8]) -> Result<Vec<f32>> {
        if crop.len() != SIZE * SIZE * 3 {
            return Err(format!("selfie segmentation: expected a {SIZE}×{SIZE} RGB crop"));
        }
        let [lo, hi] = INPUT_RANGE;
        let x: Vec<f32> = crop.iter().map(|&v| lo + v as f32 / 255.0 * (hi - lo)).collect();
        let mut out = self.model.run(&[&x])?.into_iter().next().ok_or("selfie segmentation: no output")?;
        if out.len() != SIZE * SIZE * CLASSES {
            return Err("selfie segmentation: unexpected output".into());
        }
        out.par_chunks_mut(CLASSES).for_each(|p| {
            let m = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0.0;
            for v in p.iter_mut() {
                *v = (*v - m).exp();
                total += *v;
            }
            for v in p.iter_mut() {
                *v /= total;
            }
        });
        Ok(out)
    }

    /// Class confidences of a `SIZE×SIZE` RGB crop (bytes, row-major, interleaved).
    pub fn classes_of_crop(&self, crop: &[u8]) -> Result<SkinClasses> {
        let p = self.probabilities(crop)?;
        let mut data = vec![0u8; CLASSES * SIZE * SIZE];
        for (i, px) in p.chunks(CLASSES).enumerate() {
            for (c, v) in px.iter().enumerate() {
                // Truncated, as the reference's `(m * 255).astype(uint8)`; NaN becomes 0.
                if let Some(d) = data.get_mut(c * SIZE * SIZE + i) {
                    *d = (v * 255.0) as u8;
                }
            }
        }
        Ok(SkinClasses { data })
    }
}

impl SkinModel for SelfieSegmenter {
    fn info(&self) -> &'static ModelInfo {
        &SELFIE_MULTICLASS
    }

    fn classes(&self, rgb: &[[f32; 3]], w: usize, h: usize, roi: [usize; 4]) -> Result<SkinClasses> {
        self.classes_of_crop(&area_resize(rgb, w, h, roi, SIZE)?)
    }
}

/// Per output index along one axis: the first source index and the weights of the source pixels
/// the output pixel covers (`len` source pixels onto `n`; each output covers `len/n` of them).
fn area_taps(len: usize, n: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = len as f64 / n as f64;
    (0..n)
        .map(|o| {
            let (a, b) = (o as f64 * scale, (o + 1) as f64 * scale);
            let first = (a.floor() as usize).min(len.saturating_sub(1));
            let last = ((b.ceil() as usize).max(first + 1)).min(len);
            let w = (first..last).map(|s| (((s + 1) as f64).min(b) - (s as f64).max(a)).max(0.0) / scale).map(|v| v as f32).collect();
            (first, w)
        })
        .collect()
}

/// The `roi` of a frame (straight sRGB 0–1) resampled to `n×n` RGB bytes by area averaging
/// (OpenCV's `INTER_AREA` when shrinking; enlarging blends the one or two source pixels each output
/// pixel overlaps by area). Values are rounded to whole 0–255 steps before and after.
pub fn area_resize(rgb: &[[f32; 3]], w: usize, h: usize, roi: [usize; 4], n: usize) -> Result<Vec<u8>> {
    let [x0, y0, x1, y1] = roi;
    if w.checked_mul(h).is_none_or(|len| rgb.len() < len) {
        return Err("the frame is smaller than its size".into());
    }
    if x0 >= x1 || y0 >= y1 || x1 > w || y1 > h || n == 0 {
        return Err(format!("bad region {roi:?} for a {w}×{h} frame"));
    }
    let (tx, ty) = (area_taps(x1 - x0, n), area_taps(y1 - y0, n));
    let byte = |v: f32| if v.is_finite() { (v * 255.0).round().clamp(0.0, 255.0) } else { 0.0 };
    // Rows first: each source row of the region, shrunk to `n` pixels.
    let rows: Vec<Vec<[f32; 3]>> = (y0..y1)
        .into_par_iter()
        .map(|y| {
            let row = rgb.get(y * w + x0..y * w + x1).unwrap_or(&[]);
            tx.iter()
                .map(|(first, wt)| {
                    let mut s = [0.0f32; 3];
                    for (k, &f) in wt.iter().enumerate() {
                        if let Some(p) = row.get(first + k) {
                            for c in 0..3 {
                                s[c] += f * byte(p[c]);
                            }
                        }
                    }
                    s
                })
                .collect()
        })
        .collect();
    let mut out = vec![0u8; n * n * 3];
    out.par_chunks_mut(n * 3).zip(&ty).for_each(|(line, (first, wt))| {
        for (i, px) in line.chunks_mut(3).enumerate() {
            let mut s = [0.0f32; 3];
            for (k, &f) in wt.iter().enumerate() {
                if let Some(p) = rows.get(first + k).and_then(|r| r.get(i)) {
                    for c in 0..3 {
                        s[c] += f * p[c];
                    }
                }
            }
            for (d, v) in px.iter_mut().zip(s) {
                *d = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn area_resize_averages_whole_and_partial_pixels() {
        // 4×4 → 2×2: each output is the mean of a 2×2 block.
        let rgb: Vec<[f32; 3]> = (0..16).map(|i| [(i * 10) as f32 / 255.0, 0.0, 1.0]).collect();
        let out = area_resize(&rgb, 4, 4, [0, 0, 4, 4], 2).unwrap();
        let r: Vec<u8> = out.chunks(3).map(|p| p[0]).collect();
        assert_eq!(r, [25, 45, 105, 125]);
        assert!(out.chunks(3).all(|p| p[1] == 0 && p[2] == 255));
        // 3 → 2 along a row: output 0 covers pixel 0 and half of pixel 1.
        let row: Vec<[f32; 3]> = [0.0, 90.0, 180.0].iter().map(|v| [v / 255.0; 3]).collect();
        let out = area_resize(&row, 3, 1, [0, 0, 3, 1], 2).unwrap();
        // (0 + 45) / 1.5 = 30 and (45 + 180) / 1.5 = 150, rows: (one source row onto two) the same.
        assert_eq!(out[0], 30);
        assert_eq!(out[3], 150);
        // A sub-region at 1:1 is a copy.
        let out = area_resize(&rgb, 4, 4, [1, 1, 3, 3], 2).unwrap();
        assert_eq!(out.chunks(3).map(|p| p[0]).collect::<Vec<_>>(), [50, 60, 90, 100]);
    }

    #[test]
    fn bad_regions_and_frames_are_errors() {
        let rgb = vec![[0.5f32; 3]; 16];
        for roi in [[0, 0, 0, 4], [2, 0, 1, 4], [0, 0, 5, 4], [0, 0, 4, 5], [usize::MAX, 0, 4, 4]] {
            assert!(area_resize(&rgb, 4, 4, roi, 8).is_err(), "{roi:?}");
        }
        assert!(area_resize(&rgb, 8, 8, [0, 0, 4, 4], 8).is_err());
        assert!(area_resize(&rgb, usize::MAX, 2, [0, 0, 1, 1], 8).is_err());
        assert!(area_resize(&rgb, 4, 4, [0, 0, 4, 4], 0).is_err());
        let s = SkinClasses { data: vec![7; CLASSES * SIZE * SIZE] };
        assert_eq!(s.plane(OTHERS).map(<[u8]>::len), Some(SIZE * SIZE));
        assert!(s.plane(CLASSES).is_none() && s.plane(usize::MAX).is_none());
    }

    #[test]
    fn other_models_are_refused() {
        assert!(SelfieSegmenter::from_tflite(b"").is_err());
    }

    /// The synthetic 256×256 frame of the reference run (integer formulas).
    fn synthetic() -> Vec<[f32; 3]> {
        let mut rgb = Vec::with_capacity(SIZE * SIZE);
        for y in 0..SIZE as i64 {
            for x in 0..SIZE as i64 {
                let r = (x * 7 + y * 3 + (x * y) / 64) % 256;
                let g = (x * 2 + y * 5 + ((x - 128) * (x - 128) + (y - 100) * (y - 100)) / 50) % 256;
                let b = (255 - x + y / 2) % 256;
                rgb.push([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]);
            }
        }
        rgb
    }

    /// The official model (`EFFECTCRAFT_SELFIE_MULTICLASS` = path to
    /// `selfie_multiclass_256x256.tflite`) on a synthetic frame matches MediaPipe's own
    /// `ImageSegmenter` (mediapipe 1.3.0 for Python, XNNPACK on the CPU, run once to record these).
    #[test]
    fn matches_mediapipe_on_the_official_weights() {
        let Some(path) = std::env::var_os("EFFECTCRAFT_SELFIE_MULTICLASS") else { return };
        let m = SelfieSegmenter::from_tflite(&std::fs::read(path).unwrap()).unwrap();
        let rgb = synthetic();
        let crop = area_resize(&rgb, SIZE, SIZE, [0, 0, SIZE, SIZE], SIZE).unwrap();
        let p = m.probabilities(&crop).unwrap();
        let want = [25_731.431_893, 1_448.967_111, 1_778.474_771, 1_430.764_982, 33_974.030_554, 1_172.330_697];
        for (c, want) in want.iter().enumerate() {
            let s: f64 = p.iter().skip(c).step_by(CLASSES).map(|v| *v as f64).sum();
            println!("class {c}: {s} vs {want}");
            assert!((s - want).abs() <= 0.05, "class {c}: {s} vs {want}");
        }
        let samples: [((usize, usize), [f32; 6]); 3] = [
            ((0, 0), [0.888_846, 0.020_694, 0.019_91, 0.019_174, 0.022_923, 0.028_452]),
            ((128, 128), [0.145_961, 0.030_941, 0.033_143, 0.042_486, 0.728_72, 0.018_75]),
            ((255, 255), [0.353_746, 0.046_134, 0.034_739, 0.042_056, 0.487_335, 0.035_99]),
        ];
        for ((y, x), want) in samples {
            let got = &p[(y * SIZE + x) * CLASSES..][..CLASSES];
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-4, "({y}, {x}): {got:?} vs {want:?}");
            }
        }
        // The stored bytes: ⌊p·255⌋ per class (sums of the reference's bytes).
        let c = m.classes(&rgb, SIZE, SIZE, [0, 0, SIZE, SIZE]).unwrap();
        let want = [6_528_656u64, 337_380, 422_024, 333_592, 8_630_844, 268_225];
        for (k, want) in want.iter().enumerate() {
            let s: u64 = c.plane(k).unwrap().iter().map(|&v| v as u64).sum();
            println!("class {k} bytes: {s} vs {want}");
            // A probability within 1e-6 of a step boundary may truncate the other way.
            assert!(s.abs_diff(*want) <= 8, "class {k}: {s} vs {want}");
        }
    }
}
