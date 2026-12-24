//! Run Skin Retouch's spot fit (pass 3) on a dumped clip and write what it decided in the shape of
//! the reference's `plan.json`; with `--render`, heal every frame by the fit's patches (healing
//! only, no smoothing) and write a crop of it. The spots' places come either from the dump's own
//! tracker places (`--spots`) or from our whole pipeline on the dump's frames (`--nets`).
//!
//! ```text
//! cargo run --release -p effectcraft-effects --example skin_fit_clip -- <dump dir> --spots 0,4,8 --out <plan.json> \
//!     [--render <dir> [--crop <x> <y> <w> <h>]]
//! cargo run --release -p effectcraft-effects --example skin_fit_clip -- <dump dir> \
//!     --nets <face_landmarker.task> <selfie_multiclass_256x256.tflite> [--sensitivity S] [--conf-min X [--with-dark]] [--only i,j,k] \
//!     --out <plan.json> [--cands <cands.json> [--cand-frames a,b,c]] [--mean <mean.png>] [--render <dir> [--crop <x> <y> <w> <h>] [--masks <dir>]
//!     [--soften <amount> [--soften-face-h <px>] [--soften-eye-zone <grow>] [--keep-discs]]]
//! ```
//!
//! `--render` writes `<dir>/a%03d.png` (1-based) of the crop at `(x, y)` sized `w × h` (no `--crop`:
//! the whole frame), so the frames compare with a reference run pixel for pixel. The buffer is the
//! analysed frame itself (k = 1); values are written truncated to 8 bits, as the reference's
//! `astype(np.uint8)` does. Prints the time `plan_heal` takes per frame. `--masks` (with `--nets`)
//! also writes `<dir>/m%03d.png`, the stage-1 skin mask of each frame in the same crop (the
//! directory must exist). `--soften <amount 0..1>` (with `--nets`) then runs the soft blemish
//! filter ([`spots::plan_soften`] and [`spots::apply_heal`]) on each frame after the fitted
//! patches, with the frame's render-time analysis (as the frame looked before the patches; its
//! mesh's zones included); no place is kept. `--soften-face-h` overrides the analysis's face height
//! for the filter only (the reference `soften_ref.py` takes one face height for the clip). With
//! `--soften` the values are written rounded, as the reference's soften writes them, the time
//! `plan_soften` takes per frame is printed, and `<dir>/zones.json` lists each frame's zones (frame
//! pixels, `grow` in face heights) with the face height the filter took. `--soften-eye-zone` grows
//! the eyes' zones by another margin than `spots::EYE_ZONE` (face heights), to tune it.
//!
//! Moles (pass 1's `keep` candidates) are followed and fitted whatever `--only` or `--conf-min`
//! say, as the engine's job follows them, but never patched: the render applies the default
//! choices (a mole kept, every other followed spot healed). `--keep-discs` (with `--soften`) also
//! gives the filter the kept spots' tracked places as discs it leaves alone, as the app does
//! (`skin_retouch::frame_healing`); without it the filter sees no kept place, as before moles.
//!
//! **`--spots`** (the reference's places): the dump directory is the one `skin_spots_clip` reads
//! (see its header): `info.txt` (with `spots`), `frames.rgb`, `lm.f32`, `has_lm.u8`, `face.u8`,
//! `H.f32`, `roi.i32`, `seg.u8`, and `track.f32` (frames × spots × 4: x, y, r, alpha in frame pixels,
//! NaN where not placed). The per-frame records are made from the dump's network results the way
//! pass 1 makes them; the chosen spots' places are taken from `track.f32`; the render's skin plane
//! of the guard is the dump's own segmentation.
//!
//! **`--nets`** (the whole pipeline): only `info.txt` and `frames.rgb` are read (the other files may
//! be empty). Pass 1 runs our networks on every frame as the engine's job does, at `--sensitivity`
//! (default [`SENSITIVITY`]); `--only i,j,k` follows exactly these candidates (their indices in
//! `cands.json`), whatever their kind; `--conf-min X` then overrides which candidates are followed: every red
//! one with `conf ≥ X` (and with `--with-dark` every dark one too), none else, which reaches below the
//! lowest threshold a sensitivity gives. Pass 2 follows them, pass 3 fits them, and the render's skin
//! plane is the render-time analysis of each frame. `plan.json`'s keys are then the candidates'
//! indices, each spot with its `uv` (`[u, v, r]`), `conf`, `kind` and `track` (the tracker's
//! `[x, y, r, alpha]` or null per frame). `--cands` writes every candidate pass 1 kept with whether
//! it was followed (`followed`) and survived pass 2 (`tracked`), and its place in each frame of
//! `--cand-frames` (default: the middle one) by that frame's mesh (null without one), and its mole
//! measure (`depth`) and whether it is a mole (`keep`). `--mean` writes
//! the mean face texture pass 1 searched (RGBA; alpha 255 where the search was allowed), which the
//! candidates' `u, v` index after subtracting the origin it prints.
//!
//! Places in the output are in frame pixels.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use effectcraft_effects::skin_retouch::spots::{
    self, Candidate, ClipLook, Fitter, FrameRecord, HealSpot, HealTracks, Kind, LeftAlone, MeanTexture, SENSITIVITY, SpotCollector, Tracker, UvMap,
};
use effectcraft_effects::skin_retouch::{self, FrameLook, Portrait};
use effectcraft_raster::Image;
use effectcraft_segment::mediapipe::{FaceLandmarker, Thresholds};
use effectcraft_segment::selfie::{self, SelfieSegmenter, SkinClasses, SkinModel};
use serde_json::{Value, json};

type Res<T> = Result<T, String>;

struct Dump {
    w: usize,
    h: usize,
    n: usize,
    fps: f64,
    /// Only the reference's dumps list their spots.
    spots: Option<usize>,
    lm: Vec<f32>,
    has_lm: Vec<u8>,
    face: Vec<u8>,
    fh: Vec<f32>,
    roi: Vec<i32>,
    seg: Vec<u8>,
}

fn read(p: &Path) -> Res<Vec<u8>> {
    std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn i32s(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

impl Dump {
    fn open(dir: &Path) -> Res<Dump> {
        let info = String::from_utf8_lossy(&read(&dir.join("info.txt"))?).to_string();
        let mut kv = HashMap::new();
        for l in info.lines() {
            let mut it = l.split_whitespace();
            if let (Some(k), Some(v)) = (it.next(), it.next()) {
                kv.insert(k.to_string(), v.to_string());
            }
        }
        let num = |k: &str| kv.get(k).and_then(|v| v.parse::<usize>().ok()).ok_or(format!("info.txt: {k}"));
        Ok(Dump {
            w: num("width")?,
            h: num("height")?,
            n: num("frames")?,
            spots: num("spots").ok(),
            fps: kv.get("fps").and_then(|v| v.parse().ok()).unwrap_or(30.0),
            lm: f32s(&read(&dir.join("lm.f32"))?),
            has_lm: read(&dir.join("has_lm.u8"))?,
            face: read(&dir.join("face.u8"))?,
            fh: f32s(&read(&dir.join("H.f32"))?),
            roi: i32s(&read(&dir.join("roi.i32"))?),
            seg: read(&dir.join("seg.u8"))?,
        })
    }

    fn look(&self, i: usize) -> Option<FrameLook> {
        if self.face.get(i) != Some(&1) {
            return None;
        }
        let mesh = (self.has_lm.get(i) == Some(&1))
            .then(|| self.lm.get(i * 478 * 3..(i + 1) * 478 * 3).map(|s| s.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()))
            .flatten();
        let r = self.roi.get(i * 4..i * 4 + 4)?;
        let plane = 6 * 256 * 256;
        Some(FrameLook {
            mesh,
            roi: [r[0] as usize, r[1] as usize, r[2] as usize, r[3] as usize],
            face_h: f64::from(*self.fh.get(i)?),
            classes: SkinClasses { data: self.seg.get(i * plane..(i + 1) * plane)?.to_vec() },
        })
    }

    fn frame(&self, file: &mut File, i: usize) -> Res<Vec<[f32; 3]>> {
        let size = self.w * self.h * 3;
        file.seek(SeekFrom::Start((i * size) as u64)).map_err(|e| e.to_string())?;
        let mut b = vec![0u8; size];
        file.read_exact(&mut b).map_err(|e| e.to_string())?;
        Ok(b.chunks_exact(3).map(|c| [c[0], c[1], c[2]].map(|v| f32::from(v) / 255.0)).collect())
    }
}

fn image_of(rgb: &[[f32; 3]], w: usize, h: usize) -> Image {
    let mut img = Image::new(w as u32, h as u32);
    for (px, c) in img.data.iter_mut().zip(rgb) {
        *px = [c[0], c[1], c[2], 1.0];
    }
    img
}

fn why(l: Option<LeftAlone>) -> Value {
    match l {
        None => Value::Null,
        Some(LeftAlone::NoMark) => json!("no mark"),
        Some(LeftAlone::Lost) => json!("lost"),
        Some(LeftAlone::Edge) => json!("edge"),
    }
}

fn kind_name(k: Kind) -> &'static str {
    match k {
        Kind::Red => "red",
        Kind::Dark => "dark",
    }
}

/// What passes 1 and 2 found with our networks.
struct Found {
    /// Every candidate of pass 1, kind and `auto` as pass 1 left them.
    cands: Vec<Candidate>,
    /// Whether each went into pass 2 to be healed.
    followed: Vec<bool>,
    /// The mean face texture pass 1 searched.
    seen: MeanTexture,
}

/// Passes 1 and 2 on the dump's frames with the installed networks: the per-frame records, the
/// followed spots' places, and the candidates.
fn follow(
    d: &Dump,
    file: &mut File,
    uv: Arc<UvMap>,
    sensitivity: f32,
    conf_min: Option<f32>,
    with_dark: bool,
    only: Option<&[usize]>,
) -> Res<(Vec<Option<FrameRecord>>, HealTracks, Found)> {
    let t0 = Instant::now();
    let mut col = SpotCollector::new(uv, d.n, sensitivity);
    let mut clip_look = ClipLook::new();
    for i in 0..d.n {
        let rgb = d.frame(file, i)?;
        // The pixels the networks were shown, as the engine's job hands them to the collector.
        let (rgb, look) = clip_look.look(&image_of(&rgb, d.w, d.h), false).ok_or("no skin model or bad frame")?;
        col.add(i, &rgb, d.w, d.h, look.as_ref());
    }
    let (mut clip, seen) = col.finish_seen(&|| false).ok_or("pass 1 stopped")?;
    let t_pass1 = t0.elapsed().as_secs_f64();
    let cands = clip.candidates.clone();
    let followed: Vec<bool> = cands
        .iter()
        .enumerate()
        .map(|(i, c)| match (only, conf_min) {
            (Some(list), _) => list.contains(&i),
            (None, Some(x)) => (c.kind == Kind::Red || with_dark) && c.conf >= x,
            (None, None) => c.auto && c.kind == Kind::Red,
        })
        .collect();
    // The tracker follows red `auto` candidates (and moles): a followed dark one goes in as red
    // (the kind means nothing else to passes 2 and 3).
    for (c, &f) in clip.candidates.iter_mut().zip(&followed) {
        c.auto = f;
        if f {
            c.kind = Kind::Red;
        }
    }
    let count = |k: Kind, f: &dyn Fn(usize) -> bool| cands.iter().enumerate().filter(|(j, c)| c.kind == k && f(*j)).count();
    println!(
        "pass 1: {:.1} s ({:.0} ms per frame, networks included); faces in {} frames, meshes in {}; sensitivity {sensitivity}",
        t_pass1,
        1000.0 * t_pass1 / d.n.max(1) as f64,
        clip.records.iter().flatten().count(),
        clip.records.iter().flatten().filter(|r| r.mesh.is_some()).count(),
    );
    println!(
        "candidates {}: red {} (auto {}), dark {} (auto {}); followed {} (red {}, dark {}) by {}",
        cands.len(),
        count(Kind::Red, &|_| true),
        count(Kind::Red, &|j| cands[j].auto),
        count(Kind::Dark, &|_| true),
        count(Kind::Dark, &|j| cands[j].auto),
        followed.iter().filter(|f| **f).count(),
        count(Kind::Red, &|j| followed[j]),
        count(Kind::Dark, &|j| followed[j]),
        conf_min.map_or("pass 1's auto".to_string(), |x| format!("conf >= {x}{}", if with_dark { ", dark too" } else { "" }))
    );
    let mut by_depth: Vec<(usize, &Candidate)> = cands.iter().enumerate().filter(|(_, c)| c.kind == Kind::Dark).collect();
    by_depth.sort_by(|a, b| b.1.depth.total_cmp(&a.1.depth));
    println!(
        "moles {} (depth >= {}; face height on the layout {:.0} UV px); deepest dark candidates:",
        cands.iter().filter(|c| c.keep).count(),
        spots::MOLE_DEPTH,
        clip.uv.height()
    );
    for (j, c) in by_depth.iter().take(10) {
        println!("  {j}: uv {:.0} {:.0} r {:.1} depth {:.2} conf {:.2}{}", c.u, c.v, c.r, c.depth, c.conf, if c.keep { " MOLE" } else { "" });
    }

    let t0 = Instant::now();
    let mut tr = Tracker::new(clip, d.fps);
    if tr.needs_frames() {
        for i in 0..d.n {
            tr.add(i, &d.frame(file, i)?, d.w, d.h);
        }
    }
    let (tracks, back) = tr.finish_keep(0.0, 1.0 / d.fps);
    println!(
        "pass 2: {:.1} s; {} spots tracked ({} dropped at a hard edge)",
        t0.elapsed().as_secs_f64(),
        tracks.spots.len(),
        followed.iter().filter(|f| **f).count().saturating_sub(tracks.spots.len())
    );
    Ok((back.records, tracks, Found { cands, followed, seen }))
}

/// Where candidates are in a frame by its mesh, as `skin_spots_clip` places them (`None` where the
/// layout's triangle is folded away).
fn placed(uv: &UvMap, mesh: &[[f32; 2]], c: &[Candidate]) -> Vec<Option<[f64; 2]>> {
    let scale = uv.tri_scale(mesh);
    c.iter().map(|s| uv.locate(mesh, f64::from(s.u), f64::from(s.v)).filter(|(_, t)| scale.get(*t).is_some_and(|v| *v > 0.0)).map(|(p, _)| p)).collect()
}

fn write_json(path: &Path, v: &Value) -> Res<()> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    std::fs::write(path, serde_json::to_string(v).map_err(|e| e.to_string())?).map_err(|e| format!("{}: {e}", path.display()))
}

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().collect();
    let usage = "usage: <dump dir> (--spots 0,4,8 | --nets <face_landmarker.task> <selfie_multiclass_256x256.tflite> [--sensitivity S] \
                 [--conf-min X [--with-dark]] [--cands <cands.json> [--cand-frames a,b,c]]) --out <plan.json> [--render <dir> [--crop <x> <y> <w> <h>] [--masks <dir>] [--soften <amount> [--soften-face-h <px>] [--soften-eye-zone <grow>]]]";
    let dir = PathBuf::from(a.get(1).ok_or(usage)?);
    let arg_at = |k: &str, n: usize| a.iter().position(|s| s == k).and_then(|i| a.get(i + n)).cloned();
    let arg = |k: &str| arg_at(k, 1);
    let float = |k: &str| arg(k).map(|v| v.parse::<f32>().map_err(|e| format!("{k}: {e}"))).transpose();
    let out = PathBuf::from(arg("--out").ok_or(usage)?);
    let d = Dump::open(&dir)?;
    let uv = UvMap::canonical().ok_or("canonical layout")?;
    let mut file = File::open(dir.join("frames.rgb")).map_err(|e| e.to_string())?;
    let nets = a.iter().any(|s| s == "--nets");
    let (records, tracks, found) = if nets {
        let (Some(task), Some(tflite)) = (arg_at("--nets", 1), arg_at("--nets", 2)) else { return Err(usage.into()) };
        // The thresholds the app installs the landmarker with.
        let face = Arc::new(FaceLandmarker::from_task(&read(Path::new(&task))?)?.with_thresholds(Thresholds { detection: 0.3, presence: 0.3, tracking: 0.3 }));
        let skin: Arc<dyn SkinModel> = Arc::new(SelfieSegmenter::from_tflite(&read(Path::new(&tflite))?)?);
        skin_retouch::set_models(Some(face), Some(skin));
        println!("clip {} frames {} ({}x{}, {:.3} fps), looks from our networks", dir.display(), d.n, d.w, d.h, d.fps);
        let only: Option<Vec<usize>> =
            arg("--only").map(|v| v.split(',').map(|n| n.trim().parse::<usize>().map_err(|e| format!("--only: {e}"))).collect()).transpose()?;
        let (records, tracks, found) = follow(
            &d,
            &mut file,
            uv.clone(),
            float("--sensitivity")?.unwrap_or(SENSITIVITY),
            float("--conf-min")?,
            a.iter().any(|s| s == "--with-dark"),
            only.as_deref(),
        )?;
        (records, tracks, Some(found))
    } else {
        let chosen: Vec<usize> =
            arg("--spots").ok_or(usage)?.split(',').map(|s| s.trim().parse::<usize>().map_err(|e| format!("--spots: {e}"))).collect::<Res<_>>()?;
        let ns = d.spots.ok_or("info.txt: spots")?;
        // The records pass 1 leaves: the dump's network results, no pixels (none are unwrapped).
        let mut col = SpotCollector::new(uv.clone(), d.n, SENSITIVITY);
        for i in 0..d.n {
            col.add(i, &[], d.w, d.h, d.look(i).as_ref());
        }
        let records = col.records().to_vec();
        let track = f32s(&read(&dir.join("track.f32"))?);
        let spots: Vec<HealSpot> = chosen
            .iter()
            .map(|&k| {
                let places: Vec<Option<[f32; 4]>> = (0..d.n)
                    .map(|f| {
                        let at = (f * ns + k) * 4;
                        track.get(at..at + 4).map(|p| [p[0], p[1], p[2], p[3]]).filter(|p| p.iter().all(|v| v.is_finite()))
                    })
                    .collect();
                HealSpot::from_dense(k, &places)
            })
            .collect();
        (records, HealTracks { faces: Default::default(), start: 0.0, frame_duration: 1.0 / d.fps, size: [d.w as u32, d.h as u32], frames: d.n, spots }, None)
    };
    let indices: Vec<usize> = tracks.spots.iter().map(|s| s.index).collect();
    let t_pass3 = Instant::now();
    let mut fit = Fitter::new(&tracks, &records, [d.w, d.h]);
    println!(
        "clip {} frames {} ({}x{}), spots {indices:?}; needs frames {}, ring {} frames",
        dir.display(),
        d.n,
        d.w,
        d.h,
        fit.needs_frames(),
        fit.ring_frames()
    );
    let needed = fit.needs_frames();
    for pass in 0..Fitter::PASSES {
        let (mut t_read, mut t_fit) = (0.0, 0.0);
        for i in (0..d.n).filter(|_| needed) {
            let t = Instant::now();
            let rgb = d.frame(&mut file, i)?;
            t_read += t.elapsed().as_secs_f64();
            let t = Instant::now();
            fit.add(pass, i, &rgb, d.w, d.h);
            t_fit += t.elapsed().as_secs_f64();
        }
        println!("pass {pass}: {:.1} ms per frame ({:.1} s; reading frames {:.1} s)", 1000.0 * t_fit / d.n.max(1) as f64, t_fit, t_read);
    }
    let peak = fit.peak_bytes();
    let t = Instant::now();
    let (fits, facts) = fit.finish_facts();
    println!("finish: {:.0} ms; peak held {:.1} MB", 1000.0 * t.elapsed().as_secs_f64(), peak as f64 / 1048576.0);
    if nets {
        println!("pass 3: {:.1} s", t_pass3.elapsed().as_secs_f64());
    }
    let mut plan = serde_json::Map::new();
    for ((sp, f), s) in tracks.spots.iter().zip(&facts).zip(&fits) {
        let k = sp.index;
        let frames = f.amount.iter().filter(|a| **a > 0.0).count();
        let cand = found.as_ref().and_then(|x| x.cands.get(k));
        println!(
            "spot {k}: {} (reference {:?}, shape {} px, astray {:.1} of {:.1}; stored {} frames){}",
            match f.left {
                None => format!("healed in {frames} frames"),
                Some(w) => format!("LEFT ALONE: {w:?}"),
            },
            f.reference,
            f.shape_px,
            f.astray,
            f.tether,
            s.frames(),
            cand.map_or(String::new(), |c| format!(" [{} conf {:.2}, uv {:.0} {:.0} r {:.1}]", kind_name(c.kind), c.conf, c.u, c.v, c.r))
        );
        let mut entry = json!({
            "healed": f.left.is_none(),
            "why": why(f.left),
            "frames": frames,
            "reference": f.reference,
            "place": f.place.iter().map(|p| p.map(|p| vec![p[0], p[1]])).collect::<Vec<_>>(),
            "amount": f.amount,
            "clear": f.clear,
            "score": f.score,
            "shape_px": f.shape_px,
            "grain": f.grain,
        });
        if let (Some(c), Some(m)) = (cand, entry.as_object_mut()) {
            m.insert("uv".into(), json!(sp.uv));
            m.insert("conf".into(), json!(c.conf));
            m.insert("kind".into(), json!(kind_name(c.kind)));
            m.insert("track".into(), json!((0..d.n).map(|i| sp.at(i)).collect::<Vec<_>>()));
            m.insert("keep".into(), json!(sp.keep));
            m.insert("depth".into(), json!(c.depth));
        }
        plan.insert(k.to_string(), entry);
    }
    write_json(&out, &Value::Object(plan))?;
    println!("wrote {}", out.display());
    if let (Some(found), Some(path)) = (found.as_ref(), arg("--mean")) {
        // Alpha marks where the search was allowed; the candidates' `u, v` minus the origin index it.
        let m = &found.seen;
        let bytes: Vec<u8> = m
            .rgb
            .chunks(3)
            .zip(&m.ok)
            .flat_map(|(c, ok)| {
                let b = |i: usize| (c.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0) * 255.0).round() as u8;
                [b(0), b(1), b(2), if *ok { 255 } else { 0 }]
            })
            .collect();
        image::save_buffer(&path, &bytes, m.size[0] as u32, m.size[1] as u32, image::ColorType::Rgba8).map_err(|e| format!("{path}: {e}"))?;
        println!("wrote {path} ({}x{}, origin {:?} on the layout)", m.size[0], m.size[1], m.origin);
    }
    if let (Some(found), Some(path)) = (found.as_ref(), arg("--cands")) {
        let at: Vec<usize> = match arg("--cand-frames") {
            Some(s) => s.split(',').map(|v| v.trim().parse::<usize>().map_err(|e| format!("--cand-frames: {e}"))).collect::<Res<_>>()?,
            None => vec![d.n / 2],
        };
        let places: Vec<(usize, Vec<Option<[f64; 2]>>)> = at
            .iter()
            .map(|&f| {
                let mesh = records.get(f).and_then(|r| r.as_ref()).and_then(|r| r.mesh.as_deref());
                (f, mesh.map_or_else(|| vec![None; found.cands.len()], |m| placed(&uv, m, &found.cands)))
            })
            .collect();
        let list: Vec<Value> = found
            .cands
            .iter()
            .enumerate()
            .map(|(j, c)| {
                let place: serde_json::Map<String, Value> = places.iter().map(|(f, p)| (f.to_string(), json!(p.get(j).copied().flatten()))).collect();
                json!({
                    "index": j,
                    "u": c.u,
                    "v": c.v,
                    "r": c.r,
                    "conf": c.conf,
                    "kind": kind_name(c.kind),
                    "auto": c.auto,
                    "depth": c.depth,
                    "keep": c.keep,
                    "followed": found.followed.get(j).copied().unwrap_or(false),
                    "tracked": indices.contains(&j),
                    "place": place,
                })
            })
            .collect();
        let path = PathBuf::from(path);
        write_json(&path, &Value::Array(list))?;
        println!("wrote {} ({} candidates, places in frames {at:?})", path.display(), found.cands.len());
    }
    if let Some(dir) = arg("--render") {
        let crop = match a.iter().position(|s| s == "--crop") {
            Some(at) => {
                let c: Vec<usize> =
                    (1..=4).map(|k| a.get(at + k).and_then(|v| v.parse().ok()).ok_or_else(|| "--crop <x> <y> <w> <h>".to_string())).collect::<Res<_>>()?;
                [c[0], c[1], c[2], c[3]]
            }
            None => [0, 0, d.w, d.h],
        };
        let tracks = HealTracks { spots: tracks.spots.into_iter().zip(fits).map(|(s, f)| HealSpot { fit: Some(f), ..s }).collect(), ..tracks };
        // The guard's skin plane: the dump's segmentation, or what the render-time analysis sees.
        let skin = |i: usize, img: &Image| if nets { skin_retouch::portrait(img, false) } else { portrait(&d, i).map(Arc::new) };
        let soften = float("--soften")?
            .map(|amount| -> Res<Soften> {
                Ok(Soften { amount, face_h: float("--soften-face-h")?, eye_zone: float("--soften-eye-zone")?, discs: a.iter().any(|s| s == "--keep-discs") })
            })
            .transpose()?;
        let masks = arg("--masks");
        let extra = Extra { masks: masks.as_deref().map(Path::new), soften };
        render(&d, &mut file, &tracks, Path::new(&dir), crop, &skin, &extra)?;
    }
    Ok(())
}

/// The dump's own segmentation of frame `i` as the render-time analysis's skin plane.
fn portrait(d: &Dump, i: usize) -> Option<Portrait> {
    let l = d.look(i)?;
    let skin = spots::skin_plane(&l.classes, selfie::SIZE)?;
    Some(Portrait { x0: l.roi[0], y0: l.roi[1], side: l.roi[2] - l.roi[0], face_h: l.face_h as f32, mask: Vec::new(), skin, zones: Vec::new() })
}

/// The soft blemish filter's settings of a render.
struct Soften {
    amount: f32,
    face_h: Option<f32>,
    /// The eyes' zones grown by this instead of [`spots::EYE_ZONE`] (face heights).
    eye_zone: Option<f32>,
    /// The kept spots' tracked places are left alone.
    discs: bool,
}

/// What a render writes or does besides the patches.
struct Extra<'a> {
    masks: Option<&'a Path>,
    soften: Option<Soften>,
}

fn render(
    d: &Dump,
    file: &mut File,
    tracks: &HealTracks,
    dir: &Path,
    crop: [usize; 4],
    skin: &dyn Fn(usize, &Image) -> Option<Arc<Portrait>>,
    extra: &Extra,
) -> Res<()> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let [cx, cy, cw, ch] = crop;
    if cx + cw > d.w || cy + ch > d.h {
        return Err("the crop leaves the frame".into());
    }
    let (mut t_plan, mut planned, mut most) = (0.0, 0usize, 0f64);
    let (mut t_soft, mut softened, mut most_soft) = (0.0, 0usize, 0f64);
    let mut zones: Vec<Value> = Vec::new();
    for i in 0..d.n {
        let mut img = image_of(&d.frame(file, i)?, d.w, d.h);
        // The analysis of the frame before anything heals it (cached by its pixels).
        let seen = if extra.masks.is_some() || extra.soften.is_some() { skin(i, &img) } else { None };
        if let Some(mdir) = extra.masks {
            // The stage-1 skin mask of the frame, in the crop (black outside its square).
            let p = seen.clone();
            let mut out = image::GrayImage::new(cw as u32, ch as u32);
            if let Some(p) = p.as_deref().filter(|p| p.mask.len() == p.side * p.side) {
                for (x, y, v) in out.enumerate_pixels_mut() {
                    let (fx, fy) = (cx + x as usize, cy + y as usize);
                    if fx >= p.x0 && fy >= p.y0 && fx < p.x0 + p.side && fy < p.y0 + p.side {
                        *v = image::Luma([p.mask[(fy - p.y0) * p.side + fx - p.x0]]);
                    }
                }
            }
            let path = mdir.join(format!("m{:03}.png", i + 1));
            out.save(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        // The default choices: every followed spot healed but the moles, which are kept.
        let choices = spots::SpotChoices::default();
        let patches = tracks.patches(i, 1.0, [1.0, 1.0], [0.0, 0.0], |s| choices.enabled(s));
        if !patches.is_empty() {
            let skin = skin(i, &img);
            let t = Instant::now();
            let heals = spots::plan_heal(&img, &patches, skin.as_deref(), false);
            let dt = t.elapsed().as_secs_f64();
            (t_plan, planned, most) = (t_plan + dt, planned + 1, most.max(dt));
            spots::apply_heal(&mut img, &heals, false);
        }
        if let (Some(sf), Some(p)) = (&extra.soften, &seen) {
            let mut p = Portrait { face_h: sf.face_h.unwrap_or(p.face_h), ..(**p).clone() };
            for z in p.zones.iter_mut().filter(|z| z.grow == spots::EYE_ZONE) {
                z.grow = sf.eye_zone.unwrap_or(z.grow);
            }
            let hulls: Vec<Value> = p.zones.iter().map(|z| json!({ "grow": z.grow, "hull": z.hull })).collect();
            zones.push(json!({ "frame": i + 1, "face_h": p.face_h, "analysis_face_h": seen.as_ref().map(|s| s.face_h), "zones": hulls }));
            let t = Instant::now();
            // As `frame_healing` maps them, the buffer being the analysed frame (k = 1, no offset).
            let keep: Vec<spots::KeepPlace> = if sf.discs {
                tracks
                    .spots
                    .iter()
                    .filter(|s| choices.kept(s))
                    .filter_map(|s| s.at(i))
                    .map(|p| spots::KeepPlace { x: p[0], y: p[1], r: p[2], a: p[3] })
                    .collect()
            } else {
                Vec::new()
            };
            let heal = spots::plan_soften(&img, &p, sf.amount, &keep, false);
            let dt = t.elapsed().as_secs_f64();
            (t_soft, softened, most_soft) = (t_soft + dt, softened + 1, most_soft.max(dt));
            spots::apply_heal(&mut img, heal.as_slice(), false);
        }
        // The patches' reference truncates (`astype(np.uint8)`, the margin keeps exact bytes exact);
        // the soften reference rounds.
        let half = if extra.soften.is_some() { 0.5 } else { 1e-3 };
        let mut out = image::RgbImage::new(cw as u32, ch as u32);
        for (x, y, p) in out.enumerate_pixels_mut() {
            let q = img.data[(cy + y as usize) * d.w + cx + x as usize];
            *p = image::Rgb([0, 1, 2].map(|k| (q[k].clamp(0.0, 1.0) * 255.0 + half).floor() as u8));
        }
        let path = dir.join(format!("a{:03}.png", i + 1));
        out.save(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    println!(
        "render: plan_heal {:.1} ms per healed frame (worst {:.1} ms) over {planned} frames; wrote {}",
        1000.0 * t_plan / planned.max(1) as f64,
        1000.0 * most,
        dir.display()
    );
    if extra.soften.is_some() {
        write_json(&dir.join("zones.json"), &Value::Array(zones))?;
        println!(
            "render: plan_soften {:.1} ms per frame (worst {:.1} ms) over {softened} frames with an analysis, {} threads",
            1000.0 * t_soft / softened.max(1) as f64,
            1000.0 * most_soft,
            std::thread::available_parallelism().map_or(0, |n| n.get())
        );
    }
    Ok(())
}
