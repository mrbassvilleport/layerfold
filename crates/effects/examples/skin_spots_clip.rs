//! Run Skin Retouch's spot healing on a dumped clip and compare it with a reference: pass 1 (the
//! clip's spot candidates) and pass 2 (the healed spots' place in every frame).
//!
//! ```text
//! cargo run --release -p effectcraft-effects --example skin_spots_clip -- <dump dir> \
//!     [--ref-layout] [--ref-spots] [--every N] [--show K] [--nets <face_landmarker.task> <selfie_multiclass_256x256.tflite>]
//! ```
//!
//! The dump directory holds little-endian raw arrays: `info.txt` (`width`, `height`, `fps`,
//! `frames`, `spots` lines), `frames.rgb` (frames × height × width × 3 bytes), `lm.f32` (frames ×
//! 478 × 3, frame pixels), `has_lm.u8`, `face.u8` (frames), `H.f32` (frames), `roi.i32` (frames ×
//! 4), `seg.u8` (frames × 6 × 256 × 256), and the reference: `spots.txt` (`index kind auto u v r
//! conf` per line), `track.f32` (frames × spots × 4: x, y, r, alpha in frame pixels, NaN where not
//! placed) and `uv_proto.f32` (the reference's own layout, 478 × 2, used with `--ref-layout` to
//! tell layout differences from algorithm differences).
//!
//! By default the per-frame network results of the dump are injected (no networks run); with
//! `--nets` our networks look at every frame, frame after frame ([`ClipLook`]). `--ref-spots`
//! (implies `--ref-layout`) runs pass 2 on the reference's candidates instead of ours. Every
//! candidate is mapped into frames (every `N`-th frame with a mesh, default 10) through the layout
//! and that frame's mesh, and matched against the reference spots placed there. `--show K` prints
//! every frame's place of reference spot `K` and of ours.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use effectcraft_effects::skin_retouch::spots::{
    Candidate, ClipLook, FACE_TRIS, HealTracks, Kind, LAYOUT_POINTS, SENSITIVITY, SpotCollector, Tracker, UV_SIZE, UvMap,
};
use effectcraft_effects::skin_retouch::{self, FrameLook};
use effectcraft_raster::Image;
use effectcraft_segment::mediapipe::{FaceLandmarker, Thresholds};
use effectcraft_segment::selfie::{SelfieSegmenter, SkinClasses, SkinModel};

type Res<T> = Result<T, String>;

struct Dump {
    w: usize,
    h: usize,
    n: usize,
    fps: f64,
    lm: Vec<f32>,
    has_lm: Vec<u8>,
    face: Vec<u8>,
    fh: Vec<f32>,
    roi: Vec<i32>,
    seg: Vec<u8>,
}

#[derive(Clone, Debug)]
struct RefSpot {
    kind: Kind,
    auto: bool,
    u: f32,
    v: f32,
    r: f32,
    conf: f32,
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
            fps: kv.get("fps").and_then(|v| v.parse().ok()).unwrap_or(30.0),
            lm: f32s(&read(&dir.join("lm.f32"))?),
            has_lm: read(&dir.join("has_lm.u8"))?,
            face: read(&dir.join("face.u8"))?,
            fh: f32s(&read(&dir.join("H.f32"))?),
            roi: i32s(&read(&dir.join("roi.i32"))?),
            seg: read(&dir.join("seg.u8"))?,
        })
    }

    fn mesh(&self, i: usize) -> Option<Vec<[f32; 3]>> {
        if self.has_lm.get(i) != Some(&1) {
            return None;
        }
        let s = self.lm.get(i * 478 * 3..(i + 1) * 478 * 3)?;
        Some(s.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect())
    }

    fn look(&self, i: usize) -> Option<FrameLook> {
        if self.face.get(i) != Some(&1) {
            return None;
        }
        let r = self.roi.get(i * 4..i * 4 + 4)?;
        let plane = 6 * 256 * 256;
        Some(FrameLook {
            mesh: self.mesh(i),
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

fn reference(dir: &Path) -> Res<Vec<RefSpot>> {
    let txt = String::from_utf8_lossy(&read(&dir.join("spots.txt"))?).to_string();
    let mut out = Vec::new();
    let num = |s: &str| s.parse::<f32>().map_err(|_| format!("spots.txt: {s}"));
    for l in txt.lines() {
        let p: Vec<&str> = l.split_whitespace().collect();
        if p.len() < 7 {
            continue;
        }
        out.push(RefSpot {
            kind: if p[1] == "red" { Kind::Red } else { Kind::Dark },
            auto: p[2] == "1",
            u: num(p[3])?,
            v: num(p[4])?,
            r: num(p[5])?,
            conf: num(p[6])?,
        });
    }
    Ok(out)
}

fn kind(k: Kind) -> &'static str {
    match k {
        Kind::Red => "red",
        Kind::Dark => "dark",
    }
}

/// Where every candidate is in frame `i` (None: not on a drawn, facing triangle).
fn placed(uv: &UvMap, mesh: &[[f32; 2]], c: &[Candidate]) -> Vec<Option<[f64; 2]>> {
    let scale = uv.tri_scale(mesh);
    c.iter().map(|s| uv.locate(mesh, f64::from(s.u), f64::from(s.v)).filter(|(_, t)| scale.get(*t).is_some_and(|v| *v > 0.0)).map(|(p, _)| p)).collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// `3-7 12` from a sorted list of frames.
fn ranges(v: &[usize]) -> String {
    let mut out = Vec::new();
    let mut i = 0;
    while i < v.len() {
        let mut j = i;
        while j + 1 < v.len() && v[j + 1] == v[j] + 1 {
            j += 1;
        }
        out.push(if j > i { format!("{}-{}", v[i], v[j]) } else { v[i].to_string() });
        i = j + 1;
    }
    if out.len() > 12 {
        let n = out.len();
        out.truncate(12);
        out.push(format!("... ({n} runs)"));
    }
    out.join(" ")
}

/// One reference spot against one of ours over a set of frames.
#[derive(Default)]
struct Cmp {
    both: usize,
    only_ref: Vec<usize>,
    only_mine: Vec<usize>,
    /// (px, face heights, frame) over the frames where both are visible.
    dist: Vec<(f64, f64, usize)>,
    da: Vec<f64>,
}

impl Cmp {
    fn line(&self) -> String {
        if self.both + self.only_ref.len() + self.only_mine.len() == 0 {
            return "no frames".into();
        }
        let med = median(self.dist.iter().map(|d| d.0).collect());
        let medh = median(self.dist.iter().map(|d| d.1).collect());
        let worst = self.dist.iter().copied().max_by(|a, b| a.0.total_cmp(&b.0));
        let da = self.da.iter().sum::<f64>() / self.da.len().max(1) as f64;
        format!(
            "both {} ref-only {} mine-only {} | dist med {med:.2} px ({medh:.4} H) worst {} | mean|da| {da:.3}{}{}",
            self.both,
            self.only_ref.len(),
            self.only_mine.len(),
            worst.map_or("-".into(), |w| format!("{:.2} px ({:.4} H) at {}", w.0, w.1, w.2)),
            if self.only_ref.is_empty() { String::new() } else { format!("\n        ref-only frames: {}", ranges(&self.only_ref)) },
            if self.only_mine.is_empty() { String::new() } else { format!("\n        mine-only frames: {}", ranges(&self.only_mine)) },
        )
    }
}

/// The reference's track `k` against our healed spot `j`, over all frames and over those without a
/// mesh (in the reference).
fn compare(d: &Dump, track: &[f32], ns: usize, k: usize, mine: &HealTracks, j: usize) -> (Cmp, Cmp) {
    let (mut all, mut gap) = (Cmp::default(), Cmp::default());
    let spot = mine.spots.iter().find(|s| s.index == j);
    for f in 0..d.n {
        let at = (f * ns + k) * 4;
        let r = track.get(at..at + 4).filter(|r| r[0].is_finite() && r[3] > 0.02);
        let m = spot.and_then(|s| s.at(f));
        let fh = f64::from(d.fh.get(f).copied().unwrap_or(f32::NAN));
        let no_mesh = d.has_lm.get(f) != Some(&1);
        for c in if no_mesh { vec![&mut all, &mut gap] } else { vec![&mut all] } {
            match (r, m) {
                (Some(r), Some(m)) => {
                    c.both += 1;
                    let px = f64::from(r[0] - m[0]).hypot(f64::from(r[1] - m[1]));
                    c.dist.push((px, px / fh, f));
                    c.da.push(f64::from(r[3] - m[3]).abs());
                }
                (Some(r), None) => {
                    c.only_ref.push(f);
                    c.da.push(f64::from(r[3]));
                }
                (None, Some(m)) => {
                    c.only_mine.push(f);
                    c.da.push(f64::from(m[3]));
                }
                (None, None) => {}
            }
        }
    }
    (all, gap)
}

fn image_of(rgb: &[[f32; 3]], w: usize, h: usize) -> Image {
    let mut img = Image::new(w as u32, h as u32);
    for (d, c) in img.data.iter_mut().zip(rgb) {
        *d = [c[0], c[1], c[2], 1.0];
    }
    img
}

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(a.get(1).ok_or("usage: <dump dir> [--ref-layout] [--ref-spots] [--every N] [--nets <face.task> <selfie.tflite>]")?);
    let ref_spots = a.iter().any(|s| s == "--ref-spots");
    let ref_layout = ref_spots || a.iter().any(|s| s == "--ref-layout");
    let every: usize = a.iter().position(|s| s == "--every").and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(10);
    let show: Option<usize> = a.iter().position(|s| s == "--show").and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok());
    let nets = a.iter().position(|s| s == "--nets").map(|i| (a.get(i + 1).cloned(), a.get(i + 2).cloned()));
    let d = Dump::open(&dir)?;
    let refs = reference(&dir)?;
    let track = f32s(&read(&dir.join("track.f32"))?);
    let uv = if ref_layout {
        let p = f32s(&read(&dir.join("uv_proto.f32"))?);
        let pts: Vec<[f32; 2]> = p.chunks_exact(2).take(LAYOUT_POINTS).map(|c| [c[0], c[1]]).collect();
        Arc::new(UvMap::new(&pts, &FACE_TRIS, UV_SIZE).ok_or("reference layout")?)
    } else {
        UvMap::canonical().ok_or("canonical layout")?
    };
    println!(
        "clip {} frames {} ({}x{}, {:.3} fps), layout {} (height {:.1} UV px, {} folded), looks {}{}",
        dir.display(),
        d.n,
        d.w,
        d.h,
        d.fps,
        if ref_layout { "reference" } else { "canonical" },
        uv.height(),
        uv.folded(),
        if nets.is_some() { "from our networks" } else { "injected" },
        if ref_spots { ", reference candidates" } else { "" }
    );
    if let Some((Some(task), Some(tflite))) = &nets {
        let t = Instant::now();
        let face = Arc::new(FaceLandmarker::from_task(&read(Path::new(task))?)?.with_thresholds(Thresholds { detection: 0.3, presence: 0.3, tracking: 0.3 }));
        let skin: Arc<dyn SkinModel> = Arc::new(SelfieSegmenter::from_tflite(&read(Path::new(tflite))?)?);
        skin_retouch::set_models(Some(face), Some(skin));
        println!("models loaded: {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);
    } else if nets.is_some() {
        return Err("--nets <face_landmarker.task> <selfie_multiclass_256x256.tflite>".into());
    }

    // ---- pass 1
    let t_all = Instant::now();
    let mut file = File::open(dir.join("frames.rgb")).map_err(|e| e.to_string())?;
    let mut col = SpotCollector::new(uv.clone(), d.n, SENSITIVITY);
    let mut clip_look = ClipLook::new();
    let (mut t_add, mut n_add, mut peak, mut t_read, mut t_look, mut n_mesh, mut n_face) = (0.0, 0, 0, 0.0, 0.0, 0, 0);
    let t0 = Instant::now();
    for i in 0..d.n {
        let t = Instant::now();
        let (rgb, look) = if nets.is_some() {
            let rgb = d.frame(&mut file, i)?;
            let img = image_of(&rgb, d.w, d.h);
            t_read += t.elapsed().as_secs_f64();
            let t = Instant::now();
            let got = clip_look.look(&img, false).ok_or("no skin model or bad frame")?;
            t_look += t.elapsed().as_secs_f64();
            (rgb, got.1)
        } else {
            let look = d.look(i);
            let need = !ref_spots && col.samples_frame(i) && look.as_ref().is_some_and(|l| l.mesh.is_some());
            let rgb = if need { d.frame(&mut file, i)? } else { Vec::new() };
            t_read += t.elapsed().as_secs_f64();
            (rgb, look)
        };
        n_face += usize::from(look.is_some());
        n_mesh += usize::from(look.as_ref().is_some_and(|l| l.mesh.is_some()));
        let rgb = if ref_spots { Vec::new() } else { rgb };
        let unwrap = !rgb.is_empty() && col.samples_frame(i) && look.as_ref().is_some_and(|l| l.mesh.is_some());
        let t = Instant::now();
        col.add(i, &rgb, d.w, d.h, look.as_ref());
        if unwrap {
            t_add += t.elapsed().as_secs_f64();
            n_add += 1;
        }
        peak = peak.max(col.stored_bytes());
    }
    let t_collect = t0.elapsed().as_secs_f64();
    let (samples, step) = (col.samples(), col.step());
    let t = Instant::now();
    let mut got = col.finish();
    let t_finish = t.elapsed().as_secs_f64();
    let ref_mesh = d.has_lm.iter().take(d.n).filter(|v| **v == 1).count();
    let ref_face = d.face.iter().take(d.n).filter(|v| **v == 1).count();
    println!("faces {n_face} (reference {ref_face}), meshes {n_mesh} (reference {ref_mesh})");
    if nets.is_some() {
        println!("networks: {:.0} ms per frame (reading frames {:.0} ms per frame)", 1000.0 * t_look / d.n.max(1) as f64, 1000.0 * t_read / d.n.max(1) as f64);
    }
    println!(
        "pass 1 collection: {:.1} s in all, {:.0} ms per unwrapped frame ({n_add} frames, step {step}, {samples} kept); finish {:.1} s; peak stored {:.1} MB",
        t_collect,
        1000.0 * t_add / n_add.max(1) as f64,
        t_finish,
        peak as f64 / 1048576.0
    );
    if ref_spots {
        got.candidates = refs.iter().map(|r| Candidate { u: r.u, v: r.v, r: r.r, conf: r.conf, kind: r.kind, auto: r.auto, depth: 0.0, keep: false }).collect();
    }
    let c = got.candidates.clone();
    println!("{} candidates, {} auto ({} red auto)", c.len(), c.iter().filter(|s| s.auto).count(), c.iter().filter(|s| s.auto && s.kind == Kind::Red).count());
    for (j, s) in c.iter().enumerate() {
        println!("  {j:2} {:4} {} u {:6.1} v {:6.1} r {:5.2} conf {:6.3}", kind(s.kind), u8::from(s.auto), s.u, s.v, s.r, s.conf);
    }

    // ---- pass 1 against the reference, in frame pixels
    let ns = refs.len();
    let frames: Vec<usize> = (0..d.n).filter(|&i| d.has_lm.get(i) == Some(&1)).step_by(every.max(1)).collect();
    // dist[k][j]: distances of reference spot k to candidate j over the frames where both are placed.
    let mut dist = vec![vec![Vec::new(); c.len()]; ns];
    let mut heights = Vec::new();
    for &f in &frames {
        let Some(mesh) = d.mesh(f) else { continue };
        let m2: Vec<[f32; 2]> = mesh.iter().map(|p| [p[0], p[1]]).collect();
        let mine = placed(&uv, &m2, &c);
        heights.push(f64::from(d.fh[f]));
        for k in 0..ns {
            let at = (f * ns + k) * 4;
            let (x, y) = (f64::from(track[at]), f64::from(track[at + 1]));
            if !x.is_finite() {
                continue;
            }
            for (j, p) in mine.iter().enumerate() {
                if let Some(p) = p {
                    dist[k][j].push((p[0] - x).hypot(p[1] - y));
                }
            }
        }
    }
    let hh = median(heights);
    // Median distance of each pair; the match of a reference spot is the candidate nearest by it.
    let md: Vec<Vec<f64>> = dist.iter().map(|row| row.iter().map(|v| median(v.clone())).collect()).collect();
    let best = |k: usize| {
        if ref_spots {
            return Some((k, 0.0));
        }
        md[k].iter().enumerate().filter(|(_, v)| v.is_finite()).min_by(|a, b| a.1.total_cmp(b.1)).map(|(j, v)| (j, *v))
    };
    println!("\nface height (median over the compared frames) {hh:.1} px; {} frames compared", frames.len());
    if !ref_spots {
        println!("reference auto spots (red first): ref kind conf | mine kind auto conf | distance px, face heights");
        let mut order: Vec<usize> = (0..ns).filter(|&k| refs[k].auto).collect();
        order.sort_by_key(|&k| (refs[k].kind != Kind::Red, k));
        let (mut dark_any, mut dark_auto, mut dark_n) = (0, 0, 0);
        for k in order {
            let r = &refs[k];
            let line = match best(k) {
                Some((j, v)) => {
                    let s = &c[j];
                    let worst = dist[k][j].iter().copied().fold(0.0, f64::max);
                    format!(
                        "{j:2} {:4} {} {:6.3} | {v:6.2} px {:.4} H (worst frame {worst:.2} px, {} frames)",
                        kind(s.kind),
                        u8::from(s.auto),
                        s.conf,
                        v / hh,
                        dist[k][j].len()
                    )
                }
                None => "not placed".to_string(),
            };
            println!("  {k:2} {:4} {:6.3} | {line}", kind(r.kind), r.conf);
            if r.kind == Kind::Dark {
                dark_n += 1;
                if let Some((j, v)) = best(k)
                    && v <= 0.015 * hh
                {
                    dark_any += 1;
                    if c[j].auto && c[j].kind == Kind::Dark {
                        dark_auto += 1;
                    }
                }
            }
        }
        println!("dark auto reference spots: {dark_n}; matched within 0.015 H by a candidate: {dark_any}, by a dark auto one: {dark_auto}");
    }

    // ---- pass 2
    let t0 = Instant::now();
    let mut tr = Tracker::new(got, d.fps);
    let ring = tr.ring_frames();
    let (mut t_track, mut t_read2) = (0.0, 0.0);
    let needed = tr.needs_frames();
    // Without a candidate healed by default the second pass over the clip is skipped.
    println!("\npass 2 needs the frames: {needed}");
    for i in (0..d.n).filter(|_| needed) {
        let t = Instant::now();
        let rgb = d.frame(&mut file, i)?;
        t_read2 += t.elapsed().as_secs_f64();
        let t = Instant::now();
        tr.add(i, &rgb, d.w, d.h);
        t_track += t.elapsed().as_secs_f64();
    }
    let after = tr.candidates();
    let ring_peak = tr.peak_ring_bytes();
    let t = Instant::now();
    let heal = tr.finish(0.0, 1.0 / d.fps);
    let t_tr_finish = t.elapsed().as_secs_f64();
    let t_pass2 = t0.elapsed().as_secs_f64();
    let t = Instant::now();
    let text = heal.encode();
    let t_enc = t.elapsed().as_secs_f64();
    let raw_bytes = text.len() / 4 * 3;
    let round = HealTracks::decode(&text).is_some_and(|b| b == heal);
    println!(
        "\npass 2: {:.0} ms per frame (reading frames {:.0} ms per frame), finish {:.0} ms; {:.1} s in all; ring {ring} frames, peak {:.1} MB",
        1000.0 * t_track / d.n.max(1) as f64,
        1000.0 * t_read2 / d.n.max(1) as f64,
        1000.0 * t_tr_finish,
        t_pass2,
        ring_peak as f64 / 1048576.0
    );
    println!(
        "result: {} healed spots, {} placed spot-frames; encoded {} chars ({} bytes, {:.2} bytes per place) in {:.1} ms; round trip {}",
        heal.spots.len(),
        heal.places(),
        text.len(),
        raw_bytes,
        raw_bytes as f64 / heal.places().max(1) as f64,
        1000.0 * t_enc,
        if round { "exact" } else { "DIFFERS" }
    );
    if nets.is_some() {
        println!("whole analysis (both passes, reading included): {:.1} s", t_all.elapsed().as_secs_f64());
    }
    for (j, (b, a)) in c.iter().zip(&after).enumerate() {
        if b.auto && !a.auto {
            println!("  candidate {j} ({}) loses auto: hard edge", kind(b.kind));
        }
    }

    // ---- pass 2 against the reference
    report(&d, &track, &refs, &heal, &best, &md, show);
    Ok(())
}

/// Pass 2 against the reference: every reference red auto spot against the candidate matched to it.
fn report(d: &Dump, track: &[f32], refs: &[RefSpot], heal: &HealTracks, best: &dyn Fn(usize) -> Option<(usize, f64)>, md: &[Vec<f64>], show: Option<usize>) {
    let ns = refs.len();
    let ref_red: Vec<usize> = (0..ns).filter(|&k| refs[k].auto && refs[k].kind == Kind::Red).collect();
    let mine_healed: Vec<usize> = heal.spots.iter().map(|s| s.index).collect();
    println!("reference healed (red auto): {ref_red:?}; mine: {mine_healed:?}");
    let mut matched = Vec::new();
    for &k in &ref_red {
        let Some((j, v)) = best(k) else {
            println!("  ref {k}: no candidate of ours placed near it");
            continue;
        };
        matched.push(j);
        let healed = mine_healed.contains(&j);
        println!("  ref {k} -> mine {j} ({:.2} px median in pass 1){}", v, if healed { "" } else { "  NOT HEALED by us" });
        let (all, gap) = compare(d, track, ns, k, heal, j);
        println!("      all frames: {}", all.line());
        println!("      no mesh:    {}", gap.line());
        if show == Some(k) {
            let spot = heal.spots.iter().find(|s| s.index == j);
            for f in 0..d.n {
                let at = (f * ns + k) * 4;
                let r = track.get(at..at + 4).unwrap_or(&[f32::NAN; 4]);
                let m = spot.and_then(|s| s.at(f)).unwrap_or([f32::NAN; 4]);
                println!(
                    "      {f:4} mesh {} ref {:7.1} {:7.1} {:4.1} {:.3} | mine {:7.1} {:7.1} {:4.1} {:.3} | {:.2}",
                    d.has_lm.get(f).copied().unwrap_or(0),
                    r[0],
                    r[1],
                    r[2],
                    r[3],
                    m[0],
                    m[1],
                    m[2],
                    m[3],
                    (r[0] - m[0]).hypot(r[1] - m[1])
                );
            }
        }
    }
    for j in mine_healed.iter().filter(|j| !matched.contains(j)) {
        let near = (0..ns).filter_map(|k| md.get(k).and_then(|r| r.get(*j)).filter(|v| v.is_finite()).map(|v| (k, *v))).min_by(|a, b| a.1.total_cmp(&b.1));
        let s = heal.spots.iter().find(|s| s.index == *j);
        println!(
            "  EXTRA mine {j} ({} spot-frames), nearest reference spot {:?}",
            s.map_or(0, |s| s.runs.iter().map(|r| r.1.len()).sum::<usize>()),
            near.map(|(k, v)| format!("{k} ({} auto {}) at {v:.1} px", kind(refs[k].kind), u8::from(refs[k].auto)))
        );
    }
}
