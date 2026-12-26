use super::*;
use effectcraft_segment::selfie::{CLASSES, SIZE, SkinClasses};

const SKIN: [f32; 3] = [0.78, 0.58, 0.48];
/// Test grid (half the real one, so the tests stay fast).
const GRID: usize = 512;
const FRAME: usize = 560;

fn map(size: usize) -> Arc<UvMap> {
    Arc::new(UvMap::new(&FACE_UV, &FACE_TRIS, size).unwrap())
}

/// Deterministic noise in −1..1.
fn noise(i: u64) -> f32 {
    let mut x = i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5851_f42d_4c95_7f2d;
    x ^= x >> 29;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 32;
    (x % 20001) as f32 / 10000.0 - 1.0
}

fn all_face_skin() -> SkinClasses {
    let mut data = vec![0u8; CLASSES * SIZE * SIZE];
    data[FACE_SKIN * SIZE * SIZE..(FACE_SKIN + 1) * SIZE * SIZE].fill(255);
    SkinClasses { data }
}

/// The layout on the test grid as a 478-point mesh in frame pixels, moved by `(dx, dy)`.
fn mesh_of(uv: &UvMap, dx: f32, dy: f32) -> Vec<[f32; 3]> {
    let mut m: Vec<[f32; 3]> = (0..LAYOUT_POINTS).map(|i| uv.point(i).unwrap()).map(|p| [p[0] as f32 + dx, p[1] as f32 + dy, 0.0]).collect();
    let last = m[0];
    m.resize(478, last);
    m
}

#[derive(Clone, Copy)]
enum Mark {
    Red,
    Dark,
    /// A dark dot of this depth (sRGB 0..1 off every channel at its centre).
    Deep(f32),
    /// A thin horizontal line of this half length.
    Line(f32),
}

/// A flat skin frame with marks at frame positions and per-frame noise.
fn frame(marks: &[([f32; 2], Mark)], seed: u64) -> Vec<[f32; 3]> {
    let mut rgb = vec![SKIN; FRAME * FRAME];
    for (i, c) in rgb.iter_mut().enumerate() {
        let (x, y) = ((i % FRAME) as f32, (i / FRAME) as f32);
        let n = 0.006 * noise(seed * 1_000_003 + i as u64);
        for ch in c.iter_mut() {
            *ch += n;
        }
        for &(p, m) in marks {
            let (dx, dy) = (x - p[0], y - p[1]);
            match m {
                Mark::Red => {
                    let g = (-(dx * dx + dy * dy) / (2.0 * 2.2 * 2.2)).exp();
                    c[0] += 0.10 * g;
                    c[1] -= 0.07 * g;
                    c[2] -= 0.05 * g;
                }
                Mark::Dark | Mark::Deep(_) => {
                    let depth = if let Mark::Deep(d) = m { d } else { 0.12 };
                    let g = (-(dx * dx + dy * dy) / (2.0 * 2.0 * 2.0)).exp();
                    for ch in c.iter_mut() {
                        *ch -= depth * g;
                    }
                }
                Mark::Line(half) => {
                    let along = (dx.abs() - half).max(0.0);
                    let g = (-(along * along + dy * dy) / (2.0 * 0.9 * 0.9)).exp();
                    for ch in c.iter_mut() {
                        *ch -= 0.10 * g;
                    }
                }
            }
        }
    }
    rgb
}

/// Collect `n` frames of a face whose mesh slides by up to a pixel and a half.
fn run(uv: &Arc<UvMap>, marks: &[([f32; 2], Mark)], n: usize) -> ClipSpots {
    collect(uv, marks, n).finish()
}

fn collect(uv: &Arc<UvMap>, marks: &[([f32; 2], Mark)], n: usize) -> SpotCollector {
    let mut c = SpotCollector::new(uv.clone(), n, SENSITIVITY);
    for i in 0..n {
        let slide = [1.5 * noise(7 * i as u64 + 1), 1.5 * noise(7 * i as u64 + 2)];
        let look =
            FrameLook { mesh: Some(mesh_of(uv, 10.0 + slide[0], 10.0 + slide[1])), roi: [0, 0, FRAME, FRAME], face_h: uv.height(), classes: all_face_skin() };
        let rgb = if c.samples_frame(i) { frame(marks, i as u64) } else { Vec::new() };
        c.add(i, &rgb, FRAME, FRAME, Some(&look));
    }
    c
}

/// A frame position (mesh moved by 10, 10) of a layout point, nudged by `(du, dv)` UV pixels.
fn at_point(uv: &UvMap, i: usize, du: f64, dv: f64) -> [f32; 2] {
    let p = uv.point(i).unwrap();
    [(p[0] + du + 10.0) as f32, (p[1] + dv + 10.0) as f32]
}

/// Whether the disc of radius `r` around frame position `p` is all in the search zone.
fn deep_in_zone(uv: &UvMap, p: [f32; 2], r: i64) -> bool {
    let z = uv.search_zone();
    let (u, v) = ((p[0] - 10.0) as i64, (p[1] - 10.0) as i64);
    (-r..=r).all(|dy| (-r..=r).all(|dx| dx * dx + dy * dy > r * r || z[((v + dy) * uv.size() as i64 + u + dx) as usize]))
}

/// Mesh points whose surroundings are clean search zone, on the cheeks, forehead and chin.
fn spot_places(uv: &UvMap) -> Vec<[f32; 2]> {
    [205, 425, 50, 280, 151, 9, 108, 337, 199, 18, 101, 330].iter().map(|&i| at_point(uv, i, 0.0, 0.0)).filter(|&p| deep_in_zone(uv, p, 16)).collect()
}

fn nearest(c: &[Candidate], p: [f32; 2]) -> Option<(f32, Candidate)> {
    c.iter().map(|s| ((s.u + 10.0 - p[0]).hypot(s.v + 10.0 - p[1]), *s)).min_by(|a, b| a.0.total_cmp(&b.0))
}

#[test]
fn canonical_layout_covers_the_face_and_skips_folded_triangles() {
    let uv = UvMap::canonical().unwrap();
    assert_eq!(uv.size(), UV_SIZE);
    assert_eq!(uv.triangles().len(), 898);
    assert_eq!(uv.folded(), 12);
    // The drawn share equals the drawn triangles' area (they do not overlap).
    let s = UV_SIZE as f64;
    let drawn: f64 = uv.area.iter().filter(|a| **a * uv.area[0].signum() >= 1e-6).map(|a| a.abs()).sum::<f64>() / (s * s);
    let cov = uv.coverage();
    assert!((cov - drawn).abs() < 0.01, "coverage {cov} vs triangle area {drawn}");
    assert!((0.3..0.6).contains(&cov), "{cov}");
    assert!((uv.height() - 545.6).abs() < 1.0, "{}", uv.height());
    let z = uv.search_zone();
    let zone = z.iter().filter(|v| **v).count() as f64 / (s * s);
    assert!(zone > 0.5 * cov && zone < cov, "{zone}");
    // The eyes, the lips and the nose base are out of the search.
    for i in [159, 386, 13, 2] {
        let p = uv.point(i).unwrap();
        assert!(!z[p[1] as usize * UV_SIZE + p[0] as usize], "point {i}");
    }
}

#[test]
fn locate_round_trips_an_affine_mesh() {
    let uv = map(GRID);
    let (a, b, c, d, tx, ty) = (0.78, -0.14, 0.14, 0.78, 31.0, 47.0);
    let mesh: Vec<[f32; 2]> =
        (0..LAYOUT_POINTS).map(|i| uv.point(i).unwrap()).map(|p| [(a * p[0] + b * p[1] + tx) as f32, (c * p[0] + d * p[1] + ty) as f32]).collect();
    let mut tested = 0;
    for (u, v) in [(256.0, 300.0), (150.0, 250.0), (380.0, 220.0), (256.0, 160.0), (200.5, 330.9)] {
        let Some((xy, t)) = uv.locate(&mesh, u, v) else { continue };
        let (cu, cv) = (f64::floor(u) + 0.5, f64::floor(v) + 0.5);
        assert!((xy[0] - (a * cu + b * cv + tx)).abs() < 1e-2 && (xy[1] - (c * cu + d * cv + ty)).abs() < 1e-2, "{u} {v}: {xy:?}");
        assert_eq!(uv.triangle_at(u, v), Some(t));
        tested += 1;
    }
    assert!(tested >= 4);
    // Every drawn triangle is scaled by the transform's √det.
    let scale = uv.tri_scale(&mesh);
    let want = ((a * d - b * c) as f32).sqrt();
    let drawn = uv.area.iter().map(|ar| *ar * uv.area[0].signum() >= 1e-6);
    for (s, ok) in scale.iter().zip(drawn) {
        if ok {
            assert!((s - want).abs() < 1e-3, "{s}");
        }
    }
    assert!(uv.locate(&mesh, -3.0, 10.0).is_none() && uv.locate(&mesh, 2.0, 2.0).is_none());
    assert!(uv.locate(&mesh[..100], 256.0, 300.0).is_none());
}

#[test]
fn finds_painted_spots_with_their_kind_and_nothing_on_clean_skin() {
    let uv = map(GRID);
    let places = spot_places(&uv);
    assert!(places.len() >= 3, "{places:?}");
    let (red, dark, red2) = (places[0], places[1], places[2]);
    let marks = [(red, Mark::Red), (dark, Mark::Dark), (red2, Mark::Red)];
    let got = run(&uv, &marks, 24);
    let autos: Vec<&Candidate> = got.candidates.iter().filter(|c| c.auto).collect();
    for (p, kind) in [(red, Kind::Red), (dark, Kind::Dark), (red2, Kind::Red)] {
        let (d, c) = nearest(&got.candidates, p).unwrap();
        assert!(d < 2.5, "{p:?}: nearest {d} {c:?}");
        assert_eq!(c.kind, kind, "{p:?}");
        assert!(c.auto, "{p:?}: {c:?}");
    }
    assert_eq!(autos.len(), 3, "{autos:?}");
    assert_eq!(got.records.len(), 24);
    assert!(got.records.iter().all(|r| r.as_ref().is_some_and(|r| r.mesh.is_some() && r.skin_res == SIZE)));
    let rec = got.records[3].as_ref().unwrap();
    assert!((rec.skin_at(100.0, 100.0) - 1.0).abs() < 1e-6);

    // Clean skin: no candidate at all.
    let clean = run(&uv, &[], 24);
    assert!(clean.candidates.iter().all(|c| !c.auto), "{:?}", clean.candidates);
}

#[test]
fn a_line_is_not_a_spot() {
    let uv = map(GRID);
    let places = spot_places(&uv);
    let (mid, dot) = (places[0], places[1]);
    let got = run(&uv, &[(mid, Mark::Line(30.0)), (dot, Mark::Dark)], 24);
    // A dot is a spot; nothing along the line is healed by default (it may stay a weak candidate).
    // Its two ends are round and dark, as the end of a crease is: those may be spots.
    let (d, c) = nearest(&got.candidates, dot).unwrap();
    assert!(d < 2.5 && c.auto, "{c:?}");
    for c in &got.candidates {
        let (dx, dy) = (c.u + 10.0 - mid[0], c.v + 10.0 - mid[1]);
        assert!(!(dx.abs() < 22.0 && dy.abs() < 5.0 && c.auto), "{c:?} {mid:?}");
    }
}

#[test]
fn a_crowd_of_dark_dots_loses_auto() {
    let h = 545.0;
    let dot = |u: f32, v: f32, kind: Kind| Candidate { u, v, r: 4.0, conf: 8.0, kind, auto: true, depth: 0.0, keep: false };
    // Nine dots 15 px apart (more than 1.6·(r + r'), all within 0.08·h of each other), a red one
    // among them, an isolated dark one and a pair (a second view of one mark is no neighbour).
    let mut c: Vec<Candidate> = (0..9).map(|i| dot(300.0 + 15.0 * (i % 3) as f32, 400.0 + 15.0 * (i / 3) as f32, Kind::Dark)).collect();
    c.push(dot(307.0, 407.0, Kind::Red));
    c.push(dot(700.0, 400.0, Kind::Dark));
    c.push(dot(704.0, 400.0, Kind::Dark));
    crowd_auto(&mut c, h);
    assert!(c[..9].iter().all(|s| !s.auto));
    assert!(c[9..].iter().all(|s| s.auto));
    let again = c.clone();
    crowd_auto(&mut c, h);
    assert_eq!(c, again);
}

#[test]
fn a_deep_dark_dot_is_a_mole_and_a_shallow_or_red_one_is_not() {
    let uv = map(GRID);
    let places = spot_places(&uv);
    let (deep, shallow, red) = (places[0], places[1], places[2]);
    let got = run(&uv, &[(deep, Mark::Deep(0.4)), (shallow, Mark::Deep(0.06)), (red, Mark::Red)], 24);
    let (d, c) = nearest(&got.candidates, deep).unwrap();
    assert!(d < 2.5 && c.kind == Kind::Dark && c.keep && c.depth >= MOLE_DEPTH, "{c:?}");
    for p in [shallow, red] {
        let (d, c) = nearest(&got.candidates, p).unwrap();
        assert!(d < 2.5 && !c.keep && c.depth < MOLE_DEPTH, "{p:?}: {c:?}");
    }
    assert_eq!(got.candidates.iter().filter(|c| c.keep).count(), 1, "{:?}", got.candidates);
}

#[test]
fn moles_are_the_deepest_dark_candidates_up_to_the_cap() {
    let at = |i: usize, kind: Kind, depth: f32| Candidate { u: 10.0 * i as f32, v: 0.0, r: 4.0, conf: 8.0, kind, auto: false, depth, keep: true };
    // MAX_MOLES + 3 deep dark ones (deeper with the index), a deeper red one, shallow dark ones.
    let mut c: Vec<Candidate> = (0..MAX_MOLES + 3).map(|i| at(i, Kind::Dark, MOLE_DEPTH + i as f32)).collect();
    c.push(at(90, Kind::Red, 99.0));
    c.extend((0..4).map(|i| at(100 + i, Kind::Dark, MOLE_DEPTH - 0.5 - i as f32)));
    pick_moles(&mut c);
    let moles: Vec<usize> = (0..c.len()).filter(|&i| c[i].keep).collect();
    assert_eq!(moles, (3..MAX_MOLES + 3).collect::<Vec<_>>(), "the deepest dark ones, no red and no shallow one");
    // Crowding takes `auto` only: a mole among many dark dots stays one.
    crowd_auto(&mut c, 545.0);
    assert_eq!((0..c.len()).filter(|&i| c[i].keep).count(), MAX_MOLES);
}

#[test]
fn garbage_gives_no_candidates() {
    let uv = map(GRID);
    // An empty clip.
    assert!(SpotCollector::new(uv.clone(), 0, SENSITIVITY).finish().candidates.is_empty());
    let mut c = SpotCollector::new(uv.clone(), 12, f32::NAN);
    let good = FrameLook { mesh: Some(mesh_of(&uv, 10.0, 10.0)), roi: [0, 0, FRAME, FRAME], face_h: uv.height(), classes: all_face_skin() };
    let nan = vec![[f32::NAN; 3]; FRAME * FRAME];
    for i in 0..12 {
        match i % 6 {
            // Not finite pixels.
            0 => c.add(i, &nan, FRAME, FRAME, Some(&good)),
            // A zero-sized or short frame.
            1 => c.add(i, &[], 0, 0, Some(&good)),
            2 => c.add(i, &nan[..10], FRAME, FRAME, Some(&good)),
            // A short mesh, a mesh with NaNs, broken classes, an absurd square.
            3 => c.add(i, &nan, FRAME, FRAME, Some(&FrameLook { mesh: Some(vec![[1.0; 3]; 100]), ..good.clone() })),
            4 => c.add(
                i,
                &nan,
                FRAME,
                FRAME,
                Some(&FrameLook { mesh: Some(vec![[f32::NAN; 3]; 478]), classes: SkinClasses { data: vec![1, 2, 3] }, ..good.clone() }),
            ),
            _ => c.add(i, &nan, FRAME, FRAME, Some(&FrameLook { roi: [50, 0, 10, usize::MAX], face_h: f64::NAN, ..good.clone() })),
        }
    }
    c.add(99, &nan, FRAME, FRAME, Some(&good));
    assert!(c.records()[4].is_none() && c.records()[5].is_none());
    assert!(c.records()[3].as_ref().is_some_and(|r| r.mesh.is_none()));
    let got = c.finish();
    assert!(got.candidates.is_empty(), "{:?}", got.candidates);
    assert_eq!(got.records.len(), 12);
    // Layouts that cannot be drawn.
    assert!(UvMap::new(&[], &FACE_TRIS, GRID).is_none());
    assert!(UvMap::new(&FACE_UV, &[], GRID).is_none());
    assert!(UvMap::new(&FACE_UV, &FACE_TRIS, 0).is_none());
    assert!(UvMap::new(&[[f32::NAN; 2]; 468], &FACE_TRIS, GRID).is_none());
}

#[test]
fn sampling_respects_the_texture_budget() {
    let uv = UvMap::canonical().unwrap();
    for frames in [1, 201, 300, 393, 10_000] {
        let c = SpotCollector::new(uv.clone(), frames, SENSITIVITY);
        let sampled = (0..frames).filter(|&i| c.samples_frame(i)).count();
        assert!(c.step() >= 2 && sampled <= MAX_SAMPLES + 1, "{frames}: {sampled}");
        let [x0, y0, x1, y1] = uv.bbox();
        assert!(sampled * (x1 - x0) * (y1 - y0) * 4 <= TEXTURE_BUDGET + (x1 - x0) * (y1 - y0) * 4);
    }
    // Very long clips get a coarser skin plane.
    let long = SpotCollector::new(uv, 20_000, SENSITIVITY);
    assert!(long.skin_res < SIZE && long.skin_res >= 16);
}

#[test]
fn the_longest_accepted_clip_keeps_its_memory_bounds() {
    let n = MAX_CLIP_FRAMES;
    assert!((60_000..70_000).contains(&n), "{n}");
    // The records shrink their skin planes to fit the budget, never below the smallest side.
    let col = SpotCollector::new(map(64), n, SENSITIVITY);
    assert!(col.skin_res >= MIN_SKIN_RES);
    let records = n * (RECORD_BASE_BYTES + col.skin_res * col.skin_res);
    assert!(records <= RECORD_BUDGET, "{records}");
    let longer = SpotCollector::new(map(64), n + 1, SENSITIVITY);
    assert!((n + 1) * (RECORD_BASE_BYTES + longer.skin_res * longer.skin_res) > RECORD_BUDGET, "the limit is the budget's");
    // The tracker's rows (`f32` places as `Option`, a facing) for every candidate it can heal.
    let rows = MAX_SPOTS * n * (std::mem::size_of::<Option<[f32; 4]>>() + std::mem::size_of::<f32>());
    assert!(rows <= 128 << 20, "{rows}");
}

#[test]
fn finding_the_spots_stops_between_batches_when_asked() {
    let uv = map(GRID);
    let asked = std::cell::Cell::new(0usize);
    let whole = collect(&uv, &[], 24).finish_with(&|| {
        asked.set(asked.get() + 1);
        false
    });
    let checks = asked.get();
    assert!(whole.is_some() && checks >= 4, "asked {checks} times");
    // Stopping at any of those checks gives up there, with nothing.
    for at in [1, checks / 2, checks] {
        let n = std::cell::Cell::new(0usize);
        let got = collect(&uv, &[], 24).finish_with(&|| {
            n.set(n.get() + 1);
            n.get() >= at
        });
        assert!(got.is_none() && n.get() == at, "stop at {at}: asked {}", n.get());
    }
    assert_eq!(whole.map(|c| c.candidates), Some(run(&uv, &[], 24).candidates));
}

#[test]
fn what_lies_over_the_face_is_neither_skin_nor_background() {
    use effectcraft_segment::selfie::{BACKGROUND, FACE_SKIN, HAIR};
    // Left to right: background, hair, skin, each a quarter or more of the square.
    let class = |x: usize| [BACKGROUND, HAIR, FACE_SKIN, FACE_SKIN][4 * x / SIZE];
    let data = (0..CLASSES * SIZE * SIZE).map(|i| if class(i % SIZE) == i / (SIZE * SIZE) { 255 } else { 0 }).collect();
    let classes = SkinClasses { data };
    assert_eq!(cover_plane(&classes, 4).unwrap(), [0, 255, 0, 0].repeat(4));
    assert_eq!(skin_plane(&classes, 4).unwrap(), [0, 0, 255, 255].repeat(4));
    assert_eq!(cover_plane(&SkinClasses { data: vec![0; 5] }, 4), None);
    let rec = record_of(&FrameLook { mesh: None, classes, roi: [0, 0, 400, 400], face_h: 300.0 }, 8);
    let rec = rec.unwrap();
    assert_eq!((rec.cover_res(), rec.cover.len(), rec.cover_at(150.0, 200.0), rec.cover_at(50.0, 200.0)), (4, 16, 1.0, 0.0));
}
