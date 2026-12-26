//! Pass 2 on synthetic clips: a textured face that moves, with painted spots.

use super::track::{FACE_BOX_FRAMES, face_box_of, final_alpha};
use super::*;
use effectcraft_track::roto::rle::{base64_decode, base64_encode};

const SKIN: [f32; 3] = [0.78, 0.58, 0.48];
const GRID: usize = 512;
pub(super) const W: usize = 640;
pub(super) const H: usize = 640;
const FPS: f64 = 30.0;

pub(super) fn map() -> Arc<UvMap> {
    Arc::new(UvMap::new(&FACE_UV, &FACE_TRIS, GRID).unwrap())
}

fn hash(x: i64, y: i64) -> f32 {
    let mut v = (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
    v ^= v >> 31;
    v = v.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    v ^= v >> 29;
    (v % 20001) as f32 / 10000.0 - 1.0
}

/// Smooth skin texture (value noise on a 5 px lattice) that moves with the face.
fn texture(x: f32, y: f32) -> f32 {
    let (gx, gy) = (x / 5.0, y / 5.0);
    let (ix, iy) = (gx.floor(), gy.floor());
    let (fx, fy) = (gx - ix, gy - iy);
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let n = |dx: i64, dy: i64| hash(ix as i64 + dx, iy as i64 + dy);
    let top = n(0, 0) + (n(1, 0) - n(0, 0)) * sx;
    let bottom = n(0, 1) + (n(1, 1) - n(0, 1)) * sx;
    top + (bottom - top) * sy
}

#[derive(Clone, Copy)]
pub(super) enum Mark {
    Red,
    Dark,
    /// A dark disc with a sharp border (a stud).
    Hard,
    /// A red mark with a sharp highlight on it.
    Glossy,
    /// A grey metal ball with the same highlight.
    Metal,
}

/// A frame of a face moved by `off`, with marks at face (= layout) positions.
pub(super) fn frame(off: [f32; 2], marks: &[([f32; 2], Mark)]) -> Vec<[f32; 3]> {
    (0..W * H)
        .map(|i| {
            let (fx, fy) = ((i % W) as f32 - off[0], (i / W) as f32 - off[1]);
            let t = 0.05 * texture(fx, fy);
            let mut c = SKIN.map(|v| v + t);
            for &(p, m) in marks {
                let (dx, dy) = (fx - p[0], fy - p[1]);
                match m {
                    Mark::Red => {
                        let g = (-(dx * dx + dy * dy) / (2.0 * 2.2 * 2.2)).exp();
                        c[0] += 0.12 * g;
                        c[1] -= 0.09 * g;
                        c[2] -= 0.06 * g;
                    }
                    Mark::Dark => {
                        let g = (-(dx * dx + dy * dy) / (2.0 * 2.0 * 2.0)).exp();
                        c = c.map(|v| v - 0.12 * g);
                    }
                    Mark::Hard => {
                        if dx.hypot(dy) < 4.0 {
                            c = [0.15, 0.12, 0.12];
                        }
                    }
                    Mark::Glossy => {
                        let g = (-(dx * dx + dy * dy) / (2.0 * 2.2 * 2.2)).exp();
                        c = [c[0] + 0.12 * g, c[1] - 0.09 * g, c[2] - 0.06 * g];
                        if dx.hypot(dy) < 1.8 {
                            c = [1.0, 0.97, 0.95];
                        }
                    }
                    Mark::Metal => {
                        if dx.hypot(dy) < 4.0 {
                            c = [0.42, 0.42, 0.44];
                        }
                        if dx.hypot(dy) < 1.8 {
                            c = [1.0, 0.97, 0.95];
                        }
                    }
                }
            }
            c.map(|v| v.clamp(0.0, 1.0))
        })
        .collect()
}

/// The layout moved by `off` as a mesh; `squash` pulls every point left of `x` towards it (the
/// surface there turned away from the camera).
pub(super) fn mesh(uv: &UvMap, off: [f32; 2], squash: Option<f32>) -> Vec<[f32; 2]> {
    (0..LAYOUT_POINTS)
        .map(|i| {
            let p = uv.point(i).unwrap();
            let mut x = p[0] as f32;
            if let Some(s) = squash
                && x < s
            {
                x = s + (x - s) * 0.02;
            }
            [x + off[0], p[1] as f32 + off[1]]
        })
        .collect()
}

pub(super) fn record(uv: &UvMap, mesh: Option<Vec<[f32; 2]>>) -> FrameRecord {
    FrameRecord { mesh, late: None, roi: [0, 0, W, H], face_h: uv.height() as f32, skin_res: 16, skin: vec![255; 256], cover: Vec::new() }
}

/// A layout position (pixel centre) on the left cheek, and one on the right.
pub(super) fn cheeks(uv: &UvMap) -> ([f32; 2], [f32; 2]) {
    let c = |i: usize| uv.point(i).map(|p| [p[0].floor() as f32 + 0.5, p[1].floor() as f32 + 0.5]).unwrap();
    (c(205), c(425))
}

fn red_at(p: [f32; 2]) -> Candidate {
    Candidate { u: p[0], v: p[1], r: 3.0, conf: 5.0, kind: Kind::Red, auto: true, depth: 0.0, keep: false }
}

pub(super) fn offset(i: usize) -> [f32; 2] {
    [40.0 + 1.3 * i as f32, 50.0 + 0.6 * i as f32]
}

struct Clip {
    candidates: Vec<Candidate>,
    records: Vec<Option<FrameRecord>>,
    marks: Vec<([f32; 2], Mark)>,
}

fn track_clip(uv: &Arc<UvMap>, clip: Clip, ring: Option<(usize, usize)>) -> (HealTracks, Vec<Candidate>, usize) {
    let n = clip.records.len();
    let spots = ClipSpots { candidates: clip.candidates, records: clip.records, uv: uv.clone(), size: [W, H] };
    let mut t = Tracker::new(spots, FPS);
    assert_eq!(t.ring_scale(), 1);
    if let Some((frames, scale)) = ring {
        t = t.with_ring(frames, scale);
    }
    for i in 0..n {
        t.add(i, &frame(offset(i), &clip.marks), W, H);
    }
    let (cands, peak) = (t.candidates(), t.peak_ring_bytes());
    (t.finish(1.5, 1.0 / FPS), cands, peak)
}

/// The healed place of candidate `k` in frame `i`, and its distance from where it is painted.
fn place(t: &HealTracks, k: usize, i: usize, p: [f32; 2]) -> Option<(SpotPlace, f32)> {
    let s = t.at(i).into_iter().find(|s| s.index == k)?;
    let o = offset(i);
    Some((s, (s.x - p[0] - o[0]).hypot(s.y - p[1] - o[1])))
}

#[test]
fn a_spot_is_followed_with_and_without_a_mesh() {
    let uv = map();
    let (spot, _) = cheeks(&uv);
    let n = 36;
    // The mesh is lost for frames 12..22: the track carries the spot through the gap.
    let records = (0..n).map(|i| Some(record(&uv, (!(12..22).contains(&i)).then(|| mesh(&uv, offset(i), None))))).collect();
    let clip = Clip { candidates: vec![red_at(spot)], records, marks: vec![(spot, Mark::Red)] };
    let (got, cands, _) = track_clip(&uv, clip, None);
    assert!(cands[0].auto);
    assert_eq!((got.frames, got.size, got.spots.len()), (n, [W as u32, H as u32], 1));
    for i in 0..n {
        let (s, d) = place(&got, 0, i, spot).unwrap_or_else(|| panic!("frame {i} not healed"));
        assert!(d < 1.5, "frame {i}: {d} px off");
        assert!(s.alpha > 0.9 && (s.r - 3.0).abs() < 0.2, "frame {i}: {s:?}");
    }
    assert_eq!(got.frame_at(1.5 + 7.2 / FPS), Some(7));
    // Held for up to a frame outside the analysed span, nothing further out.
    assert_eq!(got.frame_at(1.5 - 0.9 / FPS), Some(0));
    assert_eq!(got.frame_at(1.5 + (n as f64 + 0.9) / FPS), Some(n - 1));
    assert_eq!(got.frame_at(1.5 - 1.1 / FPS), None);
    assert_eq!(got.frame_at(1.5 + (n as f64 + 1.1) / FPS), None);
    assert_eq!(got.frame_at(-100.0), None);
    assert_eq!(got.frame_at(1e9), None);
}

#[test]
fn a_spot_fades_out_and_in_around_a_lost_face() {
    let uv = map();
    let (spot, _) = cheeks(&uv);
    let n = 48;
    let gap = 20..26;
    let records = (0..n).map(|i| (!gap.contains(&i)).then(|| record(&uv, Some(mesh(&uv, offset(i), None))))).collect();
    let clip = Clip { candidates: vec![red_at(spot)], records, marks: vec![(spot, Mark::Red)] };
    let (got, _, _) = track_clip(&uv, clip, None);
    let alpha = |i: usize| place(&got, 0, i, spot).map_or(0.0, |(s, _)| s.alpha);
    for i in gap.clone() {
        assert_eq!(alpha(i), 0.0, "frame {i}");
    }
    // ramp = 6 frames at 30 fps.
    for i in (0..=10).chain(36..n) {
        assert!(alpha(i) > 0.98, "frame {i}: {}", alpha(i));
    }
    for i in 14..19 {
        assert!(alpha(i + 1) < alpha(i), "fade out at {i}");
    }
    for i in 26..31 {
        assert!(alpha(i + 1) > alpha(i), "fade in at {i}");
    }
    assert!(alpha(19) < 0.2 && alpha(26) < 0.2);
}

#[test]
fn the_alpha_rules() {
    let ramp = 6;
    let n = 40;
    let row: Vec<Option<[f64; 4]>> = (0..n).map(|i| (i != 20).then_some([0.0, 0.0, 2.0, 1.0])).collect();
    let a = final_alpha(&row, &vec![1.0; n], &vec![true; n], ramp);
    // A box of 7 frames, then the fade over 6 frames around the gap.
    assert!((a[17] - 6.0 / 7.0 * 0.5).abs() < 1e-9 && (a[23] - 6.0 / 7.0 * 0.5).abs() < 1e-9, "{a:?}");
    assert!(a[20] == 0.0 && (a[26] - 1.0).abs() < 1e-9 && (a[0] - 1.0).abs() < 1e-9);

    // Turned away at 10..15 and 18..20, lost by the mesh between: away frames keep their own alpha,
    // take no part in the average, and cast no fade.
    let has: Vec<bool> = (0..n).map(|i| !(15..18).contains(&i)).collect();
    let geo: Vec<f32> = (0..n).map(|i| if (10..15).contains(&i) || (18..20).contains(&i) { 0.3 } else { 1.0 }).collect();
    let row: Vec<Option<[f64; 4]>> = (0..n).map(|i| (!(15..18).contains(&i)).then_some([0.0, 0.0, 2.0, if geo[i] < 0.5 { 0.4 } else { 1.0 }])).collect();
    let a = final_alpha(&row, &geo, &has, ramp);
    for i in 0..n {
        let want = if (15..18).contains(&i) {
            0.0
        } else if geo[i] < 0.5 {
            0.4
        } else {
            1.0
        };
        assert!((a[i] - want).abs() < 1e-9, "frame {i}: {} vs {want}", a[i]);
    }
    // The same gap facing the camera fades.
    let a = final_alpha(&row, &vec![1.0; n], &has, ramp);
    assert!(a[14] < 0.2 && a[18] < 0.2, "{a:?}");
}

#[test]
fn a_spot_turned_away_is_not_carried_along_the_silhouette() {
    let uv = map();
    let (spot, _) = cheeks(&uv);
    let n = 30;
    // From frame 16 the left of the face (the spot's side) turns away: the mesh squashes it, then
    // loses the face from frame 20. A track kept through the turn would ride on into the gap.
    let records = (0..n).map(|i| Some(record(&uv, (i < 20).then(|| mesh(&uv, offset(i), (i >= 16).then_some(spot[0] + 30.0)))))).collect();
    let clip = Clip { candidates: vec![red_at(spot)], records, marks: vec![(spot, Mark::Red)] };
    let (got, _, _) = track_clip(&uv, clip, None);
    // The gap at the clip's end is no turn (no away frame after it): it fades over 6 frames.
    for i in 0..16 {
        let (s, d) = place(&got, 0, i, spot).unwrap_or_else(|| panic!("frame {i}"));
        assert!(d < 1.5 && s.alpha > if i < 15 { 0.9 } else { 0.8 }, "frame {i}: {s:?}");
    }
    for i in 16..n {
        assert!(place(&got, 0, i, spot).is_none(), "frame {i}: {:?}", got.at(i));
    }
}

#[test]
fn a_spot_is_tracked_back_into_frames_before_the_mesh_places_it() {
    let uv = map();
    let (spot, _) = cheeks(&uv);
    let n = 24;
    let first = 10;
    // A face without a mesh until frame 10: nothing places the spot there going forward.
    let records: Vec<Option<FrameRecord>> = (0..n).map(|i| Some(record(&uv, (i >= first).then(|| mesh(&uv, offset(i), None))))).collect();
    let marks = vec![(spot, Mark::Red)];
    let (got, _, peak) = track_clip(&uv, Clip { candidates: vec![red_at(spot)], records: records.clone(), marks: marks.clone() }, None);
    assert!(peak > 0 && peak <= RING_BYTES);
    for i in 0..n {
        let (s, d) = place(&got, 0, i, spot).unwrap_or_else(|| panic!("frame {i}"));
        assert!(d < 1.5 && s.alpha > 0.9, "frame {i}: {s:?} {d}");
    }
    // The ring of a large face keeps its frames at half the resolution: still found.
    let (got, _, half) = track_clip(&uv, Clip { candidates: vec![red_at(spot)], records: records.clone(), marks: marks.clone() }, Some((64, 2)));
    assert!(half < peak / 3, "{half} vs {peak}");
    for i in 0..n {
        let (s, d) = place(&got, 0, i, spot).unwrap_or_else(|| panic!("frame {i} at half resolution"));
        assert!(d < 1.5 && s.alpha > 0.9, "frame {i} at half resolution: {s:?} {d}");
    }
    // A ring of 4 frames reaches back 3 frames only.
    let (got, _, _) = track_clip(&uv, Clip { candidates: vec![red_at(spot)], records, marks }, Some((4, 1)));
    for i in 0..first - 3 {
        assert!(place(&got, 0, i, spot).is_none_or(|(s, _)| s.alpha < 0.5), "frame {i}");
    }
    assert!(place(&got, 0, first - 1, spot).is_some_and(|(_, d)| d < 1.5));
}

#[test]
fn a_hard_edged_dot_loses_auto() {
    let uv = map();
    let (soft, stud) = cheeks(&uv);
    let n = 8;
    let records = (0..n).map(|i| Some(record(&uv, Some(mesh(&uv, offset(i), None))))).collect();
    let clip = Clip { candidates: vec![red_at(soft), red_at(stud)], records, marks: vec![(soft, Mark::Red), (stud, Mark::Hard)] };
    let (got, cands, _) = track_clip(&uv, clip, None);
    assert!(cands[0].auto && !cands[1].auto, "{cands:?}");
    assert_eq!(got.spots.iter().map(|s| s.index).collect::<Vec<_>>(), vec![0]);
}

#[test]
fn a_highlight_is_no_hard_edge_but_metal_is() {
    let uv = map();
    let (pimple, stud) = cheeks(&uv);
    let n = 8;
    let records = (0..n).map(|i| Some(record(&uv, Some(mesh(&uv, offset(i), None))))).collect();
    let clip = Clip { candidates: vec![red_at(pimple), red_at(stud)], records, marks: vec![(pimple, Mark::Glossy), (stud, Mark::Metal)] };
    let (_, cands, _) = track_clip(&uv, clip, None);
    assert!(cands[0].auto && !cands[1].auto, "{cands:?}");
}

#[test]
fn tracking_only_the_healed_chains_changes_nothing() {
    let uv = map();
    let (spot, far) = cheeks(&uv);
    // A dark neighbour within the shared-shift reach (10 UV px here), a dark spot far away.
    let near = [spot[0] + 7.0, spot[1] + 2.0];
    let n = 30;
    // No mesh at first (tracked back), then a mesh, then a gap (the pull of the chain).
    let records: Vec<Option<FrameRecord>> = (0..n).map(|i| Some(record(&uv, (i >= 4 && !(16..22).contains(&i)).then(|| mesh(&uv, offset(i), None))))).collect();
    let dark = |p: [f32; 2]| Candidate { kind: Kind::Dark, ..red_at(p) };
    let candidates = vec![dark(far), red_at(spot), dark(near)];
    let marks = vec![(spot, Mark::Red), (near, Mark::Dark), (far, Mark::Dark)];
    let run = |all: bool| {
        let clip = ClipSpots { candidates: candidates.clone(), records: records.clone(), uv: uv.clone(), size: [W, H] };
        let mut t = if all { Tracker::tracking_all(clip, FPS) } else { Tracker::new(clip, FPS) };
        assert!(t.needs_frames());
        for i in 0..n {
            t.add(i, &frame(offset(i), &marks), W, H);
        }
        (t.candidates(), t.finish(0.0, 1.0 / FPS))
    };
    let (fast, full) = (run(false), run(true));
    assert_eq!(fast, full);
    assert_eq!(fast.1.spots.iter().map(|s| s.index).collect::<Vec<_>>(), vec![1]);
    assert!(fast.1.places() > 20, "{}", fast.1.places());

    // Nothing healed by default: no frames needed, an empty result.
    let clip = ClipSpots { candidates: vec![dark(far), dark(near)], records, uv: uv.clone(), size: [W, H] };
    let t = Tracker::new(clip, FPS);
    assert!(!t.needs_frames());
    let got = t.finish(0.0, 1.0 / FPS);
    assert!(got.spots.is_empty() && got.frames == n);
}

#[test]
fn the_face_crop_of_a_long_clip_comes_from_a_bounded_sample() {
    let uv = map();
    // A face drifting across the frame, losing its mesh now and then.
    let clip = |n: usize| -> Vec<Option<FrameRecord>> {
        (0..n).map(|i| Some(record(&uv, (i % 37 != 5).then(|| mesh(&uv, [40.0 + 60.0 * (i as f32 * 0.01).sin(), 50.0 + 0.01 * i as f32], None))))).collect()
    };
    let size = [W, H];
    // Up to the limit every frame counts, as before the limit existed.
    let short = clip(FACE_BOX_FRAMES);
    assert_eq!(face_box_of(&short, size, FACE_BOX_FRAMES), face_box_of(&short, size, usize::MAX));
    // Past it the sample's box stays within a few pixels of the whole clip's.
    let long = clip(3 * FACE_BOX_FRAMES + 17);
    let (a, b) = (face_box_of(&long, size, FACE_BOX_FRAMES), face_box_of(&long, size, usize::MAX));
    assert!(a.iter().zip(&b).all(|(p, q)| p.abs_diff(*q) <= 4), "{a:?} vs {b:?}");
    assert!(face_box_of(&[], size, FACE_BOX_FRAMES) == [0, 0, W, H] && face_box_of(&long, size, 0) == [0, 0, W, H]);
}

#[test]
fn places_the_text_cannot_hold_are_dropped_not_stored() {
    // The text holds positions and radii up to 2^26 eighths of a pixel (64 frame sides of 2^20).
    let lim = (1u32 << 23) as f32;
    let places = [Some([lim, -lim, lim, 1.0]), Some([lim + 1.0, 5.0, 3.0, 1.0]), Some([5.0, -lim - 1.0, 3.0, 1.0]), Some([5.0, 5.0, 3.0, 1.0])];
    let spot = HealSpot::from_dense(0, &places);
    assert_eq!(spot.runs, vec![(0, vec![[lim, -lim, lim, 1.0]]), (3, vec![[5.0, 5.0, 3.0, 1.0]])]);
    let t = HealTracks { faces: Default::default(), start: 0.0, frame_duration: 0.04, size: [1080, 1920], frames: 4, spots: vec![spot] };
    assert_eq!(HealTracks::decode(&t.encode()), Some(t));
}

fn sample_tracks() -> HealTracks {
    let places = |k: usize| -> Vec<Option<[f32; 4]>> {
        (0..300)
            .map(|i| {
                let t = i as f32;
                (i % 97 > 10 + k).then_some([
                    300.0 + 0.7 * t + (t * 0.1).sin() * 3.0,
                    500.0 - 0.3 * t,
                    3.0 + (t * 0.05).sin(),
                    (0.5 + 0.5 * (t * 0.03).cos()).max(0.03),
                ])
            })
            .collect()
    };
    let spots = (0..3).map(|k| HealSpot::from_dense(k * 2, &places(k))).collect();
    HealTracks { faces: Default::default(), start: 1.25, frame_duration: 1.0 / 59.94, size: [1080, 1920], frames: 300, spots }
}

#[test]
fn encoding_round_trips_and_rejects_garbage() {
    let t = sample_tracks();
    let text = t.encode();
    let back = HealTracks::decode(&text).unwrap();
    assert_eq!(back, t);
    // Places keep 1/16 px and 1/510 of their unrounded value.
    let raw: Vec<Option<[f32; 4]>> = (0..300).map(|i| t.spots[0].at(i)).collect();
    let fresh = HealSpot::from_dense(0, &raw);
    assert_eq!(fresh, t.spots[0]);
    let p = [123.456_f32, 78.9, 2.71, 0.333];
    let q = HealSpot::from_dense(0, &[Some(p)]).at(0).unwrap();
    for (a, b, tol) in [(p[0], q[0], 1.0 / 16.0), (p[1], q[1], 1.0 / 16.0), (p[2], q[2], 1.0 / 16.0), (p[3], q[3], 1.0 / 510.0)] {
        assert!((a - b).abs() <= tol + 1e-6, "{a} {b}");
    }
    let bytes = base64_decode(&text).unwrap();
    assert!(bytes.len() <= 6 * t.places() + 64, "{} bytes for {} places", bytes.len(), t.places());

    for bad in ["", "SRH", "not base64 at all!", "AAAA", &base64_encode(b"SRH\x02"), &base64_encode(b"SRH\x03"), &base64_encode(b"SRH\x04")] {
        assert!(HealTracks::decode(bad).is_none(), "{bad}");
    }
    for cut in [1, 2, 7, bytes.len() / 2, bytes.len() - 1] {
        assert!(HealTracks::decode(&base64_encode(&bytes[..cut])).is_none(), "cut at {cut}");
    }
    let mut extra = bytes.clone();
    extra.push(0);
    assert!(HealTracks::decode(&base64_encode(&extra)).is_none());
    // Absurd counts in a short payload.
    let spot_header = |version: u8, frames: u64, spots: u64, fields: &[u64]| {
        let mut b = b"SRH".to_vec();
        b.push(version);
        for v in [16u64, 16, frames] {
            put_var(&mut b, v);
        }
        b.extend_from_slice(&0f64.to_le_bytes());
        b.extend_from_slice(&0.04f64.to_le_bytes());
        put_var(&mut b, spots);
        for v in fields {
            put_var(&mut b, *v);
        }
        base64_encode(&b)
    };
    // index, flags, u, v, r, runs, gap, len.
    let header = |frames: u64, spots: u64, runs: u64, len: u64| spot_header(5, frames, spots, &[0, 0, 80, 80, 8, runs, 0, len]);
    assert!(HealTracks::decode(&header(u64::MAX, 1, 1, 1)).is_none());
    assert!(HealTracks::decode(&header(9_000_000, 1, 1, 9_000_000)).is_none());
    assert!(HealTracks::decode(&header(100, 1 << 40, 1, 1)).is_none());
    assert!(HealTracks::decode(&header(100, 1, 1000, 1)).is_none());
    assert!(HealTracks::decode(&header(100, 1, 1, 200)).is_none());
    // Unknown flags and absurd face places.
    // A place: x, y, r zigzag (0, 0, 0.5 px), alpha 16/255.
    let place = [0u64, 0, 8, 16];
    // The last field: no fit.
    let fields = |flags: u64, u: u64| [0, flags, u, 80, 8, 1, 0, 1, place[0], place[1], place[2], place[3], 0];
    let with = |flags: u64, u: u64| spot_header(5, 100, 1, &fields(flags, u));
    let read = |flags: u64| HealTracks::decode(&with(flags, 80)).map(|t| (t.spots[0].manual, t.spots[0].keep));
    // 1: made by hand, 2: a mole (kept by default), which a hand-made spot never is.
    assert_eq!([0, 1, 2, 3].map(read), [Some((false, false)), Some((true, false)), Some((false, true)), Some((true, false))]);
    assert!(HealTracks::decode(&with(8, 80)).is_none() && HealTracks::decode(&with(0, 1 << 40)).is_none());
    // Version 4 (no large marks) is not read: such an analysis is made again.
    assert!(HealTracks::decode(&spot_header(4, 100, 1, &fields(0, 80))).is_none());
    // A mole goes through the encoding.
    let mole = HealTracks { spots: vec![HealSpot { keep: true, ..t.spots[1].clone() }, t.spots[0].clone()], ..t.clone() };
    assert_eq!(HealTracks::decode(&mole.encode()), Some(mole.clone()));
    // Version 1 (no face places): read as no analysis at all, so it is made again.
    let v1 = spot_header(1, 100, 1, &[0, 1, 0, 1, place[0], place[1], place[2], place[3]]);
    assert!(HealTracks::decode(&v1).is_none());
    // Past the longest analysis: more frames, more spots, a longer text than it can make.
    let frames = |n: usize| HealTracks::decode(&HealTracks { frames: n, spots: vec![], ..t.clone() }.encode()).is_some();
    assert!(frames(MAX_CLIP_FRAMES) && !frames(MAX_CLIP_FRAMES + 1));
    assert!(HealTracks::decode(&header(100, MAX_SPOTS as u64 + 1, 1, 1)).is_none());
    const { assert!(super::heal::MAX_TEXT < 256 << 20) };
    assert!(HealTracks::decode(&"A".repeat(super::heal::MAX_TEXT + 4)).is_none());
    // Not finite times.
    let mut b = base64_decode(&HealTracks { spots: vec![], ..t.clone() }.encode()).unwrap();
    let at = b.len() - 9;
    b[at..at + 8].copy_from_slice(&f64::NAN.to_le_bytes());
    assert!(HealTracks::decode(&base64_encode(&b)).is_none());
}

fn put_var(b: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            b.push(byte);
            return;
        }
        b.push(byte | 0x80);
    }
}

#[test]
fn an_empty_clip_and_garbage_do_not_panic() {
    let uv = map();
    let empty = ClipSpots { candidates: vec![], records: vec![], uv: uv.clone(), size: [0, 0] };
    let mut t = Tracker::new(empty, f64::NAN);
    t.add(0, &[], 0, 0);
    let got = t.finish(f64::NAN, f64::NAN);
    assert!(got.frames == 0 && got.spots.is_empty() && got.at(0).is_empty() && got.frame_at(0.0).is_none());
    assert_eq!(HealTracks::decode(&got.encode()).map(|t| t.frames), Some(0));

    let (spot, _) = cheeks(&uv);
    let n = 6;
    let mut records: Vec<Option<FrameRecord>> = (0..n).map(|i| Some(record(&uv, Some(mesh(&uv, offset(i), None))))).collect();
    records[2] = Some(FrameRecord { face_h: f32::NAN, ..record(&uv, Some(vec![[f32::NAN; 2]; LAYOUT_POINTS])) });
    records[3] = Some(FrameRecord { skin: vec![], roi: [9, 9, 0, 0], ..record(&uv, Some(vec![[1.0; 2]; 3])) });
    let mut odd = red_at(spot);
    odd.u = f32::NAN;
    let clip = ClipSpots { candidates: vec![red_at(spot), odd], records, uv, size: [W, H] };
    let mut t = Tracker::new(clip, 1e9);
    let nan = vec![[f32::NAN; 3]; W * H];
    t.add(0, &nan, W, H);
    t.add(1, &frame(offset(1), &[]), W, H);
    t.add(2, &nan, W, H);
    t.add(3, &nan, W, H);
    t.add(4, &nan[..10], W, H);
    t.add(5, &nan, W + 1, H);
    t.add(5, &nan, W, H);
    t.add(99, &nan, W, H);
    let got = t.finish(0.0, 0.0);
    assert_eq!(got.frames, n);
    for i in 0..n {
        assert!(got.at(i).iter().all(|s| s.x.is_finite() && s.y.is_finite() && s.r.is_finite() && s.alpha > 0.02));
    }
}

#[test]
fn a_frame_point_maps_to_the_face_surface_and_back() {
    let uv = map();
    // The face shown 1.5 × 1.4 larger, sheared and moved.
    let shown: Vec<[f32; 2]> = (0..LAYOUT_POINTS)
        .map(|i| {
            let p = uv.point(i).unwrap();
            [(1.5 * p[0] + 0.2 * p[1] + 30.0) as f32, (1.4 * p[1] + 12.0) as f32]
        })
        .collect();
    let mut checked = 0;
    for j in (0..GRID).step_by(5) {
        for i in (0..GRID).step_by(5) {
            let (u0, v0) = (i as f64 + 0.5, j as f64 + 0.5);
            let Some(([x, y], _)) = uv.locate(&shown, u0, v0) else { continue };
            let ([u, v], t, scale, facing) = uv.uv_at(&shown, x, y).unwrap_or_else(|| panic!("{u0}, {v0} at {x}, {y}"));
            assert!((u - u0).abs() < 1e-3 && (v - v0).abs() < 1e-3, "{u0}, {v0} came back as {u}, {v}");
            assert!((scale - (1.5f64 * 1.4).sqrt()).abs() < 1e-3 && (facing - 1.0).abs() < 1e-3, "{scale} {facing}");
            assert!(uv.triangle_at(u, v).is_some() && t < uv.triangles().len());
            // Any point of the surface: back within half a UV pixel each way of where it was (the
            // grid pixel's centre: `|A·(½, ½)|` of the mesh's matrix, 1.10 px).
            if let Some(([u, v], ..)) = uv.uv_at(&shown, x + 0.37, y - 0.29) {
                let (p, _) = uv.locate(&shown, u, v).unwrap();
                assert!((p[0] - x - 0.37).hypot(p[1] - y + 0.29) <= 1.11, "{x}, {y} -> {p:?}");
            }
            checked += 1;
        }
    }
    assert!(checked > 1000, "{checked}");
    for (x, y) in [(-50.0, -50.0), (5000.0, 10.0), (f64::NAN, 10.0), (10.0, f64::INFINITY)] {
        assert!(uv.uv_at(&shown, x, y).is_none(), "{x}, {y}");
    }
    assert!(uv.uv_at(&[], 100.0, 100.0).is_none() && uv.uv_at(&vec![[f32::NAN; 2]; LAYOUT_POINTS], 100.0, 100.0).is_none());
    // A side turned away from the camera (squashed): the point is there, barely facing.
    let (spot, _) = cheeks(&uv);
    let turned = mesh(&uv, [0.0, 0.0], Some(spot[0] + 30.0));
    let (p, _) = uv.locate(&turned, f64::from(spot[0] - 20.0), f64::from(spot[1])).unwrap();
    let (_, _, _, facing) = uv.uv_at(&turned, p[0], p[1]).unwrap();
    assert!(facing < 0.3, "{facing}");
}

/// A frame whose skin texture and `still` red marks stay put while the `moving` red marks ride a
/// face moved by `off`: what a tracking window sees where the side of a turning face meets the
/// neck. A mark is its face position and its strength (1: [`Mark::Red`]).
fn frame_over_still_ground(off: [f32; 2], moving: &[([f32; 2], f32)], still: &[([f32; 2], f32)]) -> Vec<[f32; 3]> {
    let mut f = frame([0.0, 0.0], &[]);
    for (i, c) in f.iter_mut().enumerate() {
        let (x, y) = ((i % W) as f32, (i / W) as f32);
        let marks = moving.iter().map(|&(p, s)| ([p[0] + off[0], p[1] + off[1]], s)).chain(still.iter().copied());
        for (p, s) in marks {
            let g = s * (-((x - p[0]).powi(2) + (y - p[1]).powi(2)) / (2.0 * 2.2 * 2.2)).exp();
            *c = [c[0] + 0.12 * g, c[1] - 0.09 * g, c[2] - 0.06 * g].map(|v| v.clamp(0.0, 1.0));
        }
    }
    f
}

/// The face stands for 6 frames, then moves right by three quarters of the sliding distance a frame.
fn slide(uv: &UvMap, i: usize) -> [f32; 2] {
    let v = (0.75 * f64::from(SLIDE) * uv.height()).round() as f32;
    [40.0 + v * i.saturating_sub(5) as f32, 50.0]
}

#[test]
fn a_track_left_behind_does_not_hold_the_spot_back() {
    let uv = map();
    let (spot, _) = cheeks(&uv);
    let n = 26;
    let records = (0..n).map(|i| Some(record(&uv, Some(mesh(&uv, slide(&uv, i), None))))).collect();
    let mut t = Tracker::new(ClipSpots { candidates: vec![red_at(spot)], records, uv: uv.clone(), size: [W, H] }, FPS);
    // The texture the track follows stays where it was: the track does not carry the motion.
    for i in 0..n {
        t.add(i, &frame_over_still_ground(slide(&uv, i), &[(spot, 1.0)], &[]), W, H);
    }
    let got = t.finish(0.0, 1.0 / FPS);
    for i in 0..n {
        let (p, o) = (got.spots[0].at(i).unwrap_or_else(|| panic!("frame {i} not placed")), slide(&uv, i));
        let d = (p[0] - spot[0] - o[0]).hypot(p[1] - spot[1] - o[1]);
        assert!(d < 1.5, "frame {i}: {d} px behind its mark");
    }
}

#[test]
fn a_mesh_coming_back_far_off_does_not_take_the_spot_from_its_track() {
    let uv = map();
    let (spot, _) = cheeks(&uv);
    let n = 34;
    let far = (2.0 * f64::from(SLIDE) * uv.height()) as f32;
    // No mesh in frames 10..20 (the face turned away); the first four it gets again are two sliding
    // distances off, as a mesh found on a face still half turned is.
    let records = (0..n)
        .map(|i| {
            let o = offset(i);
            let o = if (20..24).contains(&i) { [o[0] + far, o[1]] } else { o };
            Some(record(&uv, (!(10..20).contains(&i)).then(|| mesh(&uv, o, None))))
        })
        .collect();
    let clip = Clip { candidates: vec![red_at(spot)], records, marks: vec![(spot, Mark::Red)] };
    let (got, _, _) = track_clip(&uv, clip, None);
    for i in 0..n {
        let (_, d) = place(&got, 0, i, spot).unwrap_or_else(|| panic!("frame {i} not healed"));
        assert!(d < 1.5, "frame {i}: {d} px off");
    }
}

#[test]
fn a_track_on_a_stronger_mark_loses_to_the_mesh_out_of_its_reach() {
    let uv = map();
    let (spot, _) = cheeks(&uv);
    let n = 26;
    let records: Vec<Option<FrameRecord>> = (0..n).map(|i| Some(record(&uv, Some(mesh(&uv, slide(&uv, i), None))))).collect();
    let o = slide(&uv, 0);
    let mut t = Tracker::new(ClipSpots { candidates: vec![red_at(spot)], records, uv: uv.clone(), size: [W, H] }, FPS);
    // A faint mark that was found, and a strong one that stays where the faint one started (a
    // scratch on the neck the cheek turns away from): the track holds on to the strong one.
    let still = [([spot[0] + o[0], spot[1] + o[1]], 2.0)];
    for i in 0..n {
        t.add(i, &frame_over_still_ground(slide(&uv, i), &[(spot, 0.6)], &still), W, H);
    }
    let got = t.finish(0.0, 1.0 / FPS);
    for i in 0..n {
        let (p, o) = (got.spots[0].at(i).unwrap_or_else(|| panic!("frame {i} not placed")), slide(&uv, i));
        let d = (p[0] - spot[0] - o[0]).hypot(p[1] - spot[1] - o[1]);
        // Leaving, the strong mark is within the sliding distance for a frame and may win it; the
        // mesh's own correction then lets go of it over a few frames.
        let most = match i {
            0..6 | 12.. => 1.5,
            6 => f64::from(SLIDE) * uv.height(),
            _ => 3.0,
        };
        assert!(f64::from(d) < most, "frame {i}: {d} px from the mark");
    }
}

#[test]
fn choices_read_back_and_stay_bounded() {
    let off = ManualSpot { enabled: false, ..ManualSpot::new(600.0, 410.0, 4.0).unwrap() };
    let c = SpotChoices { manual: vec![ManualSpot::new(512.3, 400.06, 5.75).unwrap(), off], off: vec![[300.0, 200.5, 6.125]], heal: vec![[700.0, 100.0, 5.0]] };
    assert_eq!((c.manual[0].u, c.manual[0].v), (512.25, 400.0), "rounded to 1/8 UV px");
    assert_eq!(c.manual_text(), "512.25,400,5.75;600,410,4,off");
    assert_eq!(c.off_text(), "700,100,5,heal;300,200.5,6.125");
    assert_eq!(SpotChoices::decode(&c.manual_text(), &c.off_text()), c);
    assert_eq!(SpotChoices::decode("", ""), SpotChoices::default());
    // Unreadable entries are left out, the rest kept.
    let d = SpotChoices::decode("1,2;x,y,z;1,2,3,maybe;-5,1,1;1,1,0;NaN,1,1;1,1,1,off,more;3, 4 ,5;;1e30,1,1;7,7,1e9;9,9,2,heal", "1,2,3,off;4,5,6");
    assert_eq!(d.manual, vec![ManualSpot::new(3.0, 4.0, 5.0).unwrap()]);
    assert_eq!((d.off, d.heal), (vec![[4.0, 5.0, 6.0]], vec![]));
    // A place both kept and healed (a hand-edited project) is kept.
    let d = SpotChoices::decode("", "4,5,6,heal;5,5,6;90,90,4,heal");
    assert_eq!((d.off, d.heal), (vec![[5.0, 5.0, 6.0]], vec![[90.0, 90.0, 4.0]]));
    // A repeated entry is read once (it would never get tracks of its own); another radius at the
    // same place is another spot.
    let d = SpotChoices::decode("500,400,5;500,400,5;500.01,400,5,off;500,400,7", "4,5,6;4,5,6");
    assert_eq!(d.manual, vec![ManualSpot::new(500.0, 400.0, 5.0).unwrap(), ManualSpot::new(500.0, 400.0, 7.0).unwrap()]);
    assert_eq!(d.off, vec![[4.0, 5.0, 6.0]]);
    // Caps: from a project file, and from switching.
    let many = |k: usize| (0..k).map(|i| format!("{},{},3", i % 1000, i / 1000)).collect::<Vec<_>>().join(";");
    let d = SpotChoices::decode(&many(500), &many(500));
    assert_eq!((d.manual.len(), d.off.len()), (MAX_MANUAL, MAX_OFF));
    assert!(SpotChoices::decode(&"1,1,1;".repeat(5000), "").manual.is_empty(), "past the longest text");
    let mut d = SpotChoices::default();
    for i in 0..MAX_OFF + 5 {
        d.set_off([(i * 10) as f32, 0.0, 3.0], true);
    }
    assert_eq!((d.off.len(), d.off[0][0]), (MAX_OFF, 50.0), "the oldest forgotten");
    // The spots to heal take their room from the kept ones, and survive the round trip of a full
    // list (of places on the layout: a reader drops any other).
    let mut d = SpotChoices::default();
    for i in 0..MAX_OFF {
        d.set_off([(i % 50 * 10) as f32, (i / 50 * 10) as f32, 3.0], true);
    }
    for i in 0..MAX_HEAL + 3 {
        d.set_auto([(i * 10) as f32, 500.0, 3.0], true, true);
    }
    assert_eq!((d.off.len(), d.heal.len(), d.heal[0][0]), (MAX_OFF, MAX_HEAL, 30.0));
    let back = SpotChoices::decode("", &d.off_text());
    assert_eq!((back.heal.len(), back.off.len()), (MAX_HEAL, MAX_OFF - MAX_HEAL));
    assert_eq!(back.off.last(), d.off.last(), "the newest kept ones stay");
}

#[test]
fn a_switched_off_spot_stays_off_after_a_new_analysis() {
    let place = [Some([10.0, 10.0, 3.0, 1.0])];
    let spot = |index: usize, manual: bool, uv: [f32; 3]| HealSpot::from_dense(index, &place).on_face(manual, uv);
    let mut c = SpotChoices::default();
    let first = spot(3, false, [400.0, 300.0, 6.0]);
    assert!(c.enabled(&first));
    c.set_off(first.uv, true);
    c.set_off(first.uv, true);
    assert!(!c.enabled(&first) && c.off.len() == 1);
    // A new analysis finds the same mark a little elsewhere, under another index; a neighbour is not it.
    let again = spot(0, false, [403.0, 298.0, 5.0]);
    let other = spot(1, false, [412.0, 300.0, 6.0]);
    assert!(!c.enabled(&again) && c.enabled(&other));
    // A hand-made spot is never switched by the automatic list.
    let m = ManualSpot::new(400.0, 300.0, 6.0).unwrap();
    c.manual.push(m);
    let tracked = spot(0, true, m.uv());
    assert!(c.enabled(&tracked));
    let t = HealTracks {
        faces: Default::default(),
        start: 0.0,
        frame_duration: 0.04,
        size: [64, 64],
        frames: 1,
        spots: vec![tracked.clone(), again.clone(), other.clone()],
    };
    let listed = list_spots(Some(&t), &c);
    assert_eq!(
        listed.iter().map(|e| (e.manual, e.enabled, e.track)).collect::<Vec<_>>(),
        vec![(true, true, Some(0)), (false, false, Some(1)), (false, true, Some(2))]
    );
    // What the fit decided goes with each: healed, not fitted, left alone.
    let healed = HealSpot { fit: SpotFit::healed(0, vec![true], [0.0; 2], [0.0; 3], &[]), ..tracked.clone() };
    let lost = HealSpot { fit: Some(SpotFit::left_alone(LeftAlone::Lost)), ..other.clone() };
    let fitted = HealTracks { spots: vec![healed, again.clone(), lost], ..t.clone() };
    assert_eq!(
        list_spots(Some(&fitted), &c).iter().map(|e| (e.fitted, e.left, e.heals())).collect::<Vec<_>>(),
        vec![(true, None, true), (false, None, false), (true, Some(LeftAlone::Lost), false)]
    );
    assert!(c.untracked(Some(&t)).is_empty() && c.untracked(None) == vec![0]);
    // Tracks of that place at another radius are not that spot's.
    assert_eq!(c.manual_of(&spot(0, true, [400.0, 300.0, 9.0])), None);
    // Switched off by hand, then removed: neither heals its tracks.
    c.manual[0].enabled = false;
    assert!(!c.enabled(&tracked));
    c.manual.clear();
    assert!(!c.enabled(&tracked) && list_spots(Some(&t), &c).len() == 2);
    // On again: every remembered place of the mark is forgotten.
    c.set_off(again.uv, false);
    assert!(c.enabled(&first) && c.off.is_empty());
    // Through the encoding: the face places and kinds are kept.
    let back = HealTracks::decode(&t.encode()).unwrap();
    assert_eq!(back, t);
}

#[test]
fn choices_of_ordinary_spots_moles_and_hand_made_ones() {
    let place = [Some([10.0, 10.0, 3.0, 1.0])];
    let ordinary = HealSpot::from_dense(0, &place).on_face(false, [300.0, 300.0, 6.0]);
    let mole = HealSpot { keep: true, ..HealSpot::from_dense(1, &place).on_face(false, [500.0, 300.0, 6.0]) };
    let m = ManualSpot::new(400.0, 500.0, 6.0).unwrap();
    let hand = HealSpot::from_dense(0, &place).on_face(true, m.uv());
    let mut c = SpotChoices { manual: vec![m], ..SpotChoices::default() };
    // (healed, kept) of the ordinary spot, the mole and the hand-made one.
    let state = |c: &SpotChoices| [&ordinary, &mole, &hand].map(|s| (c.enabled(s), c.kept(s)));
    // By default an ordinary spot is healed, a mole kept, a hand-made one healed.
    assert_eq!(state(&c), [(true, false), (false, true), (true, false)]);
    // Asked for the other outcome (the automatic ones) and switched off (the hand-made one).
    c.set_auto(ordinary.uv, false, false);
    c.set_auto(mole.uv, true, true);
    c.manual[0].enabled = false;
    assert_eq!(state(&c), [(false, true), (true, false), (false, true)]);
    assert_eq!((c.off.len(), c.heal.len()), (1, 1));
    // The choice is the outcome, not a switch of the default: an analysis that judges the two
    // marks the other way round leaves the kept one kept and the healed one healed.
    let swapped = [HealSpot { keep: true, ..ordinary.clone() }, HealSpot { keep: false, ..mole.clone() }];
    assert_eq!(swapped.each_ref().map(|s| (c.enabled(s), c.kept(s))), [(false, true), (true, false)]);
    assert_eq!(SpotChoices::decode(&c.manual_text(), &c.off_text()), c);
    let t = HealTracks {
        faces: Default::default(),
        start: 0.0,
        frame_duration: 0.04,
        size: [64, 64],
        frames: 1,
        spots: vec![hand.clone(), ordinary.clone(), mole.clone()],
    };
    assert_eq!(
        list_spots(Some(&t), &c).iter().map(|e| (e.manual, e.mole, e.enabled)).collect::<Vec<_>>(),
        vec![(true, false, false), (false, false, false), (false, true, true)]
    );
    // Asked the other way: healing an ordinary spot needs no entry, keeping a mole is remembered
    // (a later analysis may take it for no mole), and no place is in both lists.
    c.set_auto(ordinary.uv, false, true);
    c.set_auto(mole.uv, true, false);
    assert_eq!((c.off.clone(), c.heal.len()), (vec![mole.uv], 0));
    assert_eq!(state(&c)[..2], [(true, false), (false, true)]);
    assert!(c.kept(&HealSpot { keep: false, ..mole.clone() }), "kept whatever a later analysis thinks");
    // A hand-made spot removed from the list is neither healed nor kept.
    c.manual.clear();
    assert_eq!(state(&c)[2], (false, false));
}

#[test]
fn a_clips_faces_survive_the_text() {
    use super::super::faces::{ClipFaces, Face, Scene};
    let f = |x: f32| Face { x, y: 300.0, h: 220.0 };
    let one = |i: usize| Scene { chosen: f(100.0 + i as f32), seen: i != 2, others: if i == 1 { vec![] } else { vec![f(900.0), f(1500.0 - i as f32)] } };
    let frames: Vec<_> = (0..300).map(|i| (i != 5).then(|| one(i))).collect();
    let t = HealTracks { faces: vec![ClipFaces { frames: frames.clone() }, ClipFaces { frames }], ..sample_tracks() };
    assert_eq!(HealTracks::decode(&t.encode()), Some(t.clone()));
    // Cut short: unreadable, not a clip without faces.
    let b = base64_decode(&t.encode()).unwrap();
    assert!(HealTracks::decode(&base64_encode(&b[..b.len() - 4])).is_none());
}
