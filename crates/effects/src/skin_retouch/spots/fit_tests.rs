//! Pass 3 on synthetic clips: a textured skin that moves, with a painted mark.

use super::fit::{FIT_MIN, RING, det, eased, stood};
use super::*;
use effectcraft_track::roto::rle::{base64_decode, base64_encode};

const SKIN: [f32; 3] = [0.78, 0.58, 0.48];
const W: usize = 200;
const H: usize = 200;
/// Skin plane cells (4 px each).
const RES: usize = 50;
/// The mark's place on the moving skin, and the radius the tracker gives it.
const MARK: [f32; 2] = [80.5, 70.5];
const R: f32 = 4.0;

fn hash(x: i64, y: i64) -> f32 {
    let mut v = (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (y as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
    v ^= v >> 31;
    v = v.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    v ^= v >> 29;
    (v % 20001) as f32 / 10000.0 - 1.0
}

/// Smooth skin-like texture (value noise on a 5 px lattice).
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

/// The skin moved by `off`, with a dark mark at `MARK` when `mark`.
fn frame(off: [f32; 2], mark: bool) -> Vec<[f32; 3]> {
    (0..W * H)
        .map(|i| {
            let (fx, fy) = ((i % W) as f32 - off[0], (i / W) as f32 - off[1]);
            let t = 0.012 * texture(fx, fy);
            let mut c = SKIN.map(|v| v + t);
            if mark {
                let (dx, dy) = (fx - MARK[0], fy - MARK[1]);
                let g = (-(dx * dx + dy * dy) / (2.0 * 2.0 * 2.0)).exp();
                c = c.map(|v| v - 0.12 * g);
            }
            c.map(|v| v.clamp(0.0, 1.0))
        })
        .collect()
}

fn offset(i: usize) -> [f32; 2] {
    [20.0 + 1.3 * i as f32, 25.0 + 0.6 * i as f32]
}

/// Where the mark is in frame `i`.
fn truth(i: usize) -> [f32; 2] {
    let o = offset(i);
    [MARK[0] + o[0], MARK[1] + o[1]]
}

/// A mesh that moves with the skin (a grid of 478 points).
fn mesh(off: [f32; 2]) -> Vec<[f32; 2]> {
    (0..478).map(|i| [(i % 22) as f32 * 7.0 + off[0], (i / 22) as f32 * 7.0 + off[1]]).collect()
}

/// A record; the skin plane calls everything right of `edge` (frame pixels) not skin.
fn record(off: [f32; 2], edge: Option<f32>) -> Option<FrameRecord> {
    let cell = W as f32 / RES as f32;
    let skin = (0..RES * RES).map(|i| if edge.is_some_and(|e| ((i % RES) as f32 + 0.5) * cell > e) { 0 } else { 255 }).collect();
    Some(FrameRecord { mesh: Some(mesh(off)), late: None, roi: [0, 0, W, H], face_h: 100.0, skin_res: RES, skin, cover: Vec::new() })
}

fn tracks(n: usize, place: impl Fn(usize) -> [f32; 2]) -> HealTracks {
    let places: Vec<Option<[f32; 4]>> = (0..n).map(|i| Some([place(i)[0], place(i)[1], R, 1.0])).collect();
    HealTracks {
        faces: Default::default(),
        start: 0.0,
        frame_duration: 1.0 / 30.0,
        size: [W as u32, H as u32],
        frames: n,
        spots: vec![HealSpot::from_dense(0, &places)],
    }
}

/// Both passes over a clip of `n` frames.
fn fit(t: &HealTracks, records: &[Option<FrameRecord>], mark: bool, ring: Option<usize>) -> (Vec<SpotFit>, Vec<FitFacts>) {
    let mut f = Fitter::new(t, records, [W, H]);
    if let Some(r) = ring {
        f = f.with_ring(r);
    }
    assert!(f.needs_frames());
    for pass in 0..Fitter::PASSES {
        for i in 0..t.frames {
            f.add(pass, i, &frame(offset(i), mark), W, H);
        }
    }
    assert!(f.peak_bytes() > 0 && f.peak_bytes() <= RING_BYTES_LIMIT);
    f.finish_facts()
}

const RING_BYTES_LIMIT: usize = 256 << 20;

/// The tracker off by a few pixels, back and forth.
fn wobbly(i: usize) -> [f32; 2] {
    let t = truth(i);
    [t[0] + 2.5 * (i as f32 * 0.7).sin(), t[1] - 2.0 * (i as f32 * 0.5).cos()]
}

#[test]
fn a_moving_mark_is_healed_in_every_frame_at_its_own_place() {
    let n = 24;
    let records: Vec<_> = (0..n).map(|i| record(offset(i), None)).collect();
    let (fits, facts) = fit(&tracks(n, wobbly), &records, true, None);
    let f = &fits[0];
    assert_eq!(f.left, None, "{:?}", facts[0]);
    assert_eq!(f.frames(), n);
    for i in 0..n {
        let p = f.at(i).unwrap_or_else(|| panic!("frame {i} not healed"));
        let t = truth(i);
        let d = (p[0] - t[0]).hypot(p[1] - t[1]);
        assert!(d < 1.0, "frame {i}: {d} px from the mark ({:?})", facts[0].score[i]);
        // The skin only moves: the local change is none.
        assert!((p[2] - 1.0).abs() < 0.01 && p[3].abs() < 0.01 && p[4].abs() < 0.01 && (p[5] - 1.0).abs() < 0.01 && p[6] > 0.99, "frame {i}: {p:?}");
    }
    assert!(f.shape.iter().filter(|v| **v).count() > 20 && f.shape.len() == (2 * usize::from(f.half) + 1).pow(2));
    assert!(f.skin[0] > 20.0 && f.skin[0] < 80.0, "{:?}", f.skin);
}

#[test]
fn a_mark_next_to_what_is_not_skin_is_left_alone_in_every_frame() {
    let n = 12;
    // Everything 6 px right of the mark is not skin, in every frame.
    let records: Vec<_> = (0..n).map(|i| record(offset(i), Some(truth(i)[0] + 6.0))).collect();
    let (fits, facts) = fit(&tracks(n, wobbly), &records, true, None);
    assert_eq!(fits[0], SpotFit::left_alone(LeftAlone::Edge), "{:?}", facts[0].clear);
    assert!(facts[0].amount.iter().all(|a| *a == 0.0));
    assert!(facts[0].clear.iter().filter(|c| **c < WHOLE).count() >= WHOLE_FRAMES);
}

#[test]
fn a_place_without_a_mark_is_left_alone() {
    let n = 8;
    let records: Vec<_> = (0..n).map(|i| record(offset(i), None)).collect();
    let (fits, facts) = fit(&tracks(n, truth), &records, false, None);
    assert_eq!(fits[0], SpotFit::left_alone(LeftAlone::NoMark));
    assert_eq!(facts[0].left, Some(LeftAlone::NoMark));
}

#[test]
fn a_track_that_walks_away_from_its_mark_is_lost() {
    let n = 24;
    let records: Vec<_> = (0..n).map(|i| record(offset(i), None)).collect();
    // The tracker slides off the mark by 1.6 px a frame: 37 px at the end, past the tether (22).
    let (fits, facts) = fit(&tracks(n, |i| [truth(i)[0] + 1.6 * i as f32, truth(i)[1]]), &records, true, None);
    assert_eq!(fits[0], SpotFit::left_alone(LeftAlone::Lost), "{:?}", facts[0]);
    assert!(facts[0].astray > facts[0].tether && facts[0].amount.iter().all(|a| *a == 0.0));
    // The fit stayed on the mark all along.
    let last = facts[0].place[n - 1].unwrap();
    assert!(((last[0] - f64::from(truth(n - 1)[0])).hypot(last[1] - f64::from(truth(n - 1)[1]))) < 1.5, "{last:?}");
}

#[test]
fn a_short_ring_and_a_frame_out_of_order_change_nothing() {
    let n = 16;
    let records: Vec<_> = (0..n).map(|i| record(offset(i), None)).collect();
    let t = tracks(n, wobbly);
    let full = fit(&t, &records, true, None);
    assert_eq!(full.0[0].left, None);
    assert_eq!(fit(&t, &records, true, Some(2)), full);
    // A frame again, or out of order, or of another size, is ignored.
    let mut f = Fitter::new(&t, &records, [W, H]);
    assert_eq!(f.ring_frames(), RING + 1);
    for pass in 0..Fitter::PASSES {
        for i in 0..n {
            f.add(pass, i, &frame(offset(i), true), W, H);
            if i == 5 {
                f.add(pass, 3, &frame(offset(9), true), W, H);
                f.add(pass, i, &frame(offset(9), true), W, H);
                f.add(pass, i + 1, &frame(offset(9), true), W + 1, H);
            }
        }
    }
    f.add(0, 2, &frame(offset(9), true), W, H);
    assert_eq!(f.finish_facts(), full);
}

#[test]
fn a_large_glossy_mark_gets_its_whole_hole_and_a_donor() {
    // A red dome 13 px wide each way with a highlight on its upper rim; a small mark stays ordinary.
    let n = 10;
    let small = [MARK[0] + 45.0, MARK[1] + 40.0];
    // `lips`: in the first frames the mark cannot be seen and something red lies there from it.
    let pic = |i: usize, lips: Option<[f32; 2]>| -> Vec<[f32; 3]> {
        let o = offset(i);
        let mut f = frame(o, false);
        for (j, c) in f.iter_mut().enumerate() {
            let (x, y) = ((j % W) as f32 - o[0], (j / W) as f32 - o[1]);
            if let Some(l) = lips.filter(|_| i < 3) {
                if (x - MARK[0] - l[0]).hypot(y - MARK[1] - l[1]) < 9.0 {
                    *c = [0.75, 0.3, 0.35];
                }
                continue;
            }
            let d = (x - MARK[0]).hypot(y - MARK[1]) / 13.0;
            let g = (1.0 - d.powi(4)).clamp(0.0, 1.0);
            let s = (-((x - MARK[0]).powi(2) + (y - MARK[1] + 12.0).powi(2)) / 12.0).exp();
            let t = (-((x - small[0]).powi(2) + (y - small[1]).powi(2)) / 8.0).exp();
            *c = [c[0] - 0.03 * g + 0.2 * s - 0.12 * t, c[1] - 0.14 * g + 0.33 * s - 0.12 * t, c[2] - 0.1 * g + 0.35 * s - 0.12 * t];
        }
        f
    };
    let records: Vec<_> = (0..n).map(|i| record(offset(i), None)).collect();
    let at = |p: [f32; 2], r: f32| (0..n).map(|i| Some([p[0] + offset(i)[0], p[1] + offset(i)[1], r, 1.0])).collect::<Vec<_>>();
    let t = HealTracks { spots: vec![HealSpot::from_dense(0, &at(MARK, 11.0)), HealSpot::from_dense(1, &at(small, 4.0))], ..tracks(n, truth) };
    let run = |lips: Option<[f32; 2]>| {
        let mut f = Fitter::new(&t, &records, [W, H]);
        for pass in 0..Fitter::PASSES {
            (0..n).for_each(|i| f.add(pass, i, &pic(i, lips), W, H));
        }
        f.finish()
    };
    let fits = run(None);
    let f = &fits[0];
    let wide = f.wide.expect("a large mark");
    assert!(wide.trust > 0.5 && wide.fine > 0.0, "{wide:?}");
    // The highlight is in the hole, the donor beside it.
    let (half, side) = (usize::from(f.half), 2 * usize::from(f.half) + 1);
    assert!(f.shape[(half - 12) * side + half] && f.shape[half * side + half]);
    let r = (f.shape.iter().filter(|v| **v).count() as f32 / std::f32::consts::PI).sqrt();
    assert!((13.0..22.0).contains(&r) && f.grain[0].hypot(f.grain[1]) > 2.0 * r, "r {r}, {:?}", f.grain);
    assert!(fits[1].left.is_none() && fits[1].wide.is_none());
    assert_eq!(run(None), fits);
    // Frames where the mark is not found have their say about the donor too.
    let other = &run(Some(f.grain))[0];
    assert!(other.wide.is_some());
    let apart = (other.grain[0] - f.grain[0]).hypot(other.grain[1] - f.grain[1]);
    assert!(apart > r, "{:?}, before {:?}", other.grain, f.grain);
}

/// A frame with a red dome 13 px wide each way at `at`.
fn dome(i: usize, at: [f32; 2]) -> Vec<[f32; 3]> {
    let mut f = frame(offset(i), false);
    for (j, c) in f.iter_mut().enumerate() {
        let d = ((j % W) as f32 - at[0]).hypot((j / W) as f32 - at[1]) / 13.0;
        let g = (1.0 - d.powi(4)).clamp(0.0, 1.0);
        *c = [c[0] - 0.03 * g, c[1] - 0.14 * g, c[2] - 0.1 * g];
    }
    f
}

/// Both passes over `n` frames of domes at `at`, which the tracker puts at `track`.
fn domes(records: &[Option<FrameRecord>], at: impl Fn(usize) -> [f32; 2], track: impl Fn(usize) -> [f32; 2]) -> (SpotFit, FitFacts) {
    let n = records.len();
    let places: Vec<_> = (0..n).map(|i| Some([track(i)[0], track(i)[1], 11.0, 1.0])).collect();
    let t = HealTracks { spots: vec![HealSpot::from_dense(0, &places)], ..tracks(n, &track) };
    let mut f = Fitter::new(&t, records, [W, H]);
    for pass in 0..Fitter::PASSES {
        (0..n).for_each(|i| f.add(pass, i, &dome(i, at(i)), W, H));
    }
    let (mut fits, mut facts) = f.finish_facts();
    (fits.remove(0), facts.remove(0))
}

#[test]
fn a_large_mark_is_healed_at_the_face_s_edge_and_not_next_to_hair() {
    // Next to the mark in frames 18..22: the background, or hair (which is no skin either).
    let n = 40;
    let run = |near: std::ops::Range<usize>, hair: bool| {
        let records: Vec<_> = (0..n)
            .map(|i| {
                let r = record(offset(i), near.contains(&i).then(|| truth(i)[0] + 16.0))?;
                let half = RES / 2;
                let cover = (0..half * half).map(|j| if hair { 255 - r.skin[j / half * 2 * RES + j % half * 2] } else { 0 }).collect();
                Some(FrameRecord { cover, ..r })
            })
            .collect();
        domes(&records, truth, truth)
    };
    let (fit, facts) = run(18..22, false);
    assert!(fit.wide.is_some() && facts.amount.iter().all(|a| *a == 1.0), "{facts:?}");
    let (fit, facts) = run(18..22, true);
    let a = &facts.amount;
    assert!(fit.wide.is_some() && fit.left.is_none(), "{facts:?}");
    // (never half healed where it is in plain sight)
    assert!((0..n).all(|i| a[i] == if (18..22).contains(&i) { 0.0 } else { 1.0 }), "{a:?}");
    // A mark that lives under hair is left alone.
    assert_eq!(run(4..n, true).0, SpotFit::left_alone(LeftAlone::Edge));
}

#[test]
fn a_large_mark_found_clearly_corrects_the_frames_before_it() {
    // In frames 12..20 the tracker sits 17 px off, on a shade that looks a little like the mark (narrower and
    // fainter); from frame 20 on it is back at the mark.
    let n = 36;
    let records: Vec<_> = (0..n).map(|i| record(offset(i), None)).collect();
    let off = |i: usize| if (12..20).contains(&i) { 17.0 } else { 0.0 };
    let track = |i: usize| [truth(i)[0] + off(i), truth(i)[1]];
    let places: Vec<_> = (0..n).map(|i| Some([track(i)[0], track(i)[1], 11.0, if off(i) > 0.0 { 0.9 } else { 1.0 }])).collect();
    let t = HealTracks { spots: vec![HealSpot::from_dense(0, &places)], ..tracks(n, track) };
    let pic = |i: usize| {
        let mut f = dome(i, truth(i));
        if (12..20).contains(&i) {
            let shade = track(i);
            for (j, c) in f.iter_mut().enumerate() {
                let (x, y) = ((j % W) as f32 - shade[0], (j / W) as f32 - shade[1]);
                let g = (1.0 - ((x / 6.0).hypot(y / 13.0)).powi(4)).clamp(0.0, 1.0);
                *c = [c[0] - 0.02 * g, c[1] - 0.08 * g, c[2] - 0.06 * g];
            }
        }
        f
    };
    let mut f = Fitter::new(&t, &records, [W, H]);
    for pass in 0..Fitter::PASSES {
        (0..n).for_each(|i| f.add(pass, i, &pic(i), W, H));
    }
    let facts = f.finish_facts().1.remove(0);
    let astray = |i: usize| facts.place[i].map_or(99.0, |p| (p[0] - f64::from(truth(i)[0])).hypot(p[1] - f64::from(truth(i)[1])));
    assert!((0..n).all(|i| astray(i) < 3.0), "{:?} {:?}", (0..n).map(astray).collect::<Vec<_>>(), facts.score);
}

#[test]
fn a_large_mark_is_found_where_its_track_jumps_away() {
    // The mesh slides over the skin in a fast turn: in frames 20..26 the track is 40 px off, and never comes near.
    let n = 40;
    let records: Vec<_> = (0..n).map(|i| record(offset(i), None)).collect();
    let track = |i: usize| [truth(i)[0], truth(i)[1] + if (20..26).contains(&i) { 40.0 } else { 0.0 }];
    let (fit, facts) = domes(&records, truth, track);
    assert!(fit.left.is_none() && facts.amount.iter().all(|a| *a == 1.0), "{facts:?}");
    let astray = |i: usize| facts.place[i].map_or(99.0, |p| (p[0] - f64::from(truth(i)[0])).hypot(p[1] - f64::from(truth(i)[1])));
    assert!((0..n).all(|i| astray(i) < 2.0), "{:?} {:?}", (0..n).map(astray).collect::<Vec<_>>(), facts.score);
}

#[test]
fn another_mark_followed_by_mistake_is_let_go() {
    // Until frame 14 the mark is hidden, and its track starts on a flatter mark 34 px off, which stays in sight.
    let n = 40;
    let records: Vec<_> = (0..n).map(|i| record(offset(i), None)).collect();
    let other = |i: usize| [truth(i)[0] + 34.0, truth(i)[1]];
    let track = |i: usize| if i < 10 { other(i) } else { truth(i) };
    let places: Vec<_> = (0..n).map(|i| Some([track(i)[0], track(i)[1], 11.0, 1.0])).collect();
    let t = HealTracks { spots: vec![HealSpot::from_dense(0, &places)], ..tracks(n, track) };
    let pic = |i: usize| {
        let mut f = if i < 14 { frame(offset(i), false) } else { dome(i, truth(i)) };
        for (j, c) in f.iter_mut().enumerate() {
            let (x, y) = ((j % W) as f32 - other(i)[0], (j / W) as f32 - other(i)[1]);
            let g = (1.0 - (x / 7.0).hypot(y / 14.0).powi(4)).clamp(0.0, 1.0);
            *c = [c[0] - 0.02 * g, c[1] - 0.08 * g, c[2] - 0.06 * g];
        }
        f
    };
    let mut f = Fitter::new(&t, &records, [W, H]);
    for pass in 0..Fitter::PASSES {
        (0..n).for_each(|i| f.add(pass, i, &pic(i), W, H));
    }
    let facts = f.finish_facts().1.remove(0);
    let astray = |i: usize| facts.place[i].map_or(99.0, |p| (p[0] - f64::from(truth(i)[0])).hypot(p[1] - f64::from(truth(i)[1])));
    let seen: Vec<_> = (14..n).map(|i| (astray(i), facts.amount[i])).collect();
    assert!(seen.iter().all(|(d, a)| *d < 2.0 && *a == 1.0), "{seen:?} {:?}", facts.score);
}

#[test]
fn a_large_mark_whose_picture_changes_is_covered_by_its_redness() {
    // In frames 16..24 the dome is a flat stripe 9 px up from its place, with no look of the mark in it.
    // Few frames may fit the ring, as on a large picture.
    for ring in [RING + 1, 4] {
        let facts = turned_away(40, ring, |y| y / 6.0);
        let off = |i: usize| facts.place[i].map_or(99.0, |p| (p[1] - f64::from(truth(i)[1] - 9.0)).abs());
        let far: Vec<_> = (16..24).map(off).collect();
        assert!(far[1..7].iter().all(|d| *d < 3.0) && facts.amount.iter().all(|a| *a == 1.0), "{ring} {far:?} {facts:?}");
    }
}

#[test]
fn a_large_mark_stays_healed_when_the_clip_ends_in_a_turn() {
    // The same, but two red stripes, even less like the mark, until the last frame.
    let facts = turned_away(24, RING + 1, |y| (y.abs() - 7.0) / 3.0);
    assert!(facts.score[17..].iter().any(|s| *s < FIT_MIN), "{:?}", facts.score);
    assert!(facts.amount.iter().all(|a| *a == 1.0), "{facts:?}");
}

/// A dome that in frames 16..24 is something red 9 px up from its place: how far from the middle of it a height is.
fn turned_away(n: usize, ring: usize, height: impl Fn(f32) -> f32) -> FitFacts {
    let records: Vec<_> = (0..n).map(|i| record(offset(i), None)).collect();
    let places: Vec<_> = (0..n).map(|i| Some([truth(i)[0], truth(i)[1], 11.0, 1.0])).collect();
    let t = HealTracks { spots: vec![HealSpot::from_dense(0, &places)], ..tracks(n, truth) };
    let turned = |i: usize| (16..24).contains(&i);
    let at = |i: usize| [truth(i)[0], truth(i)[1] - 9.0];
    let pic = |i: usize| {
        if !turned(i) {
            return dome(i, truth(i));
        }
        let mut f = frame(offset(i), false);
        for (j, c) in f.iter_mut().enumerate() {
            let (x, y) = ((j % W) as f32 - at(i)[0], (j / W) as f32 - at(i)[1]);
            let g = (1.0 - ((x / 15.0).hypot(height(y))).powi(4)).clamp(0.0, 1.0);
            *c = [c[0] - 0.03 * g, c[1] - 0.14 * g, c[2] - 0.1 * g];
        }
        f
    };
    let mut f = Fitter::new(&t, &records, [W, H]).with_ring(ring);
    for pass in 0..Fitter::PASSES {
        (0..n).for_each(|i| f.add(pass, i, &pic(i), W, H));
    }
    f.finish_facts().1.remove(0)
}

#[test]
fn a_large_mark_stays_healed_through_a_dip_of_its_alpha_only() {
    let n = 40;
    let records: Vec<_> = (0..n).map(|i| record(offset(i), None)).collect();
    // Hardly seen in frames 0..6, 18..24 (the depth of a turn) and next to 32..36, where it is hidden.
    let alpha = |i: usize| match i {
        0..6 | 18..24 | 30..32 | 36..38 => 0.05,
        32..36 => 0.0,
        _ => 1.0,
    };
    let places: Vec<_> = (0..n).map(|i| Some([truth(i)[0], truth(i)[1], 11.0, alpha(i)])).collect();
    let t = HealTracks { spots: vec![HealSpot::from_dense(0, &places)], ..tracks(n, truth) };
    let mut f = Fitter::new(&t, &records, [W, H]);
    for pass in 0..Fitter::PASSES {
        (0..n).for_each(|i| f.add(pass, i, &dome(i, truth(i)), W, H));
    }
    let a = f.finish_facts().1.remove(0).amount;
    assert!((9..27).all(|i| a[i] == 1.0), "{a:?}");
    assert!((0..6).chain(30..38).all(|i| a[i] == 0.0), "{a:?}");
}

#[test]
fn before_a_large_mark_is_seen_its_patch_works_at_the_contour_only() {
    // The place is covered by something like skin until frame 14; the tracker has it all the time.
    let n = 40;
    let run = |back: bool| {
        let records: Vec<_> = (0..n).map(|i| record(offset(i), (back && i < 14).then(|| truth(i)[0] + 16.0))).collect();
        let places: Vec<_> = (0..n).map(|i| Some([truth(i)[0], truth(i)[1], 11.0, 1.0])).collect();
        let t = HealTracks { spots: vec![HealSpot::from_dense(0, &places)], ..tracks(n, truth) };
        let mut f = Fitter::new(&t, &records, [W, H]);
        for pass in 0..Fitter::PASSES {
            (0..n).for_each(|i| f.add(pass, i, &if i < 14 { frame(offset(i), false) } else { dome(i, truth(i)) }, W, H));
        }
        f.finish_facts().1.remove(0).amount
    };
    let a = run(false);
    assert!((0..12).all(|i| a[i] == 0.0) && (17..n).all(|i| a[i] == 1.0), "{a:?}");
    let a = run(true);
    assert!(a.iter().all(|a| *a == 1.0), "{a:?}");
}

#[test]
fn an_edge_takes_the_amount_away_slowly() {
    // Not healed where the place is not seen, a third of it more in each frame from there; at half the way
    // to the hair half, a sixth more in each frame.
    let (amount, clear) = ([1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0], [99.0, 99.0, 15.0, 99.0, 99.0, 99.0, 99.0, 99.0]);
    let a = eased(&amount, &clear, &[false; 8]).unwrap();
    let want = [5.0 / 6.0, 2.0 / 3.0, 1.0 / 3.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0];
    assert!(a.iter().zip(want).all(|(a, w)| (a - w).abs() < 1e-5), "{a:?}");
    // Whole where the mark is in plain sight, but never where hair is as near as that.
    let a = eased(&amount, &clear, &[true, true, true, true, false, true, true, true]).unwrap();
    let want = [1.0, 1.0, 0.5, 0.0, 2.0 / 3.0, 1.0, 1.0, 1.0];
    assert!(a.iter().zip(want).all(|(a, w)| (a - w).abs() < 1e-5), "{a:?}");
    assert_eq!(eased(&[1.0; 5], &[WHOLE; 5], &[true; 5]), None);
    // A strand that flickers past every tenth frame does not leave the mark there in the others.
    let clear: Vec<f32> = (0..40).map(|k| if k % 10 == 5 { 0.0 } else { 99.0 }).collect();
    let a = eased(&[1.0; 40], &clear, &[true; 40]).unwrap();
    assert!((0..40).all(|k| a[k] == if k % 10 == 5 { 0.0 } else { 1.0 }), "{a:?}");
    // One that moves there all the time does: the patch would blink.
    let clear: Vec<f32> = (0..40).map(|k| if k % 4 < 2 { 0.0 } else { 99.0 }).collect();
    assert_eq!(eased(&[1.0; 40], &clear, &[true; 40]), None);
    assert_eq!(eased(&[], &[], &[]), Some(vec![]));
}

#[test]
fn a_patch_is_squeezed_to_a_half_at_most() {
    let near = |a: [[f64; 2]; 2], b: [[f64; 2]; 2]| (0..4).all(|i| (a[i / 2][i % 2] - b[i / 2][i % 2]).abs() < 1e-9);
    assert!(near(stood(&[[0.1, 0.0], [0.0, 0.9]], 0.5), [[0.45, 0.0], [0.0, 0.9]]));
    assert!(near(stood(&[[0.8, 0.1], [-0.1, 0.9]], 0.5), [[0.8, 0.1], [-0.1, 0.9]]));
    // Turned, and mirrored: the long axis stays, and the side it is seen from.
    let m = [[0.06, -0.72], [0.08, 0.54]];
    let s = stood(&m, 0.5);
    assert!((det(&s) - 0.5 * 0.9 * 0.9).abs() < 1e-9 && (s[0][1] / s[1][1] + 4.0 / 3.0).abs() < 1e-9, "{s:?}");
    assert!(det(&stood(&[[-0.1, 0.0], [0.0, 0.9]], 0.5)) < 0.0);
    assert!(near(stood(&[[0.0; 2]; 2], 0.5), [[0.0; 2]; 2]));
}

#[test]
fn nothing_to_fit_needs_no_frames() {
    let records: Vec<_> = (0..4).map(|i| record(offset(i), None)).collect();
    // Half seen only: no candidate for the reference frame.
    let places: Vec<Option<[f32; 4]>> = (0..4).map(|i| Some([truth(i)[0], truth(i)[1], R, 0.5])).collect();
    let t = HealTracks { spots: vec![HealSpot::from_dense(0, &places)], ..tracks(4, truth) };
    let f = Fitter::new(&t, &records, [W, H]);
    assert!(!f.needs_frames());
    assert_eq!(f.finish(), vec![SpotFit::left_alone(LeftAlone::NoMark)]);
    let empty = HealTracks { spots: vec![], ..t };
    assert!(Fitter::new(&empty, &records, [W, H]).finish().is_empty());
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
fn fits_round_trip_and_bad_ones_are_rejected() {
    let n = 40;
    let places: Vec<Option<[f32; 7]>> = (0..n)
        .map(|i| {
            let t = i as f32;
            (i % 13 != 4).then_some([300.0 + 0.7 * t, 500.0 - 0.3 * t, 1.0 + 0.01 * t.sin(), 0.02 * t.cos(), -0.01, 0.98, (0.2 + 0.02 * t).min(1.0)])
        })
        .collect();
    let shape: Vec<bool> = (0..81).map(|i| (i % 9 + i / 9) % 3 != 0).collect();
    let healed = SpotFit::healed(4, shape.clone(), [12.34, -7.0], [41.3, 140.6, 151.2], &places).unwrap();
    assert_eq!(healed.frames(), places.iter().flatten().count());
    // Stored at 1/8 px, 1/1024 and 1/255.
    let (p, q) = (places[1].unwrap(), healed.at(1).unwrap());
    for (k, tol) in [(0, 1.0 / 16.0), (1, 1.0 / 16.0), (2, 1.0 / 2048.0), (3, 1.0 / 2048.0), (6, 1.0 / 510.0)] {
        assert!((p[k] - q[k]).abs() <= tol + 1e-6, "{k}: {} {}", p[k], q[k]);
    }
    assert!(SpotFit::healed(4, vec![true; 80], [0.0; 2], [0.0; 3], &places).is_none());
    assert!(SpotFit::healed(MAX_HALF + 1, vec![true; (2 * MAX_HALF + 3).pow(2)], [0.0; 2], [0.0; 3], &places).is_none());
    let row = |k: usize| -> Vec<Option<[f32; 4]>> { (0..n).map(|i| Some([10.0 + i as f32, 20.0 + k as f32, 3.0, 1.0])).collect() };
    let spot = |k: usize, fit: Option<SpotFit>| HealSpot { fit, ..HealSpot::from_dense(k, &row(k)) };
    let t = HealTracks {
        faces: Default::default(),
        start: 0.5,
        frame_duration: 0.04,
        size: [1080, 1920],
        frames: n,
        spots: vec![
            spot(0, Some(healed.clone())),
            spot(1, Some(SpotFit::left_alone(LeftAlone::Edge))),
            spot(2, None),
            spot(3, Some(SpotFit::left_alone(LeftAlone::Lost))),
            spot(4, Some(healed.clone().widened(Some(Wide { calm: 3.21, fine: 1.07, trust: 0.63 })))),
        ],
    };
    let kept = t.spots[4].fit.as_ref().unwrap().wide.unwrap();
    assert!((kept.calm - 3.21).abs() < 0.01 && (kept.fine - 1.07).abs() < 0.01 && (kept.trust - 0.63).abs() < 0.01);
    assert!(healed.clone().widened(Some(Wide { calm: f32::NAN, fine: 1.0, trust: 1.0 })).wide.is_none());
    assert!(SpotFit::left_alone(LeftAlone::Edge).widened(Some(kept)).wide.is_none());
    let text = t.encode();
    assert_eq!(HealTracks::decode(&text), Some(t.clone()));
    assert_eq!(t.fit_at(0, 1), healed.at(1));
    assert!(t.fit_at(0, 4).is_none() && t.fit_at(1, 1).is_none() && t.fit_at(2, 1).is_none() && t.fit_at(9, 1).is_none());
    let bytes = base64_decode(&text).unwrap();
    for cut in [5, bytes.len() / 3, bytes.len() / 2, bytes.len() - 2, bytes.len() - 1] {
        assert!(HealTracks::decode(&base64_encode(&bytes[..cut])).is_none(), "cut at {cut}");
    }
    // One spot without places and a fit read from a hand-made payload.
    let payload = |version: u8, fit: &[u64], tail: &[u8]| {
        let mut b = b"SRH".to_vec();
        b.push(version);
        for v in [16u64, 16, 10] {
            put_var(&mut b, v);
        }
        b.extend_from_slice(&0f64.to_le_bytes());
        b.extend_from_slice(&0.04f64.to_le_bytes());
        // One spot: index, flags, u, v, r, no runs.
        for v in [1u64, 0, 0, 80, 80, 8, 0] {
            put_var(&mut b, v);
        }
        for v in fit {
            put_var(&mut b, *v);
        }
        b.extend_from_slice(tail);
        base64_encode(&b)
    };
    // Healed, half 0 (one pixel, set), grain, skin, no large mark, one run of one place.
    let place = [1u64, 0, 2048, 0, 0, 2048];
    let mut ok = vec![1u64, 0];
    let ok_tail = |amount: u64| -> Vec<u8> {
        let mut t = vec![1u8];
        for v in [0u64, 0, 8, 8, 8, 0, 1, 2, 1] {
            put_var(&mut t, v);
        }
        for v in place {
            put_var(&mut t, v);
        }
        put_var(&mut t, amount);
        t
    };
    let got = HealTracks::decode(&payload(5, &ok, &ok_tail(255))).unwrap();
    let f = got.spots[0].fit.clone().unwrap();
    assert_eq!((f.half, f.shape.clone(), f.frames()), (0, vec![true], 1));
    assert_eq!(f.at(2), Some([-0.125, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0]));
    // Amount out of range, a run past the clip, a half past the limit, an unknown tag, version 4.
    assert!(HealTracks::decode(&payload(5, &ok, &ok_tail(0))).is_none() && HealTracks::decode(&payload(5, &ok, &ok_tail(256))).is_none());
    let mut past = ok_tail(255);
    past[8] = 10;
    assert!(HealTracks::decode(&payload(5, &ok, &past)).is_none());
    // The largest varint is i64::MIN once unzigzagged, whose `abs` overflows: as a grain value and
    // as a place it is refused, not a panic.
    let wild_tail = |at: usize| -> Vec<u8> {
        let mut t = vec![1u8];
        for (i, v) in [0u64, 0, 8, 8, 8, 0, 1, 2, 1].into_iter().chain(place).enumerate() {
            put_var(&mut t, if i == at { u64::MAX } else { v });
        }
        put_var(&mut t, 255);
        t
    };
    assert!(HealTracks::decode(&payload(5, &ok, &wild_tail(0))).is_none() && HealTracks::decode(&payload(5, &ok, &wild_tail(9))).is_none());
    assert!(HealTracks::decode(&payload(5, &ok, &wild_tail(11))).is_none() && HealTracks::decode(&payload(5, &ok, &wild_tail(99))).is_some());
    ok[1] = MAX_HALF as u64 + 1;
    assert!(HealTracks::decode(&payload(5, &ok, &vec![0u8; 40000])).is_none());
    assert!(HealTracks::decode(&payload(5, &[7], &[])).is_none());
    assert!(HealTracks::decode(&payload(5, &[0], &[])).is_some() && HealTracks::decode(&payload(4, &[0], &[])).is_none());
    // A large mark's limits: read, past the limit, a tag of neither.
    let limits = |tag: u64, calm: u64| -> Vec<u8> {
        let mut t = vec![1u8];
        for v in [0u64, 0, 8, 8, 8, tag, calm, 64, 255, 1, 2, 1].into_iter().chain(place).chain([255]) {
            put_var(&mut t, v);
        }
        t
    };
    ok[1] = 0;
    let wide = HealTracks::decode(&payload(5, &ok, &limits(1, 128))).unwrap().spots[0].fit.clone().unwrap().wide;
    assert_eq!(wide, Some(Wide { calm: 2.0, fine: 1.0, trust: 1.0 }));
    assert!(HealTracks::decode(&payload(5, &ok, &limits(1, 65 * 64))).is_none() && HealTracks::decode(&payload(5, &ok, &limits(1, u64::MAX))).is_none());
    assert!(HealTracks::decode(&payload(5, &ok, &limits(2, 128))).is_none());
    // Left alone stores nothing else.
    assert_eq!(HealTracks::decode(&payload(5, &[4], &[])).unwrap().spots[0].fit, Some(SpotFit::left_alone(LeftAlone::Edge)));
    assert!(HealTracks::decode(&payload(5, &[4], &[0])).is_none());
}
