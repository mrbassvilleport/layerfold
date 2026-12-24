//! Pass 3 on synthetic clips: a textured skin that moves, with a painted mark.

use super::fit::RING;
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
    Some(FrameRecord { mesh: Some(mesh(off)), late: None, roi: [0, 0, W, H], face_h: 100.0, skin_res: RES, skin })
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
        ],
    };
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
    // Healed, half 0 (one pixel, set), grain, skin, one run of one place.
    let place = [1u64, 0, 2048, 0, 0, 2048];
    let mut ok = vec![1u64, 0];
    let ok_tail = |amount: u64| -> Vec<u8> {
        let mut t = vec![1u8];
        for v in [0u64, 0, 8, 8, 8, 1, 2, 1] {
            put_var(&mut t, v);
        }
        for v in place {
            put_var(&mut t, v);
        }
        put_var(&mut t, amount);
        t
    };
    let got = HealTracks::decode(&payload(4, &ok, &ok_tail(255))).unwrap();
    let f = got.spots[0].fit.clone().unwrap();
    assert_eq!((f.half, f.shape.clone(), f.frames()), (0, vec![true], 1));
    assert_eq!(f.at(2), Some([-0.125, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0]));
    // Amount out of range, a run past the clip, a half past the limit, an unknown tag, version 3.
    assert!(HealTracks::decode(&payload(4, &ok, &ok_tail(0))).is_none() && HealTracks::decode(&payload(4, &ok, &ok_tail(256))).is_none());
    let mut past = ok_tail(255);
    past[7] = 10;
    assert!(HealTracks::decode(&payload(4, &ok, &past)).is_none());
    // The largest varint is i64::MIN once unzigzagged, whose `abs` overflows: as a grain value and
    // as a place it is refused, not a panic.
    let wild_tail = |at: usize| -> Vec<u8> {
        let mut t = vec![1u8];
        for (i, v) in [0u64, 0, 8, 8, 8, 1, 2, 1].into_iter().chain(place).enumerate() {
            put_var(&mut t, if i == at { u64::MAX } else { v });
        }
        put_var(&mut t, 255);
        t
    };
    assert!(HealTracks::decode(&payload(4, &ok, &wild_tail(0))).is_none() && HealTracks::decode(&payload(4, &ok, &wild_tail(8))).is_none());
    assert!(HealTracks::decode(&payload(4, &ok, &wild_tail(10))).is_none() && HealTracks::decode(&payload(4, &ok, &wild_tail(99))).is_some());
    ok[1] = MAX_HALF as u64 + 1;
    assert!(HealTracks::decode(&payload(4, &ok, &vec![0u8; 40000])).is_none());
    assert!(HealTracks::decode(&payload(4, &[7], &[])).is_none());
    assert!(HealTracks::decode(&payload(4, &[0], &[])).is_some() && HealTracks::decode(&payload(3, &[0], &[])).is_none());
    // Left alone stores nothing else.
    assert_eq!(HealTracks::decode(&payload(4, &[4], &[])).unwrap().spots[0].fit, Some(SpotFit::left_alone(LeftAlone::Edge)));
    assert!(HealTracks::decode(&payload(4, &[4], &[0])).is_none());
}
