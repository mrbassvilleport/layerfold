//! Spots made by hand on synthetic clips: the clicked place is healed whatever is there, and
//! followed by the picture where the mesh is off, missing or not vouched for.

use super::track_tests::{H, Mark, W, cheeks, frame, map, mesh, offset, record};
use super::*;
use effectcraft_raster::Image;

const N: usize = 40;
const CLICKED: usize = 20;

fn image(rgb: &[[f32; 3]]) -> Image {
    let mut img = Image::new(W as u32, H as u32);
    for (d, c) in img.data.iter_mut().zip(rgb) {
        *d = [c[0], c[1], c[2], 1.0];
    }
    img
}

/// A click at face position `p` of the clicked frame, `r` UV pixels wide.
fn click(uv: &UvMap, p: [f32; 2], r: f32) -> HandMark {
    let o = offset(CLICKED);
    let at = [f64::from(p[0] + o[0]) - 0.5, f64::from(p[1] + o[1]) - 0.5];
    let ([u, v], ..) = uv.uv_at(&mesh(uv, o, None), at[0], at[1]).unwrap();
    HandMark { index: 0, spot: ManualSpot::new(u as f32, v as f32, r).unwrap(), click: Some((CLICKED, at)) }
}

fn follow(uv: &UvMap, records: &[Option<FrameRecord>], mark: HandMark, pic: impl Fn(usize) -> Vec<[f32; 3]>) -> HealSpot {
    let mut f = HandFitter::new(records, uv, [W, H], &[mark]);
    for k in f.anchors() {
        f.anchor(k, &image(&pic(k)), false, [0.0; 2]);
    }
    for pass in 0..f.passes() {
        for k in 0..records.len() {
            f.add(pass, k, &image(&pic(k)), false);
        }
        f.end_pass(pass);
    }
    f.finish().remove(0)
}

/// How far off the healed place is in frame `k`, and the amount there.
fn off(s: &HealSpot, k: usize, p: [f32; 2]) -> Option<(f32, f32)> {
    let q = s.at(k)?;
    let o = offset(k);
    // (the frames are drawn with pixel centres on whole numbers)
    Some(((q[0] - p[0] - o[0]).hypot(q[1] - p[1] - o[1]), q[3]))
}

/// Every frame healed fully, within `most` pixels of the mark.
fn holds(s: &HealSpot, p: [f32; 2], most: f32) {
    assert!(s.heals(), "{:?}", s.fit.as_ref().map(|f| f.left));
    for k in 0..N {
        let (d, a) = off(s, k, p).unwrap_or_else(|| panic!("frame {k} not healed"));
        assert!(d < most && a > 0.99, "frame {k}: {d} px off, amount {a}");
    }
}

#[test]
fn a_clicked_mark_is_followed_over_a_mesh_that_slides_and_goes() {
    let uv = map();
    let (spot, _) = cheeks(&uv);
    // The mesh slides over the skin by up to 6 px, and is missing in 6 frames.
    let slide = |k: usize| {
        let (o, a) = (offset(k), (k as f32 - CLICKED as f32) * 0.35);
        [o[0] + 6.0 * a.sin(), o[1] - 5.0 * (0.7 * a).sin()]
    };
    let records: Vec<_> = (0..N).map(|k| Some(record(&uv, (!(26..32).contains(&k)).then(|| mesh(&uv, slide(k), None))))).collect();
    for m in [Mark::Dark, Mark::Red, Mark::Hard] {
        holds(&follow(&uv, &records, click(&uv, spot, 5.0), |k| frame(offset(k), &[(spot, m)])), spot, 1.2);
    }
}

#[test]
fn a_strand_of_hair_does_not_move_the_patch_to_the_next_mark() {
    let uv = map();
    let (spot, _) = cheeks(&uv);
    let next = [spot[0] + 13.0, spot[1] + 3.0];
    let records: Vec<_> = (0..N).map(|k| Some(record(&uv, Some(mesh(&uv, offset(k), None))))).collect();
    // A bright strand sweeps over both marks in frames 25..31.
    let pic = |k: usize| {
        let mut f = frame(offset(k), &[(spot, Mark::Dark), (next, Mark::Dark)]);
        if (25..31).contains(&k) {
            let x0 = spot[0] + offset(k)[0] - 12.0 + 5.0 * (k as f32 - 25.0);
            for (i, c) in f.iter_mut().enumerate() {
                if ((i % W) as f32 - x0).abs() < 5.0 {
                    *c = [0.95, 0.9, 0.7];
                }
            }
        }
        f
    };
    holds(&follow(&uv, &records, click(&uv, spot, 5.0), pic), spot, 1.5);
}

#[test]
fn plain_skin_is_healed_where_it_was_clicked() {
    let uv = map();
    let (spot, other) = cheeks(&uv);
    let records: Vec<_> = (0..N).map(|k| Some(record(&uv, Some(mesh(&uv, offset(k), None))))).collect();
    // The only mark of the face is somewhere else.
    let s = follow(&uv, &records, click(&uv, spot, 5.0), |k| frame(offset(k), &[(other, Mark::Dark)]));
    holds(&s, spot, 1.5);
    let shape = s.fit.unwrap().shape.iter().filter(|v| **v).count();
    assert!((40..200).contains(&shape), "a disc about as wide as the spot: {shape} px");
}

#[test]
fn a_large_mark_is_covered_with_its_rim() {
    let uv = map();
    let (spot, _) = cheeks(&uv);
    let records: Vec<_> = (0..N).map(|k| Some(record(&uv, Some(mesh(&uv, offset(k), None))))).collect();
    // A red core 11 px wide each way and a faint rim out to 15 px; the click's own circle holds neither.
    let pic = |k: usize| {
        let mut f = frame(offset(k), &[]);
        for (i, c) in f.iter_mut().enumerate() {
            let d = ((i % W) as f32 - offset(k)[0] - spot[0]).hypot((i / W) as f32 - offset(k)[1] - spot[1]);
            let g = 0.12 * ((13.0 - d) / 4.0).clamp(0.0, 1.0) + 0.025 * ((16.0 - d) / 2.0).clamp(0.0, 1.0);
            // (the skin of these clips is rough: a faint rim would drown in it)
            *c = [0.78 + 0.2 * (c[0] - 0.78), 0.58 + 0.2 * (c[1] - 0.58) - g, 0.48 + 0.2 * (c[2] - 0.48) - 0.7 * g];
        }
        f
    };
    for click_r in [6.5, 8.0, 10.0] {
        let s = follow(&uv, &records, click(&uv, spot, click_r), pic);
        holds(&s, spot, 1.5);
        // Its circle is the mark's, whatever the click's is.
        assert!((14.0..17.0).contains(&s.at(CLICKED).unwrap()[2]), "{:?}", s.at(CLICKED));
        let f = s.fit.unwrap();
        let r = (f.shape.iter().filter(|v| **v).count() as f32 / std::f32::consts::PI).sqrt();
        assert!(f.wide.is_some() && (19.0..24.0).contains(&r), "click {click_r}: the hole's radius: {r}");
    }
    // At the face's contour the plane calls the place no skin: the patch stays, but not under hair.
    let there = |hair: bool| {
        let at = |k: usize| (20..30).contains(&k);
        let of = |k: usize| FrameRecord {
            skin: vec![if at(k) { 0 } else { 255 }; 256],
            cover: vec![if hair && at(k) { 255 } else { 0 }; 64],
            ..record(&uv, Some(mesh(&uv, offset(k), None)))
        };
        let s = follow(&uv, &(0..N).map(|k| Some(of(k))).collect::<Vec<_>>(), click(&uv, spot, 8.0), pic);
        (0..N).map(|k| s.at(k).map_or(0.0, |p| p[3])).collect::<Vec<_>>()
    };
    assert!(there(false).iter().all(|a| *a > 0.99));
    assert!(there(true)[23..27].iter().all(|a| *a == 0.0));
}

#[test]
fn an_unsure_mesh_far_off_only_carries_the_spot() {
    let uv = map();
    let (spot, _) = cheeks(&uv);
    // Outside frames 15..25 the model only guesses, 30 px off and jumping.
    let records: Vec<_> = (0..N)
        .map(|k| {
            let o = offset(k);
            let wrong = [o[0] + 24.0 + (k % 3) as f32 * 4.0, o[1] - 20.0];
            let sure = (15..25).contains(&k);
            let r = record(&uv, sure.then(|| mesh(&uv, o, None)));
            Some(FrameRecord { late: (!sure).then(|| mesh(&uv, wrong, None)), ..r })
        })
        .collect();
    holds(&follow(&uv, &records, click(&uv, spot, 5.0), |k| frame(offset(k), &[(spot, Mark::Dark)])), spot, 1.5);
    // The same with the mark and the face out of the picture there: nothing is healed for certain.
    let gone = |k: usize| if (15..25).contains(&k) { frame(offset(k), &[(spot, Mark::Dark)]) } else { vec![[0.3, 0.3, 0.3]; W * H] };
    let s = follow(&uv, &records, click(&uv, spot, 5.0), gone);
    assert!(s.at(CLICKED).is_some());
    assert!((0..8).chain(32..N).all(|k| s.at(k).is_none()), "healed with neither a sure mesh nor a match");
}

#[test]
fn the_patch_fades_where_the_place_turns_away_and_the_other_frames_keep_it() {
    let uv = map();
    let (spot, _) = cheeks(&uv);
    let turned = |k: usize| (k >= 32).then_some(spot[0] + 20.0);
    let records: Vec<_> = (0..N).map(|k| Some(record(&uv, Some(mesh(&uv, offset(k), turned(k)))))).collect();
    let s = follow(&uv, &records, click(&uv, spot, 5.0), |k| frame(offset(k), &[(spot, Mark::Dark)]));
    assert!((0..28).all(|k| off(&s, k, spot).is_some_and(|(d, a)| d < 1.2 && a > 0.99)));
    assert!((34..N).all(|k| s.at(k).is_none()), "healed on the side turned away");
}

#[test]
fn a_click_and_a_pending_spot_go_through_the_project() {
    let spot = ManualSpot { click: Click::new(1.25, 740.5, 677.0), ..ManualSpot::new(330.25, 500.5, 5.75).unwrap() };
    let c = SpotChoices { manual: vec![spot, ManualSpot { enabled: false, ..spot }, ManualSpot::new(1.0, 2.0, 3.0).unwrap()], ..Default::default() };
    assert_eq!(c.manual_text().split(';').next(), Some("330.25,500.5,5.75,at,1.25,740.5,677"));
    let back = SpotChoices::decode(&c.manual_text(), "");
    // (one place twice is one spot)
    assert_eq!(back.manual, vec![c.manual[0], c.manual[2]]);
    let off = SpotChoices { manual: vec![c.manual[1]], ..Default::default() };
    assert_eq!(SpotChoices::decode(&off.manual_text(), ""), off);
    assert!(SpotChoices::decode("1,2,3,at,1,2;1,2,3,at,x,2,3;1,2,3,at,1,2,3,4", "").manual.is_empty());

    let fit = SpotFit::healed(2, vec![true; 25], [1.0, 0.0], [120.0, 128.0, 128.0], &[None, Some([9.0, 9.0, 1.0, 0.0, 0.0, 1.0, 1.0]), None]).unwrap();
    let h = HealSpot { pending: true, fit: Some(fit), ..HealSpot::from_dense(0, &[None, Some([9.0, 9.0, 2.0, 1.0]), None]).on_face(true, spot.uv()) };
    let t = HealTracks { faces: Default::default(), start: 0.0, frame_duration: 0.04, size: [64, 64], frames: 3, spots: vec![h] };
    assert_eq!(HealTracks::decode(&t.encode()), Some(t.clone()));
    // Healed already, and still to be followed.
    let one = SpotChoices { manual: vec![spot], ..Default::default() };
    assert!(t.spots[0].heals());
    assert_eq!(one.untracked(Some(&t)), vec![0]);
}
