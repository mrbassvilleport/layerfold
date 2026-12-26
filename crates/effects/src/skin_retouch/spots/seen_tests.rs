//! A large mark told by its redness alone, on a drawn piece of skin.

use super::fit::{Grid, Part, STAND};
use super::seen::{Seen, covering};

const SIDE: usize = 160;
const SKIN: [u8; 3] = [200, 150, 125];
/// Lab₈ a, b of [`SKIN`].
const TONE: [f32; 2] = [143.0, 148.0];
const R: f64 = 12.0;

/// Skin with a dome of the radii `size` at `at`, past `edge` a grey wall, and red lips under `lips`.
fn part(at: [f64; 2], size: [f64; 2], edge: f64, lips: f64) -> Part {
    let rgb = |x: usize, y: usize| {
        let (x, y) = (x as f64, y as f64);
        if x > edge {
            return [150, 152, 150];
        }
        let d = ((x - at[0]) / size[0]).hypot((y - at[1]) / size[1]);
        let g = if y > lips { 1.0 } else { (1.0 - d.powi(4)).clamp(0.0, 1.0) };
        [SKIN[0] - (10.0 * g) as u8, SKIN[1] - (45.0 * g) as u8, SKIN[2] - (35.0 * g) as u8]
    };
    Part::cut_with(rgb, SIDE, SIDE, [0, 0, SIDE as isize, SIDE as isize], false).unwrap()
}

fn seen(p: &Part, at: [f64; 2], like: Option<(&Seen, f64)>) -> Option<Seen> {
    Seen::of(p, at, R, TONE, like)
}

#[test]
fn a_mark_is_seen_where_it_is_and_as_wide_as_it_is() {
    let like = seen(&part([80.0, 80.0], [12.0, 12.0], 999.0, 999.0), [80.0, 80.0], None).unwrap();
    assert!((like.at[0] - 80.0).abs() < 1.0 && (like.at[1] - 80.0).abs() < 1.0, "{like:?}");
    // Turned to a narrow stripe, 11 px from where the picture of it settled, by the wall behind the cheek.
    let got = seen(&part([88.0, 73.0], [6.0, 13.0], 98.0, 999.0), [80.0, 80.0], Some((&like, 1.0))).unwrap();
    assert!((got.at[0] - 88.0).abs() < 1.5 && (got.at[1] - 73.0).abs() < 1.5, "{:?}", got.at);
    let to = got.reach(got.at);
    assert!(to[0] < 8.0 && to[4] > 9.0, "{to:?}");
}

#[test]
fn clean_skin_and_the_lips_are_no_mark() {
    let like = seen(&part([80.0, 80.0], [12.0, 12.0], 999.0, 999.0), [80.0, 80.0], None).unwrap();
    assert!(seen(&part([999.0, 999.0], [12.0, 12.0], 999.0, 999.0), [80.0, 80.0], Some((&like, 1.0))).is_none());
    assert!(seen(&part([999.0, 999.0], [12.0, 12.0], 999.0, 92.0), [80.0, 80.0], Some((&like, 1.0))).is_none());
    // A speck next to where the mark was is another mark.
    assert!(seen(&part([84.0, 80.0], [3.0, 3.0], 999.0, 999.0), [80.0, 80.0], Some((&like, 1.0))).is_none());
    // Nor is there anything to see outside the picture.
    assert!(seen(&part([80.0, 80.0], [12.0, 12.0], 999.0, 999.0), [-400.0, 80.0], None).is_none());
}

#[test]
fn the_hole_widens_no_more_than_the_mark_asks_for() {
    let half = 16usize;
    let side = 2 * half + 1;
    let far = |i: usize| ((i % side) as f64 - half as f64).hypot((i / side) as f64 - half as f64);
    let hole = Grid { w: side, h: side, d: (0..side * side).map(|i| far(i) <= 14.0).collect() };
    let turned = [[0.3, 0.0], [0.0, 1.0]];
    // A mark as flat as the skin: the hole as it is. A dome that stands out: less squeezed. A larger one: grown.
    assert_eq!(covering(&hole, half, &turned, &[4.0; 16], STAND), (STAND, 1.0));
    let (s, g) = covering(&hole, half, &turned, &[10.0; 16], STAND);
    assert!(s > STAND && s <= 1.0 && g == 1.0, "{s} {g}");
    let (s, g) = covering(&hole, half, &turned, &[15.0; 16], STAND);
    assert!(s == 1.0 && g > 1.1 && g < 1.4, "{s} {g}");
    // Never without an end.
    assert!(covering(&hole, half, &turned, &[90.0; 16], STAND).1 < 2.0);
}
