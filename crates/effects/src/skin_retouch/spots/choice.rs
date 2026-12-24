//! The user's choices about a clip's spots, kept in hidden parameters apart from the analysis so
//! that they outlive it: the spots made by hand (a place on the face surface each, which every
//! analysis follows through the clip; healed, or switched off: kept) and what the user asked for
//! automatic spots (by their place on the face surface, so an analysis that finds the same mark
//! again finds the choice): kept, or healed. Without a choice an automatic spot is healed, or kept
//! if it looks like a mole ([`HealSpot::keep`]); a kept spot is left alone by the soft blemish
//! filter too ([`SpotChoices::kept`]). The choice is the outcome asked for, not a switch of the
//! default: a later analysis may judge the same mark a mole or not, and a mark the user keeps
//! stays kept either way.
//!
//! The text of either list: entries `u,v,r` (UV pixels of the canonical layout, 1/8 steps)
//! separated by `;`; a hand-made spot that is switched off (kept) ends in `,off`, an automatic
//! spot to heal ends in `,heal` (it shares the Spots Off parameter with the kept ones, which have
//! no ending). A hand-made spot made by a click on a frame ends in `,at,t,x,y` after that: the
//! layer time (seconds) and layer pixel clicked, where its patch sits exactly. A reader skips entries it cannot use and repeated entries, and keeps at most
//! [`MAX_MANUAL`] / [`MAX_OFF`] of them, so a hand-edited project cannot make the lists unbounded.

use super::super::faces::MAX_PEOPLE;
use super::heal::{HealSpot, HealTracks, LeftAlone, uv_round};
use super::{MAX_MANUAL, MAX_MOLES, MAX_SPOTS, UV_SIZE};

/// Most choices about automatic spots remembered (kept and healed together): the oldest is
/// forgotten past it (an analysis keeps at most [`MAX_SPOTS`], and old entries may be of marks no
/// analysis finds any more).
pub const MAX_OFF: usize = 2 * MAX_SPOTS;
/// Most moles to heal remembered (an analysis keeps at most [`MAX_MOLES`]).
pub const MAX_HEAL: usize = 2 * MAX_MOLES;
/// Longest text read (a full list takes about 1 KB).
const MAX_TEXT: usize = 16 << 10;
/// Largest radius and coordinate accepted, UV pixels. A place off the canonical layout could never
/// be followed: every place on it (a click's, a candidate's) is within [`UV_SIZE`], on the layout of
/// its person ([`person_u`](super::person_u)).
const MAX_R: f32 = 256.0;
const MAX_UV: f32 = UV_SIZE as f32;
const MAX_U: f32 = (MAX_PEOPLE * UV_SIZE) as f32;
/// A hand-made spot's tracks carry its own rounded place: anything closer is the same spot.
const SAME_MANUAL: f32 = 1.0 / 16.0;

/// A spot made by hand: its place on the face surface (UV pixels, rounded to 1/8) and whether it
/// is healed (`false`: kept, the soft blemish filter leaves it alone).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ManualSpot {
    pub u: f32,
    pub v: f32,
    pub r: f32,
    pub enabled: bool,
    /// Where it was clicked (`None`: made from its place on the face surface alone).
    pub click: Option<Click>,
}

/// A click on a frame: layer time (seconds) and layer pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Click {
    pub t: f64,
    pub x: f32,
    pub y: f32,
}

impl Click {
    /// Rounded as stored; `None` for what no layer has.
    pub fn new(t: f64, x: f64, y: f64) -> Option<Click> {
        let ok = |v: f64, most: f64| v.is_finite() && v.abs() <= most;
        let q = |v: f64, s: f64| (v * s).round() / s;
        (ok(t, 1e6) && ok(x, 1e6) && ok(y, 1e6)).then(|| Click { t: q(t, 1e5), x: q(x, 8.0) as f32, y: q(y, 8.0) as f32 })
    }
}

impl ManualSpot {
    /// A healed spot at `(u, v)` of radius `r` (rounded as stored); `None` for a place the lists
    /// cannot hold.
    pub fn new(u: f32, v: f32, r: f32) -> Option<ManualSpot> {
        let ok = |x: f32, hi: f32| x.is_finite() && x >= 0.0 && x <= hi;
        // Checked before rounding: the rounding maps what it cannot hold to 0.
        let fits = ok(u, MAX_U) && ok(v, MAX_UV) && ok(r, MAX_R);
        let (u, v, r) = (uv_round(u), uv_round(v), uv_round(r));
        (fits && r > 0.0).then_some(ManualSpot { u, v, r, enabled: true, click: None })
    }

    pub fn uv(&self) -> [f32; 3] {
        [self.u, self.v, self.r]
    }
}

/// Two places on the face surface are one mark when closer than half the sum of their radii (the
/// rule pass 1 merges its own peaks by).
pub fn same_mark(a: [f32; 3], b: [f32; 3]) -> bool {
    (a[0] - b[0]).hypot(a[1] - b[1]) < 0.5 * (a[2] + b[2])
}

/// The hand-made spots and the choices about automatic ones of an instance.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpotChoices {
    pub manual: Vec<ManualSpot>,
    /// Places (`u, v, r`) of automatic spots the user keeps.
    pub off: Vec<[f32; 3]>,
    /// Places of automatic spots the user heals although the analysis keeps them (moles). No
    /// place is in both lists.
    pub heal: Vec<[f32; 3]>,
}

/// How a list entry ends.
#[derive(Clone, Copy, PartialEq)]
enum Tag {
    Plain,
    Off,
    Heal,
}

fn entries(text: &str, most: usize) -> Vec<(ManualSpot, Tag)> {
    if text.len() > MAX_TEXT {
        return Vec::new();
    }
    let mut out = Vec::new();
    for e in text.split(';') {
        if out.len() >= most {
            break;
        }
        let mut f = e.split(',').map(str::trim);
        let mut num = || f.next().and_then(|v| v.parse::<f32>().ok());
        let (Some(u), Some(v), Some(r)) = (num(), num(), num()) else { continue };
        let mut end = f.next();
        let tag = match end {
            Some("off") => Tag::Off,
            Some("heal") => Tag::Heal,
            _ => Tag::Plain,
        };
        if tag != Tag::Plain {
            end = f.next();
        }
        let click = match end {
            None => None,
            Some("at") => {
                let mut num = || f.next().and_then(|v| v.parse::<f64>().ok());
                let (Some(t), Some(x), Some(y)) = (num(), num(), num()) else { continue };
                let Some(c) = Click::new(t, x, y) else { continue };
                Some(c)
            }
            Some(_) => continue,
        };
        if f.next().is_some() {
            continue;
        }
        // A repeat (a hand-edited project) is kept once.
        if let Some(m) = ManualSpot::new(u, v, r).map(|m| ManualSpot { click, ..m })
            && !out.iter().any(|(k, t): &(ManualSpot, Tag)| k.uv() == m.uv() && *t == tag)
        {
            out.push((m, tag));
        }
    }
    out
}

fn text_of(e: impl Iterator<Item = ([f32; 3], String)>) -> String {
    e.map(|(p, end)| format!("{},{},{}{end}", p[0], p[1], p[2])).collect::<Vec<_>>().join(";")
}

/// The newest `most` of a list.
fn newest(list: &[[f32; 3]], most: usize) -> &[[f32; 3]] {
    &list[list.len().saturating_sub(most)..]
}

impl SpotChoices {
    /// The lists from the text of the hidden parameters (see the module doc); anything unreadable
    /// is left out.
    pub fn decode(manual: &str, off: &str) -> SpotChoices {
        // A hand-made entry cannot end in `heal`, nor an automatic one in `off`: such entries are
        // unreadable. A place in both automatic lists is kept (the safe reading).
        let auto = entries(off, MAX_OFF);
        let of = |tag: Tag| auto.iter().filter(|(_, t)| *t == tag).map(|(m, _)| m.uv()).collect::<Vec<_>>();
        let kept = of(Tag::Plain);
        let mut heal = of(Tag::Heal);
        heal.retain(|h| !kept.iter().any(|o| same_mark(*o, *h)));
        heal.drain(..heal.len().saturating_sub(MAX_HEAL));
        // One hand-made spot a place: a second entry of it (switched the other way) would never
        // get tracks of its own (`manual_of` finds the first), so following it would never end.
        let mut by_hand: Vec<ManualSpot> = Vec::new();
        for (m, t) in entries(manual, MAX_MANUAL) {
            if t != Tag::Heal && !by_hand.iter().any(|k| k.uv() == m.uv()) {
                by_hand.push(ManualSpot { enabled: t != Tag::Off, ..m });
            }
        }
        SpotChoices { manual: by_hand, off: kept, heal }
    }

    pub fn manual_text(&self) -> String {
        text_of(self.manual.iter().take(MAX_MANUAL).map(|m| {
            let at = m.click.map_or(String::new(), |c| format!(",at,{},{},{}", c.t, c.x, c.y));
            (m.uv(), format!("{}{at}", if m.enabled { "" } else { ",off" }))
        }))
    }

    /// The text of the Spots Off parameter: the spots to heal first (few), then the kept ones, so
    /// that a reader's cap drops the oldest kept ones.
    pub fn off_text(&self) -> String {
        let heal = newest(&self.heal, MAX_HEAL);
        let off = newest(&self.off, MAX_OFF - heal.len());
        text_of(heal.iter().map(|p| (*p, ",heal".to_string())).chain(off.iter().map(|p| (*p, String::new()))))
    }

    /// Whether the user keeps the automatic spot at `uv`.
    pub fn is_off(&self, uv: [f32; 3]) -> bool {
        self.off.iter().any(|o| same_mark(*o, uv))
    }

    /// Whether the user heals the automatic spot at `uv` whatever the analysis thinks of it.
    pub fn is_heal(&self, uv: [f32; 3]) -> bool {
        self.heal.iter().any(|o| same_mark(*o, uv))
    }

    /// Keep the automatic spot at `uv` (remembered, the oldest forgotten past [`MAX_OFF`]) or
    /// forget that (every remembered place of that mark, a choice to heal it too).
    pub fn set_off(&mut self, uv: [f32; 3], off: bool) {
        self.heal.retain(|o| !same_mark(*o, uv));
        if !off {
            self.off.retain(|o| !same_mark(*o, uv));
        } else if !self.is_off(uv) {
            self.off.push(uv.map(uv_round));
            let extra = self.off.len().saturating_sub(MAX_OFF - self.heal.len().min(MAX_HEAL));
            self.off.drain(..extra);
        }
    }

    /// The hand-made spot a followed spot of an analysis is (`None`: automatic, or made by hand but
    /// removed since). The radius counts too: a spot made again at the same place with another
    /// radius is another spot, to be followed at its own size.
    pub fn manual_of(&self, s: &HealSpot) -> Option<usize> {
        if !s.manual {
            return None;
        }
        let close = |a: f32, b: f32| (a - b).abs() < SAME_MANUAL;
        self.manual.iter().position(|m| close(m.u, s.uv[0]) && close(m.v, s.uv[1]) && close(m.r, s.uv[2]))
    }

    /// Whether a followed spot of an analysis is healed: an automatic one the user heals, or one
    /// the user does not keep and the analysis takes for no mole; a hand-made one while it is in
    /// the list and switched on.
    pub fn enabled(&self, s: &HealSpot) -> bool {
        if s.manual {
            self.manual_of(s).and_then(|k| self.manual.get(k)).is_some_and(|m| m.enabled)
        } else {
            !self.is_off(s.uv) && (!s.keep || self.is_heal(s.uv))
        }
    }

    /// Whether a followed spot is a mark kept (the soft blemish filter leaves it alone): an
    /// automatic one not healed (kept by the user, or a mole the user does not heal), a hand-made
    /// one in the list and switched off. A hand-made spot removed from the list is neither healed
    /// nor kept.
    pub fn kept(&self, s: &HealSpot) -> bool {
        if s.manual { self.manual_of(s).and_then(|k| self.manual.get(k)).is_some_and(|m| !m.enabled) } else { !self.enabled(s) }
    }

    /// Make the automatic spot at `uv` (`mole`: kept without a choice) healed (`enabled`) or kept.
    /// Keeping is remembered for a mole too (a later analysis may take it for no mole); healing
    /// only for a mole (an ordinary spot is healed anyway, and kept if it later looks like a mole).
    pub fn set_auto(&mut self, uv: [f32; 3], mole: bool, enabled: bool) {
        self.set_off(uv, !enabled);
        if enabled && mole {
            self.heal.push(uv.map(uv_round));
            self.heal.drain(..self.heal.len().saturating_sub(MAX_HEAL));
        }
    }

    /// The hand-made spots (their indices) the analysis `t` does not follow yet: without tracks,
    /// or placed on their clicked frame alone ([`HealSpot::pending`]).
    pub fn untracked(&self, t: Option<&HealTracks>) -> Vec<usize> {
        let tracked: Vec<usize> = t.map_or(Vec::new(), |t| t.spots.iter().filter(|s| !s.pending).filter_map(|s| self.manual_of(s)).collect());
        (0..self.manual.len()).filter(|k| !tracked.contains(k)).collect()
    }
}

/// One entry of an instance's spot list ([`list_spots`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ListedSpot {
    pub manual: bool,
    /// An automatic spot kept by default (it looks like a mole).
    pub mole: bool,
    /// Healed by the user's choice (`false`: kept, [`SpotChoices::kept`]).
    pub enabled: bool,
    /// Its place on the face surface (`u, v, r`, UV pixels).
    pub uv: [f32; 3],
    /// Its tracks: the index in [`HealTracks::spots`] (`None`: a hand-made spot not followed yet).
    pub track: Option<usize>,
    /// Its tracks carry a fit (pass 3). Only a fitted spot is healed: one followed but not fitted
    /// waits for an analysis.
    pub fitted: bool,
    /// Why the fit leaves it alone in every frame (`None`: healed, or not fitted). Switching it
    /// between healed and kept is remembered all the same: a later analysis may heal it.
    pub left: Option<LeftAlone>,
}

impl ListedSpot {
    /// Whether the analysis heals it where it is switched on.
    pub fn heals(&self) -> bool {
        self.fitted && self.left.is_none()
    }
}

/// Every spot of an instance, in the order commands address them by: the hand-made ones in their
/// list's order, then the automatic ones of the analysis `t` in its order.
pub fn list_spots(t: Option<&HealTracks>, c: &SpotChoices) -> Vec<ListedSpot> {
    let spots = t.map_or(&[][..], |t| t.spots.as_slice());
    let fit = |track: Option<usize>| {
        let f = track.and_then(|i| spots.get(i)).and_then(|s| s.fit.as_ref());
        (f.is_some(), f.and_then(|f| f.left))
    };
    let mut out: Vec<ListedSpot> = c
        .manual
        .iter()
        .enumerate()
        .map(|(k, m)| {
            let track = spots.iter().position(|s| c.manual_of(s) == Some(k));
            let (fitted, left) = fit(track);
            ListedSpot { manual: true, mole: false, enabled: m.enabled, uv: m.uv(), track, fitted, left }
        })
        .collect();
    out.extend(spots.iter().enumerate().filter(|(_, s)| !s.manual).map(|(i, s)| {
        let (fitted, left) = fit(Some(i));
        ListedSpot { manual: false, mole: s.keep, enabled: c.enabled(s), uv: s.uv, track: Some(i), fitted, left }
    }));
    out
}
