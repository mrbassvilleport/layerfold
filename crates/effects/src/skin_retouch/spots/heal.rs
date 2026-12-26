//! The result of spot healing's analysis: the spots it follows (the automatic ones healed by
//! default, the moles kept by default and the hand-made ones) and their place in every frame, with
//! a compact text encoding for a project file.
//!
//! Encoding (standard base64 of): `"SRH"`, version byte `5`; LEB128 varints `width`, `height`,
//! `frames`; `start` and `frame_duration` as little-endian f64 bits; varint spot count; per spot
//! its index (a candidate's, or a hand-made spot's place in its list), a flags varint (1: made by
//! hand, 2: kept by default, a mole, 4: placed on its clicked frame alone; other bits make the text unreadable), its place on the face surface `u, v, r` (varints, 1/8 UV pixel) and its run count, and
//! per run the frames skipped since the previous run (or since frame 0) and its length, followed
//! by its places. A place is `x, y, r` in 1/8 pixel and `alpha` in 1/255: the spot's first place
//! as zigzag varints (alpha plain), every next one as zigzag varint deltas from the previous. A
//! moving spot costs about 4 bytes per frame; positions and radii are rounded to 1/16 pixel at
//! most, alpha to 1/510.
//!
//! Then the spot's fit (pass 3, see `fit`), a tag varint: 0 none, 1 healed, 2..4 left alone
//! ([`LeftAlone`] `NoMark`, `Lost`, `Edge`; nothing follows). A healed spot continues with `half`
//! (varint, at most [`MAX_HALF`]), the shape as `(2·half + 1)²` bits row-major, least significant
//! bit first, padded to whole bytes, `grain` (2 zigzag varints, 1/8 pixel), `skin` (3 zigzag
//! varints, 1/8), a varint 0 or, for a large mark ([`Wide`]), 1 and three more (`calm` and `fine` in
//! 1/64, `trust` in 1/255), and runs like the places', a fit place being `x, y` in 1/8 pixel, the 2×2 `m` in
//! 1/1024 (all zigzag) and `amount` in 1/255 (plain in the first place), deltas after the first.
//! After the last spot, only for a clip that shows several faces at once ([`ClipFaces`]): for every
//! person retouched (at most [`MAX_PEOPLE`], to the end of the text), per frame
//! a varint, 0 for nothing known, else twice the number of faces plus 1 where the chosen one was
//! seen; then the faces, the chosen one first, as zigzag varints `x, y, h` in whole pixels,
//! deltas from the same place in the list of the last frame that had it.
//! Versions 1 (no face places), 2 (no fit), 3 (no moles) and 4 (no large marks) are not read: such
//! an analysis is made again.

use effectcraft_track::roto::rle::{base64_decode, base64_encode};

use super::super::faces::{ClipFaces, Face, MAX_OTHERS, MAX_PEOPLE, Scene};
use super::patch::{MAX_PLACES, MIN_AMOUNT, Patch};
use super::wide::Wide;

const MAGIC: &[u8; 3] = b"SRH";
const VERSION: u8 = 5;
/// Position and radius steps per pixel (and per UV pixel), and alpha steps.
pub(super) const POS_Q: f64 = 8.0;
const ALPHA_Q: f64 = 255.0;
/// Steps of a fit's 2×2 `m` per unit (its amount has [`ALPHA_Q`], its grain and skin [`POS_Q`]).
const M_Q: f64 = 1024.0;
/// Steps of a large mark's `calm` and `fine` (its `trust` has [`ALPHA_Q`]).
const LIMIT_Q: f64 = 64.0;
/// Largest stored `m` entry, in steps: the fit follows no mark through a larger change (its own
/// limit is a row sum of 4).
const MAX_M: i64 = 8 * M_Q as i64;
/// Largest skin value (Lab, 8-bit a and b), in steps.
const MAX_SKIN: i64 = 512 * POS_Q as i64;
/// Largest shape half side a fit stores: a mark of radius ~150 pixels.
pub const MAX_HALF: usize = 255;
/// Bounds a decoded payload must stay within: what the longest analysis can hold (every
/// candidate and hand-made spot placed and fitted in every frame of the longest clip), and its
/// text at 6 bytes a place and 16 a fitted frame (real ones take about 4 and 8) plus the shapes,
/// in base64: about 230 MB. A project's text past them is not decoded.
const MAX_FRAMES: usize = super::MAX_CLIP_FRAMES;
const MAX_SPOTS: usize = MAX_PEOPLE * super::MAX_SPOTS + super::MAX_MANUAL;
/// (of one person: several with every spot in every frame of the longest clip are no real analysis)
const MAX_TOTAL_PLACES: usize = (super::MAX_SPOTS + super::MAX_MANUAL) * MAX_FRAMES;
const MAX_SIDE: u64 = 1 << 20;
/// Largest stored position or radius, in steps ([`POS_Q`] per pixel): 64 frame sides.
const MAX_POS: i64 = (MAX_SIDE as i64) * 64;
/// Largest face-surface coordinate and radius, in 1/8 UV pixels (a layout is at most 4096 wide, and
/// every person has one beside the last person's: [`super::person_u`]).
const MAX_UV: u64 = 8192 * 8;
const FLAG_MANUAL: u64 = 1;
const FLAG_KEEP: u64 = 2;
const FLAG_PENDING: u64 = 4;
/// A fit place takes about 7 bytes (deltas of 7 values, mostly one byte each); the bound allows
/// 16, and every spot's largest shape.
const SHAPE_BYTES: usize = ((2 * MAX_HALF + 1) * (2 * MAX_HALF + 1)).div_ceil(8);
pub(super) const MAX_TEXT: usize = (MAX_TOTAL_PLACES * (6 + 16) + MAX_SPOTS * SHAPE_BYTES + (1 << 20)) / 3 * 4;

/// One followed spot's tracked place in one frame (the healing uses its fit's exact place).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpotPlace {
    /// The candidate's index in pass 1's list.
    pub index: usize,
    /// Layer pixels at 100 % ([`HealTracks::size`]): an analysis takes away the offset of the
    /// buffer it tracked on, so an effect above that grows the layer does not shift the places.
    pub x: f32,
    pub y: f32,
    pub r: f32,
    /// 0..1 (only places above 0.02 are kept).
    pub alpha: f32,
}

/// One followed spot: runs of consecutive frames where it is placed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HealSpot {
    /// The candidate's index in pass 1's list, or a hand-made spot's in the list it was tracked from.
    pub index: usize,
    /// Made by hand (`SpotChoices::manual`), not found by the analysis.
    pub manual: bool,
    /// Kept by default (an automatic spot that looks like a mole): healed only once the user
    /// asks for that (`SpotChoices::enabled`). Never set on a hand-made one.
    pub keep: bool,
    /// A hand-made one just clicked: healed on that frame at once, until a job has followed it
    /// through the clip and takes its place.
    pub pending: bool,
    /// Its place on the face surface: `u, v, r` in UV pixels of the canonical layout, rounded to
    /// 1/8. The user's choices find their spot by it, across analyses.
    pub uv: [f32; 3],
    /// `(first frame, places [x, y, r, alpha])`, in frame order, not overlapping.
    pub runs: Vec<(usize, Vec<[f32; 4]>)>,
    /// Pass 3's result (`None`: followed but not fitted; such a spot is not healed).
    pub fit: Option<SpotFit>,
}

/// Why a followed spot is healed in no frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LeftAlone {
    /// No mark where the tracker puts it.
    NoMark,
    /// The mark the picture carries goes further from its track than the tether.
    Lost,
    /// The mark is seen next to what is not skin in too many frames.
    Edge,
}

/// One spot's fit (pass 3, see `fit`): healed in every frame it lists, or left alone.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpotFit {
    /// `None`: healed.
    pub left: Option<LeftAlone>,
    /// The shape is `(2·half + 1)²` pixels of the reference frame, row-major.
    pub half: u16,
    pub shape: Vec<bool>,
    /// Where the fine grain comes from: reference-frame pixels from the mark.
    pub grain: [f32; 2],
    /// A large mark's limits (see `wide`): `shape` is its whole hole, `grain` where its donor lies.
    pub wide: Option<Wide>,
    /// The darkest float Lab L of the mark (its 2nd percentile), and the 8-bit Lab a, b of the skin
    /// around it, at the reference frame.
    pub skin: [f32; 3],
    /// Like [`HealSpot::runs`], only the frames with an amount: `[x, y, m00, m01, m10, m11,
    /// amount]`, the mark's exact place (analysed-frame pixels, layer pixels once stored like the
    /// tracker's places), the skin's local change from the reference frame to this one, and the
    /// patch's strength 0..1.
    pub runs: Vec<(usize, Vec<[f32; 7]>)>,
}

fn q(v: f32, s: f64) -> f32 {
    ((f64::from(v) * s).round() / s) as f32
}

fn quantize_fit(p: [f32; 7]) -> [f32; 7] {
    [q(p[0], POS_Q), q(p[1], POS_Q), q(p[2], M_Q), q(p[3], M_Q), q(p[4], M_Q), q(p[5], M_Q), q(p[6], ALPHA_Q)]
}

impl SpotFit {
    /// A spot left alone (it stores nothing else).
    pub fn left_alone(why: LeftAlone) -> SpotFit {
        SpotFit { left: Some(why), ..SpotFit::default() }
    }

    /// A healed spot from one place per frame (`None`: no patch there), rounded to the stored
    /// precision; places that do not survive it (not finite, out of the stored range, an amount
    /// below 1/255) are dropped. `None` for a shape that is not `(2·half + 1)²` or past
    /// [`MAX_HALF`].
    pub fn healed(half: usize, shape: Vec<bool>, grain: [f32; 2], skin: [f32; 3], places: &[Option<[f32; 7]>]) -> Option<SpotFit> {
        if half > MAX_HALF || shape.len() != (2 * half + 1) * (2 * half + 1) {
            return None;
        }
        let pos = |v: f32| (f64::from(v) * POS_Q).round().abs() <= MAX_POS as f64;
        let small = |v: f32, q: f64, most: i64| (f64::from(v) * q).round().abs() <= most as f64;
        let grain = grain.map(|v| if v.is_finite() && pos(v) { q(v, POS_Q) } else { 0.0 });
        let skin = skin.map(|v| if v.is_finite() && small(v, POS_Q, MAX_SKIN) { q(v, POS_Q) } else { 0.0 });
        let mut runs: Vec<(usize, Vec<[f32; 7]>)> = Vec::new();
        for (i, p) in places.iter().enumerate() {
            let p = p
                .filter(|p| p.iter().all(|v| v.is_finite()) && p[..2].iter().all(|v| pos(*v)) && p[2..6].iter().all(|v| small(*v, M_Q, MAX_M)))
                .map(quantize_fit)
                .filter(|p| p[6] > 0.0 && p[6] <= 1.0);
            let Some(p) = p else { continue };
            match runs.last_mut() {
                Some((s, v)) if *s + v.len() == i => v.push(p),
                _ => runs.push((i, vec![p])),
            }
        }
        Some(SpotFit { left: None, half: half as u16, shape, grain, wide: None, skin, runs })
    }

    /// The same fit as a large mark's (`None`: an ordinary one's), rounded to the stored precision.
    pub fn widened(self, wide: Option<Wide>) -> SpotFit {
        let wide = wide.and_then(Wide::sane).filter(|_| self.left.is_none());
        SpotFit { wide: wide.map(|w| Wide { calm: q(w.calm, LIMIT_Q), fine: q(w.fine, LIMIT_Q), trust: q(w.trust, ALPHA_Q) }), ..self }
    }

    /// The fit place in frame `i`: `[x, y, m00, m01, m10, m11, amount]`.
    pub fn at(&self, i: usize) -> Option<[f32; 7]> {
        let k = self.runs.partition_point(|(s, _)| *s <= i).checked_sub(1)?;
        let (s, v) = self.runs.get(k)?;
        v.get(i - s).copied()
    }

    /// Frames with a patch.
    pub fn frames(&self) -> usize {
        self.runs.iter().map(|(_, v)| v.len()).sum()
    }
}

/// A face-surface coordinate rounded as stored (0 for anything the encoding cannot hold).
pub(super) fn uv_round(v: f32) -> f32 {
    let q = (f64::from(v) * POS_Q).round();
    if q.is_finite() && (0.0..=MAX_UV as f64).contains(&q) { (q / POS_Q) as f32 } else { 0.0 }
}

fn quantize(p: [f32; 4]) -> [f32; 4] {
    let q = |v: f32, s: f64| ((f64::from(v) * s).round() / s) as f32;
    [q(p[0], POS_Q), q(p[1], POS_Q), q(p[2], POS_Q), q(p[3], ALPHA_Q)]
}

impl HealSpot {
    /// From one place per frame (`None`: not healed there); places are rounded to the stored
    /// precision, and places that do not survive it (not finite, alpha below 1/255) dropped.
    pub fn from_dense(index: usize, places: &[Option<[f32; 4]>]) -> HealSpot {
        let mut runs: Vec<(usize, Vec<[f32; 4]>)> = Vec::new();
        for (i, p) in places.iter().enumerate() {
            // Only what `decode` reads back: one absurd place must not make the whole text unreadable.
            let stored = |v: &f32| (f64::from(*v) * POS_Q).round().abs() <= MAX_POS as f64;
            let p =
                p.filter(|p| p.iter().all(|v| v.is_finite()) && p[..3].iter().all(stored)).map(quantize).filter(|p| p[3] > 0.0 && p[3] <= 1.0 && p[2] >= 0.0);
            let Some(p) = p else { continue };
            match runs.last_mut() {
                Some((s, v)) if *s + v.len() == i => v.push(p),
                _ => runs.push((i, vec![p])),
            }
        }
        HealSpot { index, runs, ..HealSpot::default() }
    }

    /// The spot with its place on the face surface (rounded to the stored 1/8 UV pixel; a place
    /// that is not finite or off the layout becomes 0).
    pub fn on_face(self, manual: bool, uv: [f32; 3]) -> HealSpot {
        HealSpot { manual, uv: uv.map(uv_round), ..self }
    }

    /// Whether its fit heals it (in the frames the fit lists): fitted and not left alone.
    pub fn heals(&self) -> bool {
        self.fit.as_ref().is_some_and(|f| f.left.is_none())
    }

    /// The spot's place in frame `i`.
    pub fn at(&self, i: usize) -> Option<[f32; 4]> {
        let k = self.runs.partition_point(|(s, _)| *s <= i).checked_sub(1)?;
        let (s, v) = self.runs.get(k)?;
        v.get(i - s).copied()
    }
}

/// The spots followed in a clip.
#[derive(Clone, Debug, PartialEq)]
pub struct HealTracks {
    /// Layer time (seconds) of frame 0, and the frame duration (set by the caller).
    pub start: f64,
    pub frame_duration: f64,
    /// The size of the layer the places are in (pixels at 100 %).
    pub size: [u32; 2],
    pub frames: usize,
    /// In candidate order (the healing priority).
    pub spots: Vec<HealSpot>,
    /// The people retouched and where their faces and the others are, in a clip that shows several
    /// at once (empty: it does not).
    pub faces: Vec<ClipFaces>,
}

impl HealTracks {
    /// Frame index at a layer time, held at the ends for up to one frame duration outside the
    /// analysed span `[start, start + frames·frame_duration]`; `None` further out (the layer was
    /// extended or moved after the analysis: those frames were never looked at).
    pub fn frame_at(&self, layer_time: f64) -> Option<usize> {
        if self.frames == 0 || self.frame_duration.is_nan() || self.frame_duration <= 0.0 || !layer_time.is_finite() {
            return None;
        }
        let t = (layer_time - self.start) / self.frame_duration;
        if !(-1.0..=self.frames as f64 + 1.0).contains(&t) {
            return None;
        }
        Some(t.round().clamp(0.0, (self.frames - 1) as f64) as usize)
    }

    /// The spots placed in frame `i`, in priority order.
    pub fn at(&self, i: usize) -> Vec<SpotPlace> {
        self.spots.iter().filter_map(|s| s.at(i).map(|p| SpotPlace { index: s.index, x: p[0], y: p[1], r: p[2], alpha: p[3] })).collect()
    }

    /// Spot `spot`'s fit place in frame `i` (`[x, y, m00, m01, m10, m11, amount]`): `None` where
    /// it has no patch, is not fitted or is left alone.
    pub fn fit_at(&self, spot: usize, i: usize) -> Option<[f32; 7]> {
        self.spots.get(spot)?.fit.as_ref()?.at(i)
    }

    /// The patches of frame `i` (see `patch`) in a buffer holding the analysed frame scaled by `k`
    /// per axis and shifted by `offset`: `x' = (x + 0.5)·kx + offset − 0.5`, `m' = diag(kx, ky)·m`.
    /// Every spot `keep` leaves on whose fit heals frame `i` with more than [`MIN_AMOUNT`] once
    /// times `amount` (Blemishes 0..1), in priority order, at most [`MAX_PLACES`] a person. A spot without a
    /// fit, or left alone, gives none.
    pub fn patches(&self, i: usize, amount: f32, k: [f64; 2], offset: [f64; 2], keep: impl Fn(&HealSpot) -> bool) -> Vec<Patch> {
        let [kx, ky] = k;
        self.spots
            .iter()
            .filter(|s| keep(s))
            .filter_map(|s| {
                let f = s.fit.as_ref().filter(|f| f.left.is_none())?;
                let p = f.at(i)?;
                let a = p[6] * amount;
                (a > MIN_AMOUNT).then(|| Patch {
                    index: s.index,
                    x: ((f64::from(p[0]) + 0.5) * kx + offset[0] - 0.5) as f32,
                    y: ((f64::from(p[1]) + 0.5) * ky + offset[1] - 0.5) as f32,
                    m: [(f64::from(p[2]) * kx) as f32, (f64::from(p[3]) * kx) as f32, (f64::from(p[4]) * ky) as f32, (f64::from(p[5]) * ky) as f32],
                    amount: a,
                    half: usize::from(f.half),
                    shape: f.shape.clone(),
                    grain: f.grain,
                    skin: f.skin,
                    k: ((kx + ky) / 2.0) as f32,
                    wide: f.wide,
                })
            })
            .take(MAX_PLACES * self.faces.len().max(1))
            .collect()
    }

    /// Placed spot-frames.
    pub fn places(&self) -> usize {
        self.spots.iter().flat_map(|s| &s.runs).map(|(_, v)| v.len()).sum()
    }

    pub fn encode(&self) -> String {
        let mut b = Vec::new();
        b.extend_from_slice(MAGIC);
        b.push(VERSION);
        for v in [u64::from(self.size[0]), u64::from(self.size[1]), self.frames as u64] {
            put(&mut b, v);
        }
        b.extend_from_slice(&self.start.to_le_bytes());
        b.extend_from_slice(&self.frame_duration.to_le_bytes());
        put(&mut b, self.spots.len() as u64);
        for s in &self.spots {
            put(&mut b, s.index as u64);
            put(
                &mut b,
                if s.manual { FLAG_MANUAL } else { 0 } | if s.keep && !s.manual { FLAG_KEEP } else { 0 } | if s.pending && s.manual { FLAG_PENDING } else { 0 },
            );
            for v in s.uv {
                put(&mut b, (f64::from(uv_round(v)) * POS_Q).round() as u64);
            }
            put(&mut b, s.runs.len() as u64);
            let mut end = 0usize;
            let mut last: Option<[i64; 4]> = None;
            for (start, places) in &s.runs {
                put(&mut b, start.saturating_sub(end) as u64);
                put(&mut b, places.len() as u64);
                end = start + places.len();
                for p in places {
                    let q = [
                        (f64::from(p[0]) * POS_Q).round() as i64,
                        (f64::from(p[1]) * POS_Q).round() as i64,
                        (f64::from(p[2]) * POS_Q).round() as i64,
                        (f64::from(p[3]) * ALPHA_Q).round() as i64,
                    ];
                    match last {
                        None => {
                            for v in &q[..3] {
                                put(&mut b, zig(*v));
                            }
                            put(&mut b, q[3].max(0) as u64);
                        }
                        Some(l) => {
                            for (v, o) in q.iter().zip(l) {
                                put(&mut b, zig(v - o));
                            }
                        }
                    }
                    last = Some(q);
                }
            }
            put_fit(&mut b, s.fit.as_ref());
        }
        for person in &self.faces {
            put_faces(&mut b, person);
        }
        base64_encode(&b)
    }

    /// The tracks of [`encode`](Self::encode); `None` for anything else.
    pub fn decode(text: &str) -> Option<HealTracks> {
        if text.len() > MAX_TEXT {
            return None;
        }
        let b = base64_decode(text)?;
        let mut r = Reader { b: &b, at: 0 };
        if r.bytes(3)? != MAGIC || r.bytes(1)? != [VERSION] {
            return None;
        }
        let (w, h, frames) = (r.var()?, r.var()?, r.var()?);
        if w > MAX_SIDE || h > MAX_SIDE || frames > MAX_FRAMES as u64 {
            return None;
        }
        let frames = frames as usize;
        let start = f64::from_le_bytes(r.bytes(8)?.try_into().ok()?);
        let frame_duration = f64::from_le_bytes(r.bytes(8)?.try_into().ok()?);
        if !start.is_finite() || !frame_duration.is_finite() {
            return None;
        }
        let n = r.var()? as usize;
        if n > MAX_SPOTS {
            return None;
        }
        let mut spots = Vec::new();
        let (mut total, mut fitted) = (0usize, 0usize);
        for _ in 0..n {
            let s = r.spot(frames)?;
            total = total.checked_add(s.runs.iter().map(|(_, v)| v.len()).sum())?;
            fitted = fitted.checked_add(s.fit.as_ref().map_or(0, SpotFit::frames))?;
            if total > MAX_TOTAL_PLACES || fitted > MAX_TOTAL_PLACES {
                return None;
            }
            spots.push(s);
        }
        let mut faces = Vec::new();
        while r.at < b.len() && faces.len() < MAX_PEOPLE {
            faces.push(r.faces(frames)?);
        }
        (r.at == b.len()).then_some(HealTracks { start, frame_duration, size: [w as u32, h as u32], frames, spots, faces })
    }
}

fn put(b: &mut Vec<u8>, mut v: u64) {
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

const TAG_NONE: u64 = 0;
const TAG_HEALED: u64 = 1;
const LEFT_TAGS: [(LeftAlone, u64); 3] = [(LeftAlone::NoMark, 2), (LeftAlone::Lost, 3), (LeftAlone::Edge, 4)];

fn put_fit(b: &mut Vec<u8>, fit: Option<&SpotFit>) {
    let Some(f) = fit else {
        put(b, TAG_NONE);
        return;
    };
    if let Some(why) = f.left {
        put(b, LEFT_TAGS.iter().find(|(w, _)| *w == why).map_or(TAG_NONE, |(_, t)| *t));
        return;
    }
    put(b, TAG_HEALED);
    put(b, u64::from(f.half));
    let side = 2 * usize::from(f.half) + 1;
    let mut bits = vec![0u8; (side * side).div_ceil(8)];
    for (i, _) in f.shape.iter().enumerate().filter(|(_, on)| **on) {
        if let Some(v) = bits.get_mut(i / 8) {
            *v |= 1 << (i % 8);
        }
    }
    b.extend_from_slice(&bits);
    for v in f.grain.iter().chain(&f.skin) {
        put(b, zig((f64::from(*v) * POS_Q).round() as i64));
    }
    let wide = f.wide.and_then(Wide::sane);
    put(b, u64::from(wide.is_some()));
    for (v, s) in wide.iter().flat_map(|w| [(w.calm, LIMIT_Q), (w.fine, LIMIT_Q), (w.trust, ALPHA_Q)]) {
        put(b, (f64::from(v) * s).round() as u64);
    }
    put(b, f.runs.len() as u64);
    let mut end = 0usize;
    let mut last: Option<[i64; 7]> = None;
    for (start, places) in &f.runs {
        put(b, start.saturating_sub(end) as u64);
        put(b, places.len() as u64);
        end = start + places.len();
        for p in places {
            let s = [POS_Q, POS_Q, M_Q, M_Q, M_Q, M_Q, ALPHA_Q];
            let q: [i64; 7] = std::array::from_fn(|i| (f64::from(p.get(i).copied().unwrap_or(0.0)) * s.get(i).copied().unwrap_or(1.0)).round() as i64);
            match last {
                None => {
                    for v in &q[..6] {
                        put(b, zig(*v));
                    }
                    put(b, q[6].max(0) as u64);
                }
                Some(l) => {
                    for (v, o) in q.iter().zip(l) {
                        put(b, zig(v - o));
                    }
                }
            }
            last = Some(q);
        }
    }
}

fn put_faces(b: &mut Vec<u8>, faces: &ClipFaces) {
    let mut last = [[0i64; 3]; MAX_OTHERS + 1];
    for f in &faces.frames {
        let Some(s) = f else {
            put(b, 0);
            continue;
        };
        put(b, 2 * s.others.len().min(MAX_OTHERS) as u64 + 2 + u64::from(s.seen));
        for (f, l) in std::iter::once(&s.chosen).chain(&s.others).zip(&mut last) {
            let q = [f.x, f.y, f.h].map(|v| v.round() as i64);
            for (v, o) in q.iter().zip(*l) {
                put(b, zig(v - o));
            }
            *l = q;
        }
    }
}

fn zig(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

fn unzig(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn bytes(&mut self, n: usize) -> Option<&[u8]> {
        let s = self.b.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(s)
    }

    fn var(&mut self) -> Option<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = *self.b.get(self.at)?;
            self.at += 1;
            v |= u64::from(byte & 0x7f).checked_shl(shift)?;
            if byte & 0x80 == 0 {
                return Some(v);
            }
        }
        None
    }

    fn faces(&mut self, frames: usize) -> Option<ClipFaces> {
        let mut last = [[0i64; 3]; MAX_OTHERS + 1];
        let mut out = Vec::new();
        for _ in 0..frames {
            let tag = self.var()?;
            if tag == 0 {
                out.push(None);
                continue;
            }
            let n = usize::try_from(tag / 2).ok()?;
            let mut all = Vec::new();
            for l in last.get_mut(..n)? {
                for v in l.iter_mut() {
                    *v = v.checked_add(unzig(self.var()?)).filter(|v| v.unsigned_abs() <= MAX_POS as u64)?;
                }
                all.push(Face { x: l[0] as f32, y: l[1] as f32, h: l[2] as f32 });
            }
            if all.is_empty() || all.iter().any(|f| f.h < 1.0) {
                return None;
            }
            let chosen = all.remove(0);
            out.push(Some(Scene { chosen, seen: tag % 2 == 1, others: all }));
        }
        Some(ClipFaces { frames: out })
    }

    fn spot(&mut self, frames: usize) -> Option<HealSpot> {
        let index = self.var()? as usize;
        let flags = self.var()?;
        let uv = [self.var()?, self.var()?, self.var()?];
        let nruns = self.var()? as usize;
        if index > MAX_SPOTS * 16 || flags & !(FLAG_MANUAL | FLAG_KEEP | FLAG_PENDING) != 0 || uv.iter().any(|v| *v > MAX_UV) || nruns > frames {
            return None;
        }
        let mut runs = Vec::new();
        let (mut end, mut last): (usize, Option<[i64; 4]>) = (0, None);
        for k in 0..nruns {
            let gap = usize::try_from(self.var()?).ok()?;
            let len = usize::try_from(self.var()?).ok()?;
            let start = end.checked_add(gap)?;
            end = start.checked_add(len)?;
            if len == 0 || end > frames || (k > 0 && gap == 0) {
                return None;
            }
            let mut places = Vec::new();
            // Every place takes at least 4 bytes: a short payload cannot claim a huge run.
            places.try_reserve_exact(len.min(self.b.len().saturating_sub(self.at) / 4 + 1)).ok()?;
            for _ in 0..len {
                let q = match last {
                    None => [unzig(self.var()?), unzig(self.var()?), unzig(self.var()?), i64::try_from(self.var()?).ok()?],
                    Some(l) => {
                        let mut q = [0i64; 4];
                        for (v, o) in q.iter_mut().zip(l) {
                            *v = o.checked_add(unzig(self.var()?))?;
                        }
                        q
                    }
                };
                if !(1..=255).contains(&q[3]) || q[..3].iter().any(|v| v.unsigned_abs() > MAX_POS as u64) || q[2] < 0 {
                    return None;
                }
                places.push([q[0] as f64 / POS_Q, q[1] as f64 / POS_Q, q[2] as f64 / POS_Q, q[3] as f64 / ALPHA_Q].map(|v| v as f32));
                last = Some(q);
            }
            runs.push((start, places));
        }
        let fit = self.fit(frames)?;
        let manual = flags & FLAG_MANUAL != 0;
        Some(HealSpot {
            index,
            manual,
            keep: !manual && flags & FLAG_KEEP != 0,
            pending: manual && flags & FLAG_PENDING != 0,
            uv: uv.map(|v| (v as f64 / POS_Q) as f32),
            runs,
            fit,
        })
    }

    /// A spot's fit: `Some(None)` for none, `None` for anything unreadable.
    fn fit(&mut self, frames: usize) -> Option<Option<SpotFit>> {
        let tag = self.var()?;
        if tag == TAG_NONE {
            return Some(None);
        }
        if let Some((why, _)) = LEFT_TAGS.iter().find(|(_, t)| *t == tag) {
            return Some(Some(SpotFit::left_alone(*why)));
        }
        if tag != TAG_HEALED {
            return None;
        }
        let half = usize::try_from(self.var()?).ok().filter(|h| *h <= MAX_HALF)?;
        let side = 2 * half + 1;
        let bits = self.bytes((side * side).div_ceil(8))?;
        let shape: Vec<bool> = (0..side * side).map(|i| bits.get(i / 8).is_some_and(|v| v >> (i % 8) & 1 != 0)).collect();
        let mut vals = [0f32; 5];
        for (k, v) in vals.iter_mut().enumerate() {
            let s = unzig(self.var()?);
            // `unsigned_abs`: the text may hold i64::MIN, whose `abs` overflows.
            if s.unsigned_abs() > if k < 2 { MAX_POS } else { MAX_SKIN } as u64 {
                return None;
            }
            *v = (s as f64 / POS_Q) as f32;
        }
        let wide = match self.var()? {
            0 => None,
            1 => {
                let mut limit = |s: f64, most: f32| self.var().map(|v| (v as f64 / s) as f32).filter(|v| *v <= most);
                Some(Wide { calm: limit(LIMIT_Q, Wide::MOST)?, fine: limit(LIMIT_Q, Wide::MOST)?, trust: limit(ALPHA_Q, 1.0)? })
            }
            _ => return None,
        };
        let nruns = self.var()? as usize;
        if nruns > frames {
            return None;
        }
        let scale = [POS_Q, POS_Q, M_Q, M_Q, M_Q, M_Q, ALPHA_Q];
        let mut runs = Vec::new();
        let (mut end, mut last): (usize, Option<[i64; 7]>) = (0, None);
        for k in 0..nruns {
            let gap = usize::try_from(self.var()?).ok()?;
            let len = usize::try_from(self.var()?).ok()?;
            let start = end.checked_add(gap)?;
            end = start.checked_add(len)?;
            if len == 0 || end > frames || (k > 0 && gap == 0) {
                return None;
            }
            let mut places = Vec::new();
            // Every fit place takes at least 7 bytes: a short payload cannot claim a huge run.
            places.try_reserve_exact(len.min(self.b.len().saturating_sub(self.at) / 7 + 1)).ok()?;
            for _ in 0..len {
                let mut q = [0i64; 7];
                for (i, v) in q.iter_mut().enumerate() {
                    let raw = self.var()?;
                    *v = match last {
                        None if i == 6 => i64::try_from(raw).ok()?,
                        None => unzig(raw),
                        Some(l) => l.get(i).copied()?.checked_add(unzig(raw))?,
                    };
                }
                if !(1..=255).contains(&q[6])
                    || q[..2].iter().any(|v| v.unsigned_abs() > MAX_POS as u64)
                    || q[2..6].iter().any(|v| v.unsigned_abs() > MAX_M as u64)
                {
                    return None;
                }
                places.push(std::array::from_fn(|i| (q.get(i).copied().unwrap_or(0) as f64 / scale.get(i).copied().unwrap_or(1.0)) as f32));
                last = Some(q);
            }
            runs.push((start, places));
        }
        Some(Some(SpotFit { left: None, half: half as u16, shape, grain: [vals[0], vals[1]], wide, skin: [vals[2], vals[3], vals[4]], runs }))
    }
}
