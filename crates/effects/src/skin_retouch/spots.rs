//! Spot healing's analysis; here pass 1: the blemish candidates of a clip.
//!
//! Blemishes are found once per clip on the unwrapped face surface, not per frame, so the list
//! is stable in time and a spot can be healed in every frame or in none. The networks only look
//! (the face mesh and the segmenter's classes of every frame, [`FrameLook`]); everything here is
//! classical resampling and filtering, deterministic and independent of the thread count.
//!
//! # The face surface
//!
//! [`UvMap`]: the layout [`FACE_UV`] (468 mesh points, see [`face_uv`]) on a `1024 × 1024` grid.
//! Every grid pixel (centre `(i + 0.5, j + 0.5)`) inside a triangle of [`FACE_TRIS`] gets that
//! triangle and its barycentric weights (inside: every weight ≥ −1e-4; later triangles overwrite
//! earlier ones). A triangle whose signed area, against the sign of the median area, is below
//! 1e-6 UV px² is folded over in the layout and skipped. `height`: the UV distance of points 10
//! and 152 (the face height on the layout). The search zone is the inside minus the eyes, brows
//! and lips (the convex hulls of [`FEATURES`](super) grown by an elliptic disc of 0.042, 0.010 and
//! 0.026 `height`), the nose base grown by 0.012 `height` (its shadows look exactly like dark
//! spots) and discs of 0.08 `height` around the mouth corners (the end of a smile crease is as
//! round as a spot). Everything below is cropped to the bounding box of the inside.
//!
//! # Collection ([`SpotCollector::add`])
//!
//! Every frame leaves a [`FrameRecord`] (mesh, square, face height, a skin plane) for the
//! tracking pass. Every `step`-th frame, `step = max(2, ⌈frames / 120⌉)`, that has a mesh is also
//! unwrapped: each UV pixel's frame position is the barycentric mix of its triangle's mesh points;
//! the texture is the frame sampled there bilinearly (positions on OpenCV's 1/32-pixel grid,
//! outside the frame black), rounded to bytes. A triangle faces the camera when
//! `√(frame area / UV area) > 0.5 ×` the median of that scale over the triangles with a positive
//! one. `valid` = facing ∧ skin > 0.6 ∧ hair < 0.5 ∧ zone, where skin is `face·(1 − hair)·(1 −
//! others)` of the 256-grid classes sampled bilinearly at `(x − x0)/side·256`, and hair is the
//! stage-1 hair gate's weight (`smoothstep(0.022, 0.036, e)` on the crop, with this skin resized to
//! the crop as its mask) sampled at `(x − x0, y − y0)`. A frame with fewer than 500 valid pixels
//! is dropped. Stored per pixel: 3 colour bytes and a flag byte (valid, facing).
//!
//! # Registration ([`SpotCollector::finish`])
//!
//! The mesh slides on the skin by up to [`SLIDE`] and jitters, so the textures of different
//! frames do not line up. `gray` is OpenCV's integer `BGR2GRAY`. A frame is registered onto a
//! reference by the dense flow of [`flow`] from the reference's gray to the frame's (the
//! reference's own gray where the frame does not face the camera, so no flow there); it is
//! resampled at `x + flow` (bilinear, 1/32 grid, outside 0), and its mask resampled the same way
//! must exceed 0.99, with `|flow| ≤ 3·tol`, `tol = max(2, ⌊SLIDE·height⌋)`. `ref₁` is the plain
//! mean over the facing pixels; `ref₂` the mean of the frames registered onto `ref₁` (facing
//! masks); the mean texture and its count `cnt` the frames registered onto `ref₂` with the valid
//! masks. Means are `round(clamp(m)·255)` bytes for the references, floats for the mean.
//!
//! # Scores and candidates
//!
//! `blob_scores` on OpenCV's float Lab (L 0..100, a), for every `s = max(1.2, rel·height)`,
//! `rel` in [`SPOT_SCALES`]: `inner` = the valid pixels eroded by a `k × k` square,
//! `k = ⌊5s⌋ | 1` (outside the box counts as valid); scales with fewer than 200 inner pixels are
//! skipped. `sm`, `ring` = mask-normalised Gaussian blurs (σ = s, 2.5s) of L and a; the smaller
//! principal curvature of `sm.L` (a round dip) and minus the larger of `sm.a` (a round bump),
//! from 3×3 Sobel second derivatives (reflect-101) times s², each turned into robust sigmas over
//! `inner` (`max((x − median)/(1.4826·MAD + 1e-6), 0)`); the score is their `hypot` on `inner`,
//! zeroed where neither `ring.L − sm.L` nor `sm.a − ring.a` reaches 1 Lab unit. The best scale
//! wins per pixel; red when `redder > 0.6·darker` there.
//!
//! Candidates: local maxima of the mean's score (`≥ 3`, at least the 7×7 maximum − 1e-6) where
//! `cnt ≥ max(5, 0.3·n)`. Every registered frame (500+ mask pixels) scores the same way, dilated
//! by a 7×7 ellipse, and gives `p` at the candidates inside its mask. With at least
//! `max(5, 0.3·n)` values, `conf = max(√(score·median p), percentile₆₀ p)`, `r = 2.2·s + 1`.
//! Sorted by `conf` (stable), a candidate closer than half the sum of the radii to a kept one is
//! the same mark; `auto = conf ≥ 9 − 5·sensitivity`; at most [`MAX_SPOTS`]. Then [`crowd_auto`].
//!
//! # Moles
//!
//! A mark the soft blemish filter keeps by its own mole rule (a dip deeper than its `MOLE` depth,
//! measured per frame) can drop under that depth in a blurred frame, or with the head turned away,
//! and fade there. So pass 1
//! measures every candidate the way that rule does, once, on the mean texture: `depth` = the
//! filter's dip depth `D` (`soften`: the minimum over 12 directions of the closings of the
//! pre-blurred L by a segment of 0.036 face heights, minus L; the pixels outside the search are no
//! wall), its maximum within the rule's disc around the candidate, with the layout's face height as
//! the filter's (`mole_depths`). A dark candidate at least [`MOLE_DEPTH`] deep is a mole
//! ([`pick_moles`], at most [`MAX_MOLES`], deepest first): pass 2 follows it, pass 3 fits it, and
//! it is kept by default ([`HealSpot::keep`]): the filter leaves a disc on its track alone in every
//! frame. [`MOLE_DEPTH`] is lower than the depth the rule starts to keep from: the mean of a clip
//! is shallower than the mark in its sharp frames, and a dark pimple kept by mistake (the user's
//! one click heals it) is a smaller fault than a mole that fades when the head turns.
//!
//! # Order of work
//!
//! A clip is analysed in two passes over its frames, in order: [`ClipLook::look`] on every frame
//! feeds [`SpotCollector::add`]; [`SpotCollector::finish`] gives the [`ClipSpots`]; a second pass
//! feeds every frame to [`Tracker::add`] (pass 2, see `track`), and [`Tracker::finish`] gives the
//! [`HealTracks`]; two more passes feed every frame to [`Fitter::add`] (pass 3), whose
//! [`SpotFit`]s go into the tracks' spots before a project keeps them ([`HealTracks::encode`]).
//! At render time each frame's fitted
//! spots become patches ([`HealTracks::patches`], [`plan_heal`], see `patch`, and `wide` for the
//! large marks of a close-up), then the soft
//! blemish filter ([`plan_soften`], see `soften`; no analysis of the clip needed) plans its change
//! of the patched frame, the spots the user keeps left alone ([`SpotChoices::kept`]), and
//! [`apply_heal`] adds both to the frame in one pass.
//!
//! # Pass 3: the fit
//!
//! The tracker's places are a first guess. [`Fitter`] (see `fit`) takes every frame twice more,
//! in order, and gives each followed spot one [`SpotFit`]: the mark's exact place in every frame
//! (matched by its look), one shape for the clip, and one decision: healed in every frame that sees
//! it, or left alone in all of them ([`LeftAlone`]: no mark at its place, lost in the motion, or
//! seen next to what is not skin).
//!
//! # Spots chosen by hand
//!
//! The user's own choices ([`SpotChoices`], `choice`) are kept apart from the analysis: spots made
//! by hand, each the clicked frame and pixel ([`Click`]) and its place on the face surface
//! ([`UvMap::uv_at`]), which [`HandFitter`] follows from the click through the clip (see `hand`)
//! and which are healed whatever their colour or kept (switched off), and automatic spots the user keeps, or heals although they look like
//! moles. Switching is applied at render time, so it needs no new analysis.

mod choice;
mod donor;
mod face_uv;
mod fit;
mod flow;
mod hand;
mod heal;
mod look;
mod patch;
mod seen;
mod soften;
mod telea;
mod track;
mod wide;

use std::sync::{Arc, OnceLock};

use effectcraft_segment::selfie::{self, BACKGROUND, BODY_SKIN, FACE_SKIN, HAIR, OTHERS, SkinClasses};
use rayon::prelude::*;

pub use choice::{Click, ListedSpot, MAX_HEAL, MAX_OFF, ManualSpot, SpotChoices, list_spots, same_mark};
pub use face_uv::{FACE_TRIS, FACE_UV};
pub use fit::{FitFacts, Fitter, WHOLE, WHOLE_FRAMES};
use flow::{Plane, dense_flow};
pub use hand::{HandFitter, HandMark};
pub use heal::{HealSpot, HealTracks, LeftAlone, MAX_HALF, SpotFit, SpotPlace};
pub use look::{ClipLook, late_mesh};
pub use patch::{Heal, MAX_PLACES, MIN_AMOUNT, Patch, apply_heal, plan_heal};
pub(super) use soften::zones;
pub use soften::{EYE_ZONE, KeepPlace, NOSE_ZONE, SOFTEN, plan_soften};
pub use track::{HARD_EDGE, RING_BYTES, Tracker};
pub use wide::Wide;

use super::{FEATURES, FrameLook, HAIR_E, HAIR_FINE, HAIR_POOL, MIN_SIGMA, convex_hull, hull_row, masked_blur, reflect101, upsample};
use crate::util::smoothstep;

/// Part of the key a stored clip analysis is saved with: bump it whenever passes 1 or 2 change
/// what they find (or the stored places change meaning), so older analyses are cleared and made
/// again. 2: places in layer pixels. 3: spots carry their face-surface place and hand-made spots.
/// 4: a sure mesh places a spot whose track is left behind or sits on another mark. 5: spots carry
/// pass 3's fit (exact places, one shape, healed or left alone). 6: moles, followed and kept by
/// default. 7: hand-made spots are healed where they were clicked (`hand`). 8: large marks carry
/// their whole hole and their donor (`donor`). 9: a highlight is no hard edge, a large mark is healed
/// up to the face's edge, a clicked one with its rim.
pub const CLIP_ANALYSIS_VERSION: u32 = 9;
/// Side of the UV grid, pixels.
pub const UV_SIZE: usize = 1024;

/// The `u` of a spot on the face of person `who` ([`HealTracks::faces`]): their layouts lie side by
/// side, so marks at one place of two faces are two marks to the lists of choices.
pub fn person_u(who: usize, u: f32) -> f32 {
    (who * UV_SIZE) as f32 + u
}

/// The person and the place on their own layout of such a `u`.
pub fn person_of(u: f32) -> (usize, f32) {
    let who = (u.max(0.0) / UV_SIZE as f32) as usize;
    (who, u - (who * UV_SIZE) as f32)
}
/// Points of the mesh the layout knows (the irises are not in it).
pub const LAYOUT_POINTS: usize = 468;
/// Spot scales, in face heights. Nothing wider than ~7 mm: a broad red patch is blush or a flush,
/// the tone evening's job, not a hole to fill.
pub const SPOT_SCALES: [f32; 3] = [0.004, 0.006, 0.009];
/// How far the mesh may slide over the skin, in face heights (next to nothing on the cheeks, up to
/// ~2 % on the chin and the jaw line).
pub const SLIDE: f32 = 0.02;
/// Weakest score of the mean texture (robust sigmas) that still becomes a candidate: the list is
/// meant to hold every visible mark, ranked; the user switches them by hand.
pub const CAND_MIN: f32 = 3.0;
/// A dark candidate with at least `CROWD.1` other candidates closer than `CROWD.0` face heights on
/// the face surface is texture (a dimpled chin, freckles, stubble), not a mark: it is not healed by
/// default.
pub const CROWD: (f32, usize) = (0.08, 6);
/// Longest candidate list.
pub const MAX_SPOTS: usize = 80;
/// A dark candidate this deep ([`Candidate::depth`], Lab L) is a mole, kept by default. Set between
/// what two clips showed: the dark marks that were pimples measured at most 4.4, the two moles 9.75
/// and 24.8. The filter's own rule starts to keep at 9 (its `MOLE.0`) in a frame, which the mole
/// at 9.75 on the mean fell under in most frames of a turned head: the filter alone wiped it there.
pub const MOLE_DEPTH: f32 = 7.0;
/// Most moles followed (the deepest).
pub const MAX_MOLES: usize = 12;
/// Most spots made by hand on one instance.
pub const MAX_MANUAL: usize = 40;
/// Default sensitivity: `auto` from a confidence of 6.5 robust sigmas.
pub const SENSITIVITY: f32 = 0.5;
/// Most textures kept for the search, and the byte budgets of the stored textures and of the
/// per-frame records.
pub const MAX_SAMPLES: usize = 120;
pub const TEXTURE_BUDGET: usize = 300 << 20;
pub const RECORD_BUDGET: usize = 256 << 20;
/// A frame's record without its skin plane (the mesh as `f32` pairs, the rest), and the smallest
/// skin plane side the records shrink to.
pub const RECORD_BASE_BYTES: usize = LAYOUT_POINTS * 8 + 128;
pub const MIN_SKIN_RES: usize = 16;
/// The longest clip an analysis accepts: the most frames whose records still fit
/// [`RECORD_BUDGET`] at the smallest skin plane (about 63,000: 17 minutes at 60 fps). Then the
/// tracker's rows add at most ([`MAX_SPOTS`] + [`MAX_MANUAL`]) × frames × 24 bytes (`f32` places
/// and a facing).
pub const MAX_CLIP_FRAMES: usize = RECORD_BUDGET / (RECORD_BASE_BYTES + MIN_SKIN_RES * MIN_SKIN_RES);

/// How far the spot search keeps away from each of [`FEATURES`](super), in face heights. The brows
/// get a narrow margin: brow hairs are kept out by the hair gate, not by distance, and a wide one
/// hid a real pimple next to a brow.
const SEARCH_MARGIN: [f32; 5] = [0.042, 0.042, 0.010, 0.010, 0.026];
/// Nostrils and the groove under the nose: their shadows look exactly like dark spots.
const NOSE_BASE: [usize; 21] = [129, 102, 49, 64, 98, 97, 2, 326, 327, 294, 279, 331, 358, 438, 457, 274, 1, 44, 237, 218, 164];
const NOSE_MARGIN: f32 = 0.012;
const MOUTH_CORNERS: [usize; 2] = [61, 291];
const MOUTH_CORNER_R: f32 = 0.08;
/// Skin and hair limits of a valid texture pixel.
const SEEN_SKIN: f32 = 0.6;
const HAIRY: f32 = 0.5;
/// Fewest valid pixels of a kept texture, and of a registered frame.
const MIN_VALID: usize = 500;
/// Fewest eroded pixels of a scale.
const MIN_INNER: usize = 200;
/// Scores are zeroed where the spot is fainter than this (Lab units).
const MIN_CONTRAST: f32 = 1.0;
const RED_SHARE: f32 = 0.6;
/// Registered frames: the 7×7 neighbourhood that absorbs what the flow leaves misaligned.
const NEAR: usize = 3;
/// Frames registered at once (bounds the working memory; the result does not depend on it).
const BATCH: usize = 4;
const FLAG_VALID: u8 = 1;
const FLAG_FACING: u8 = 2;

// ------------------------------------------------------------------ the face surface

/// The face surface layout rasterised on a square grid (see the module doc).
#[derive(Clone, Debug)]
pub struct UvMap {
    size: usize,
    px: Vec<[f64; 2]>,
    tris: Vec<[usize; 3]>,
    area: Vec<f64>,
    tri_id: Vec<i32>,
    bary: Vec<[f32; 3]>,
    height: f64,
    folded: usize,
    bbox: [usize; 4],
}

impl UvMap {
    /// The layout `uv` (0..1 per point) with `tris` on a `size × size` grid. `None` for an empty or
    /// absurd grid, a layout without points 10 and 152, or one where no triangle is drawn.
    pub fn new(uv: &[[f32; 2]], tris: &[[u16; 3]], size: usize) -> Option<UvMap> {
        if !(16..=4096).contains(&size) || uv.iter().flatten().any(|v| !v.is_finite()) {
            return None;
        }
        let s = size as f64;
        let px: Vec<[f64; 2]> = uv.iter().map(|p| [f64::from(p[0]) * s, f64::from(p[1]) * s]).collect();
        let tris: Vec<[usize; 3]> = tris.iter().map(|t| t.map(usize::from)).filter(|t| t.iter().all(|&i| i < px.len())).collect();
        let corner = |t: &[usize; 3], k: usize| t.get(k).and_then(|&i| px.get(i)).copied().unwrap_or([0.0; 2]);
        let area: Vec<f64> = tris.iter().map(|t| signed_area(corner(t, 0), corner(t, 1), corner(t, 2))).collect();
        let winding = median_f64(&area).map_or(1.0, f64::signum);
        let mut tri_id = vec![-1i32; size * size];
        let mut bary = vec![[0f32; 3]; size * size];
        let mut folded = 0;
        for (t, (tri, &ar)) in tris.iter().zip(&area).enumerate() {
            if ar * winding < 1e-6 {
                folded += 1;
                continue;
            }
            raster_triangle([corner(tri, 0), corner(tri, 1), corner(tri, 2)], ar, t as i32, size, &mut tri_id, &mut bary);
        }
        let bbox = inside_box(&tri_id, size)?;
        let (a, b) = (px.get(10)?, px.get(152)?);
        let height = (a[0] - b[0]).hypot(a[1] - b[1]);
        (height.is_finite() && height > 1.0).then_some(UvMap { size, px, tris, area, tri_id, bary, height, folded, bbox })
    }

    /// The canonical layout ([`FACE_UV`], [`FACE_TRIS`]) at [`UV_SIZE`], built once.
    pub fn canonical() -> Option<Arc<UvMap>> {
        static M: OnceLock<Option<Arc<UvMap>>> = OnceLock::new();
        M.get_or_init(|| UvMap::new(&FACE_UV, &FACE_TRIS, UV_SIZE).map(Arc::new)).clone()
    }

    pub fn size(&self) -> usize {
        self.size
    }
    /// The face height on the layout (UV pixels).
    pub fn height(&self) -> f64 {
        self.height
    }
    /// Triangles skipped because they are folded over in the layout.
    pub fn folded(&self) -> usize {
        self.folded
    }
    /// The triangles (point indices).
    pub fn triangles(&self) -> &[[usize; 3]] {
        &self.tris
    }
    /// `[x0, y0, x1, y1)` of the drawn pixels.
    pub fn bbox(&self) -> [usize; 4] {
        self.bbox
    }
    /// The share of the grid inside the face.
    pub fn coverage(&self) -> f64 {
        self.tri_id.iter().filter(|t| **t >= 0).count() as f64 / (self.size * self.size) as f64
    }
    /// The layout position of point `i` (UV pixels).
    pub fn point(&self, i: usize) -> Option<[f64; 2]> {
        self.px.get(i).copied()
    }

    /// The triangle under the UV pixel `(⌊u⌋, ⌊v⌋)`.
    pub fn triangle_at(&self, u: f64, v: f64) -> Option<usize> {
        let (x, y) = (u.floor(), v.floor());
        if !(x >= 0.0 && y >= 0.0 && x < self.size as f64 && y < self.size as f64) {
            return None;
        }
        let t = *self.tri_id.get(y as usize * self.size + x as usize)?;
        usize::try_from(t).ok()
    }

    /// Per triangle: frame pixels per UV pixel in the frame whose mesh (frame pixels) is `mesh`; 0
    /// where the triangle faces away (or a point is missing or not finite).
    pub fn tri_scale(&self, mesh: &[[f32; 2]]) -> Vec<f32> {
        let p = |i: usize| mesh.get(i).map(|q| [f64::from(q[0]), f64::from(q[1])]);
        self.tris
            .iter()
            .zip(&self.area)
            .map(|(t, &uv_area)| {
                let (Some(a), Some(b), Some(c)) = (p(t[0]), p(t[1]), p(t[2])) else { return 0.0 };
                let ratio = signed_area(a, b, c) / if uv_area.abs() < 1e-6 { 1.0 } else { uv_area };
                let s = ratio.max(0.0).sqrt();
                if s.is_finite() { s as f32 } else { 0.0 }
            })
            .collect()
    }

    /// The frame position (pixels) of the UV pixel `(⌊u⌋, ⌊v⌋)` in the frame whose mesh is `mesh`,
    /// and its triangle.
    pub fn locate(&self, mesh: &[[f32; 2]], u: f64, v: f64) -> Option<([f64; 2], usize)> {
        let t = self.triangle_at(u, v)?;
        let i = v.floor() as usize * self.size + u.floor() as usize;
        Some((self.frame_xy(mesh, i, t)?, t))
    }

    /// Frame position of grid pixel `i` inside triangle `t`.
    fn frame_xy(&self, mesh: &[[f32; 2]], i: usize, t: usize) -> Option<[f64; 2]> {
        let (b, tri) = (self.bary.get(i)?, self.tris.get(t)?);
        let mut xy = [0f64; 2];
        for (w, &k) in b.iter().zip(tri) {
            let q = mesh.get(k)?;
            xy[0] += f64::from(*w) * f64::from(q[0]);
            xy[1] += f64::from(*w) * f64::from(q[1]);
        }
        (xy[0].is_finite() && xy[1].is_finite()).then_some(xy)
    }

    /// The layout position (UV pixels; grid pixel `(⌊u⌋, ⌊v⌋)` holds it) of the frame point `(x, y)`
    /// in the frame whose mesh is `mesh`: the inverse of [`locate`](Self::locate). Of the drawn
    /// triangles facing the camera that hold the point (barycentric weights ≥ −1e-6), the one shown
    /// largest (the front one where the mesh folds over itself) wins. Also returns its triangle,
    /// its frame pixels per UV pixel and how squarely it faces the camera (its scale over the
    /// median of the positive ones). `None`: the point is on no such triangle.
    pub fn uv_at(&self, mesh: &[[f32; 2]], x: f64, y: f64) -> Option<([f64; 2], usize, f64, f64)> {
        if !(x.is_finite() && y.is_finite()) {
            return None;
        }
        let scale = self.tri_scale(mesh);
        let front = f64::from(track::front_of(&scale));
        let p = |i: usize| mesh.get(i).map(|q| [f64::from(q[0]), f64::from(q[1])]);
        let mut best: Option<([f64; 2], usize, f64)> = None;
        for (t, tri) in self.tris.iter().enumerate() {
            let sc = f64::from(scale.get(t).copied().unwrap_or(0.0));
            if sc <= 0.0 || best.is_some_and(|b| b.2 >= sc) {
                continue;
            }
            let (Some(a), Some(b), Some(c)) = (p(tri[0]), p(tri[1]), p(tri[2])) else { continue };
            let area = signed_area(a, b, c);
            if area.abs() < 1e-9 {
                continue;
            }
            let w = [signed_area([x, y], b, c) / area, signed_area(a, [x, y], c) / area, signed_area(a, b, [x, y]) / area];
            if w.iter().any(|v| *v < -1e-6) {
                continue;
            }
            let mut uv = [0.0; 2];
            for (wk, &k) in w.iter().zip(tri) {
                let q = self.px.get(k)?;
                uv[0] += wk * q[0];
                uv[1] += wk * q[1];
            }
            // A triangle folded over in the layout is not drawn: its points belong to no grid pixel.
            if self.triangle_at(uv[0], uv[1]).is_some() {
                best = Some((uv, t, sc));
            }
        }
        best.map(|(uv, t, sc)| (uv, t, sc, sc / front))
    }

    /// The radius (UV pixels) a spot made by hand gets when none is given: a candidate's at the
    /// smallest of [`SPOT_SCALES`] (`2.2·s + 1`, `s = max(1.2, scale·height)`). The patch follows
    /// the mark's own shape out to `1.6·r + 3` anyway; a larger default reached past small marks
    /// into the skin around them and weakened the patch where the mark is faint.
    pub fn manual_r(&self) -> f32 {
        2.2 * (f64::from(SPOT_SCALES[0]) * self.height).max(1.2) as f32 + 1.0
    }

    /// Where spots are searched for: inside the face, outside the protected features (row-major
    /// `size²`).
    pub fn search_zone(&self) -> Vec<bool> {
        let s = self.size;
        let mut feat = vec![false; s * s];
        let lists = FEATURES.iter().map(|f| f.0).zip(SEARCH_MARGIN).chain(std::iter::once((&NOSE_BASE[..], NOSE_MARGIN)));
        for (idx, margin) in lists {
            let pts: Vec<[f64; 2]> = idx.iter().filter_map(|&i| self.px.get(i)).copied().collect();
            let hull: Vec<[f64; 2]> = convex_hull(pts).into_iter().map(|p| [p[0].trunc(), p[1].trunc()]).collect();
            let k = ((f64::from(margin) * self.height) as usize).max(1);
            fill_dilated_hull(&mut feat, s, s, &hull, k);
        }
        let r = (f64::from(MOUTH_CORNER_R) * self.height).floor();
        for c in MOUTH_CORNERS.iter().filter_map(|&i| self.px.get(i)) {
            fill_disc(&mut feat, s, s, [c[0].trunc(), c[1].trunc()], r);
        }
        self.tri_id.iter().zip(&feat).map(|(t, f)| *t >= 0 && !f).collect()
    }
}

fn signed_area(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
}

/// Mark the grid pixels inside triangle `p` (signed area `area`) as triangle `t`.
fn raster_triangle(p: [[f64; 2]; 3], area: f64, t: i32, size: usize, tri_id: &mut [i32], bary: &mut [[f32; 3]]) {
    let [pa, pb, pc] = p;
    let last = (size - 1) as f64;
    let x0 = pa[0].min(pb[0]).min(pc[0]).floor().clamp(0.0, last) as usize;
    let y0 = pa[1].min(pb[1]).min(pc[1]).floor().clamp(0.0, last) as usize;
    let x1 = pa[0].max(pb[0]).max(pc[0]).ceil().clamp(0.0, last) as usize;
    let y1 = pa[1].max(pb[1]).max(pc[1]).ceil().clamp(0.0, last) as usize;
    let den = 2.0 * area;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let (qx, qy) = (x as f64 + 0.5, y as f64 + 0.5);
            let w0 = ((pb[0] - qx) * (pc[1] - qy) - (pb[1] - qy) * (pc[0] - qx)) / den;
            let w1 = ((pc[0] - qx) * (pa[1] - qy) - (pc[1] - qy) * (pa[0] - qx)) / den;
            let w2 = 1.0 - w0 - w1;
            if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                let i = y * size + x;
                if let (Some(id), Some(b)) = (tri_id.get_mut(i), bary.get_mut(i)) {
                    *id = t;
                    *b = [w0 as f32, w1 as f32, w2 as f32];
                }
            }
        }
    }
}

fn inside_box(tri_id: &[i32], size: usize) -> Option<[usize; 4]> {
    let mut b = [usize::MAX, usize::MAX, 0, 0];
    for (i, _) in tri_id.iter().enumerate().filter(|(_, t)| **t >= 0) {
        let (x, y) = (i % size, i / size);
        b = [b[0].min(x), b[1].min(y), b[2].max(x + 1), b[3].max(y + 1)];
    }
    (b[0] < b[2]).then_some(b)
}

/// Fill the convex polygon `hull` (integer vertices) grown by an elliptic disc of radius `k`
/// (OpenCV's `MORPH_ELLIPSE` of size `2k + 1`).
fn fill_dilated_hull(m: &mut [bool], w: usize, h: usize, hull: &[[f64; 2]], k: usize) {
    if hull.is_empty() {
        return;
    }
    let kf = k as f64;
    let half: Vec<f64> = (0..=2 * k).map(|i| (kf * kf - (i as f64 - kf).powi(2)).max(0.0).sqrt().round_ties_even()).collect();
    let (ymin, ymax) = hull.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, u), p| (l.min(p[1]), u.max(p[1])));
    let lo = (ymin - kf).max(0.0) as usize;
    let hi = ((ymax + kf).min((h - 1) as f64)).max(0.0) as usize;
    for y in lo..=hi.min(h.saturating_sub(1)) {
        let mut span: Option<(f64, f64)> = None;
        for (d, hw) in half.iter().enumerate() {
            let Some((l, r)) = hull_row(hull, y as f64 + d as f64 - kf) else { continue };
            span = Some(span.map_or((l - hw, r + hw), |(a, b)| (a.min(l - hw), b.max(r + hw))));
        }
        let Some((l, r)) = span else { continue };
        if r < 0.0 || l > (w - 1) as f64 {
            continue;
        }
        let (l, r) = (l.max(0.0) as usize, r.min((w - 1) as f64) as usize);
        if let Some(row) = m.get_mut(y * w + l..=y * w + r) {
            row.fill(true);
        }
    }
}

fn fill_disc(m: &mut [bool], w: usize, h: usize, c: [f64; 2], r: f64) {
    let (x0, x1) = ((c[0] - r).max(0.0) as usize, (c[0] + r).clamp(0.0, (w - 1) as f64) as usize);
    let (y0, y1) = ((c[1] - r).max(0.0) as usize, (c[1] + r).clamp(0.0, (h - 1) as f64) as usize);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let (dx, dy) = (x as f64 - c[0], y as f64 - c[1]);
            if dx * dx + dy * dy <= r * r
                && let Some(v) = m.get_mut(y * w + x)
            {
                *v = true;
            }
        }
    }
}

// ------------------------------------------------------------------ per-frame records

/// What every frame of a clip leaves for the tracking pass.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameRecord {
    /// The mesh's points (frame pixels), when the frame has a mesh.
    pub mesh: Option<Vec<[f32; 2]>>,
    /// Without one: the mesh of a second look ([`late_mesh`]), for hand-made spots only (the
    /// automatic ones would else depend on whether a spot was made before they were looked for).
    /// Empty: looked for and not found.
    pub late: Option<Vec<[f32; 2]>>,
    /// The segmenter's square `[x0, y0, x1, y1]`.
    pub roi: [usize; 4],
    pub face_h: f32,
    /// Side of the skin plane (256, less for very long clips).
    pub skin_res: usize,
    /// `round(255·clamp(face + body, 0, 1)·(1 − hair)·(1 − others))` on the square, row-major.
    pub skin: Vec<u8>,
    /// What may lie over the face, neither skin nor background (hair, glasses, clothes): the same at half
    /// the plane's side ([`cover_plane`]). Empty: nothing.
    pub cover: Vec<u8>,
}

impl FrameRecord {
    /// Side of the cover's plane.
    pub fn cover_res(&self) -> usize {
        self.skin_res.div_ceil(2)
    }

    /// The mesh hand-made spots are followed with.
    pub fn any_mesh(&self) -> Option<&[[f32; 2]]> {
        self.mesh.as_deref().or(self.late.as_deref().filter(|m| !m.is_empty()))
    }

    /// The skin plane at frame position `(x, y)`, 0..1 (the cell under it; the square's edge cells
    /// outside it).
    pub fn skin_at(&self, x: f64, y: f64) -> f32 {
        self.plane_at(&self.skin, self.skin_res, x, y)
    }

    /// The same of the cover's plane.
    pub fn cover_at(&self, x: f64, y: f64) -> f32 {
        self.plane_at(&self.cover, self.cover_res(), x, y)
    }

    fn plane_at(&self, plane: &[u8], side: usize, x: f64, y: f64) -> f32 {
        let res = side as f64;
        let cell = |v: f64, a: usize, b: usize| {
            let t = (v - a as f64) / (b.saturating_sub(a)).max(1) as f64 * res;
            if t.is_finite() { t.clamp(0.0, res - 1.0) as usize } else { 0 }
        };
        let (sx, sy) = (cell(x, self.roi[0], self.roi[2]), cell(y, self.roi[1], self.roi[3]));
        plane.get(sy * side + sx).map_or(0.0, |v| f32::from(*v) / 255.0)
    }
}

/// A frame's record, its skin plane at `res × res` cells.
pub fn record_of(look: &FrameLook, res: usize) -> Option<FrameRecord> {
    let [x0, y0, x1, y1] = look.roi;
    if x1 <= x0 || y1 <= y0 || !(look.face_h.is_finite() && look.face_h > 0.0) {
        return None;
    }
    let skin = skin_plane(&look.classes, res)?;
    let mesh = usable_mesh(look.mesh.as_deref());
    let skin_res = res.clamp(1, selfie::SIZE);
    let cover = cover_plane(&look.classes, skin_res.div_ceil(2))?;
    Some(FrameRecord { mesh, late: None, roi: look.roi, face_h: look.face_h as f32, skin_res, skin, cover })
}

/// The skin plane of the segmenter's classes on `res × res` cells (at most 256, the classes' own
/// grid): `round(255·clamp(face + body, 0, 1)·(1 − hair)·(1 − others))`, each cell the mean of the
/// class cells it covers. `None` for classes of another size.
pub fn skin_plane(classes: &SkinClasses, res: usize) -> Option<Vec<u8>> {
    if classes.data.len() != selfie::CLASSES * selfie::SIZE * selfie::SIZE {
        return None;
    }
    let planes = [classes.plane(FACE_SKIN)?, classes.plane(BODY_SKIN)?, classes.plane(HAIR)?, classes.plane(OTHERS)?];
    Some(cells(planes, res, |[f, b, hr, o]| (f + b).clamp(0.0, 1.0) * (1.0 - hr) * (1.0 - o)))
}

/// What is neither skin nor background on `res × res` cells: `round(255·(1 − background)·(1 − face −
/// body))`, as [`skin_plane`].
pub fn cover_plane(classes: &SkinClasses, res: usize) -> Option<Vec<u8>> {
    if classes.data.len() != selfie::CLASSES * selfie::SIZE * selfie::SIZE {
        return None;
    }
    let planes = [classes.plane(FACE_SKIN)?, classes.plane(BODY_SKIN)?, classes.plane(BACKGROUND)?];
    Some(cells(planes, res, |[f, b, back]| (1.0 - back) * (1.0 - f - b).clamp(0.0, 1.0)))
}

/// `of` the classes' values (0..1), averaged over `res × res` cells.
fn cells<const N: usize>(planes: [&[u8]; N], res: usize, of: impl Fn([f32; N]) -> f32) -> Vec<u8> {
    let n = selfie::SIZE;
    let full: Vec<f32> = (0..n * n).map(|i| of(planes.map(|p| f32::from(p.get(i).copied().unwrap_or(0)) / 255.0))).collect();
    let res = res.clamp(1, n);
    (0..res * res)
        .map(|i| {
            let (cx, cy) = (i % res, i / res);
            let (xa, xb) = (cx * n / res, ((cx + 1) * n / res).max(cx * n / res + 1));
            let (ya, yb) = (cy * n / res, ((cy + 1) * n / res).max(cy * n / res + 1));
            let mut s = 0f32;
            for y in ya..yb {
                s += full.get(y * n + xa..y * n + xb).map_or(0.0, |r| r.iter().sum());
            }
            (s / ((xb - xa) * (yb - ya)) as f32 * 255.0).round().clamp(0.0, 255.0) as u8
        })
        .collect()
}

/// The mesh's frame positions when it has every layout point, all finite.
fn usable_mesh(mesh: Option<&[[f32; 3]]>) -> Option<Vec<[f32; 2]>> {
    let m = mesh?;
    (m.len() >= LAYOUT_POINTS && m.iter().all(|p| p[0].is_finite() && p[1].is_finite())).then(|| m.iter().map(|p| [p[0], p[1]]).collect())
}

// ------------------------------------------------------------------ candidates

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// Redder than the skin around (a pimple).
    Red,
    /// Darker (a mole, a freckle, a dark dot).
    Dark,
}

/// A blemish candidate on the face surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    /// UV pixels of the layout the collector used.
    pub u: f32,
    pub v: f32,
    /// Radius, UV pixels.
    pub r: f32,
    /// Robust sigmas.
    pub conf: f32,
    pub kind: Kind,
    /// Healed by default.
    pub auto: bool,
    /// How deep the soft blemish filter's mole rule sees it on the mean face texture (Lab L, see
    /// [`pick_moles`]).
    pub depth: f32,
    /// Kept by default: it looks like a mole ([`pick_moles`]). Followed and fitted like a healed
    /// one, so the user's one click heals it without a new analysis.
    pub keep: bool,
}

/// Dark candidates whose [`Candidate::depth`] reaches [`MOLE_DEPTH`] become moles (`keep`), the
/// deepest [`MAX_MOLES`] of them; every other candidate is no mole. Red ones never are: a deep red
/// bump is a pimple. Crowding ([`crowd_auto`]) does not apply: a mole among freckles is still one,
/// and keeping it only repeats what the filter's own rule does there.
pub fn pick_moles(spots: &mut [Candidate]) {
    let depth = |i: usize| spots.get(i).map_or(0.0, |s| s.depth);
    let mut deep: Vec<usize> = (0..spots.len()).filter(|&i| spots.get(i).is_some_and(|s| s.kind == Kind::Dark && s.depth >= MOLE_DEPTH)).collect();
    // Stable: equal depths keep the ranking's order.
    deep.sort_by(|a, b| depth(*b).total_cmp(&depth(*a)));
    deep.truncate(MAX_MOLES);
    for (i, s) in spots.iter_mut().enumerate() {
        s.keep = deep.contains(&i);
    }
}

/// Dark candidates with at least `CROWD.1` neighbours closer than `CROWD.0·height` lose `auto`
/// (closer than `1.6·(r + r')` is a second view of the same mark, not a neighbour). Idempotent:
/// only `auto` changes and the crowd is counted over all candidates.
pub fn crowd_auto(spots: &mut [Candidate], height: f64) {
    let reach = f64::from(CROWD.0) * height;
    let crowded: Vec<bool> = spots
        .iter()
        .map(|s| {
            let n = spots
                .iter()
                .filter(|o| {
                    let d = (f64::from(o.u) - f64::from(s.u)).hypot(f64::from(o.v) - f64::from(s.v));
                    d > 1.6 * f64::from(o.r + s.r) && d < reach
                })
                .count();
            s.kind == Kind::Dark && s.auto && n >= CROWD.1
        })
        .collect();
    for (s, c) in spots.iter_mut().zip(crowded) {
        if c {
            s.auto = false;
        }
    }
}

// ------------------------------------------------------------------ the collector

/// One unwrapped frame, cropped to the layout's box.
struct Sample {
    index: usize,
    /// RGB bytes, row-major.
    tex: Vec<u8>,
    /// [`FLAG_VALID`] | [`FLAG_FACING`] per pixel.
    flags: Vec<u8>,
}

/// The result of pass 1.
#[derive(Clone, Debug)]
pub struct ClipSpots {
    /// Ranked, strongest first.
    pub candidates: Vec<Candidate>,
    /// One per frame of the clip (`None`: no face seen or not added).
    pub records: Vec<Option<FrameRecord>>,
    /// The layout the candidates' `u, v` refer to.
    pub uv: Arc<UvMap>,
    /// The frame size the records refer to (`[0, 0]` when no frame was added).
    pub size: [usize; 2],
}

/// Collects a clip frame by frame and finds its spot candidates (see the module doc).
pub struct SpotCollector {
    uv: Arc<UvMap>,
    frames: usize,
    step: usize,
    thresh: f32,
    zone: Vec<bool>,
    samples: Vec<Sample>,
    records: Vec<Option<FrameRecord>>,
    skin_res: usize,
    size: [usize; 2],
}

impl SpotCollector {
    /// A collector for a clip of `frames` frames on the layout `uv`; `sensitivity` 0..1 (how readily
    /// a candidate is healed by default; [`SENSITIVITY`] is the tuned one).
    pub fn new(uv: Arc<UvMap>, frames: usize, sensitivity: f32) -> SpotCollector {
        SpotCollector::among(1, uv, frames, sensitivity)
    }

    /// [`new`](Self::new) for one of `people` of a clip: from three on they share the budgets of two.
    pub fn among(people: usize, uv: Arc<UvMap>, frames: usize, sensitivity: f32) -> SpotCollector {
        let part = |budget: usize| 2 * budget / people.max(2);
        let [x0, y0, x1, y1] = uv.bbox;
        let (bw, bh) = (x1 - x0, y1 - y0);
        let zone_full = uv.search_zone();
        let zone = (y0..y1).flat_map(|y| (x0..x1).map(move |x| (x, y))).map(|(x, y)| zone_full.get(y * uv.size + x).copied().unwrap_or(false)).collect();
        let per_sample = (bw * bh * 4).max(1);
        let most = (part(TEXTURE_BUDGET) / per_sample).clamp(1, MAX_SAMPLES);
        let step = frames.div_ceil(most).max(2);
        let skin_res =
            // (the cover's plane takes a quarter of the skin's)
            ((part(RECORD_BUDGET) / frames.max(1)).saturating_sub(RECORD_BASE_BYTES) as f64 / 1.25).sqrt().clamp(MIN_SKIN_RES as f64, selfie::SIZE as f64) as usize;
        let s = if sensitivity.is_finite() { sensitivity.clamp(0.0, 1.0) } else { SENSITIVITY };
        SpotCollector { uv, frames, step, thresh: 9.0 - 5.0 * s, zone, samples: Vec::new(), records: vec![None; frames], skin_res, size: [0, 0] }
    }

    /// Every `step`-th frame with a mesh is unwrapped.
    pub fn step(&self) -> usize {
        self.step
    }

    /// Whether [`add`](Self::add) unwraps frame `index` when it has a mesh (only then are its pixels
    /// read).
    pub fn samples_frame(&self, index: usize) -> bool {
        index < self.frames && index.is_multiple_of(self.step)
    }

    /// The records so far, one per frame.
    pub fn records(&self) -> &[Option<FrameRecord>] {
        &self.records
    }

    /// Bytes held by the stored textures and the records.
    pub fn stored_bytes(&self) -> usize {
        let tex: usize = self.samples.iter().map(|s| s.tex.len() + s.flags.len()).sum();
        let rec: usize = self.records.iter().flatten().map(|r| r.skin.len() + r.cover.len() + r.mesh.as_ref().map_or(0, |m| m.len() * 8) + 64).sum();
        tex + rec
    }

    /// Textures kept so far.
    pub fn samples(&self) -> usize {
        self.samples.len()
    }

    /// Frame `index` of the clip: `rgb` its straight sRGB-encoded 0..1 pixels (row-major `w × h`),
    /// `look` what the networks saw (`None`: no face). Frames may come in any order; a frame added
    /// twice replaces the earlier one; an index past the clip is ignored.
    pub fn add(&mut self, index: usize, rgb: &[[f32; 3]], w: usize, h: usize, look: Option<&FrameLook>) {
        let sampled = self.samples_frame(index);
        if index >= self.frames {
            return;
        }
        // The records are in the pixels of the first frame with a size (its pixels may be left
        // out: only sampled frames need them); frames of other sizes have no face.
        if self.size == [0, 0] && w.checked_mul(h).is_some_and(|n| n > 0) {
            self.size = [w, h];
        }
        let look = look.filter(|_| self.size == [w, h]);
        let Some(slot) = self.records.get_mut(index) else { return };
        *slot = look.and_then(|l| record_of(l, self.skin_res));
        let rec = slot.as_ref();
        self.samples.retain(|s| s.index != index);
        let (Some(look), Some(rec)) = (look, rec) else { return };
        let Some(mesh) = rec.mesh.as_deref() else { return };
        if !sampled || w.checked_mul(h).is_none_or(|n| n == 0 || rgb.len() < n) {
            return;
        }
        if let Some(s) = unwrap(&self.uv, &self.zone, mesh, look, Frame { rgb, w, h }) {
            self.samples.push(Sample { index, ..s });
        }
    }

    /// The candidates and the records (see the module doc). Empty without usable frames.
    pub fn finish(self) -> ClipSpots {
        let (uv, size) = (self.uv.clone(), self.size);
        self.finish_with(&|| false).unwrap_or(ClipSpots { candidates: Vec::new(), records: Vec::new(), uv, size })
    }

    /// [`finish`](Self::finish), giving up (`None`) once `stop` says so: it is asked between
    /// batches of [`BATCH`] frames, a fraction of a second apart.
    pub fn finish_with(self, stop: &dyn Fn() -> bool) -> Option<ClipSpots> {
        self.finish_seen(stop).map(|(spots, _)| spots)
    }

    /// [`finish_with`](Self::finish_with), and the texture the candidates were found on (for
    /// tools that show what the search saw).
    pub fn finish_seen(mut self, stop: &dyn Fn() -> bool) -> Option<(ClipSpots, MeanTexture)> {
        self.samples.sort_by_key(|s| s.index);
        let (candidates, seen) = find_spots(&self.uv, &self.zone, &self.samples, self.thresh, stop)?;
        Some((ClipSpots { candidates, records: self.records, uv: self.uv, size: self.size }, seen))
    }
}

#[derive(Clone, Copy)]
struct Frame<'a> {
    rgb: &'a [[f32; 3]],
    w: usize,
    h: usize,
}

impl Frame<'_> {
    fn px(&self, x: isize, y: isize) -> [f32; 3] {
        if x < 0 || y < 0 || x as usize >= self.w || y as usize >= self.h {
            return [0.0; 3];
        }
        let c = self.rgb.get(y as usize * self.w + x as usize).copied().unwrap_or([0.0; 3]);
        c.map(|v| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 })
    }
}

/// OpenCV's `remap` position: rounded to 1/32 pixel, split into the top-left pixel and weights.
fn remap_pos(x: f64, y: f64) -> Option<(isize, isize, f32, f32)> {
    let (qx, qy) = ((x * 32.0).round(), (y * 32.0).round());
    if !(qx.abs() < 1e12 && qy.abs() < 1e12) {
        return None;
    }
    let (ix, iy) = ((qx / 32.0).floor(), (qy / 32.0).floor());
    Some((ix as isize, iy as isize, ((qx - ix * 32.0) / 32.0) as f32, ((qy - iy * 32.0) / 32.0) as f32))
}

/// Bilinear sample of a plane at a remap position, outside the plane 0.
fn sample0(d: &[f32], w: usize, h: usize, x: f64, y: f64) -> f32 {
    let Some((ix, iy, tx, ty)) = remap_pos(x, y) else { return 0.0 };
    let g = |x: isize, y: isize| {
        if x < 0 || y < 0 || x as usize >= w || y as usize >= h { 0.0 } else { d.get(y as usize * w + x as usize).copied().unwrap_or(0.0) }
    };
    let a = g(ix, iy) * (1.0 - tx) + g(ix + 1, iy) * tx;
    let b = g(ix, iy + 1) * (1.0 - tx) + g(ix + 1, iy + 1) * tx;
    a * (1.0 - ty) + b * ty
}

/// The stage-1 hair gate's weight on the square `roi` of a frame, with `skin` (the crop's mask) as
/// the weights of both blurs.
fn hair_weight(f: Frame, roi: [usize; 4], skin: &[f32], face_h: f32) -> Vec<f32> {
    let side = roi[2] - roi[0];
    let luma: Vec<f32> = (0..side * side)
        .into_par_iter()
        .map(|i| {
            let c = f.px((roi[0] + i % side) as isize, (roi[1] + i / side) as isize);
            0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
        })
        .collect();
    let fine = masked_blur(&luma, skin, side, side, 1, (HAIR_FINE * face_h).max(MIN_SIGMA));
    let hp2: Vec<f32> = luma.par_iter().zip(fine.par_iter()).map(|(y, b)| (y - b) * (y - b)).collect();
    let e2 = masked_blur(&hp2, skin, side, side, 1, HAIR_POOL * face_h);
    e2.into_par_iter().map(|e| smoothstep(HAIR_E.0, HAIR_E.1, e.max(0.0).sqrt())).collect()
}

/// Unwrap one frame onto the layout's box (see the module doc). `None`: too little valid skin.
fn unwrap(uv: &UvMap, zone: &[bool], mesh: &[[f32; 2]], look: &FrameLook, f: Frame) -> Option<Sample> {
    let [x0, y0, x1, y1] = look.roi;
    let side = x1.checked_sub(x0)?;
    if y1.checked_sub(y0)? != side || side < 2 || x1 > f.w || y1 > f.h {
        return None;
    }
    let n = selfie::SIZE;
    let planes = [look.classes.plane(FACE_SKIN)?, look.classes.plane(HAIR)?, look.classes.plane(OTHERS)?];
    let skin: Vec<f32> = (0..n * n)
        .map(|i| {
            let [fa, hr, o] = planes.map(|p| f32::from(p.get(i).copied().unwrap_or(0)) / 255.0);
            fa * (1.0 - hr) * (1.0 - o)
        })
        .collect();
    let crop_skin = upsample(&skin, n, n, 1, side, side);
    let hairy = hair_weight(f, look.roi, &crop_skin, look.face_h as f32);
    let scale = uv.tri_scale(mesh);
    let front = median_f32(&scale.iter().copied().filter(|s| *s > 0.0).collect::<Vec<_>>()).unwrap_or(1.0);
    let [bx0, by0, bx1, by1] = uv.bbox;
    let bw = bx1 - bx0;
    let mut tex = vec![0u8; bw * (by1 - by0) * 3];
    let mut flags = vec![0u8; bw * (by1 - by0)];
    let (sx, sy) = (x0 as f64, y0 as f64);
    let to_grid = n as f64 / side as f64;
    tex.par_chunks_mut(bw * 3).zip(flags.par_chunks_mut(bw)).enumerate().for_each(|(j, (trow, frow))| {
        for (i, (t, fl)) in trow.chunks_mut(3).zip(frow.iter_mut()).enumerate() {
            let g = (by0 + j) * uv.size + bx0 + i;
            let Some(tri) = uv.tri_id.get(g).and_then(|&t| usize::try_from(t).ok()) else { continue };
            let Some([x, y]) = uv.frame_xy(mesh, g, tri) else { continue };
            if let Some((ix, iy, tx, ty)) = remap_pos(x, y) {
                let (p, q, r, s) = (f.px(ix, iy), f.px(ix + 1, iy), f.px(ix, iy + 1), f.px(ix + 1, iy + 1));
                for c in 0..3 {
                    let v = (p[c] * (1.0 - tx) + q[c] * tx) * (1.0 - ty) + (r[c] * (1.0 - tx) + s[c] * tx) * ty;
                    t[c] = (v * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            }
            if scale.get(tri).is_some_and(|s| *s > 0.5 * front) {
                let sk = sample0(&skin, n, n, (x - sx) * to_grid, (y - sy) * to_grid);
                let hr = sample0(&hairy, side, side, x - sx, y - sy);
                let ok = sk > SEEN_SKIN && hr < HAIRY && zone.get(j * bw + i).copied().unwrap_or(false);
                *fl = FLAG_FACING | if ok { FLAG_VALID } else { 0 };
            }
        }
    });
    let valid = flags.iter().filter(|f| **f & FLAG_VALID != 0).count();
    (valid >= MIN_VALID).then_some(Sample { index: 0, tex, flags })
}

// ------------------------------------------------------------------ the search

/// The box's working sizes and constants.
#[derive(Clone, Copy)]
struct Grid {
    w: usize,
    h: usize,
    height: f64,
    /// Largest accepted registration flow, UV pixels.
    max_flow: f32,
}

/// OpenCV's integer `BGR2GRAY` of RGB bytes.
fn gray_u8(c: &[u8]) -> f32 {
    let g = |i: usize| u32::from(c.get(i).copied().unwrap_or(0));
    ((g(0) * 4899 + g(1) * 9617 + g(2) * 1868 + 8192) >> 14) as f32
}

/// A frame registered onto a reference: its colour (0..1) and its mask.
struct Warped {
    rgb: Vec<f32>,
    mask: Vec<bool>,
}

/// Register `s` onto the reference whose gray is `reference`; `flag` picks the mask.
fn register(s: &Sample, reference: &Plane, flag: u8, g: Grid) -> Warped {
    let n = g.w * g.h;
    let facing = |i: usize| s.flags.get(i).is_some_and(|f| f & FLAG_FACING != 0);
    let d: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| if facing(i) { gray_u8(s.tex.get(i * 3..i * 3 + 3).unwrap_or(&[])) } else { reference.d.get(i).copied().unwrap_or(0.0) })
        .collect();
    let flow = dense_flow(reference, &Plane { w: g.w, h: g.h, d });
    let tex: Vec<f32> = s.tex.par_iter().map(|v| f32::from(*v) / 255.0).collect();
    let m: Vec<f32> = s.flags.par_iter().map(|f| if f & flag != 0 { 1.0 } else { 0.0 }).collect();
    let mut rgb = vec![0f32; n * 3];
    let mut mask = vec![false; n];
    rgb.par_chunks_mut(3).zip(mask.par_iter_mut()).enumerate().for_each(|(i, (c, k))| {
        let fv = flow.get(i).copied().unwrap_or([0.0; 2]);
        let (x, y) = ((i % g.w) as f64 + f64::from(fv[0]), (i / g.w) as f64 + f64::from(fv[1]));
        let Some((ix, iy, tx, ty)) = remap_pos(x, y) else { return };
        let at = |x: isize, y: isize| (x >= 0 && y >= 0 && (x as usize) < g.w && (y as usize) < g.h).then(|| y as usize * g.w + x as usize);
        let corners =
            [(at(ix, iy), (1.0 - tx) * (1.0 - ty)), (at(ix + 1, iy), tx * (1.0 - ty)), (at(ix, iy + 1), (1.0 - tx) * ty), (at(ix + 1, iy + 1), tx * ty)];
        let mut wm = 0f32;
        for (p, wt) in corners {
            let Some(p) = p else { continue };
            wm += wt * m.get(p).copied().unwrap_or(0.0);
            for (ch, cv) in c.iter_mut().enumerate() {
                *cv += wt * tex.get(p * 3 + ch).copied().unwrap_or(0.0);
            }
        }
        *k = wm > 0.99 && fv[0].hypot(fv[1]) <= g.max_flow;
    });
    Warped { rgb, mask }
}

/// Mean colour of the samples (registered onto `reference` when given) over the pixels of `flag`,
/// and the count per pixel.
fn mean_texture(samples: &[Sample], reference: Option<&Plane>, flag: u8, g: Grid, stop: &dyn Fn() -> bool) -> Option<(Vec<f64>, Vec<u32>)> {
    let n = g.w * g.h;
    let (mut acc, mut cnt) = (vec![0f64; n * 3], vec![0u32; n]);
    for batch in samples.chunks(BATCH) {
        if stop() {
            return None;
        }
        let warped: Vec<Warped> = batch
            .par_iter()
            .map(|s| match reference {
                Some(r) => register(s, r, flag, g),
                None => Warped { rgb: s.tex.iter().map(|v| f32::from(*v) / 255.0).collect(), mask: s.flags.iter().map(|f| f & flag != 0).collect() },
            })
            .collect();
        for wp in &warped {
            acc.par_chunks_mut(3).zip(cnt.par_iter_mut()).zip(wp.rgb.par_chunks(3).zip(wp.mask.par_iter())).for_each(|((a, c), (t, m))| {
                if *m {
                    for (av, tv) in a.iter_mut().zip(t) {
                        *av += f64::from(*tv);
                    }
                    *c += 1;
                }
            });
        }
    }
    acc.par_chunks_mut(3).zip(cnt.par_iter()).for_each(|(a, c)| {
        for v in a.iter_mut() {
            *v /= f64::from((*c).max(1));
        }
    });
    Some((acc, cnt))
}

/// The gray of a mean texture rounded to bytes (a registration reference).
fn reference_of(mean: &[f64], g: Grid) -> Plane {
    let d = mean
        .par_chunks(3)
        .map(|c| {
            let b: Vec<u8> = c.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8).collect();
            gray_u8(&b)
        })
        .collect();
    Plane { w: g.w, h: g.h, d }
}

/// OpenCV's float `RGB2Lab` (sRGB, D65), L and a only.
fn lab_la(c: &[f32]) -> [f32; 2] {
    let [l, a, _] = lab(c);
    [l, a]
}

/// OpenCV's float `RGB2Lab` (sRGB, D65; channels clamped to 0..1): L 0..100, a and b about ±127.
pub fn lab(c: &[f32]) -> [f32; 3] {
    let [r, g, b] = [0, 1, 2].map(|i| srgb_lin(c.get(i).copied().unwrap_or(0.0)));
    let x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.950456;
    let y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    let z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754;
    let f = |t: f32| if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
    [lightness_of(y), 500.0 * (f(x) - f(y)), 200.0 * (f(y) - f(z))]
}

/// [`lab`]'s L alone.
fn lightness(c: &[f32]) -> f32 {
    let [r, g, b] = [0, 1, 2].map(|i| srgb_lin(c.get(i).copied().unwrap_or(0.0)));
    lightness_of(0.212671 * r + 0.715160 * g + 0.072169 * b)
}

fn lightness_of(y: f32) -> f32 {
    if y > 0.008856 { 116.0 * y.cbrt() - 16.0 } else { 903.3 * y }
}

fn srgb_lin(v: f32) -> f32 {
    let v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn lab_planes(rgb: &[f32]) -> Vec<f32> {
    rgb.par_chunks(3).flat_map_iter(lab_la).collect()
}

/// Round-spot evidence on one texture (see the module doc): score, scale and red per pixel.
struct Blobs {
    score: Vec<f32>,
    scale: Vec<f32>,
    red: Vec<bool>,
}

fn blob_scores(la: &[f32], valid: &[bool], g: Grid) -> Blobs {
    let n = g.w * g.h;
    let mut out = Blobs { score: vec![0.0; n], scale: vec![0.0; n], red: vec![false; n] };
    let wt: Vec<f32> = valid.iter().map(|v| if *v { 1.0 } else { 0.0 }).collect();
    for rel in SPOT_SCALES {
        let s = (f64::from(rel) * g.height).max(1.2) as f32;
        let k = (5.0 * s) as usize | 1;
        let inner = erode_square(valid, g.w, g.h, k / 2);
        if inner.iter().filter(|v| **v).count() < MIN_INNER {
            continue;
        }
        let sm = masked_blur(la, &wt, g.w, g.h, 2, s);
        let ring = masked_blur(la, &wt, g.w, g.h, 2, 2.5 * s);
        let plane = |src: &[f32], c: usize| -> Vec<f32> { src.iter().skip(c).step_by(2).copied().collect() };
        let (sl, sa) = (plane(&sm, 0), plane(&sm, 1));
        let dark = curvature(&sl, g.w, g.h, s, false);
        let red = curvature(&sa, g.w, g.h, s, true);
        let (zd, zr) = (robust_z(&dark, &inner), robust_z(&red, &inner));
        out.score.par_iter_mut().zip(out.scale.par_iter_mut().zip(out.red.par_iter_mut())).enumerate().for_each(|(i, (sc, (scl, rd)))| {
            let inn = inner.get(i).copied().unwrap_or(false);
            let mut v = if inn { zd.get(i).copied().unwrap_or(0.0).hypot(zr.get(i).copied().unwrap_or(0.0)) } else { 0.0 };
            let at = |p: &[f32], c: usize| p.get(i * 2 + c).copied().unwrap_or(0.0);
            let (darker, redder) = (at(&ring, 0) - at(&sm, 0), at(&sm, 1) - at(&ring, 1));
            if darker.max(redder) < MIN_CONTRAST || darker.max(redder).is_nan() {
                v = 0.0;
            }
            if v > *sc {
                *sc = v;
                *scl = s;
                *rd = redder > RED_SHARE * darker;
            }
        });
    }
    out
}

/// The smaller principal curvature (`larger`: minus the larger) of `p`, times `s²`, from 3×3 Sobel
/// second derivatives with reflect-101 borders.
fn curvature(p: &[f32], w: usize, h: usize, s: f32, larger: bool) -> Vec<f32> {
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w.max(1)).enumerate().for_each(|(y, row)| {
        let ys = [reflect101(y as isize - 1, h), y, reflect101(y as isize + 1, h)];
        for (x, o) in row.iter_mut().enumerate() {
            let xs = [reflect101(x as isize - 1, w), x, reflect101(x as isize + 1, w)];
            let v = |j: usize, i: usize| p.get(ys[j] * w + xs[i]).copied().unwrap_or(0.0);
            let mut dxx = 0.0;
            let mut dyy = 0.0;
            for (k, wk) in [1.0f32, 2.0, 1.0].iter().enumerate() {
                dxx += wk * (v(k, 0) - 2.0 * v(k, 1) + v(k, 2));
                dyy += wk * (v(0, k) - 2.0 * v(1, k) + v(2, k));
            }
            let dxy = v(0, 0) - v(0, 2) - v(2, 0) + v(2, 2);
            let half = (dxx + dyy) / 2.0;
            let rad = ((dxx - dyy) / 2.0).hypot(dxy);
            *o = if larger { -(half + rad) * s * s } else { (half - rad) * s * s };
        }
    });
    out
}

/// `max((x − median)/(1.4826·MAD + 1e-6), 0)`, median and MAD over `inner`.
fn robust_z(x: &[f32], inner: &[bool]) -> Vec<f32> {
    let v: Vec<f32> = x.iter().zip(inner).filter(|(_, k)| **k).map(|(v, _)| *v).collect();
    let med = median_f32(&v).unwrap_or(0.0);
    let dev: Vec<f32> = v.iter().map(|a| (a - med).abs()).collect();
    let mad = median_f32(&dev).unwrap_or(0.0) * 1.4826 + 1e-6;
    x.par_iter().map(|a| ((a - med) / mad).max(0.0)).collect()
}

/// Binary erosion by a `(2r+1)²` square; outside the plane counts as set (OpenCV's default).
fn erode_square(m: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    // A pixel survives when its window holds no unset pixel: count unset pixels with prefix sums.
    let rows: Vec<bool> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let (a, b) = (x.saturating_sub(r), (x + r).min(w - 1));
            m.get(y * w + a..=y * w + b).is_some_and(|s| s.iter().all(|v| *v))
        })
        .collect();
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            (y.saturating_sub(r)..=(y + r).min(h - 1)).all(|yy| rows.get(yy * w + x).copied().unwrap_or(false))
        })
        .collect()
}

/// Grey-level dilation by the rows `-R..=R` of a structuring element of half widths `half`.
fn dilate(p: &[f32], w: usize, h: usize, half: &[usize]) -> Vec<f32> {
    let r = half.len() / 2;
    let mut widths: Vec<usize> = half.to_vec();
    widths.sort_unstable();
    widths.dedup();
    // Row maxima for every half width the element uses.
    let row_max: Vec<(usize, Vec<f32>)> = widths
        .iter()
        .map(|&hw| {
            let v = (0..w * h)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    let (a, b) = (x.saturating_sub(hw), (x + hw).min(w - 1));
                    p.get(y * w + a..=y * w + b).map_or(f32::NEG_INFINITY, |s| s.iter().copied().fold(f32::NEG_INFINITY, f32::max))
                })
                .collect();
            (hw, v)
        })
        .collect();
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let mut m = f32::NEG_INFINITY;
            for (d, hw) in half.iter().enumerate() {
                let yy = y as isize + d as isize - r as isize;
                if yy < 0 || yy as usize >= h {
                    continue;
                }
                if let Some((_, rm)) = row_max.iter().find(|(k, _)| k == hw) {
                    m = m.max(rm.get(yy as usize * w + x).copied().unwrap_or(f32::NEG_INFINITY));
                }
            }
            m
        })
        .collect()
}

/// Half widths of OpenCV's `MORPH_ELLIPSE` of size `2r + 1`.
fn ellipse(r: usize) -> Vec<usize> {
    let rf = r as f64;
    (0..=2 * r).map(|i| (rf * rf - (i as f64 - rf).powi(2)).max(0.0).sqrt().round_ties_even() as usize).collect()
}

fn median_f32(v: &[f32]) -> Option<f32> {
    let d: Vec<f64> = v.iter().map(|x| f64::from(*x)).collect();
    median_f64(&d).map(|m| m as f32)
}

/// numpy's median: the mean of the two middle values of an even count.
fn median_f64(v: &[f64]) -> Option<f64> {
    let mut d: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
    let n = d.len();
    if n == 0 {
        return None;
    }
    let (_, hi, _) = d.select_nth_unstable_by(n / 2, f64::total_cmp);
    let hi = *hi;
    if n % 2 == 1 {
        return Some(hi);
    }
    let lo = d.get(..n / 2)?.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Some((lo + hi) / 2.0)
}

/// numpy's linear-interpolation percentile `q` (0..100).
fn percentile(v: &[f32], q: f64) -> Option<f32> {
    let mut d: Vec<f64> = v.iter().map(|x| f64::from(*x)).filter(|x| !x.is_nan()).collect();
    if d.is_empty() {
        return None;
    }
    d.sort_by(f64::total_cmp);
    let pos = q / 100.0 * (d.len() - 1) as f64;
    let (lo, frac) = (pos.floor() as usize, pos - pos.floor());
    let a = *d.get(lo)?;
    let b = d.get(lo + 1).copied().unwrap_or(a);
    Some((a + (b - a) * frac) as f32)
}

/// The mean face texture of a clip on the layout's box: what the search looked at.
#[derive(Clone, Debug, Default)]
pub struct MeanTexture {
    /// Box size, and its top-left corner on the layout.
    pub size: [usize; 2],
    pub origin: [usize; 2],
    /// sRGB 0..1, three per pixel, row-major.
    pub rgb: Vec<f32>,
    /// Where the search was allowed (seen in enough frames, inside the search zone).
    pub ok: Vec<bool>,
}

/// The ranked candidates of the samples (sorted by frame), and the texture they were found on.
fn find_spots(uv: &UvMap, zone: &[bool], samples: &[Sample], thresh: f32, stop: &dyn Fn() -> bool) -> Option<(Vec<Candidate>, MeanTexture)> {
    let [x0, y0, x1, y1] = uv.bbox;
    let (w, h) = (x1 - x0, y1 - y0);
    let n = samples.len();
    if n == 0 || zone.len() != w * h {
        return Some((Vec::new(), MeanTexture::default()));
    }
    let tol = ((f64::from(SLIDE) * uv.height) as usize).max(2);
    let g = Grid { w, h, height: uv.height, max_flow: 3.0 * tol as f32 };
    // Register onto the plain mean, then once more onto the sharper registered mean.
    let ref1 = reference_of(&mean_texture(samples, None, FLAG_FACING, g, stop)?.0, g);
    let ref2 = reference_of(&mean_texture(samples, Some(&ref1), FLAG_FACING, g, stop)?.0, g);
    let (mean, cnt) = mean_texture(samples, Some(&ref2), FLAG_VALID, g, stop)?;
    let need = (0.3 * n as f64).max(5.0);
    let ok: Vec<bool> = cnt.iter().zip(zone).map(|(c, z)| f64::from(*c) >= need && *z).collect();
    let mean_rgb: Vec<f32> = mean.iter().map(|v| *v as f32).collect();
    let mb = blob_scores(&lab_planes(&mean_rgb), &ok, g);
    let peak = dilate(&mb.score, w, h, &[3; 7]);
    let at: Vec<usize> = (0..w * h).filter(|&i| mb.score.get(i).zip(peak.get(i)).is_some_and(|(s, p)| *s >= CAND_MIN && *s >= p - 1e-6)).collect();
    let near = ellipse(NEAR);
    let mut per: Vec<Vec<f32>> = Vec::with_capacity(n);
    for batch in samples.chunks(BATCH) {
        if stop() {
            return None;
        }
        let got: Vec<Option<Vec<f32>>> = batch
            .par_iter()
            .map(|s| {
                let wp = register(s, &ref2, FLAG_VALID, g);
                if wp.mask.iter().filter(|m| **m).count() < MIN_VALID {
                    return None;
                }
                let score = dilate(&blob_scores(&lab_planes(&wp.rgb), &wp.mask, g).score, w, h, &near);
                Some(at.iter().map(|&i| if wp.mask.get(i).copied().unwrap_or(false) { score.get(i).copied().unwrap_or(f32::NAN) } else { f32::NAN }).collect())
            })
            .collect();
        per.extend(got.into_iter().flatten());
    }
    let mut found: Vec<Candidate> = at
        .iter()
        .enumerate()
        .filter_map(|(j, &i)| {
            let p: Vec<f32> = per.iter().filter_map(|row| row.get(j).copied()).filter(|v| !v.is_nan()).collect();
            if (p.len() as f64) < need {
                return None;
            }
            let ms = mb.score.get(i).copied()?;
            let conf = (ms * median_f32(&p)?).max(0.0).sqrt().max(percentile(&p, 60.0)?);
            let red = mb.red.get(i).copied()?;
            let r = 2.2 * mb.scale.get(i).copied()? + 1.0;
            Some(Candidate {
                u: (i % w + x0) as f32,
                v: (i / w + y0) as f32,
                r,
                conf,
                kind: if red { Kind::Red } else { Kind::Dark },
                auto: false,
                depth: 0.0,
                keep: false,
            })
        })
        .collect();
    found.sort_by(|a, b| b.conf.total_cmp(&a.conf));
    let mut kept: Vec<Candidate> = Vec::new();
    for s in found {
        // Only the first MAX_SPOTS are kept (the truncate below): stop there, same result.
        if kept.len() >= MAX_SPOTS {
            break;
        }
        // One mark seen at two scales gives two peaks; neighbouring marks stay apart.
        if kept.iter().all(|o| (s.u - o.u).hypot(s.v - o.v) > 0.5 * (s.r + o.r)) {
            kept.push(Candidate { auto: s.conf >= thresh, ..s });
        }
    }
    kept.truncate(MAX_SPOTS);
    crowd_auto(&mut kept, uv.height);
    // The mole rule's depth on the mean, where the search looked (elsewhere no frame was averaged).
    let hole: Vec<bool> = ok.iter().map(|v| !v).collect();
    let l: Vec<f32> = mean_rgb.par_chunks(3).map(lightness).collect();
    let at: Vec<[usize; 2]> = kept.iter().map(|c| [(c.u as usize).saturating_sub(x0), (c.v as usize).saturating_sub(y0)]).collect();
    for (c, d) in kept.iter_mut().zip(soften::mole_depths(&l, &hole, w, h, uv.height, &at)) {
        c.depth = d;
    }
    pick_moles(&mut kept);
    Some((kept, MeanTexture { size: [w, h], origin: [x0, y0], rgb: mean_rgb, ok }))
}

#[cfg(test)]
mod fit_tests;
#[cfg(test)]
mod hand_tests;
#[cfg(test)]
mod seen_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod track_tests;
