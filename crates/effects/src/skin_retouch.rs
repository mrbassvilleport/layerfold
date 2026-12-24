//! Skin Retouch (Effect ▸ Blur & Sharpen): evens the texture and the colour of skin with one
//! Strength slider, and heals the clip's blemishes with a Blemishes slider.
//!
//! Neural networks only *look*: a face mesh ([`FaceLandmarker`], 478 points) and a skin / hair
//! segmentation ([`SkinModel`], 6 classes on a 256×256 crop) decide where the skin is. Pixels
//! change only through classical, mask-weighted filters whose amount is the slider. The
//! smoothing depends only on the input pixels and the parameters, never on time; the healing
//! also on the layer time, through the stored analysis of the clip (the hidden **Spots**
//! parameter, [`spots::HealTracks`]: which blemishes are where in every frame; **Spots Key**
//! records what it was made from, for the engine job that fills it). The user's own choices are
//! two more hidden parameters the analysis never clears ([`spots::SpotChoices`]): **Manual Spots**
//! (spots made by hand, which the analysis follows too) and **Spots Off** (automatic spots
//! the user keeps, and moles the user heals).
//!
//! The models come from a process-wide slot ([`set_models`]). Without a skin model the effect
//! passes its input through. The library also works without a face model, from the
//! segmentation alone (no protected zones around the eyes, brows and lips), but the app never
//! runs it that way: it hands over both models or neither, so the effect never smooths eyes,
//! brows or lips. The caller that fills the slot sets the landmarker's confidence thresholds:
//! 0.3 for all three keeps the mesh through three-quarter turns, which is what the look was
//! tuned with. Caches that keep the effect's output include [`models_key`] in their keys.
//!
//! # A. Analysis (cached; depends on the pixels only, never on Strength)
//!
//! The frame is un-premultiplied and, in a linear working space, sRGB-encoded (the transfer
//! curve only; the working gamut is ignored), then clamped to 0..1 for the networks and for the
//! mask. The face height `H` is the 3D distance of mesh points 10 and 152; the region of
//! interest is [`roi_around`] the mean of the mesh points: a square of side
//! `⌊min(2.4·H, w, h)⌋` centred `0.1·H` below that mean, moved inside the frame. Without a mesh,
//! three squares of side `min(w, h)` along the longer axis (start, centre, end) are segmented;
//! the one with the largest face-skin blob (`FACE_SKIN > 128`, at least 60 cells) wins, `H =
//! 1.2·√(blob area in frame pixels)`, and the square is moved once onto the blob's centre
//! (kept only when the blob is still seen there). No blob anywhere: pass-through.
//!
//! The skin mask on the `side × side` crop ([`skin_mask`]):
//! 1. `up(c)`: class plane `c` resized 256 → side bilinearly (OpenCV `INTER_LINEAR`: source
//!    `(i + 0.5)·256/side − 0.5`, edges clamped), divided by 255;
//!    `skin = clamp(up(FACE) + 0.6·up(BODY), 0, 1)·(1 − up(HAIR))·(1 − up(OTHERS))`.
//! 2. Guided filter (He et al.; box means of a `(2r+1)²` window, edge pixels repeated), guide =
//!    luma `0.299R + 0.587G + 0.114B` of the crop, `r = max(2, ⌊side/256·2.5⌋)`, `eps = 1e-3`,
//!    clamped to 0..1, then `smoothstep(0.35, 0.85, ·)`.
//! 3. With a mesh, `skin ·= 1 − F`: `F` is the union of the eyes, brows and lips, each the
//!    filled convex hull of its landmarks dilated by a disc of radius `max(1, ⌊grow·H⌋)` (grow
//!    0.030 eyes, 0.018 brows, 0.014 lips), Gaussian-blurred with `σ = max(1, 0.010·H)`.
//! 4. Hair gate: `hp = Y − masked_blur(Y, skin, max(0.8, 0.004·H))`,
//!    `e = √max(masked_blur(hp², skin, 0.02·H), 0)`, `skin ·= 1 − smoothstep(0.022, 0.036, e)`.
//! 5. Border ramp: `skin ·= ramp(x)·ramp(y)`, `ramp(i) = clamp(min(i + 1, side − i)/f, 0, 1)`,
//!    `f = max(2, ⌊0.05·side⌋)`. Stored as `round(skin·255)` bytes ([`Portrait::mask`]).
//!
//! # B. Smoothing ([`smooth`]; a pure function of the crop, the mask, `H` and `k`)
//!
//! `k = Strength/100`. On the crop's straight sRGB-encoded RGB (not clamped), `m = mask/255`
//! (0 where the pixel is transparent or not finite):
//! - `gauss(x, σ)`: separable, taps `−R..=R`, `R = max(1, round_half_even(3σ))`, weights
//!   `exp(−i²/(2σ²))` normalised to sum 1, border reflect-101 at the crop edges.
//! - `masked_blur(x, w, σ) = gauss(x·w, σ) / max(gauss(w, σ), 1e-4)`.
//! - `nblur(x, w, σ)`: `σ = max(0.8, σ)`; below 6 `masked_blur` at full size; otherwise on a
//!   quarter-size grid (`q = max(1, side/4)`; cell `(i, j)` the mean of the 4×4 block at
//!   `(4i, 4j)`, for `x` and `w` separately), `masked_blur(xs, ws, σ/4)`, resized back
//!   bilinearly (`INTER_LINEAR` conventions as above).
//! - `g1, g2, g3, gT = nblur(RGB, m, s·H)` for `s` = [`S_FINE`], [`S_MID`], [`S_LOW`], [`S_TONE`].
//! - `b1 = Y(g1) − Y(g2)`, `b2 = Y(g2) − Y(g3)`, `cut = k·b1 + k·0.4·b2`,
//!   `cut = RELIEF·tanh(cut/RELIEF)`.
//! - `d = gT − g1`; `ΔY = −m·cut`, `ΔCr = m·k·(d.r − Y(d))·0.713`, `ΔCb = m·k·(d.b − Y(d))·0.564`
//!   (OpenCV's float YCrCb); `R += ΔY + 1.403·ΔCr`, `G += ΔY − 0.714·ΔCr − 0.344·ΔCb`,
//!   `B += ΔY + 1.773·ΔCb`. The change is added to the input instead of converting the whole
//!   pixel to YCrCb and back: OpenCV's rounded constants are not exact inverses, and the round
//!   trip alone would tint untouched skin by up to ~4e-4.
//! - Pixels with `m = 0` and everything outside the crop are copied bit for bit; the others
//!   are decoded back to linear when the working space is, and premultiplied by their own
//!   alpha (alpha never changes). The result is not clamped.
//!
//! # C. Healing (before B; [`frame_healing`], [`plan_frame`])
//!
//! Two parts, both scaled by Blemishes/100: the patches of the clip's fitted spots, then the soft
//! blemish filter on the whole face.
//!
//! **Patches** ([`spots::plan_heal`]). The frame index is the tracks'
//! [`frame_at`](spots::HealTracks::frame_at) the layer time. The spots the choices leave on
//! ([`spots::SpotChoices::enabled`]) whose fit heals that frame (the clip analysis's pass 3: an
//! exact place, the skin's local change `m`, an amount; a spot left alone or not fitted heals in no
//! frame) become patches ([`spots::HealTracks::patches`]; at most [`spots::MAX_PLACES`] a person), mapped
//! from the analysed frame to the buffer: `k = buffer scale · layer size / analysed size` per axis,
//! `x' = (x + 0.5)·k + offset − 0.5`, `m' = diag(kx, ky)·m`; nothing is patched when the analysed
//! frame's aspect differs from the layer's by more than two pixels. Each patch's amount is the fit's
//! times Blemishes/100, and heals above [`spots::MIN_AMOUNT`]. Hand-made spots are fitted and
//! patched like the others. The patches are planned from the untouched input (see
//! `spots/patch.rs`); what the render-time analysis's skin plane ([`Portrait::skin`]) does not call
//! skin is kept out of them (a frame without a face patches without that guard).
//!
//! **The soft blemish filter** ([`spots::plan_soften`], `spots/soften.rs`): every small round dark
//! dip and red bump of the skin lifted by an amount that is a continuous function of the frame, so
//! what the analysis did not list (or the fit left alone) still fades, without a decision that
//! could flicker. Its amount is Blemishes/100; it runs on every frame with an analysis (a face)
//! while Blemishes is above 0, tracks or not, smoothing or not. It is planned from the frame with
//! the patches applied, with the analysis of the untouched frame (its mask, face height and the
//! mesh's zones: the eyes and the nose base it stays out of). The tracked places of the followed
//! spots kept ([`spots::SpotChoices::kept`]: a mole the analysis found, unless the user heals it;
//! an ordinary automatic one the user keeps; a hand-made one switched off) are left alone, each by its track's alpha, mapped like the patches (the
//! radius by the mean of `kx`, `ky`). Its plan is cached by the untouched frame's content key, the
//! patches' plan, the amount and the kept places, so a Strength drag does not plan it again.
//!
//! Both changes are added to the input in one pass ([`spots::apply_heal`], the patches' first,
//! then the filter's), so A runs whenever something may be healed. B then smooths the healed
//! pixels with the mask of A, which is still made from the untouched input, so the analysis and
//! its cache do not depend on the healing. Blemishes 0: exactly B's output.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};

use effectcraft_color::{linear_to_srgb, srgb_to_linear};
use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use effectcraft_raster::Image;
use effectcraft_segment::face::FaceModel;
use effectcraft_segment::mediapipe::FaceLandmarker;
use effectcraft_segment::selfie::{self, BODY_SKIN, FACE_SKIN, HAIR, OTHERS, SkinClasses, SkinModel};
use rayon::prelude::*;

use crate::analysis_cache::AnalysisCache;
use crate::util::{premul, smoothstep, unpremul};
use crate::{Buf, EffectCtx, EffectSpec, Params, num, p, slider};
use faces::{Face, Scene};
use spots::{Heal, HealTracks, KeepPlace, Patch};

/// The model types [`set_models`] takes, for callers that install (or, in tests, fake) them
/// without depending on the segmentation crate themselves (the GPU smoothing's tests).
pub use effectcraft_segment as segment;

/// The effect's id.
pub const ID: &str = "ec.blur.skinretouch";

/// The Blemishes slider (0..100): how much the clip's blemishes are healed.
pub const BLEMISHES: &str = "blemishes";
/// Hidden parameters: the clip's spot tracks ([`HealTracks::encode`]) and what they were made
/// from (set by the engine job that fills them).
pub const SPOTS: &str = "spots";
pub const SPOTS_KEY: &str = "spotsKey";
/// Hidden parameters of the user's choices ([`spots::SpotChoices`]): the spots made by hand and the
/// automatic spots the user keeps or (a mole) heals; the name is older than moles. Not part of
/// what the analysis is made from, and never cleared by it.
pub const SPOTS_MANUAL: &str = "spotsManual";
pub const SPOTS_OFF: &str = "spotsOff";
/// Hidden parameter of the user's choice of a face where the clip shows several
/// ([`faces::decode_picks`]). The analysis depends on it.
pub const FACES: &str = "faces";

/// The three versions, each bumped when its own stage changes what it produces:
/// - `ANALYSIS_VERSION`: step A (a frame's face and skin mask). In the per-frame analysis cache,
///   [`models_key`] and so every key below. 2: the mesh's zones the soft blemish filter stays out
///   of ([`Portrait::zones`]).
/// - [`spots::CLIP_ANALYSIS_VERSION`]: the clip analysis (which spots, where): stored analyses
///   made by an older one are cleared and made again.
/// - [`HEAL_VERSION`]: the render-time healing and smoothing of a frame (the patches, the mask's
///   use, how the stored texts are read): only in [`frames_key`], so cached frames are rendered
///   again but analyses are kept. The parameters themselves (the choices included) are in the
///   render cache's layer keys anyway. 2: Spots version 2, the choices. 3: a patch takes only the
///   mark at its place; places outside the analysed time heal nothing. 4: a mark that runs on
///   into something dark beyond its reach (the face's contour, hair) is not healed. 5: the fit's
///   patches (one shape at the exact place, Telea's fill with carried grain, kept off what is not
///   skin). 6: the soft blemish filter after the patches, on every frame with a face while
///   Blemishes is above 0, the places of the spots switched off kept out of it. 7: a frame whose
///   face mesh is unsure keeps its eyes, brows and lips out all the same (the clip analysis does
///   not use such a mesh, so stored analyses stay).
pub const ANALYSIS_VERSION: u64 = 2;
pub const HEAL_VERSION: u64 = 7;

// Every size is a fraction of the face height H, so the look does not depend on the resolution
// or on how close the camera is.
/// Fine relief (pores, small bumps) ends here.
pub const S_FINE: f32 = 0.003;
/// Small relief ends and larger uneven patches begin here.
pub const S_MID: f32 = 0.010;
/// Below this scale is the shape of the face, which is never touched.
pub const S_LOW: f32 = 0.040;
/// The widest colour deviation that is evened (blotches, redness).
pub const S_TONE: f32 = 0.10;
/// The share of the larger uneven patches (band 2) removed at full strength; small relief
/// (band 1) is removed in full.
pub const BLOTCH: f32 = 0.4;
/// The most the luma of a pixel may change (0..1). Skin relief is a few grey levels deep; a
/// nostril, a deep fold or lashes are tens. The correction saturates smoothly (tanh), so those
/// keep their depth while the relief gets the full reduction.
pub const RELIEF: f32 = 0.03;
/// The segmenter calls a beard or stubble face skin. Hair is told from skin by its fine-band
/// luma energy: measured on beards and skin, skin stays at or below ~0.020, a goatee is
/// 0.035-0.06. Fully hair above the upper limit, skin below the lower.
pub const HAIR_E: (f32, f32) = (0.022, 0.036);

/// Body skin counts this much as face skin (necks and hands are retouched more gently).
const BODY: f32 = 0.6;
/// The segmentation's soft border is pulled inward, away from the hairline.
const SKIN_EDGE: (f32, f32) = (0.35, 0.85);
const GUIDE_EPS: f32 = 1e-3;
/// Fine-band and pooling scales of the hair gate, in face heights.
const HAIR_FINE: f32 = 0.004;
const HAIR_POOL: f32 = 0.02;
/// The softening of the protected eyes, brows and lips, in face heights.
const FEATURE_SOFT: f32 = 0.010;
/// The crop ends somewhere on the neck or the chest: the treated area fades out over this
/// share of its side, or its edge would show as a straight line across the skin.
const BORDER_RAMP: f32 = 0.05;
/// The segmenter was trained on selfie framing: it gets the head and shoulders (this many face
/// heights), centred this far below the face's centre.
const ROI_SCALE: f64 = 2.4;
const ROI_DROP: f64 = 0.1;
/// Face height over the square root of the face-skin area, for frames without a mesh.
const BLOB_RATIO: f64 = 1.2;
/// A mesh found on a second look, in the skin blob's square, is the blob's face when its face
/// height over the blob's estimate is within this (a real one measured 0.85–0.95).
const BLOB_AGREES: (f64, f64) = (0.7, 1.4);
/// The same for an unsure mesh, which only takes the mask off: hair over half of the face leaves
/// less skin than its height (up to 1.45 measured), and refusing it in one frame of many flickers.
const UNSURE_AGREES: (f64, f64) = (0.7, 2.0);
/// The furthest an unsure mesh's face may be turned from the camera (degrees between the outer eye
/// corners in depth). Behind glasses and hair the good ones measured 4–23; in a profile, 51–61, the
/// features land somewhere else in every frame and flicker more than no zones at all.
const UNSURE_TURN: f32 = 30.0;
const BLOB_MIN: usize = 60;
const BLOB_ON: u8 = 128;
/// Every blur over skin is normalised by the blurred mask, so hair, lips, glasses and the
/// background never leak into the skin; this keeps the division finite far from any skin.
pub const MIN_WEIGHT: f32 = 1e-4;
/// The narrowest blur of the smoothing.
pub const MIN_SIGMA: f32 = 0.8;
/// Wider blurs run on a quarter-size grid (the result is smooth anyway).
pub const QUARTER_SIGMA: f32 = 6.0;
/// A crop smaller than this has no face worth retouching.
pub const MIN_SIDE: usize = 16;
const MIN_FRAME: usize = 32;
/// Frames above this many pixels are passed through (allocation cap).
const MAX_PIXELS: usize = 1 << 26;
/// Largest Gaussian tap radius (only absurd face heights reach it).
const MAX_TAPS: usize = 512;
const CACHE_BYTES: usize = 256 << 20;
/// The track alpha from which a kept mark is kept whole. A track fades (to 0.5 and below) while
/// its place turns away from the camera, which is when a mole foreshortens, blurs and falls under
/// the filter's own depth rule: a disc fading with the track would let the filter lighten it there.
/// Below this the disc fades with the track, so it does not pop where the track ends.
const KEEP_FULL: f32 = 0.3;
/// The filter's plans: room for the window of a face that fills a 3840×2160 frame (133 MB); a
/// face 600 pixels high takes about 12 MB.
const SOFTEN_CACHE_BYTES: usize = 160 << 20;
const MESH_POINTS: usize = 478;

/// MediaPipe Face Mesh landmarks of the protected features and how far (face heights) each
/// protected zone grows past its hull.
const FEATURES: [(&[usize], f32); 5] = [
    // Left eye.
    (&[249, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466], 0.030),
    // Right eye.
    (&[7, 33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246], 0.030),
    // Left eyebrow.
    (&[276, 282, 283, 285, 293, 295, 296, 300, 334, 336], 0.018),
    // Right eyebrow.
    (&[46, 52, 53, 55, 63, 65, 66, 70, 105, 107], 0.018),
    // Lips.
    (
        &[
            0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318,
            321, 324, 375, 402, 405, 409, 415,
        ],
        0.014,
    ),
];

// Luma and OpenCV's float YCrCb constants.
const KR: f32 = 0.299;
const KG: f32 = 0.587;
const KB: f32 = 0.114;
const CR: f32 = 0.713;
const CB: f32 = 0.564;
const R_CR: f32 = 1.403;
const G_CR: f32 = 0.714;
const G_CB: f32 = 0.344;
const B_CB: f32 = 1.773;

pub fn specs() -> Vec<EffectSpec> {
    vec![EffectSpec {
        id: ID,
        name: "Skin Retouch",
        category: "Blur & Sharpen",
        params: vec![
            p("strength", "Strength", num(50.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
            p(BLEMISHES, "Blemishes", num(100.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
            p(SPOTS, "Spots", Value::Str(String::new()), ParamUi::Hidden),
            p(SPOTS_KEY, "Spots Key", Value::Str(String::new()), ParamUi::Hidden),
            p(SPOTS_MANUAL, "Manual Spots", Value::Str(String::new()), ParamUi::Hidden),
            p(SPOTS_OFF, "Spots Off", Value::Str(String::new()), ParamUi::Hidden),
            p(FACES, "Faces", Value::Str(String::new()), ParamUi::Hidden),
        ],
        render,
        gpu: false,
        float: true,
    }]
}

// ------------------------------------------------------------------ models

type Models = (Option<Arc<FaceLandmarker>>, Option<Arc<dyn SkinModel>>);

fn slot() -> &'static RwLock<Models> {
    static M: OnceLock<RwLock<Models>> = OnceLock::new();
    M.get_or_init(|| RwLock::new((None, None)))
}

/// The face mesh and the skin segmenter Skin Retouch looks with (`None`: not installed). The
/// caller chooses the landmarker's thresholds (0.3 for all three is what the look was tuned with).
pub fn set_models(face: Option<Arc<FaceLandmarker>>, skin: Option<Arc<dyn SkinModel>>) {
    *slot().write().unwrap_or_else(PoisonError::into_inner) = (face, skin);
}

/// The installed models (see [`set_models`]).
pub fn models() -> Models {
    slot().read().unwrap_or_else(PoisonError::into_inner).clone()
}

/// What the installed models make of a frame, for caches that keep the effect's output (the
/// render cache's layer keys, kept on disk across runs): a fixed value without a skin model (the
/// effect passes its input through), otherwise derived from the models' ids, the landmarker's
/// thresholds and [`ANALYSIS_VERSION`]. The same value in every run.
pub fn models_key() -> u64 {
    const PASS_THROUGH: u64 = 0x5a17_0e7c_1f3b_9d25;
    let (face, skin) = models();
    skin.map_or(PASS_THROUGH, |skin| mix(mix(PASS_THROUGH, ANALYSIS_VERSION), Installed { face, skin }.key()))
}

/// [`models_key`] with [`HEAL_VERSION`]: the key for caches of the effect's rendered frames.
pub fn frames_key() -> u64 {
    mix(models_key(), HEAL_VERSION)
}

/// What the analysis asks of the networks (a trait, so tests can inject fakes).
trait Eyes: Sync {
    /// Identifies the models in the analysis cache key.
    fn key(&self) -> u64;
    /// Mesh points (frame pixels, depth in pixels) of the face in the frame, if any.
    fn mesh(&self, rgb: &[[f32; 3]], w: usize, h: usize) -> Option<Vec<[f32; 3]>>;
    /// [`Eyes::mesh`] of a face whose centre is in `region` (`[x0, y0, x1, y1]`, frame pixels),
    /// looked for around that region only. By default not looked for.
    fn mesh_in(&self, rgb: &[[f32; 3]], w: usize, h: usize, region: [f32; 4]) -> Option<Vec<[f32; 3]>> {
        let _ = (rgb, w, h, region);
        None
    }
    /// The best guess at a face in `region` when [`Eyes::mesh_in`] finds none: its points settle,
    /// but the model does not vouch for them. By default none.
    fn unsure_mesh_in(&self, rgb: &[[f32; 3]], w: usize, h: usize, region: [f32; 4]) -> Option<Vec<[f32; 3]>> {
        let _ = (rgb, w, h, region);
        None
    }
    /// Class confidences of the square `roi`.
    fn classes(&self, rgb: &[[f32; 3]], w: usize, h: usize, roi: [usize; 4]) -> Option<SkinClasses>;
    /// The mesh in a frame of a clip, followed from the previous frame's mesh `prev` (a video
    /// landmarker's tracking mode); by default looked for afresh.
    fn follow(&self, rgb: &[[f32; 3]], w: usize, h: usize, prev: &[[f32; 3]]) -> Option<Vec<[f32; 3]>> {
        let _ = prev;
        self.mesh(rgb, w, h)
    }
    /// The mesh of the face known to be at `at`. By default the frame's face.
    fn mesh_at(&self, rgb: &[[f32; 3]], w: usize, h: usize, at: &Face) -> Option<Vec<[f32; 3]>> {
        let _ = at;
        self.mesh(rgb, w, h)
    }
    /// The meshes of the frame's faces besides `known`. By default none.
    fn other_meshes(&self, rgb: &[[f32; 3]], w: usize, h: usize, known: &[&[[f32; 3]]]) -> Vec<Vec<[f32; 3]>> {
        let _ = (rgb, w, h, known);
        Vec::new()
    }
}

struct Installed {
    face: Option<Arc<FaceLandmarker>>,
    skin: Arc<dyn SkinModel>,
}

impl Eyes for Installed {
    fn key(&self) -> u64 {
        let mut h = mix_bytes(0, self.skin.info().id.as_bytes());
        if let Some(f) = &self.face {
            h = mix_bytes(h, FaceModel::info(f.as_ref()).id.as_bytes());
            let t = f.thresholds();
            for v in [t.detection, t.presence, t.tracking] {
                h = mix(h, u64::from(v.to_bits()));
            }
        }
        h
    }
    fn mesh(&self, rgb: &[[f32; 3]], w: usize, h: usize) -> Option<Vec<[f32; 3]>> {
        let f = self.face.as_ref()?;
        f.find_settled(rgb, w, h, [0.0, 0.0, w as f32, h as f32], true).ok().flatten().map(|m| m.points)
    }
    fn mesh_in(&self, rgb: &[[f32; 3]], w: usize, h: usize, region: [f32; 4]) -> Option<Vec<[f32; 3]>> {
        // Not the whole frame again: `mesh` has just looked there.
        let f = self.face.as_ref()?;
        f.find_settled(rgb, w, h, region, false).ok().flatten().map(|m| m.points)
    }
    fn unsure_mesh_in(&self, rgb: &[[f32; 3]], w: usize, h: usize, region: [f32; 4]) -> Option<Vec<[f32; 3]>> {
        let f = self.face.as_ref()?;
        f.find_unsure(rgb, w, h, region).ok().flatten().map(|m| m.points)
    }
    fn classes(&self, rgb: &[[f32; 3]], w: usize, h: usize, roi: [usize; 4]) -> Option<SkinClasses> {
        self.skin.classes(rgb, w, h, roi).ok()
    }
    fn follow(&self, rgb: &[[f32; 3]], w: usize, h: usize, prev: &[[f32; 3]]) -> Option<Vec<[f32; 3]>> {
        let f = self.face.as_ref()?;
        let prev = effectcraft_segment::mediapipe::Mesh { points: prev.to_vec(), score: 1.0 };
        f.follow_3d(rgb, w, h, &prev).ok().flatten().map(|m| m.points)
    }
    fn mesh_at(&self, rgb: &[[f32; 3]], w: usize, h: usize, at: &Face) -> Option<Vec<[f32; 3]>> {
        let f = self.face.as_ref()?;
        f.find_near(rgb, w, h, [at.x, at.y], at.h).ok().flatten().map(|m| m.points)
    }
    fn other_meshes(&self, rgb: &[[f32; 3]], w: usize, h: usize, known: &[&[[f32; 3]]]) -> Vec<Vec<[f32; 3]>> {
        let found = self.face.as_ref().and_then(|f| f.find_others(rgb, w, h, known).ok());
        found.unwrap_or_default().into_iter().map(|m| m.points).collect()
    }
}

// ------------------------------------------------------------------ render

fn render(ctx: &EffectCtx, buf: Buf) -> Buf {
    let k = (ctx.params.f("strength") / 100.0) as f32;
    let (face, skin) = models();
    let Some(skin) = skin else { return buf };
    let heal = frame_healing(ctx, buf.offset, buf.scale);
    render_heal(&Installed { face, skin }, buf, k, ctx.env.working_linear, &heal)
}

#[cfg(test)]
fn render_with(eyes: &dyn Eyes, buf: Buf, k: f32, linear: bool) -> Buf {
    render_heal(eyes, buf, k, linear, &FrameHealing::default())
}

fn render_heal(eyes: &dyn Eyes, mut buf: Buf, k: f32, linear: bool, heal: &FrameHealing) -> Buf {
    let smoothing = !(k.is_nan() || k <= 0.0);
    let (p, plan) = plan_with(eyes, &buf.img, heal, smoothing, linear);
    spots::apply_heal(&mut buf.img, &plan, linear);
    for p in p.iter().filter(|_| smoothing) {
        smooth(&mut buf.img, p, k, linear);
    }
    buf
}

/// What step C does in one frame ([`frame_healing`]), in buffer pixels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameHealing {
    /// Blemishes 0..1: the soft blemish filter's amount (0: neither the filter nor a patch).
    pub amount: f32,
    /// The fitted spots' patches, priority order.
    pub patches: Vec<Patch>,
    /// The tracked places of the followed spots kept ([`spots::SpotChoices::kept`]: moles by
    /// default, and the ones the user keeps): the filter leaves them alone.
    pub keep: Vec<KeepPlace>,
    /// Where the faces to work on are, in a clip that shows several (empty: the frame's face).
    pub scenes: Vec<Scene>,
}

impl FrameHealing {
    /// Nothing to heal: no change and no analysis needed for it.
    pub fn is_idle(&self) -> bool {
        self.amount.is_nan() || (self.amount <= 0.0 && self.patches.is_empty())
    }
}

/// Step C's plan of `img` (premultiplied RGBA in the working space) by `heal`, with the installed
/// models, and `img`'s analysis (one of every face worked on), which is made when something may be healed or when `analyse` asks
/// for it (the smoothing) and only then. The plan is the patches' changes ([`spots::plan_heal`],
/// planned from `img`; the analysis's skin plane keeps them off what is not skin, and a frame
/// without an analysis patches without that guard), then the soft blemish filter's
/// ([`spots::plan_soften`], planned from `img` with the patches applied but with the analysis of
/// `img` itself, so the analysis and its cache do not depend on the healing; only with an
/// analysis). One [`spots::apply_heal`] of the whole plan adds every change in this order, which
/// the GPU's one pass repeats. Several faces are planned apart, each from `img` with the patches
/// nearest to it: a pixel's shares of them add up to 1 ([`Scene::share`]). Nothing without a skin
/// model.
pub fn plan_frame(img: &Image, heal: &FrameHealing, analyse: bool, working_linear: bool) -> (Vec<Arc<Portrait>>, Vec<Heal>) {
    let (face, skin) = models();
    let Some(skin) = skin else { return (Vec::new(), Vec::new()) };
    plan_with(&Installed { face, skin }, img, heal, analyse, working_linear)
}

/// [`plan_frame`] with the networks `eyes`.
fn plan_with(eyes: &dyn Eyes, img: &Image, heal: &FrameHealing, analyse: bool, linear: bool) -> (Vec<Arc<Portrait>>, Vec<Heal>) {
    if !analyse && heal.is_idle() {
        return (Vec::new(), Vec::new());
    }
    let looks = analyses_with(eyes, img, linear, &heal.scenes);
    let one = looks.len() == 1;
    let (mut portraits, mut plan) = (Vec::new(), Vec::new());
    for (i, (key, p)) in looks.into_iter().enumerate() {
        let own: Vec<Patch>;
        let patches = if one {
            &heal.patches
        } else {
            own = heal.patches.iter().filter(|q| faces::nearest(&heal.scenes, q.x, q.y) == Some(i)).cloned().collect();
            &own
        };
        let mut heals = if patches.is_empty() { Vec::new() } else { spots::plan_heal(img, patches, p.as_deref(), linear) };
        if let Some(portrait) = p.as_deref()
            && heal.amount > 0.0
        {
            heals.extend(soften(key, img, &heals, portrait, heal, linear));
        }
        plan.extend(heals);
        portraits.extend(p);
    }
    (portraits, plan)
}

#[cfg(test)]
thread_local! {
    /// The filter's plans this thread made (cache misses).
    static SOFTENED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The soft blemish filter's change of `img` once `patches` (its plan of the patches) are applied,
/// with `img`'s analysis `p` and its content key `key`; from the cache when the same frame was
/// planned with the same patches, amount and kept places before, so a Strength drag does not pay
/// the filter again.
fn soften(key: u64, img: &Image, patches: &[Heal], p: &Portrait, heal: &FrameHealing, linear: bool) -> Option<Heal> {
    // `key` holds the pixels, the transfer and the models; the patches' plan is a function of those
    // and the patches, so hashing the plan's (small) output keys them.
    let mut k = mix(mix(key, u64::from(heal.amount.to_bits())), heal.keep.len() as u64);
    for kp in &heal.keep {
        k = [kp.x, kp.y, kp.r, kp.a].iter().fold(k, |h, v| mix(h, u64::from(v.to_bits())));
    }
    for h in patches {
        k = [h.index, h.x0, h.y0, h.w, h.h].iter().fold(mix(k, 1), |a, v| mix(a, *v as u64));
        k = h.add.iter().flatten().fold(k, |a, v| mix(a, u64::from(v.to_bits())));
    }
    let cache = || soften_cache().lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(hit) = cache().get(k) {
        return hit.as_deref().cloned();
    }
    #[cfg(test)]
    SOFTENED.with(|c| c.set(c.get() + 1));
    let got = if patches.is_empty() {
        spots::plan_soften(img, p, heal.amount, &heal.keep, linear)
    } else {
        let mut patched = img.clone();
        spots::apply_heal(&mut patched, patches, linear);
        spots::plan_soften(&patched, p, heal.amount, &heal.keep, linear)
    };
    let bytes = 64 + got.as_ref().map_or(0, |h| h.add.len() * 16);
    cache().put(k, got.clone().map(Arc::new), bytes, SOFTEN_CACHE_BYTES);
    got
}

/// The stored spot tracks of an instance, parsed once per text (`None`: not analysed, no spot,
/// or unreadable; an analysis without a spot that tells faces apart is one too).
pub fn heal_tracks(params: &Params) -> Option<Arc<HealTracks>> {
    heal_tracks_of(params.s(SPOTS))
}

/// [`heal_tracks`] from the Spots text itself (no copy of it).
pub fn heal_tracks_of(text: &str) -> Option<Arc<HealTracks>> {
    static C: AnalysisCache<HealTracks> = AnalysisCache::new();
    if text.is_empty() {
        return None;
    }
    C.get(text, HealTracks::decode).map(|(_, t)| t).filter(|t| !t.spots.is_empty() || !t.faces.is_empty())
}

/// The user's choices of an instance (the hand-made spots and the switched-off ones).
pub fn spot_choices(params: &Params) -> spots::SpotChoices {
    spots::SpotChoices::decode(params.s(SPOTS_MANUAL), params.s(SPOTS_OFF))
}

/// Blemishes as 0..1; an instance without the parameter heals at the default, 100.
fn blemishes(params: &Params) -> f32 {
    let v = params.get(BLEMISHES).map_or(100.0, Value::as_f64) / 100.0;
    if v.is_finite() { v.clamp(0.0, 1.0) as f32 } else { 0.0 }
}

/// What step C does at the effect's layer time in a buffer at `offset` and `scale` of the layer
/// (see C in the module doc): the amount (Blemishes), the patches (buffer pixels, priority order)
/// and the places the filter keeps. No patch and no kept place without tracks, in a frame of
/// another shape or outside the analysed time; idle at Blemishes 0.
pub fn frame_healing(ctx: &EffectCtx, offset: [f64; 2], scale: f64) -> FrameHealing {
    let amount = blemishes(ctx.params);
    let sc = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    let Some(t) = heal_tracks(ctx.params) else {
        // Not analysed yet: the frame a face was just clicked on shows the choice at once.
        let picked = faces::decode_picks(ctx.params.s(FACES)).into_iter().rev().find(|p| (p.t - ctx.time).abs() < 1e-3);
        return FrameHealing { amount, scenes: picked.map(|p| Scene::alone(p.face).map([sc; 2], offset)).into_iter().collect(), ..FrameHealing::default() };
    };
    let bare = FrameHealing { amount, ..FrameHealing::default() };
    let Some(i) = t.frame_at(ctx.time) else { return bare };
    let (aw, ah) = (f64::from(t.size[0]), f64::from(t.size[1]));
    let [lw, lh] = ctx.layer_size;
    let sane = aw >= 1.0 && ah >= 1.0 && lw.is_finite() && lh.is_finite() && lw > 0.0 && lh > 0.0 && offset.iter().all(|v| v.is_finite());
    if !sane || (ah * lw / aw - lh).abs() > 2.0 {
        return bare;
    }
    let (kx, ky) = (sc * lw / aw, sc * lh / ah);
    let scenes = t.faces.iter().filter_map(|p| Some(p.at(i)?.map([kx, ky], offset))).collect();
    if amount <= 0.0 {
        return FrameHealing { scenes, ..bare };
    }
    let choices = spot_choices(ctx.params);
    let patches = t.patches(i, amount, [kx, ky], offset, |s| choices.enabled(s));
    // Mapped as `HealTracks::patches` maps its places; the radius by the mean of the two axes.
    // The centre is the fit's exact place where it has one in this frame (the tracker's is a few
    // pixels off on a turning head, and a disc beside its mark would keep a neighbour instead).
    let keep = t
        .spots
        .iter()
        .filter(|s| choices.kept(s))
        .filter_map(|s| {
            let p = s.at(i)?;
            let at = s.fit.as_ref().filter(|f| f.left.is_none()).and_then(|f| f.at(i)).map_or([p[0], p[1]], |f| [f[0], f[1]]);
            Some(KeepPlace {
                x: ((f64::from(at[0]) + 0.5) * kx + offset[0] - 0.5) as f32,
                y: ((f64::from(at[1]) + 0.5) * ky + offset[1] - 0.5) as f32,
                r: (f64::from(p[2]) * (kx + ky) / 2.0) as f32,
                a: (p[3] / KEEP_FULL).clamp(0.0, 1.0),
            })
        })
        .collect();
    FrameHealing { amount, patches, keep, scenes }
}

/// The analysis of a frame: the square crop `side × side` at `(x0, y0)` that holds the face, the
/// face height in pixels, the skin mask on the crop (row-major bytes, 255 = fully skin) and the
/// segmenter's skin plane on the same square (`selfie::SIZE²` cells, [`spots::skin_plane`]; empty:
/// none), which keeps the healing off what is not skin, and the zones of the face mesh the soft
/// blemish filter stays out of (none without a mesh).
#[derive(Clone, Debug, PartialEq)]
pub struct Portrait {
    pub x0: usize,
    pub y0: usize,
    pub side: usize,
    pub face_h: f32,
    pub mask: Vec<u8>,
    pub skin: Vec<u8>,
    pub zones: Vec<Zone>,
}

/// A part of the face the soft blemish filter stays out of ([`spots::plan_soften`]): a convex
/// polygon (frame pixels) grown by `grow` face heights.
#[derive(Clone, Debug, PartialEq)]
pub struct Zone {
    pub hull: Vec<[f32; 2]>,
    pub grow: f32,
}

/// The analysis of `img` (premultiplied RGBA in the working space) with the installed models,
/// from the cache when the same pixels were analysed before. `None`: no skin model, no face, or
/// a frame too small or too large.
pub fn portrait(img: &Image, working_linear: bool) -> Option<Arc<Portrait>> {
    let (face, skin) = models();
    portrait_with(&Installed { face, skin: skin? }, img, working_linear)
}

/// The places of all the faces the installed models see in `img` (frame pixels).
pub fn faces_in(img: &Image, working_linear: bool) -> Vec<Face> {
    let (face, Some(skin)) = models() else { return Vec::new() };
    let Some((w, h, n)) = frame_size(img) else { return Vec::new() };
    faces_with(&Installed { face, skin }, &network_rgb(img, working_linear, n), w, h, None, &[])
}

/// The places of a frame's faces; `known`: the mesh of one of them; `expected`: places to look at
/// besides, where faces were a moment ago.
fn faces_with(eyes: &dyn Eyes, rgb: &[[f32; 3]], w: usize, h: usize, known: Option<&[[f32; 3]]>, expected: &[Face]) -> Vec<Face> {
    let others = eyes.other_meshes(rgb, w, h, known.as_slice());
    let mut found: Vec<Face> = known.into_iter().chain(others.iter().map(Vec::as_slice)).filter_map(|m| Face::of(m, w, h)).collect();
    for e in expected {
        if found.iter().all(|f| f.apart(e) > 0.5)
            && let Some(f) = eyes.mesh_at(rgb, w, h, e).and_then(|m| Face::of(&m, w, h))
            && found.iter().all(|k| k.apart(&f) > 0.5)
        {
            found.push(f);
        }
    }
    found
}

/// What the networks see in one frame: the inputs of the skin mask, and what the spot search of a
/// clip ([`spots`]) collects from every frame.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameLook {
    /// The face mesh (frame pixels, depth in pixels; 478 points) when the landmarker found the face.
    pub mesh: Option<Vec<[f32; 3]>>,
    /// The segmenter's square `[x0, y0, x1, y1]` in frame pixels.
    pub roi: [usize; 4],
    /// The face height in pixels.
    pub face_h: f64,
    /// The segmenter's class confidences of `roi`.
    pub classes: SkinClasses,
}

/// What the installed models see in `img` (premultiplied RGBA in the working space), with the
/// pixels they were shown (straight sRGB-encoded 0..1, row-major): the same mesh, square and
/// classes the analysis of [`portrait`] builds its mask from. Not cached. `None`: no skin model, no
/// face, or a frame too small or too large.
pub fn look(img: &Image, working_linear: bool) -> Option<(Vec<[f32; 3]>, FrameLook)> {
    look_at(img, working_linear, None)
}

/// [`look`] at the chosen face of `scene` (frame pixels).
pub fn look_at(img: &Image, working_linear: bool, scene: Option<&Scene>) -> Option<(Vec<[f32; 3]>, FrameLook)> {
    let (face, skin) = models();
    let eyes = Installed { face, skin: skin? };
    let (w, h, n) = frame_size(img)?;
    let rgb = network_rgb(img, working_linear, n);
    let got = look_with(&eyes, &rgb, w, h, scene)?;
    Some((rgb, got))
}

/// Width, height and pixel count of a frame the analysis takes.
fn frame_size(img: &Image) -> Option<(usize, usize, usize)> {
    let (w, h) = (img.width as usize, img.height as usize);
    let n = w.checked_mul(h)?;
    (w >= MIN_FRAME && h >= MIN_FRAME && n <= MAX_PIXELS && img.data.len() >= n).then_some((w, h, n))
}

fn portrait_with(eyes: &dyn Eyes, img: &Image, linear: bool) -> Option<Arc<Portrait>> {
    analyses_with(eyes, img, linear, &[]).pop()?.1
}

/// `portrait_with` of every face of `scenes` (the frame's face when empty), each with its key (the
/// frame's `content_key` and the scene; 0 for a frame the analysis does not take).
fn analyses_with(eyes: &dyn Eyes, img: &Image, linear: bool, scenes: &[Scene]) -> Vec<(u64, Option<Arc<Portrait>>)> {
    let Some((w, h, n)) = frame_size(img) else { return vec![(0, None)] };
    let frame = content_key(img, linear, eyes.key());
    let mut rgb = None;
    let mut one = |scene: Option<&Scene>| {
        let key = scene.map_or(frame, |s| s.hash(mix, frame));
        if let Some(hit) = cached(key) {
            return (key, hit);
        }
        let rgb = rgb.get_or_insert_with(|| network_rgb(img, linear, n));
        let got = analyze(eyes, rgb, w, h, scene).map(Arc::new);
        remember(key, got.clone());
        (key, got)
    };
    if scenes.is_empty() { vec![one(None)] } else { scenes.iter().map(|s| one(Some(s))).collect() }
}

/// Straight sRGB-encoded 0..1 colour of every pixel (what the networks and the mask see).
fn network_rgb(img: &Image, linear: bool, n: usize) -> Vec<[f32; 3]> {
    img.data
        .par_iter()
        .take(n)
        .map(|&px| {
            let (c, _) = unpremul(px);
            c.map(|v| {
                let v = if linear { linear_to_srgb(v) } else { v };
                if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
            })
        })
        .collect()
}

// ------------------------------------------------------------------ analysis cache

fn mix(h: u64, v: u64) -> u64 {
    (h.rotate_left(5) ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

fn mix_bytes(h: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(mix(h, bytes.len() as u64), |h, b| mix(h, u64::from(*b)))
}

/// 64-bit hash of the pixel bits, the size, the transfer and the models. Fixed-size chunks
/// hashed in parallel and combined in order, so the value does not depend on the thread count.
fn content_key(img: &Image, linear: bool, models: u64) -> u64 {
    const CHUNK: usize = 1 << 14;
    let parts: Vec<u64> = img
        .data
        .par_chunks(CHUNK)
        .map(|c| {
            c.iter().fold(0x243f_6a88_85a3_08d3, |h, px| {
                let a = u64::from(px[0].to_bits()) | u64::from(px[1].to_bits()) << 32;
                let b = u64::from(px[2].to_bits()) | u64::from(px[3].to_bits()) << 32;
                mix(mix(h, a), b)
            })
        })
        .collect();
    let mut h = mix(mix(0, ANALYSIS_VERSION), models);
    for v in [u64::from(img.width), u64::from(img.height), u64::from(linear)] {
        h = mix(h, v);
    }
    parts.into_iter().fold(h, mix)
}

/// Least recently used values by key, bounded by their bytes.
struct Cache<V> {
    map: HashMap<u64, (V, usize)>,
    order: VecDeque<u64>,
    bytes: usize,
}

impl<V: Clone> Cache<V> {
    fn new() -> Cache<V> {
        Cache { map: HashMap::new(), order: VecDeque::new(), bytes: 0 }
    }

    fn get(&mut self, key: u64) -> Option<V> {
        let hit = self.map.get(&key).map(|e| e.0.clone())?;
        if let Some(i) = self.order.iter().position(|k| *k == key) {
            self.order.remove(i);
            self.order.push_back(key);
        }
        Some(hit)
    }

    /// Keep `v` (`bytes` large), forgetting the oldest values past `limit` bytes. A value larger
    /// than the limit is not kept (it would push out every other and then itself).
    fn put(&mut self, key: u64, v: V, bytes: usize, limit: usize) {
        if bytes > limit || self.map.contains_key(&key) {
            return;
        }
        self.bytes += bytes;
        self.map.insert(key, (v, bytes));
        self.order.push_back(key);
        while self.bytes > limit {
            let Some(old) = self.order.pop_front() else { break };
            if let Some((_, b)) = self.map.remove(&old) {
                self.bytes = self.bytes.saturating_sub(b);
            }
        }
    }
}

fn entry_bytes(v: &Option<Arc<Portrait>>) -> usize {
    64 + v.as_ref().map_or(0, |p| p.mask.len() + p.skin.len() + p.zones.iter().map(|z| 32 + 8 * z.hull.len()).sum::<usize>())
}

fn cache() -> &'static Mutex<Cache<Option<Arc<Portrait>>>> {
    static C: OnceLock<Mutex<Cache<Option<Arc<Portrait>>>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(Cache::new()))
}

/// The soft blemish filter's plans (`soften`): a 1080p face's change is a few megabytes.
fn soften_cache() -> &'static Mutex<Cache<Option<Arc<Heal>>>> {
    static C: OnceLock<Mutex<Cache<Option<Arc<Heal>>>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(Cache::new()))
}

fn cached(key: u64) -> Option<Option<Arc<Portrait>>> {
    cache().lock().unwrap_or_else(PoisonError::into_inner).get(key)
}

fn remember(key: u64, v: Option<Arc<Portrait>>) {
    let bytes = entry_bytes(&v);
    cache().lock().unwrap_or_else(PoisonError::into_inner).put(key, v, bytes, CACHE_BYTES);
}

// ------------------------------------------------------------------ analysis

fn analyze(eyes: &dyn Eyes, rgb: &[[f32; 3]], w: usize, h: usize, scene: Option<&Scene>) -> Option<Portrait> {
    let l = look_with(eyes, rgb, w, h, scene)?;
    // Glasses with hair over the face take the mesh's presence score to nothing while its eyes are
    // still in place. Without zones an eye is evened out as skin for those frames: it turns the
    // skin's colour and flickers. The unsure mesh only takes the mask off its features, so at worst
    // a patch of skin is left as it was; nothing is followed or measured by it.
    let unsure = if l.mesh.is_none() {
        eyes.unsure_mesh_in(rgb, w, h, l.roi.map(|v| v as f32))
            .filter(|p| agrees(p, l.face_h, w, h, UNSURE_AGREES) && turn(p) <= UNSURE_TURN && is_chosen(scene, p, w, h))
    } else {
        None
    };
    portrait_of(rgb, w, h, l.roi, l.face_h, l.mesh.as_deref().or(unsure.as_deref()), &l.classes)
}

/// Whether a mesh is of the skin blob whose estimated face height is `face_h`: their ratio is within `range`.
fn agrees(pts: &[[f32; 3]], face_h: f64, w: usize, h: usize, range: (f64, f64)) -> bool {
    face_height(pts, w, h).is_some_and(|m| (range.0..=range.1).contains(&(m / face_h)))
}

/// How far a mesh's face is turned from the camera, degrees.
fn turn(pts: &[[f32; 3]]) -> f32 {
    let (Some(a), Some(b)) = (pts.get(33), pts.get(263)) else { return 180.0 };
    (b[2] - a[2]).abs().atan2((b[0] - a[0]).hypot(b[1] - a[1])).to_degrees()
}

/// Whether a mesh is of the chosen face (any is without a choice).
fn is_chosen(scene: Option<&Scene>, pts: &[[f32; 3]], w: usize, h: usize) -> bool {
    scene.is_none_or(|s| Face::of(pts, w, h).is_some_and(|f| s.is_chosen(&f)))
}

/// What the networks see of the chosen face of `scene`, given its mesh when it has one: the same
/// square and classes as [`look_with`]'s, without the skin that is another face's. Without a mesh
/// the square is around the place the face is known to have; `None` when no face skin is there.
fn look_chosen(eyes: &dyn Eyes, rgb: &[[f32; 3]], w: usize, h: usize, scene: &Scene, mesh: Option<Vec<[f32; 3]>>) -> Option<FrameLook> {
    let at = mesh.as_deref().and_then(|m| Face::of(m, w, h)).unwrap_or(scene.chosen);
    let face_h = f64::from(at.h);
    let roi = roi_around(f64::from(at.x), f64::from(at.y), face_h, w, h)?;
    let mut classes = segment(eyes, rgb, w, h, roi)?;
    scene.cut(&mut classes, roi);
    if mesh.is_none() {
        blob(&classes, roi)?;
    }
    Some(FrameLook { mesh, roi, face_h, classes })
}

fn look_with(eyes: &dyn Eyes, rgb: &[[f32; 3]], w: usize, h: usize, scene: Option<&Scene>) -> Option<FrameLook> {
    if let Some(s) = scene {
        let mesh = eyes.mesh_at(rgb, w, h, &s.chosen).filter(|m| is_chosen(scene, m, w, h));
        return look_chosen(eyes, rgb, w, h, s, mesh);
    }
    let with_mesh = |pts: Vec<[f32; 3]>, face_h: f64| {
        let n = pts.len() as f64;
        let cx = pts.iter().map(|p| f64::from(p[0])).sum::<f64>() / n;
        let cy = pts.iter().map(|p| f64::from(p[1])).sum::<f64>() / n;
        let roi = roi_around(cx, cy, face_h, w, h)?;
        let classes = segment(eyes, rgb, w, h, roi)?;
        Some(FrameLook { mesh: Some(pts), roi, face_h, classes })
    };
    if let Some(pts) = eyes.mesh(rgb, w, h)
        && let Some(face_h) = face_height(&pts, w, h)
    {
        return with_mesh(pts, face_h);
    }
    let (roi, classes, face_h) = find_blob(eyes, rgb, w, h)?;
    // The detector misses a small or blurred face in the whole frame (a 4K clip in a fast move),
    // and without the mesh the eyes, brows and lips lose their zones for that frame only, which
    // flickers. The skin's own square frames the face closely enough for a second look; a mesh of
    // another size than the skin's blob is of something else (a curl of hair, a hand), and a wrong
    // mesh is worse than none.
    if let Some(pts) = eyes.mesh_in(rgb, w, h, roi.map(|v| v as f32))
        && agrees(&pts, face_h, w, h, BLOB_AGREES)
        && let Some(mesh_h) = face_height(&pts, w, h)
        && let Some(look) = with_mesh(pts, mesh_h)
    {
        return Some(look);
    }
    Some(FrameLook { mesh: None, roi, face_h, classes })
}

/// A usable mesh's face height (forehead top to chin in 3D: the same when the head turns), at
/// most four frame sides.
fn face_height(pts: &[[f32; 3]], w: usize, h: usize) -> Option<f64> {
    if pts.len() < MESH_POINTS || pts.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let (a, b) = (pts.get(10)?, pts.get(152)?);
    let d = (0..3).map(|i| f64::from(a[i]) - f64::from(b[i])).map(|v| v * v).sum::<f64>().sqrt();
    (d.is_finite() && d >= 1.0).then(|| d.min(4.0 * w.max(h) as f64))
}

/// The segmenter's square: `⌊min(2.4·H, w, h)⌋` pixels, centred `0.1·H` below `(cx, cy)`, moved
/// inside the frame. `None` when it would be smaller than [`MIN_SIDE`].
pub fn roi_around(cx: f64, cy: f64, face_h: f64, w: usize, h: usize) -> Option<[usize; 4]> {
    let side = (ROI_SCALE * face_h).min(w as f64).min(h as f64);
    if side.is_nan() || side < MIN_SIDE as f64 || !cx.is_finite() || !cy.is_finite() {
        return None;
    }
    let side = side as usize;
    let cy = cy + ROI_DROP * face_h;
    let x0 = (cx - side as f64 / 2.0).clamp(0.0, w.saturating_sub(side) as f64) as usize;
    let y0 = (cy - side as f64 / 2.0).clamp(0.0, h.saturating_sub(side) as f64) as usize;
    Some([x0, y0, x0 + side, y0 + side])
}

fn segment(eyes: &dyn Eyes, rgb: &[[f32; 3]], w: usize, h: usize, roi: [usize; 4]) -> Option<SkinClasses> {
    eyes.classes(rgb, w, h, roi).filter(|s| s.data.len() == selfie::CLASSES * selfie::SIZE * selfie::SIZE)
}

/// Centre and area (frame pixels) of the face skin the segmenter sees in `roi`.
fn blob(seg: &SkinClasses, roi: [usize; 4]) -> Option<(f64, f64, f64)> {
    let plane = seg.plane(FACE_SKIN)?;
    let (mut n, mut sx, mut sy) = (0usize, 0f64, 0f64);
    for (i, _) in plane.iter().enumerate().filter(|(_, v)| **v > BLOB_ON) {
        n += 1;
        sx += (i % selfie::SIZE) as f64;
        sy += (i / selfie::SIZE) as f64;
    }
    if n < BLOB_MIN {
        return None;
    }
    let sc = roi[2].saturating_sub(roi[0]) as f64 / selfie::SIZE as f64;
    let nf = n as f64;
    Some((roi[0] as f64 + sx / nf * sc, roi[1] as f64 + sy / nf * sc, nf * sc * sc))
}

/// No mesh (profile, half-hidden face): the largest face-skin blob of three squares along the
/// longer axis, then the square around it.
fn find_blob(eyes: &dyn Eyes, rgb: &[[f32; 3]], w: usize, h: usize) -> Option<([usize; 4], SkinClasses, f64)> {
    let side = w.min(h);
    let long = w.max(h) - side;
    let mut starts = vec![0, long / 2, long];
    starts.dedup();
    let mut best: Option<([usize; 4], SkinClasses, f64, f64, f64)> = None;
    for s in starts {
        let roi = if h >= w { [0, s, side, s + side] } else { [s, 0, s + side, side] };
        let Some(seg) = segment(eyes, rgb, w, h, roi) else { continue };
        let Some((cx, cy, area)) = blob(&seg, roi) else { continue };
        if best.as_ref().is_none_or(|b| area > b.4) {
            best = Some((roi, seg, cx, cy, area));
        }
    }
    let (roi, seg, cx, cy, area) = best?;
    let face_h = (BLOB_RATIO * area.sqrt()).min(4.0 * w.max(h) as f64);
    if let Some(r2) = roi_around(cx, cy, face_h, w, h)
        && let Some(s2) = segment(eyes, rgb, w, h, r2)
        && blob(&s2, r2).is_some()
    {
        return Some((r2, s2, face_h));
    }
    Some((roi, seg, face_h))
}

fn portrait_of(rgb: &[[f32; 3]], w: usize, h: usize, roi: [usize; 4], face_h: f64, mesh: Option<&[[f32; 3]]>, seg: &SkinClasses) -> Option<Portrait> {
    let face_h = face_h as f32;
    let mask = skin_mask(rgb, w, h, roi, face_h, mesh, seg)?;
    let skin = spots::skin_plane(seg, selfie::SIZE).unwrap_or_default();
    // The same usable mesh the mask's protected features take.
    let zones = mesh.filter(|p| p.len() >= MESH_POINTS && p.iter().flatten().all(|v| v.is_finite())).map(spots::zones).unwrap_or_default();
    Some(Portrait { x0: roi[0], y0: roi[1], side: roi[2] - roi[0], face_h, mask, skin, zones })
}

// ------------------------------------------------------------------ the skin mask

/// The skin mask (step A, points 1-5 of the module doc) of the square `roi` of a frame:
/// `side × side` bytes. `rgb`: straight sRGB-encoded 0..1, row-major `w × h`; `mesh`: the face
/// mesh (frame pixels) when there is one; `seg`: the segmenter's classes of `roi`. `None` for a
/// region that is not a square of at least 16 pixels inside the frame, or mismatched inputs.
pub fn skin_mask(rgb: &[[f32; 3]], w: usize, h: usize, roi: [usize; 4], face_h: f32, mesh: Option<&[[f32; 3]]>, seg: &SkinClasses) -> Option<Vec<u8>> {
    let [x0, y0, x1, y1] = roi;
    let side = x1.checked_sub(x0)?;
    let frame = w.checked_mul(h)?;
    if y1.checked_sub(y0)? != side || side < MIN_SIDE || x1 > w || y1 > h || rgb.len() < frame || !(face_h.is_finite() && face_h > 0.0) {
        return None;
    }
    let n = side * side;
    let luma: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let c = rgb.get((y0 + i / side) * w + x0 + i % side).copied().unwrap_or([0.0; 3]);
            let c = c.map(|v| if v.is_finite() { v } else { 0.0 });
            KR * c[0] + KG * c[1] + KB * c[2]
        })
        .collect();
    let mut skin = seg_skin(seg, side)?;
    // Snap the 256-pixel segmentation to the real image edges.
    let r = ((side as f32 / selfie::SIZE as f32 * 2.5) as usize).max(2);
    let filtered = guided(&luma, &skin, side, side, r, GUIDE_EPS);
    skin = filtered.into_par_iter().map(|v| smoothstep(SKIN_EDGE.0, SKIN_EDGE.1, if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 })).collect();
    if let Some(pts) = mesh.filter(|p| p.len() >= MESH_POINTS && p.iter().flatten().all(|v| v.is_finite())) {
        let fm = feature_mask(pts, x0, y0, side, face_h);
        skin.par_iter_mut().zip(fm.par_iter()).for_each(|(s, f)| *s *= 1.0 - f);
    }
    hair_gate(&mut skin, &luma, side, face_h);
    let f = ((BORDER_RAMP * side as f32) as usize).max(2) as f32;
    let ramp: Vec<f32> = (0..side).map(|i| ((i + 1).min(side - i) as f32 / f).clamp(0.0, 1.0)).collect();
    Some(
        skin.par_iter()
            .enumerate()
            .map(|(i, s)| {
                let v = s * ramp.get(i % side).unwrap_or(&0.0) * ramp.get(i / side).unwrap_or(&0.0);
                if v.is_finite() { (v * 255.0).round().clamp(0.0, 255.0) as u8 } else { 0 }
            })
            .collect(),
    )
}

/// Box mean over a `(2r+1)²` window, edge pixels repeated, of `ch` interleaved channels (the
/// windows of [`crate::util::box_plane`], in two passes without transposes; sums in f64).
fn box_mean(src: &[f32], w: usize, h: usize, ch: usize, r: usize) -> Vec<f32> {
    let row = w * ch;
    if row == 0 || h == 0 || src.len() != row * h {
        return src.to_vec();
    }
    let norm = 1.0 / (2 * r + 1) as f64;
    let ri = r as isize;
    let clamp = |i: isize, n: usize| i.clamp(0, n as isize - 1) as usize;
    let span =
        |s: &'_ [f32], at: usize, len: usize| -> Vec<f64> { s.get(at..at + len).map_or_else(|| vec![0.0; len], |v| v.iter().map(|&x| f64::from(x)).collect()) };
    // One running sum per value along the rows.
    let mut tmp = vec![0f32; src.len()];
    tmp.par_chunks_mut(row).zip(src.par_chunks(row)).for_each(|(d, s)| {
        let mut acc = vec![0f64; ch];
        for x in -ri..=ri {
            for (a, v) in acc.iter_mut().zip(span(s, clamp(x, w) * ch, ch)) {
                *a += v;
            }
        }
        for (x, out) in d.chunks_mut(ch).enumerate() {
            for (o, a) in out.iter_mut().zip(&acc) {
                *o = (a * norm) as f32;
            }
            let (add, sub) = (clamp(x as isize + ri + 1, w) * ch, clamp(x as isize - ri, w) * ch);
            if let (Some(p), Some(m)) = (s.get(add..add + ch), s.get(sub..sub + ch)) {
                for ((a, p), m) in acc.iter_mut().zip(p).zip(m) {
                    *a += f64::from(*p) - f64::from(*m);
                }
            }
        }
    });
    // Then down the columns, in strips of whole values: each strip walks the rows with one
    // running sum per value, reading contiguous runs.
    const STRIP: usize = 256;
    let strips: Vec<(usize, Vec<f32>)> = (0..row.div_ceil(STRIP))
        .into_par_iter()
        .map(|b| {
            let (x0, len) = (b * STRIP, STRIP.min(row - b * STRIP));
            let mut acc = vec![0f64; len];
            for y in -ri..=ri {
                for (a, v) in acc.iter_mut().zip(span(&tmp, clamp(y, h) * row + x0, len)) {
                    *a += v;
                }
            }
            let mut out = vec![0f32; len * h];
            for (y, o) in out.chunks_mut(len).enumerate() {
                for (o, a) in o.iter_mut().zip(&acc) {
                    *o = (a * norm) as f32;
                }
                let (add, sub) = (clamp(y as isize + ri + 1, h) * row + x0, clamp(y as isize - ri, h) * row + x0);
                if let (Some(p), Some(m)) = (tmp.get(add..add + len), tmp.get(sub..sub + len)) {
                    for ((a, p), m) in acc.iter_mut().zip(p).zip(m) {
                        *a += f64::from(*p) - f64::from(*m);
                    }
                }
            }
            (x0, out)
        })
        .collect();
    let mut out = vec![0f32; src.len()];
    out.par_chunks_mut(row).enumerate().for_each(|(y, d)| {
        for (x0, s) in &strips {
            let len = s.len() / h;
            if let (Some(dst), Some(src)) = (d.get_mut(*x0..x0 + len), s.get(y * len..(y + 1) * len)) {
                dst.copy_from_slice(src);
            }
        }
    });
    out
}

/// He et al. guided filter of `p` by guide `g` (radius `r`, regulariser `eps`): the same
/// windows and formulas as [`crate::util::guided_filter`], with the four means of the first
/// step and the two of the second taken together.
fn guided(g: &[f32], p: &[f32], w: usize, h: usize, r: usize, eps: f32) -> Vec<f32> {
    let n = w * h;
    let mut s = vec![0f32; n * 4];
    s.par_chunks_mut(4).zip(g.par_iter().zip(p.par_iter())).for_each(|(d, (&a, &b))| d.copy_from_slice(&[a, b, a * b, a * a]));
    let m = box_mean(&s, w, h, 4, r);
    let mut ab = vec![0f32; n * 2];
    ab.par_chunks_mut(2).zip(m.par_chunks(4)).for_each(|(d, v)| {
        let (mg, mp, gp, gg) = (v[0], v[1], v[2], v[3]);
        let a = (gp - mg * mp) / (gg - mg * mg + eps);
        d.copy_from_slice(&[a, mp - a * mg]);
    });
    let mab = box_mean(&ab, w, h, 2, r);
    g.par_iter().zip(mab.par_chunks(2)).map(|(&gv, v)| v[0] * gv + v[1]).collect()
}

/// Bilinear taps (OpenCV `INTER_LINEAR`) resizing `src` samples to `dst`: first index, second
/// index, weight of the second.
pub fn linear_taps(src: usize, dst: usize) -> Vec<(usize, usize, f32)> {
    let scale = src as f64 / dst.max(1) as f64;
    let last = src.saturating_sub(1);
    (0..dst)
        .map(|i| {
            let fx = ((i as f64 + 0.5) * scale - 0.5) as f32;
            let s = fx.floor();
            if s < 0.0 {
                (0, 1.min(last), 0.0)
            } else if s as usize >= last {
                (last, last, 0.0)
            } else {
                (s as usize, s as usize + 1, fx - s)
            }
        })
        .collect()
}

/// `clamp(up(FACE) + 0.6·up(BODY), 0, 1)·(1 − up(HAIR))·(1 − up(OTHERS))` on the crop.
fn seg_skin(seg: &SkinClasses, side: usize) -> Option<Vec<f32>> {
    let planes = [seg.plane(FACE_SKIN)?, seg.plane(BODY_SKIN)?, seg.plane(HAIR)?, seg.plane(OTHERS)?];
    let taps = linear_taps(selfie::SIZE, side);
    let mut out = vec![0f32; side * side];
    out.par_chunks_mut(side).zip(taps.par_iter()).for_each(|(row, &(ya, yb, ty))| {
        for (v, &(xa, xb, tx)) in row.iter_mut().zip(&taps) {
            let up = |p: &[u8]| {
                let g = |y: usize, x: usize| f32::from(p.get(y * selfie::SIZE + x).copied().unwrap_or(0)) / 255.0;
                let a = g(ya, xa) + (g(ya, xb) - g(ya, xa)) * tx;
                let b = g(yb, xa) + (g(yb, xb) - g(yb, xa)) * tx;
                a + (b - a) * ty
            };
            let [face, body, hair, other] = planes.map(up);
            *v = (face + BODY * body).clamp(0.0, 1.0) * (1.0 - hair) * (1.0 - other);
        }
    });
    Some(out)
}

/// Andrew's monotone chain: the convex hull of `pts`, counter-clockwise.
fn convex_hull(mut pts: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    pts.dedup();
    if pts.len() < 3 {
        return pts;
    }
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut hull: Vec<[f64; 2]> = Vec::with_capacity(pts.len() * 2);
    for pass in 0..2 {
        let start = hull.len();
        let iter: Box<dyn Iterator<Item = &[f64; 2]>> = if pass == 0 { Box::new(pts.iter()) } else { Box::new(pts.iter().rev()) };
        for &p in iter {
            while hull.len() >= start + 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0 {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
    }
    hull
}

/// Leftmost and rightmost filled pixel of a convex polygon (integer vertices) on row `y`.
fn hull_row(hull: &[[f64; 2]], y: f64) -> Option<(f64, f64)> {
    let mut span: Option<(f64, f64)> = None;
    for (i, a) in hull.iter().enumerate() {
        let b = hull.get(i + 1).or(hull.first()).unwrap_or(a);
        let (lo, hi) = (a[1].min(b[1]), a[1].max(b[1]));
        if y < lo || y > hi {
            continue;
        }
        let xs = if a[1] == b[1] { [a[0], b[0]] } else { [a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]); 2] };
        for x in xs {
            span = Some(span.map_or((x, x), |(l, r)| (l.min(x), r.max(x))));
        }
    }
    span.map(|(l, r)| (l.round(), r.round()))
}

/// The protected eyes, brows and lips (0..1) on the crop at `(x0, y0)`.
fn feature_mask(pts: &[[f32; 3]], x0: usize, y0: usize, side: usize, face_h: f32) -> Vec<f32> {
    let mut m = vec![0f32; side * side];
    for (idx, grow) in FEATURES {
        // Hull vertices truncated to whole pixels, as the reference rasteriser takes them.
        let local: Vec<[f64; 2]> = idx
            .iter()
            .filter_map(|&i| pts.get(i))
            .map(|p| [(f64::from(p[0]) - x0 as f64).clamp(-1e6, 1e6), (f64::from(p[1]) - y0 as f64).clamp(-1e6, 1e6)])
            .collect();
        let hull: Vec<[f64; 2]> = convex_hull(local).into_iter().map(|p| [p[0].trunc(), p[1].trunc()]).collect();
        if hull.is_empty() {
            continue;
        }
        let k = ((grow * face_h) as usize).clamp(1, side);
        // Half widths of OpenCV's elliptic structuring element of radius k.
        let kf = k as f64;
        let half: Vec<f64> = (0..=2 * k).map(|i| (kf * kf - (i as f64 - kf).powi(2)).max(0.0).sqrt().round_ties_even()).collect();
        let (ymin, ymax) = hull.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), p| (l.min(p[1]), h.max(p[1])));
        let rows: Vec<Option<(f64, f64)>> = (0..side + 2 * k).map(|j| hull_row(&hull, j as f64 - k as f64)).collect();
        m.par_chunks_mut(side).enumerate().for_each(|(y, row)| {
            let (yf, kf) = (y as f64, k as f64);
            if yf + kf < ymin || yf - kf > ymax {
                return;
            }
            let mut span: Option<(f64, f64)> = None;
            for (d, hw) in half.iter().enumerate() {
                // Row y + d − k of the hull is `rows[y + d]`.
                let Some(Some((l, r))) = rows.get(y + d) else { continue };
                span = Some(span.map_or((l - hw, r + hw), |(a, b)| (a.min(l - hw), b.max(r + hw))));
            }
            let Some((l, r)) = span else { return };
            if r < 0.0 || l > (side - 1) as f64 {
                return;
            }
            let (l, r) = (l.max(0.0) as usize, (r.min((side - 1) as f64)) as usize);
            if let Some(s) = row.get_mut(l..=r) {
                s.fill(1.0);
            }
        });
    }
    gauss(&m, side, side, 1, (FEATURE_SOFT * face_h).max(1.0))
}

/// Hair on the skin (a beard, stubble, a strand across the forehead) has strong fine-band luma
/// energy; the mask is taken off there. Both blurs are mask-normalised, so the hairline, the
/// background and the protected features do not leak hair evidence into the skin next to them.
fn hair_gate(skin: &mut [f32], luma: &[f32], side: usize, face_h: f32) {
    let fine = masked_blur(luma, skin, side, side, 1, (HAIR_FINE * face_h).max(MIN_SIGMA));
    let hp2: Vec<f32> = luma.par_iter().zip(fine.par_iter()).map(|(y, b)| (y - b) * (y - b)).collect();
    let e2 = masked_blur(&hp2, skin, side, side, 1, HAIR_POOL * face_h);
    skin.par_iter_mut().zip(e2.par_iter()).for_each(|(s, e)| *s *= 1.0 - smoothstep(HAIR_E.0, HAIR_E.1, e.max(0.0).sqrt()));
}

// ------------------------------------------------------------------ blurs

/// Normalised Gaussian weights for taps `−R..=R`, `R = max(1, round_half_even(3σ))` (at most
/// [`MAX_TAPS`]).
pub fn kernel(sigma: f32) -> Vec<f32> {
    let s = if sigma.is_finite() { sigma.max(1e-3) } else { 1e-3 };
    let r = ((3.0 * s).round_ties_even() as usize).clamp(1, MAX_TAPS);
    let k: Vec<f32> = (0..=2 * r)
        .map(|i| {
            let d = i as f32 - r as f32;
            (-(d * d) / (2.0 * s * s)).exp()
        })
        .collect();
    let sum: f32 = k.iter().sum();
    k.into_iter().map(|v| v / sum).collect()
}

/// Reflect-101 (`dcb|abcd|cba`) index of position `i` on `n` samples.
fn reflect101(i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let p = 2 * (n as isize - 1);
    let j = i.rem_euclid(p);
    (if j >= n as isize { p - j } else { j }) as usize
}

/// Separable Gaussian blur of `ch` interleaved channels on `w × h`, reflect-101 borders.
fn gauss(src: &[f32], w: usize, h: usize, ch: usize, sigma: f32) -> Vec<f32> {
    let row = w * ch;
    if row == 0 || h == 0 || src.len() != row * h {
        return src.to_vec();
    }
    let k = kernel(sigma);
    let r = k.len() / 2;
    let xt: Vec<usize> = (0..w + 2 * r).map(|p| reflect101(p as isize - r as isize, w)).collect();
    let yt: Vec<usize> = (0..h + 2 * r).map(|p| reflect101(p as isize - r as isize, h)).collect();
    let mut tmp = vec![0f32; src.len()];
    tmp.par_chunks_mut(row).zip(src.par_chunks(row)).for_each(|(d, s)| {
        let mut pad = vec![0f32; (w + 2 * r) * ch];
        for (dst, &sx) in pad.chunks_mut(ch).zip(&xt) {
            if let Some(v) = s.get(sx * ch..sx * ch + ch) {
                dst.copy_from_slice(v);
            }
        }
        for (t, &kt) in k.iter().enumerate() {
            let Some(p) = pad.get(t * ch..t * ch + row) else { continue };
            for (dv, pv) in d.iter_mut().zip(p) {
                *dv += kt * pv;
            }
        }
    });
    let mut out = vec![0f32; src.len()];
    out.par_chunks_mut(row).enumerate().for_each(|(y, d)| {
        for (t, &kt) in k.iter().enumerate() {
            let Some(&sy) = yt.get(y + t) else { continue };
            let Some(s) = tmp.get(sy * row..sy * row + row) else { continue };
            for (dv, sv) in d.iter_mut().zip(s) {
                *dv += kt * sv;
            }
        }
    });
    out
}

/// `gauss(x·w, σ) / max(gauss(w, σ), 1e-4)` for `ch` interleaved channels of `x`.
fn masked_blur(x: &[f32], wt: &[f32], w: usize, h: usize, ch: usize, sigma: f32) -> Vec<f32> {
    let c1 = ch + 1;
    let mut buf = vec![0f32; w * h * c1];
    buf.par_chunks_mut(c1).zip(x.par_chunks(ch.max(1))).zip(wt.par_iter()).for_each(|((d, xs), &wv)| {
        for (dv, xv) in d.iter_mut().zip(xs) {
            *dv = xv * wv;
        }
        if let Some(last) = d.last_mut() {
            *last = wv;
        }
    });
    let b = gauss(&buf, w, h, c1, sigma);
    let mut out = vec![0f32; w * h * ch];
    out.par_chunks_mut(ch.max(1)).zip(b.par_chunks(c1)).for_each(|(o, s)| {
        let den = s.last().copied().unwrap_or(0.0).max(MIN_WEIGHT);
        for (ov, sv) in o.iter_mut().zip(s) {
            *ov = sv / den;
        }
    });
    out
}

/// [`masked_blur`]; wide blurs on a quarter-size grid, resized back bilinearly.
fn nblur(x: &[f32], wt: &[f32], w: usize, h: usize, ch: usize, sigma: f32) -> Vec<f32> {
    let sigma = sigma.max(MIN_SIGMA);
    if sigma < QUARTER_SIGMA {
        return masked_blur(x, wt, w, h, ch, sigma);
    }
    let (qw, qh) = ((w / 4).max(1), (h / 4).max(1));
    let mut xs = vec![0f32; qw * qh * ch];
    let mut ws = vec![0f32; qw * qh];
    xs.par_chunks_mut(qw * ch).zip(ws.par_chunks_mut(qw)).enumerate().for_each(|(j, (xr, wr))| {
        let rows = 4 * j..(4 * j + 4).min(h);
        for i in 0..qw {
            let cols = 4 * i..(4 * i + 4).min(w);
            let cnt = (rows.len() * cols.len()).max(1) as f32;
            let (mut acc, mut wa) = ([0f32; 4], 0f32);
            for y in rows.clone() {
                for xx in cols.clone() {
                    let at = y * w + xx;
                    wa += wt.get(at).copied().unwrap_or(0.0);
                    for (c, a) in acc.iter_mut().enumerate().take(ch) {
                        *a += x.get(at * ch + c).copied().unwrap_or(0.0);
                    }
                }
            }
            if let Some(d) = xr.get_mut(i * ch..i * ch + ch) {
                for (dv, a) in d.iter_mut().zip(acc) {
                    *dv = a / cnt;
                }
            }
            if let Some(d) = wr.get_mut(i) {
                *d = wa / cnt;
            }
        }
    });
    let small = masked_blur(&xs, &ws, qw, qh, ch, sigma / 4.0);
    upsample(&small, qw, qh, ch, w, h)
}

/// Bilinear resize (OpenCV `INTER_LINEAR`) of `ch` interleaved channels from `sw × sh` to `w × h`.
fn upsample(src: &[f32], sw: usize, sh: usize, ch: usize, w: usize, h: usize) -> Vec<f32> {
    let (tx, ty) = (linear_taps(sw, w), linear_taps(sh, h));
    let mut out = vec![0f32; w * h * ch];
    out.par_chunks_mut((w * ch).max(1)).zip(ty.par_iter()).for_each(|(row, &(ya, yb, fy))| {
        for (px, &(xa, xb, fx)) in row.chunks_mut(ch.max(1)).zip(&tx) {
            for (c, v) in px.iter_mut().enumerate() {
                let g = |y: usize, x: usize| src.get((y * sw + x) * ch + c).copied().unwrap_or(0.0);
                let a = g(ya, xa) + (g(ya, xb) - g(ya, xa)) * fx;
                let b = g(yb, xa) + (g(yb, xb) - g(yb, xa)) * fx;
                *v = a + (b - a) * fy;
            }
        }
    });
    out
}

// ------------------------------------------------------------------ smoothing

fn luma3(c: &[f32]) -> f32 {
    KR * c.first().copied().unwrap_or(0.0) + KG * c.get(1).copied().unwrap_or(0.0) + KB * c.get(2).copied().unwrap_or(0.0)
}

/// Step B: smooth the skin of `img` (premultiplied RGBA in the working space) in place, by the
/// analysis `p` at `strength` 0..1. A `p` that does not fit `img` leaves it unchanged.
pub fn smooth(img: &mut Image, p: &Portrait, strength: f32, working_linear: bool) {
    if strength.is_nan() || strength <= 0.0 {
        return;
    }
    let k = strength.min(1.0);
    let (w, h, side) = (img.width as usize, img.height as usize, p.side);
    let fits = side >= MIN_SIDE
        && p.x0.checked_add(side).is_some_and(|x1| x1 <= w)
        && p.y0.checked_add(side).is_some_and(|y1| y1 <= h)
        && side.checked_mul(side).is_some_and(|n| n == p.mask.len())
        && w.checked_mul(h).is_some_and(|n| n <= img.data.len())
        && p.face_h.is_finite()
        && p.face_h > 0.0;
    if !fits {
        return;
    }
    let n = side * side;
    let (mut rgb, mut m) = (vec![0f32; n * 3], vec![0f32; n]);
    rgb.par_chunks_mut(side * 3).zip(m.par_chunks_mut(side)).enumerate().for_each(|(y, (rr, mm))| {
        let at = (p.y0 + y) * w + p.x0;
        let (Some(src), Some(mask)) = (img.data.get(at..at + side), p.mask.get(y * side..(y + 1) * side)) else { return };
        for (((c, mv), px), mb) in rr.chunks_mut(3).zip(mm.iter_mut()).zip(src).zip(mask) {
            let (s, a) = unpremul(*px);
            // Tested before the transfer: it maps NaN to a finite −0.055.
            if *mb > 0 && a > 1e-6 && a.is_finite() && s.iter().all(|v| v.is_finite()) {
                let s = if working_linear { s.map(linear_to_srgb) } else { s };
                c.copy_from_slice(&s);
                *mv = f32::from(*mb) / 255.0;
            }
        }
    });
    let fh = p.face_h;
    let [g1, g2, g3, gt] = [S_FINE, S_MID, S_LOW, S_TONE].map(|s| nblur(&rgb, &m, side, side, 3, s * fh));
    let Some(rows) = img.data.get_mut(p.y0 * w..(p.y0 + side) * w) else { return };
    rows.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let Some(row) = row.get_mut(p.x0..p.x0 + side) else { return };
        for (x, px) in row.iter_mut().enumerate() {
            let i = y * side + x;
            let mv = m.get(i).copied().unwrap_or(0.0);
            let (Some(c), Some(a1), Some(a2), Some(a3), Some(at)) =
                (rgb.get(i * 3..i * 3 + 3), g1.get(i * 3..i * 3 + 3), g2.get(i * 3..i * 3 + 3), g3.get(i * 3..i * 3 + 3), gt.get(i * 3..i * 3 + 3))
            else {
                continue;
            };
            if mv <= 0.0 {
                continue;
            }
            let (y1, y2, y3) = (luma3(a1), luma3(a2), luma3(a3));
            let cut = k * (y1 - y2) + k * BLOTCH * (y2 - y3);
            let cut = RELIEF * (cut / RELIEF).tanh();
            let d = [at[0] - a1[0], at[1] - a1[1], at[2] - a1[2]];
            let yd = luma3(&d);
            let dy = -mv * cut;
            let dcr = mv * k * (d[0] - yd) * CR;
            let dcb = mv * k * (d[2] - yd) * CB;
            let out = [c[0] + dy + R_CR * dcr, c[1] + dy - G_CR * dcr - G_CB * dcb, c[2] + dy + B_CB * dcb];
            let out = if working_linear { out.map(srgb_to_linear) } else { out };
            *px = premul(out, px[3]);
        }
    });
}

pub mod faces;
pub mod spots;

#[cfg(test)]
mod tests;
