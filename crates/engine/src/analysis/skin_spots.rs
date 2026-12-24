//! Skin Retouch runtime: the clip analysis job (`skin.analyze`) that finds the blemishes the
//! effect heals, and keeping that analysis valid.
//!
//! The job renders the layer's input to the effect (source → masks → the effects above the Skin
//! Retouch, `Renderer::layer_input`, at the layer's full size) for every comp frame between the
//! layer's In and Out points, the frames Warp Stabilizer analyses, on a background thread:
//! 1. "looking at the faces": every frame goes through `spots::ClipLook` (the networks) into a
//!    `spots::SpotCollector`. Where the clip shows several faces at once, the frames are first
//!    looked through for all of them (`faces::FaceWatch`), then looked at again at every person's
//!    face, or, after a click on one (`skin.face.choose`), at that one's alone. Each person has a
//!    collector, a tracker and a fitter of their own through steps 1 to 5; the frames are rendered
//!    once for all. The faces are stored with the spots (`HealTracks::faces`): the render of a frame
//!    works on the same ones;
//! 2. "finding blemishes": `SpotCollector::finish_with` (10-20 s on a long clip with no progress
//!    to report; it gives up between batches of frames when cancelled);
//! 3. "following blemishes": every frame again through a `spots::Tracker`, only when it
//!    `needs_frames` (a candidate is healed or kept by default, a mole);
//! 4. and 5. "checking blemishes": every frame twice more through a `spots::Fitter` (its two
//!    passes, in order), only when it `needs_frames` (a followed spot has a frame to look for its
//!    mark in). It gives every followed spot its fit: the mark's exact place, one shape, and healed
//!    in every frame or left alone in all of them;
//! 6. "following your spots": every frame once through a `spots::HandFitter`, which follows the
//!    spots made by hand from the clicked frame and pixel. The frames whose face has no mesh are
//!    looked at once more first (`spots::late_mesh`).
//!
//! Steps 3 to 6 read the frames through the same source as step 1, the next one rendering while
//! the current one is looked at; a frame that cannot be rendered ends the job with an error. Each
//! step checks for a cancel between frames.
//!
//! Spots made by hand (`skin.spot.add`) live in the effect's Manual Spots parameter, which no
//! analysis clears; every analysis follows them too. A new one is healed on the clicked frame by
//! the command itself (`HealSpot::pending`, in the add's undo step) and needs only step 6 for the
//! others: what the stored analysis holds stays. The session keeps pass 1's result of the last job
//! ([`KeptClip`], one instance, within `spots::RECORD_BUDGET`) for the layer's frames as they are
//! now; without it (the project was reopened) step 1 runs before step 6. An instance without an
//! analysis gets a full one. Asking while a job runs queues the instance ([`SkinAnalysis::retrack`]); a
//! finished job whose instance has hand-made spots made while it ran queues it too (never for the
//! spots it was given and left unfollowed: that would repeat forever). Queued instances start as
//! soon as no job runs, also headless (on the next `skin.status`), since a command asked for them;
//! so do those added while no models are loaded, once they are.
//!
//! The result (`spots::HealTracks::encode`) is written into the effect's hidden Spots parameter
//! with Spots Key: what the frames are made from (`frames_key::analysis_key`, as Warp
//! Stabilizer's: the layer's source, timing, masks, the effects above, a precomp's contents), the
//! models that looked at them (`skin_retouch::models_key`) and `spots::CLIP_ANALYSIS_VERSION`.
//! Strength and Blemishes are not part of it.
//!
//! An analysis is what the frames give, not something the user did, so it is **no undo step**
//! (unlike Warp Stabilizer's): [`Session::poll_skin_job`] writes it into the project as it is
//! now, outside the history, as a comp's Resolution is ([`Session::set_resolution`]). The history
//! holds the user's own edits only ("Add Blemish" is one step, whenever its spot gets followed),
//! and no job is stopped, joined to a step or started again because of an undo. A result is
//! written only when it is of the instance's frames as they are now and gives the instance more
//! than it has: an analysis where it has none of these frames, or every hand-made spot it has
//! followed and at least one more (an analysis asked for with Analyze also when it only
//! differs). So a job that ends in a state it cannot improve (the add it followed was undone)
//! writes nothing, and undoing back to the saved project leaves it unmodified. What is written
//! holds the tracks (and fits) of the hand-made spots the instance lists and of no others
//! ([`fitted`]). A
//! result for a layer whose group was locked meanwhile is dropped, and the instance queued for
//! the unlock. While a frontend may put an earlier project back (a dialog with Cancel is open:
//! [`SkinAnalysis::hold`]) or a script renders, a finished job waits to be written.
//!
//! What a state of the history lacks it gets when it is shown again ([`Session::settle_skin`],
//! after undo, redo and history jumps): the analysis of the state just left when that is of the
//! same frames and gives more (so undoing the last of several quick adds leaves the earlier ones
//! healed at once, and undoing back to before an analysis ended leaves the instance analysed), and
//! for what is still missing the instance is queued, an analysis like a new instance's and spots
//! to follow like an add's. Never for an instance whose job the user cancelled or that failed,
//! while its frames and models are the ones that job had and until work on it is asked for
//! again; never on a layer no job can start on (an adjustment layer, no frames inside the comp,
//! too many); and never for spots a job was given and that stayed unfollowed. [`Session::poll_skin`] looks every project it has not seen over in the same way
//! (without a state to take over from), so a project put in place by anything else (a dialog's
//! Cancel back to its checkpoint, a hand-edited spot list) gets queued for what it lacks too.
//!
//! Edits that change the key clear the analysis (inside the edit's own step) and queue the
//! instance for re-analysis ([`invalidate`], run after every edit, as Warp Stabilizer's); so does
//! a new instance. Frontends start queued analyses with [`Session::poll_skin`], which also notices
//! when other models are loaded: analyses made with models other than the loaded ones are then
//! cleared and queued. While no models are loaded the models part of a key is not judged (they
//! load in the background after start-up, and without them the effect passes its input through
//! anyway), and queued instances wait.
//!
//! Places: the tracker and the fit work in the input buffer's pixels; [`to_layer`] takes each
//! frame's buffer offset away from both (the tracker's places and the fit's exact ones), so the
//! stored places are layer pixels.
//!
//! Time: frame `k` is the comp time `times[k]`; the tracks start at the layer time of the first
//! and step by the layer-time distance of the first two. The effect looks its frame up by layer
//! time (`HealTracks::frame_at`), which is linear in comp time for any start time, In point and
//! Stretch, so comp frame `k` heals frame `k`'s spots. Time Remap changes which source frame is
//! shown, not the layer time: the analysis is of the remapped frames, so it holds too. A layer
//! that plays backwards (negative Stretch) is refused.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use effectcraft_effects::skin_retouch::faces::{self, ClipFaces, Face, FacePick, FaceWatch, Scene};
use effectcraft_effects::skin_retouch::spots::{
    self, Click, ClipLook, ClipSpots, Fitter, HandFitter, HandMark, HealSpot, HealTracks, ManualSpot, SpotChoices, SpotCollector, Tracker, UvMap,
};
use effectcraft_effects::skin_retouch::{self, FACES, SPOTS, SPOTS_KEY, SPOTS_MANUAL, SPOTS_OFF};
use effectcraft_keyframe::Value;
use effectcraft_project::{Comp, GroupKind, ItemId, ItemKind, Layer, LayerId, Project, PropGroup, Uid};
use effectcraft_raster::Image;
use effectcraft_render::{EvalCtx, ExprHost, FootageSource, LayerCache, Renderer};
use effectcraft_time::Tick;
use rayon::prelude::*;
use serde::Serialize;

use crate::analysis::frames_key;
use crate::models::{SKIN_LOADING, SKIN_NEEDS_MODELS};
use crate::tracking::lock;
use crate::{Event, Session};

/// The longest layer analysed, in frames: what the per-frame records pass 1 keeps for pass 2 can
/// hold within their budget (`spots::MAX_CLIP_FRAMES`, about 35 minutes at 30 fps).
pub const MAX_FRAMES: usize = spots::MAX_CLIP_FRAMES;

/// Live analysis progress (serde for agents / the control channel).
#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SkinProgress {
    /// 1 = looking at the faces, 2 = finding blemishes, 3 = following them, 4 and 5 = checking
    /// them (the fit's two passes), 6 = following the hand-made spots.
    pub step: u8,
    /// Frames of the current step (step 2 has none).
    pub done: u64,
    pub total: u64,
    /// Seconds since the job started, and frames per second of the current step.
    pub elapsed: f64,
    pub fps: f64,
    pub finished: bool,
    pub cancelled: bool,
    pub error: Option<String>,
    /// Only new hand-made spots are followed (step 6, after step 1 when its result is not kept).
    pub track_only: bool,
}

impl SkinProgress {
    pub fn percent(&self) -> u64 {
        self.done.saturating_mul(100).checked_div(self.total).unwrap_or(0)
    }

    /// The status line (Effect Controls translates the same words).
    pub fn banner(&self) -> String {
        if self.track_only {
            return match self.step {
                6 => format!("Following your spots: {}%", self.percent()),
                _ => format!("Looking at the faces for your spots: {}%", self.percent()),
            };
        }
        match self.step {
            2 => "Finding blemishes (step 2 of 5)...".into(),
            3 => format!("Following blemishes (step 3 of 5): {}%", self.percent()),
            4 | 5 => format!("Checking blemishes (step {} of 5): {}%", self.step, self.percent()),
            6 => format!("Following your spots: {}%", self.percent()),
            _ => format!("Looking at the faces (step 1 of 5): {}%", self.percent()),
        }
    }
}

#[derive(Default)]
pub struct SkinShared {
    pub cancel: AtomicBool,
    pub state: Mutex<SkinProgress>,
    result: Mutex<Option<HealTracks>>,
    /// Pass 1's result, given back by the worker (also when cancelled during steps 3 to 5).
    /// One for each person of `faces` (one when that is empty).
    clip: Mutex<Option<Vec<ClipSpots>>>,
    /// The people pass 1 told apart (layer pixels).
    faces: Mutex<Vec<ClipFaces>>,
}

/// A running (or finished, not yet polled) clip analysis.
pub struct SkinJob {
    pub shared: Arc<SkinShared>,
    thread: Option<std::thread::JoinHandle<()>>,
    pub comp: ItemId,
    pub layer: LayerId,
    pub effect: Uid,
    pub frames: usize,
    /// What the analysis is made from ([`spots_key`]).
    key: String,
    pub track_only: bool,
    /// Its pass 1 result holds the candidates ([`KeptClip::whole`]).
    whole: bool,
    /// The hand-made spots it was given to follow.
    given: Vec<ManualSpot>,
    /// Asked for as an analysis (Analyze, `skin.analyze`), not started from a queue or to follow
    /// an add: its result also replaces an analysis of the same frames it only differs from.
    asked: bool,
}

impl SkinJob {
    pub fn is_finished(&self) -> bool {
        lock(&self.shared.state).finished
    }
    pub fn progress(&self) -> SkinProgress {
        lock(&self.shared.state).clone()
    }
}

/// Pass 1's result of the last finished analysis, for following new hand-made spots without it.
pub struct KeptClip {
    pub comp: ItemId,
    pub layer: LayerId,
    pub effect: Uid,
    /// The Spots Key of the frames it was made from: used only while it is the layer's key.
    key: String,
    /// One for each person of `faces` (one when that is empty).
    clip: Vec<ClipSpots>,
    faces: Vec<ClipFaces>,
    /// It holds the candidates too: an analysis can go on from it (`false`: the frames' records
    /// alone, all that following hand-made spots takes).
    whole: bool,
}

#[cfg(test)]
impl KeptClip {
    /// Another pass 1 of the same frames in its place: the fake networks of tests find no face
    /// mesh, without which nothing can be fitted.
    /// `clip`: one for each person the stored analysis has.
    pub(crate) fn set_clip(&mut self, clip: Vec<ClipSpots>) {
        self.clip = clip;
    }
}

/// The session's Skin Retouch analyses.
#[derive(Default)]
pub struct SkinAnalysis {
    /// The running (or finished, not yet polled) analysis.
    pub job: Option<SkinJob>,
    /// Instances waiting for (re-)analysis: (comp, layer, effect uid).
    pub pending: Vec<(ItemId, LayerId, Uid)>,
    /// Instances whose hand-made spots wait to be followed (started without a frontend's `auto`).
    pub retrack: Vec<(ItemId, LayerId, Uid)>,
    pub kept: Option<KeptClip>,
    /// The loaded models' key when [`Session::poll_skin`] last looked.
    models_seen: Option<u64>,
    /// Hand-made spots a finished job was given and that its instance still did not follow once
    /// the job was dealt with (the tracker lost them, or the result was no gain), with the frames
    /// it looked at (instance, Spots Key, `u, v, r`): not queued again by themselves, the outcome
    /// would be the same.
    skipped: Vec<((ItemId, LayerId, Uid), String, [f32; 3])>,
    /// Instances whose job the user cancelled or that failed, with the Spots Keys it was for:
    /// [`Session::settle_skin`] queues nothing for them while one of those is their key (the same
    /// frames and models would end the same way), until work on them is asked for (Analyze, an
    /// add). Else every undo would start the same job again. A job that starts by itself for other
    /// frames leaves them: undo and redo can bring the cancelled ones back.
    stopped: Vec<((ItemId, LayerId, Uid), String)>,
    /// A frontend may put back a project it noted earlier (a dialog with Cancel is open):
    /// finished jobs wait to be written, since the result would be dropped with the project.
    pub hold: bool,
    /// Where the project was (its address) when [`Session::poll_skin`] last settled it.
    settled: usize,
    /// Why the last job wrote nothing (failed or cancelled), for `skin.spot.add {wait}`.
    pub(crate) last_failure: Option<String>,
}

impl SkinAnalysis {
    /// An edit cleared the analysis of `target` (its frames changed): its kept pass 1 is of no use.
    pub(crate) fn forget(&mut self, target: (ItemId, LayerId, Uid)) {
        if self.kept.as_ref().is_some_and(|k| (k.comp, k.layer, k.effect) == target) {
            self.kept = None;
        }
    }

    /// Work on `target` with the frames and models of `key` is not started by itself again.
    fn stop_for(&mut self, target: (ItemId, LayerId, Uid), key: String) {
        self.stopped.retain(|(t, k)| *t != target || *k != key);
        self.stopped.push((target, key));
    }
}

/// What the worker needs, detached from the session.
struct SkinWork {
    project: Arc<Project>,
    footage: Arc<dyn FootageSource>,
    expr: Option<Arc<dyn ExprHost>>,
    cache: Arc<LayerCache>,
    comp: ItemId,
    layer: LayerId,
    /// Position of the effect in the layer's stack (the effects before it are analysed).
    effect_index: usize,
    linear: bool,
    times: Vec<Tick>,
    fps: f64,
    start: f64,
    frame_duration: f64,
    /// Every hand-made spot of the instance (kept ones too: switching is a render choice).
    manual: Vec<ManualSpot>,
    /// Pass 1's kept result: the networks need not look again.
    clip: Option<Vec<ClipSpots>>,
    /// The people of the clip, when an analysis of these frames has told them apart already.
    faces: Option<Vec<ClipFaces>>,
    /// The faces the user clicked.
    picks: Vec<FacePick>,
    /// The stored analysis of these very frames: its automatic spots and the hand-made ones it
    /// follows stay as they are, only the others are followed.
    base: Option<HealTracks>,
}

pub(crate) fn is_skin(g: &PropGroup) -> bool {
    matches!(&g.kind, GroupKind::Effect { effect } if effect == skin_retouch::ID)
}

pub(crate) fn str_of<'a>(g: &'a PropGroup, m: &str) -> &'a str {
    match g.get(m).map(|p| &p.value) {
        Some(Value::Str(s)) => s,
        _ => "",
    }
}

/// The user's choices of an instance: its hand-made spots and the automatic ones the user keeps
/// or (a mole) heals.
pub fn choices_of(g: &PropGroup) -> SpotChoices {
    SpotChoices::decode(str_of(g, SPOTS_MANUAL), str_of(g, SPOTS_OFF))
}

/// The faces the user clicked on this instance.
pub fn picks_of(g: &PropGroup) -> Vec<FacePick> {
    faces::decode_picks(str_of(g, FACES))
}

/// The hand-made spots of an instance its stored analysis does not follow (all of them without one).
pub fn untracked(g: &PropGroup) -> Vec<usize> {
    choices_of(g).untracked(skin_retouch::heal_tracks_of(str_of(g, SPOTS)).as_deref())
}

/// The places (`u, v, r`) of the hand-made spots of instance `target` its stored analysis does
/// not follow (none when the instance is gone).
fn untracked_places(p: &Project, target: (ItemId, LayerId, Uid)) -> Vec<[f32; 3]> {
    let Some(g) = p.comp(target.0).and_then(|c| c.layer(target.1)).and_then(|l| l.props.find_group(target.2)) else { return vec![] };
    let manual = choices_of(g).manual;
    untracked(g).into_iter().filter_map(|k| manual.get(k).map(ManualSpot::uv)).collect()
}

/// Whether instance `target` has a stored analysis made from its frames as they are now (with the
/// loaded models): no new analysis of it is wanted.
pub(crate) fn analysis_current(p: &Project, target: (ItemId, LayerId, Uid)) -> bool {
    let Some(c) = p.comp(target.0) else { return false };
    let Some(l) = c.layer(target.1) else { return false };
    let Some(g) = l.props.find_group(target.2) else { return false };
    spots_key(p, target.0, l, target.2).is_some_and(|k| holds_analysis(c, l, g, &k))
}

/// The installed models' key while Skin Retouch has them (`None`: not loaded).
fn loaded_models() -> Option<u64> {
    skin_retouch::models().1.is_some().then(skin_retouch::models_key)
}

/// A Spots Key from an input key and the models part.
fn full_key(input: String, models: &str) -> String {
    format!("{input}:{models}:{}", spots::CLIP_ANALYSIS_VERSION)
}

/// The models part a saved key is judged by: the loaded models', or the saved key's own while none
/// are loaded (so it is not judged).
fn models_part(saved: &str) -> String {
    match loaded_models() {
        Some(k) => format!("{k:016x}"),
        None => saved.rsplit(':').nth(1).unwrap_or_default().to_string(),
    }
}

/// The Spots Key an analysis of instance `uid` of `layer` made now would be saved with (`None`:
/// no models are loaded).
pub fn spots_key(p: &Project, comp: ItemId, layer: &Layer, uid: Uid) -> Option<String> {
    let models = loaded_models()?;
    Some(full_key(frames_key::analysis_key(p, comp, layer, uid) + &own_part(p, comp, layer, uid), &format!("{models:016x}")))
}

/// Where the composition's end cuts a layer that goes on past it (`""`: it doesn't). The analysis
/// stops there, so a longer composition shows frames it has not seen.
fn cut_at(p: &Project, comp: ItemId, layer: &Layer) -> String {
    p.comp(comp).filter(|c| layer.out_point > c.duration).map(|c| format!("@{}", c.duration.0)).unwrap_or_default()
}

/// What else an analysis of instance `uid` depends on: [`cut_at`] and the faces the user chose
/// (`""`: neither).
fn own_part(p: &Project, comp: ItemId, layer: &Layer, uid: Uid) -> String {
    let chosen = layer.props.find_group(uid).map_or("", |g| str_of(g, FACES));
    cut_at(p, comp, layer) + if chosen.is_empty() { "" } else { "&" } + chosen
}

/// Whether the analysis `text` is of another number of frames than `layer` has now. (More frames
/// than an analysis can have are other ones too.)
fn other_length(comp: &Comp, layer: &Layer, text: &str) -> bool {
    let frames = skin_retouch::heal_tracks_of(text).map(|t| t.frames).or_else(|| HealTracks::decode(text).map(|t| t.frames));
    frames.is_some_and(|n| match frame_timing(comp, layer) {
        Ok((times, ..)) => times.len() != n,
        Err(_) => frame_count(comp, layer) > MAX_FRAMES as i128,
    })
}

/// Whether instance `g` holds an analysis of `layer`'s frames as they are now, whose Spots Key is
/// `key`. The key alone doesn't tell: one saved before it held the composition's end can match
/// after the composition was made longer.
fn holds_analysis(comp: &Comp, layer: &Layer, g: &PropGroup, key: &str) -> bool {
    let text = str_of(g, SPOTS);
    !text.is_empty() && str_of(g, SPOTS_KEY) == key && !other_length(comp, layer, text)
}

/// Clear analyses that no longer match their layer (or the loaded models), after an edit.
/// Returns the instances that need (re-)analysis: cleared ones and newly applied, unanalysed ones.
pub(crate) fn invalidate(before: &Project, after: &mut Project) -> Vec<(ItemId, LayerId, Uid)> {
    let mut todo = vec![];
    let mut clear = vec![];
    for (cid, it) in &after.items {
        let ItemKind::Comp(c) = &it.kind else { continue };
        for l in &c.layers {
            let Some(fx) = l.effects() else { continue };
            if !fx.groups().any(is_skin) {
                continue;
            }
            let old_layer = before.comp(*cid).and_then(|bc| bc.layer(l.id));
            for g in fx.groups().filter(|g| is_skin(g)) {
                let saved = str_of(g, SPOTS_KEY);
                let analysed = !str_of(g, SPOTS).is_empty();
                let models = models_part(saved);
                let cut = own_part(after, *cid, l, g.uid);
                // (judged by themselves: a key saved before it held the cut says nothing of it, and
                // such an analysis may be of fewer frames than the layer shows since)
                let recut = analysed
                    && (old_layer.is_some_and(|ol| ol.props.find_group(g.uid).is_some() && own_part(before, *cid, ol, g.uid) != cut)
                        || other_length(c, l, str_of(g, SPOTS)));
                if analysed && (recut || !frames_key::analysis_key_matches(before, after, *cid, l, g.uid, saved, |k| full_key(k + &cut, &models))) {
                    clear.push((*cid, l.id, g.uid));
                    todo.push((*cid, l.id, g.uid));
                } else if !analysed && old_layer.and_then(|ol| ol.props.find_group(g.uid)).is_none() {
                    todo.push((*cid, l.id, g.uid));
                }
            }
        }
    }
    for (cid, lid, uid) in clear {
        if let Some(g) = after.comp_mut(cid).and_then(|c| c.layer_mut(lid)).and_then(|l| l.props.find_group_mut(uid)) {
            for m in [SPOTS, SPOTS_KEY] {
                if let Some(p) = g.get_mut(m) {
                    p.value = Value::Str(String::new());
                    p.keys.clear();
                }
            }
        }
    }
    todo
}

/// About how many comp frames `layer` has inside the composition.
fn frame_count(comp: &Comp, layer: &Layer) -> i128 {
    let fd = comp.frame_duration();
    let lo = comp.frame_rate.snap_nearest(layer.in_point.max(Tick::ZERO));
    let hi = layer.out_point.min(comp.duration);
    if fd.0 > 0 && hi > lo { (i128::from(hi.0) - i128::from(lo.0)).div_euclid(i128::from(fd.0)) + 1 } else { 0 }
}

/// The comp times analysed (Warp Stabilizer's: every comp frame from In to Out inside the comp),
/// the layer time of the first and the layer-time step between frames (see the module doc).
pub(crate) fn frame_timing(comp: &Comp, layer: &Layer) -> Result<(Vec<Tick>, f64, f64), String> {
    // Counted before the list is built: an absurd layer must not allocate it.
    let count = frame_count(comp, layer);
    if count > MAX_FRAMES as i128 + 1 {
        return Err(format!("the layer is about {count} frames long: Skin Retouch analyses at most {MAX_FRAMES} frames, so trim it first"));
    }
    let times = crate::warp::analysis_times(comp, layer);
    if times.len() > MAX_FRAMES {
        return Err(format!("the layer is {} frames long: Skin Retouch analyses at most {MAX_FRAMES} frames, so trim it first", times.len()));
    }
    let first = *times.first().ok_or("the layer has no frames inside the composition")?;
    let start = layer.layer_time(first).seconds();
    let step = match times.get(1) {
        Some(t) => layer.layer_time(*t).seconds() - start,
        None => comp.frame_duration().seconds(),
    };
    if !(step.is_finite() && step > 0.0 && start.is_finite()) {
        return Err("a layer that plays backwards (negative Stretch) cannot be analysed".into());
    }
    Ok((times, start, step))
}

/// Why `img`, a frame of the layer, gave the networks nothing to look at.
fn unusable(img: &Image) -> String {
    if skin_retouch::models().1.is_none() {
        return "Skin Retouch's models were removed during the analysis".into();
    }
    format!("a {}×{} frame is too small or too large for Skin Retouch", img.width, img.height)
}

/// Run the analysis (see the module doc). `Ok(None)`: cancelled. Pass 1's result goes back into
/// `shared.clip` once step 3 has it, whatever steps 3 to 5 then do.
fn run_work(w: &mut SkinWork, shared: &SkinShared) -> Result<Option<HealTracks>, String> {
    let t0 = web_time::Instant::now();
    let comp = w.project.comp(w.comp).ok_or("composition missing")?;
    let layer = comp.layer(w.layer).ok_or("layer missing")?;
    let mut r = Renderer::new(&w.project, w.footage.as_ref(), crate::offload::analysis_opts(None));
    r.expr = w.expr.as_deref();
    r.cache = Some(&w.cache);
    let r = &r;
    let ctx0 = EvalCtx::new(&w.project, w.comp, comp, Tick::ZERO);
    let ctx0 = EvalCtx { expr: w.expr.as_deref(), ..ctx0 };
    let ctx0 = &ctx0;
    let n = w.times.len();
    // With the buffer's offset: an effect above may have grown it (see `to_layer`).
    let frame = |k: usize| -> Shown {
        let t = *w.times.get(k)?;
        Some(crate::camera_track::input_frame(r, &ctx0.at(t), layer, w.effect_index).ok_or_else(|| format!("no frame at {:.3} s", t.seconds())))
    };
    let cancelled = || shared.cancel.load(Ordering::Relaxed);
    let report = |step: u8, done: usize, step_t0: web_time::Instant| {
        let mut s = lock(&shared.state);
        s.step = step;
        s.done = done as u64;
        s.total = if step == 2 { 0 } else { n as u64 };
        s.elapsed = t0.elapsed().as_secs_f64();
        let dt = step_t0.elapsed().as_secs_f64();
        s.fps = if dt > 0.0 { done as f64 / dt } else { 0.0 };
    };

    let mut faces = w.faces.take();
    // How person `who` is looked at in frame `k`, in its buffer's pixels (`None`: not there).
    let view = |people: &[ClipFaces], who: usize, k: usize, off: [f64; 2]| faces::view(people, who, k).map(|s| s.map(|s| s.map([1.0; 2], off)));
    let clip = match w.clip.take() {
        // Pass 1 of these very frames is kept: the networks need not look again.
        Some(clip) => clip,
        None => {
            // 1. Every frame through the networks; the next frame renders meanwhile.
            let uv = UvMap::canonical().ok_or("the face layout could not be built")?;
            // (with an analysis to add to, only the frames' records are wanted: no textures)
            let looks_only = w.base.is_some();
            // Once more when the clip turns out to show several faces, now at every person's.
            let cols = loop {
                let people = faces.as_deref().unwrap_or_default();
                let shown = people.iter().filter(|p| p.frames.iter().any(Option::is_some)).count();
                let mut eyes: Vec<(ClipLook, SpotCollector)> =
                    (0..people.len().max(1)).map(|_| (ClipLook::new(), SpotCollector::among(shown, uv.clone(), n, spots::SENSITIVITY))).collect();
                let mut watch = faces.is_none().then(|| FaceWatch::new(n));
                let step_t0 = web_time::Instant::now();
                report(1, 0, step_t0);
                let mut next = frame(0);
                for k in 0..n {
                    if cancelled() {
                        return Ok(None);
                    }
                    let (img, off) = next.take().ok_or("no frame")??;
                    let (iw, ih) = (img.width as usize, img.height as usize);
                    let (seen, ahead) = rayon::join(
                        || {
                            let rgb = ClipLook::pixels(&img, w.linear).filter(|_| skin_retouch::models().1.is_some()).ok_or_else(|| unusable(&img))?;
                            // (several faces seen already: this pass only tells them apart)
                            if let Some(watch) = watch.as_mut().filter(|w| w.crowded()) {
                                watch.add(&rgb, iw, ih, &ClipLook::faces(&rgb, iw, ih, None, &watch.recent()), off);
                                return Ok(());
                            }
                            let mut first = None;
                            for (who, (look, col)) in eyes.iter_mut().enumerate() {
                                let fl = view(people, who, k, off).and_then(|at| look.see(&rgb, iw, ih, at.as_ref()));
                                col.add(k, if looks_only { &[] } else { &rgb }, iw, ih, fl.as_ref());
                                first = first.or(fl);
                            }
                            if let Some(watch) = &mut watch {
                                watch.add(&rgb, iw, ih, &ClipLook::faces(&rgb, iw, ih, first.as_ref(), &watch.recent()), off);
                            }
                            Ok::<(), String>(())
                        },
                        || frame(k + 1),
                    );
                    seen?;
                    next = ahead;
                    report(1, k + 1, step_t0);
                }
                let cols: Vec<SpotCollector> = eyes.into_iter().map(|(_, col)| col).collect();
                let Some(watch) = watch else { break cols };
                let picks: Vec<(usize, Face)> = w
                    .picks
                    .iter()
                    .map(|p| (((p.t - w.start) / w.frame_duration).round(), p.face))
                    .filter(|(k, _)| *k >= 0.0 && *k < n as f64)
                    .map(|(k, f)| (k as usize, f))
                    .collect();
                faces = Some(watch.finish(&picks));
                if !watch.crowded() {
                    break cols;
                }
            };

            // 2. The candidates.
            if !looks_only {
                report(2, 0, web_time::Instant::now());
            }
            let Some(clip) = cols.into_iter().map(|c| c.finish_with(&cancelled)).collect::<Option<Vec<_>>>() else { return Ok(None) };
            clip
        }
    };

    // Steps 3 to 6: every frame once more, in order, the next one rendering meanwhile (`false`:
    // cancelled).
    let each_frame = |step: u8, add: &mut Seen<'_>| -> Result<bool, String> {
        let step_t0 = web_time::Instant::now();
        report(step, 0, step_t0);
        let mut next = frame(0);
        for k in 0..n {
            if cancelled() {
                return Ok(false);
            }
            let (img, off) = next.take().ok_or("no frame")??;
            let (seen, ahead) = rayon::join(|| add(k, &img, off), || frame(k + 1));
            seen?;
            next = ahead;
            report(step, k + 1, step_t0);
        }
        Ok(true)
    };

    let faces = faces.unwrap_or_default();
    *lock(&shared.faces) = faces.clone();
    let layer_size = ctx0.effect_bounds(layer).0;
    let choices = SpotChoices { manual: w.manual.clone(), ..SpotChoices::default() };
    let (mut tracks, mut clip) = match w.base.take() {
        // What the stored analysis holds stays.
        Some(mut base) => {
            base.spots.retain(|s| !s.manual || (!s.pending && choices.manual_of(s).is_some()));
            (base, clip)
        }
        None => match automatic(w, clip, &each_frame, shared, layer_size)? {
            Some((tracks, clip)) => (HealTracks { faces: faces.clone(), ..tracks }, clip),
            None => return Ok(None),
        },
    };

    // 6. The hand-made spots the tracks do not hold, each from its clicked frame, on the face it was
    // clicked on.
    let hand = {
        let marks: Vec<(usize, HandMark)> = choices
            .untracked(Some(&tracks))
            .into_iter()
            .filter_map(|index| {
                let mut spot = *w.manual.get(index)?;
                let click = spot.click.and_then(|c| {
                    let k = ((c.t - w.start) / w.frame_duration).round();
                    (k >= 0.0 && k < n as f64).then_some((k as usize, [f64::from(c.x), f64::from(c.y)]))
                });
                let (at, u) = spots::person_of(spot.u);
                spot.u = u;
                let there = click.map_or(vec![], |(k, _)| faces::people_at(&faces, k));
                let who = match click {
                    Some((_, [x, y])) if !there.is_empty() => {
                        let scenes: Vec<Scene> = there.iter().map(|(_, s)| s.clone()).collect();
                        // Made on a face that is not retouched now: it waits until that one is again.
                        there.get(faces::owner(&scenes, x as f32, y as f32)?)?.0
                    }
                    // (on someone the analysis does not have now)
                    _ if at >= clip.len() => return None,
                    _ => at,
                };
                Some((who, HandMark { index, spot, click }))
            })
            .collect();
        // The frames that lack the mesh, once: the kept records hold what was found.
        let dark: Vec<(usize, usize)> = clip
            .iter()
            .enumerate()
            .filter(|(who, _)| marks.iter().any(|(m, _)| m == who))
            .flat_map(|(who, c)| {
                c.records.iter().enumerate().filter(|(_, r)| r.as_ref().is_some_and(|r| r.mesh.is_none() && r.late.is_none())).map(move |(k, _)| (who, k))
            })
            .collect();
        let step_t0 = web_time::Instant::now();
        for (i, &(who, k)) in dark.iter().enumerate() {
            if cancelled() {
                break;
            }
            report(1, i * n / dark.len(), step_t0);
            let (img, off) = frame(k).ok_or("no frame")??;
            if let Some(r) = clip.get_mut(who).and_then(|c| c.records.get_mut(k)).and_then(Option::as_mut) {
                r.late = Some(spots::late_mesh(&img, w.linear, r, view(&faces, who, k, off).flatten().as_ref()));
            }
        }
        // (every person's spots in a pass over the frames of their own: made by hand, they are few)
        let mut found = Ok(Some(Vec::new()));
        for (who, c) in clip.iter().enumerate() {
            let own: Vec<HandMark> = marks.iter().filter(|(m, _)| *m == who).map(|(_, m)| *m).collect();
            if own.is_empty() {
                continue;
            }
            match (&mut found, follow_by_hand(&own, c, w.linear, &frame, &each_frame, layer_size, tracks.clone())) {
                (Ok(Some(all)), Ok(Some(more))) => all.extend(more.into_iter().map(|h| {
                    // Known by the place its list has it at.
                    let uv = w.manual.get(h.index).map_or(h.uv, ManualSpot::uv);
                    HealSpot { uv, ..h }
                })),
                (_, other) => {
                    found = other;
                    break;
                }
            }
        }
        found
    };
    // (cancelled or failed too: the next add needs no networks)
    *lock(&shared.clip) = Some(clip);
    let Some(hand) = hand? else { return Ok(None) };
    tracks.spots.extend(hand);
    // The user's own first, in their list's order; the automatic ones keep theirs.
    tracks.spots.sort_by_key(|s| if s.manual { choices.manual_of(s).unwrap_or(usize::MAX - 1) } else { usize::MAX });
    Ok(Some(tracks))
}

type Shown = Option<Result<(Arc<Image>, [f64; 2]), String>>;
type Seen<'a> = dyn FnMut(usize, &Image, [f64; 2]) -> Result<(), String> + Send + 'a;
type Every<'a> = dyn Fn(u8, &mut Seen<'_>) -> Result<bool, String> + 'a;

/// Steps 3 to 5: the automatic spots of every person of `clip` followed and fitted, in layer pixels
/// (`None`: cancelled, `clip` put into `shared`).
fn automatic(
    w: &SkinWork,
    clip: Vec<ClipSpots>,
    each_frame: &Every<'_>,
    shared: &SkinShared,
    layer_size: [f64; 2],
) -> Result<Option<(HealTracks, Vec<ClipSpots>)>, String> {
    // 3. Following the healed candidates, only when there are any.
    let mut trackers: Vec<Tracker> = clip.into_iter().map(|c| Tracker::new(c, w.fps)).collect();
    let mut offsets = vec![[0.0f64; 2]; w.times.len()];
    let followed = if trackers.iter().any(Tracker::needs_frames) {
        each_frame(3, &mut |k, img, off| {
            if let Some(o) = offsets.get_mut(k) {
                *o = off;
            }
            let rgb = ClipLook::pixels(img, w.linear).ok_or_else(|| unusable(img))?;
            trackers.par_iter_mut().filter(|t| t.needs_frames()).for_each(|t| t.add(k, &rgb, img.width as usize, img.height as usize));
            Ok(())
        })
    } else {
        Ok(true)
    };
    if !matches!(followed, Ok(true)) {
        *lock(&shared.clip) = Some(trackers.into_iter().map(Tracker::into_clip).collect());
        return followed.map(|_| None);
    }
    let (mut tracks, clip): (Vec<HealTracks>, Vec<ClipSpots>) = trackers.into_iter().map(|t| t.finish_keep(w.start, w.frame_duration)).unzip();

    // 4 and 5. The fit of every followed spot, on the analysed frames (the tracker's pixels).
    let fits = {
        let mut fitters: Vec<Fitter> = tracks.iter().zip(&clip).map(|(t, c)| Fitter::new(t, &c.records, c.size)).collect();
        let mut done = Ok(true);
        let passes = if fitters.iter().any(Fitter::needs_frames) { Fitter::PASSES } else { 0 };
        for pass in 0..passes {
            done = each_frame(4 + pass as u8, &mut |k, img, _| {
                let rgb = ClipLook::pixels(img, w.linear).ok_or_else(|| unusable(img))?;
                for f in fitters.iter_mut().filter(|f| f.needs_frames()) {
                    f.add(pass, k, &rgb, img.width as usize, img.height as usize);
                }
                Ok(())
            });
            if !matches!(done, Ok(true)) {
                break;
            }
        }
        done.map(|all| all.then(|| fitters.into_iter().map(Fitter::finish).collect::<Vec<_>>()))
    };
    let Ok(Some(fits)) = fits else {
        *lock(&shared.clip) = Some(clip);
        return fits.map(|_| None);
    };
    let mut all: Option<HealTracks> = None;
    for (who, (mut t, fits)) in tracks.drain(..).zip(fits).enumerate() {
        for (s, f) in t.spots.iter_mut().zip(fits) {
            s.fit = Some(f);
            s.uv[0] = spots::person_u(who, s.uv[0]);
        }
        match &mut all {
            Some(a) => a.spots.extend(t.spots),
            None => all = Some(t),
        }
    }
    let all = all.ok_or("nothing was looked at")?;
    Ok(Some((to_layer(all, &offsets, layer_size), clip)))
}

/// Step 6: `marks` followed on the frames of `clip`, in layer pixels (`None`: cancelled). `like`:
/// tracks of the same frames.
fn follow_by_hand(
    marks: &[HandMark],
    clip: &ClipSpots,
    linear: bool,
    frame: &dyn Fn(usize) -> Shown,
    each_frame: &Every<'_>,
    layer_size: [f64; 2],
    like: HealTracks,
) -> Result<Option<Vec<HealSpot>>, String> {
    let mut f = HandFitter::new(&clip.records, &clip.uv, clip.size, marks);
    for k in f.anchors() {
        let (img, off) = frame(k).ok_or("no frame")??;
        f.anchor(k, &img, linear, off);
    }
    let mut offsets = vec![[0.0f64; 2]; clip.records.len()];
    for pass in 0..f.passes() {
        let all = each_frame(6, &mut |k, img, off| {
            if let Some(o) = offsets.get_mut(k) {
                *o = off;
            }
            f.add(pass, k, img, linear);
            Ok(())
        })?;
        if !all {
            return Ok(None);
        }
        f.end_pass(pass);
    }
    Ok(Some(to_layer(HealTracks { spots: f.finish(), ..like }, &offsets, layer_size).spots))
}

/// Places in layer pixels: each frame's own buffer offset taken away from the tracker's places and
/// the fit's exact ones (its shape, 2×2 and grain are offsets and sizes, which do not move), and
/// the layer's size as the size they refer to. The tracker works on the input buffer, which an
/// effect above Skin Retouch may have grown (or, animated, grown differently per frame); rendering
/// maps layer pixels with its own buffer's offset and scale (`skin_retouch::frame_healing`).
pub(crate) fn to_layer(mut t: HealTracks, offsets: &[[f64; 2]], layer_size: [f64; 2]) -> HealTracks {
    fn shift<const N: usize>(runs: &mut [(usize, Vec<[f32; N]>)], offsets: &[[f64; 2]]) {
        for (first, places) in runs {
            for (i, p) in places.iter_mut().enumerate() {
                let o = offsets.get(*first + i).copied().unwrap_or([0.0; 2]);
                p[0] = (f64::from(p[0]) - o[0]) as f32;
                p[1] = (f64::from(p[1]) - o[1]) as f32;
            }
        }
    }
    for s in &mut t.spots {
        shift(&mut s.runs, offsets);
        if let Some(f) = &mut s.fit {
            shift(&mut f.runs, offsets);
        }
    }
    if layer_size.iter().all(|v| v.is_finite() && *v >= 1.0 && *v <= f64::from(u32::MAX)) {
        t.size = layer_size.map(|v| v.round() as u32);
    }
    t
}

/// Why no job starts while a finished one is held back ([`Session::skin_result_held`]).
pub(crate) const HELD: &str = "a finished Skin Retouch analysis is still waiting to be written (a dialog is open or a script is rendering)";

/// Analysis `t` as an instance with the choices `choices` stores it: without the tracks (and fits)
/// of hand-made spots it does not list (removed since, or made in another state of the history). A
/// leftover track would be taken for a spot made again at that place later, which then would not
/// be followed afresh (why `skin.spot.remove` takes a spot's tracks with it).
fn fitted(t: &HealTracks, choices: &SpotChoices) -> HealTracks {
    let mut t = t.clone();
    t.spots.retain(|h| !h.manual || choices.manual_of(h).is_some());
    t
}

/// Whether analysis `new` follows every hand-made spot of `choices` that `own` (of the same
/// frames) follows, and whether it follows at least one more. By spot, not by number: no
/// followed spot is given up for another.
fn follows(choices: &SpotChoices, new: &HealTracks, own: Option<&HealTracks>) -> (bool, bool) {
    let (n, o) = (choices.untracked(Some(new)), choices.untracked(own));
    let all = n.iter().all(|k| o.contains(k));
    (all, all && n.len() < o.len())
}

/// [`run_work`], ending the job whatever happens: a panic in the worker becomes an error.
fn run_guarded(mut w: SkinWork, shared: &SkinShared) {
    let t0 = web_time::Instant::now();
    let r = crate::guard::guarded("Skin Retouch analysis", || run_work(&mut w, shared).map_err(crate::EngineError::Other));
    let cancelled = shared.cancel.load(Ordering::Relaxed);
    if let Ok(Some(t)) = &r
        && !cancelled
    {
        *lock(&shared.result) = Some(t.clone());
    }
    let mut s = lock(&shared.state);
    match r {
        Ok(Some(_)) if !cancelled => {}
        Ok(_) => s.cancelled = true,
        Err(e) => s.error = Some(e.to_string()),
    }
    s.elapsed = t0.elapsed().as_secs_f64();
    s.finished = true;
}

impl Session {
    pub fn is_skin_analyzing(&self) -> bool {
        self.skin.job.as_ref().is_some_and(|j| !j.is_finished())
    }

    /// Progress of the running (or just finished) analysis.
    pub fn skin_progress(&self) -> Option<SkinProgress> {
        self.skin.job.as_ref().map(SkinJob::progress)
    }

    /// The instance being analysed: (comp, layer, effect uid).
    pub fn skin_target(&self) -> Option<(ItemId, LayerId, Uid)> {
        self.skin.job.as_ref().map(|j| (j.comp, j.layer, j.effect))
    }

    /// Why no analysis can run now (`None`: the models are loaded): the models notice Effect
    /// Controls shows ([`Session::skin_retouch_notice`]).
    pub fn skin_analysis_blocked(&self) -> Option<&'static str> {
        if skin_retouch::models().1.is_some() {
            return None;
        }
        Some(self.skin_retouch_notice().unwrap_or(SKIN_LOADING))
    }

    /// A finished job waits to be written: a frontend may put an earlier project back
    /// ([`SkinAnalysis::hold`]) or a script renders. No other job can start meanwhile.
    pub(crate) fn skin_result_held(&self) -> bool {
        self.skin.job.as_ref().is_some_and(SkinJob::is_finished) && self.skin_holds()
    }

    fn skin_holds(&self) -> bool {
        self.skin.hold || self.script_ui.render_host.is_some()
    }

    /// Cancel the running analysis (nothing is written) and the following of hand-made spots
    /// queued for its instance. Its progress says cancelled at once, but the job runs (and
    /// [`is_skin_analyzing`](Self::is_skin_analyzing) holds, another instance's analysis is
    /// refused) until the worker sees the flag and ends.
    pub fn stop_skin(&mut self) -> bool {
        match &self.skin.job {
            Some(j) if !j.is_finished() => {
                let target = (j.comp, j.layer, j.effect);
                self.skin.retrack.retain(|x| *x != target);
                // The worker sees the flag within about a second in every step, then ends the job.
                j.shared.cancel.store(true, Ordering::Relaxed);
                lock(&j.shared.state).cancelled = true;
                true
            }
            _ => false,
        }
    }

    /// [`stop_skin`](Self::stop_skin) as the user's Cancel: its instance is then left alone by
    /// [`settle_skin`](Self::settle_skin) until work on it is asked for again.
    pub fn cancel_skin(&mut self) -> bool {
        let job = self.skin.job.as_ref().map(|j| ((j.comp, j.layer, j.effect), j.key.clone()));
        // (first: a job that ends meanwhile must not write its result)
        let stopped = self.stop_skin();
        if let Some((target, key)) = job.filter(|_| stopped) {
            // An edit made while it ran has queued it anew with other frames: Cancel means those too.
            self.skin.pending.retain(|x| *x != target);
            // (with the job's models while none are loaded: the same ones may come back)
            if let Some(l) = self.project.comp(target.0).and_then(|c| c.layer(target.1)) {
                let frames = frames_key::analysis_key(&self.project, target.0, l, target.2) + &own_part(&self.project, target.0, l, target.2);
                self.skin.stop_for(target, full_key(frames, &models_part(&key)));
            }
            self.skin.stop_for(target, key);
        }
        stopped
    }

    /// The Spots Key instance `target` has now.
    fn skin_key(&self, target: (ItemId, LayerId, Uid)) -> Option<String> {
        let layer = self.project.comp(target.0).and_then(|c| c.layer(target.1))?;
        spots_key(&self.project, target.0, layer, target.2)
    }

    /// Whether the user cancelled work on `target` as it is now (or it failed).
    fn skin_stopped(&self, target: (ItemId, LayerId, Uid)) -> bool {
        self.skin.stopped.iter().any(|(t, _)| *t == target)
            && self.skin_key(target).is_some_and(|key| self.skin.stopped.iter().any(|(t, k)| *t == target && *k == key))
    }

    /// Start analysing Skin Retouch `effect` on `layer`. `wait`: block until done (wasm32 always
    /// does). Returns the number of frames. The instance that is already being analysed returns
    /// its job's frames.
    pub fn start_skin(&mut self, comp: ItemId, layer: LayerId, effect: Uid, wait: bool) -> Result<usize, String> {
        // (asked for: also when it can only start later, from the queue, and whatever the job
        // before it ended with)
        self.poll_skin_job();
        self.skin.stopped.retain(|(t, _)| *t != (comp, layer, effect));
        self.start_skin_job(comp, layer, effect, wait, false, true)
    }

    /// Follow the instance's spots again, its hand-made ones included: steps 3 to 5 alone while
    /// pass 1's kept result is for the layer's frames as they are now, else a full analysis
    /// ([`start_skin`](Self::start_skin)).
    pub fn track_skin(&mut self, comp: ItemId, layer: LayerId, effect: Uid, wait: bool) -> Result<usize, String> {
        self.start_skin_job(comp, layer, effect, wait, true, false)
    }

    /// The instance's hand-made spots are to be followed (one was added): now when no job runs,
    /// else queued behind the running one. Without models it waits for them in the same follow-up
    /// queue, and in the ordinary one too while the instance has no analysis at all; with `wait`
    /// the models are loaded first, as for a frame point, and their absence is an error. Returns
    /// whether a job was started.
    pub fn follow_skin_spots(&mut self, comp: ItemId, layer: LayerId, effect: Uid, wait: bool) -> Result<bool, String> {
        let target = (comp, layer, effect);
        if wait {
            self.wait_skin_job();
            self.ensure_skin_models(true)?;
            if let Some(why) = self.skin_analysis_blocked() {
                return Err(why.into());
            }
        }
        self.poll_skin_job();
        self.skin.stopped.retain(|(t, _)| *t != target);
        if self.is_skin_analyzing() || self.skin.job.is_some() {
            if !self.skin.retrack.contains(&target) {
                self.skin.retrack.push(target);
            }
            return Ok(false);
        }
        if self.skin_analysis_blocked().is_some() {
            if !self.skin.retrack.contains(&target) {
                self.skin.retrack.push(target);
            }
            // (without models the key is not judged: only a missing analysis is known to be wanted)
            let unanalysed =
                self.project.comp(comp).and_then(|c| c.layer(layer)).and_then(|l| l.props.find_group(effect)).is_some_and(|g| str_of(g, SPOTS).is_empty());
            if unanalysed && !self.skin.pending.contains(&target) {
                self.skin.pending.push(target);
            }
            return Ok(false);
        }
        self.track_skin(comp, layer, effect, wait)?;
        Ok(true)
    }

    /// Whether the instance has hand-made spots that still wait to be followed: not followed by
    /// its stored analysis, and not known to stay so on these frames ([`SkinAnalysis::skipped`]).
    fn skin_waiting(&self, target: (ItemId, LayerId, Uid)) -> bool {
        let Some(g) = self.project.comp(target.0).and_then(|c| c.layer(target.1)).and_then(|l| l.props.find_group(target.2)) else { return false };
        let key = str_of(g, SPOTS_KEY);
        let beyond = |uv: &[f32; 3]| self.skin.skipped.iter().any(|(t, k, s)| *t == target && k == key && s == uv);
        untracked_places(&self.project, target).iter().any(|uv| !beyond(uv))
    }

    /// Write analyses (`instance, Spots, Spots Key`) into the project as it is now, outside the
    /// undo history (see the module doc). The project is a new state to the history, which knows
    /// its states by address: branches that grow from the old one move with it.
    fn amend_skin(&mut self, writes: &[((ItemId, LayerId, Uid), String, String)]) {
        if writes.is_empty() {
            return;
        }
        let old = self.project.clone();
        let mut p = (*old).clone();
        for ((cid, lid, uid), text, key) in writes {
            let Some(g) = p.comp_mut(*cid).and_then(|c| c.layer_mut(*lid)).and_then(|l| l.props.find_group_mut(*uid)) else { continue };
            for (m, v) in [(SPOTS, text), (SPOTS_KEY, key)] {
                if let Some(pr) = g.get_mut(m) {
                    pr.value = Value::Str(v.clone());
                    pr.keys.clear();
                }
            }
        }
        let new = Arc::new(p);
        for b in &mut self.history.branches {
            for st in std::iter::once(&mut b.parent).chain(b.steps.iter_mut().map(|(_, st)| st)) {
                if Arc::ptr_eq(st, &old) {
                    *st = new.clone();
                }
            }
        }
        self.project = new;
        // (a write by a command, then the old project put back before the next poll: the net
        // must not take that one for seen)
        self.skin.settled = 0;
    }

    /// After undo, redo or a history jump showed another state (`left`: the state left), and when
    /// the loaded models are first seen (`None`): every instance gets what it lacks (see the
    /// module doc). The analysis the state left has of the same frames is taken over when it gives
    /// more, written outside the history like a job's result; for what is still missing the
    /// instance is queued. Nothing while no models are loaded, when keys cannot be judged:
    /// [`Session::poll_skin`] comes back here once they are. The caller bumps the session.
    pub(crate) fn settle_skin(&mut self, left: Option<&Project>) {
        if loaded_models().is_none() {
            return;
        }
        let project = self.project.clone();
        let mut takes = vec![];
        let mut found = vec![];
        for (cid, it) in &project.items {
            let ItemKind::Comp(c) = &it.kind else { continue };
            for l in &c.layers {
                let Some(fx) = l.effects() else { continue };
                for g in fx.groups().filter(|g| is_skin(g)) {
                    let Some(key) = spots_key(&project, *cid, l, g.uid) else { continue };
                    let of_these_frames = |g: &PropGroup| holds_analysis(c, l, g, &key);
                    let choices = choices_of(g);
                    let own = of_these_frames(g);
                    let mine = if own { skin_retouch::heal_tracks_of(str_of(g, SPOTS)) } else { None };
                    let other =
                        left.and_then(|p| p.comp(*cid)).and_then(|c| c.layer(l.id)).and_then(|l| l.props.find_group(g.uid)).filter(|o| of_these_frames(o));
                    // (`None`: an analysis that found nothing to follow)
                    let theirs = other.and_then(|o| skin_retouch::heal_tracks_of(str_of(o, SPOTS)));
                    // (a locked layer too: the history shows a state whole)
                    let taken = other.filter(|_| !own || theirs.as_deref().is_some_and(|t| follows(&choices, t, mine.as_deref()).1));
                    if let Some(o) = taken {
                        let text = theirs.as_deref().map_or_else(|| str_of(o, SPOTS).to_string(), |t| fitted(t, &choices).encode());
                        takes.push(((*cid, l.id, g.uid), text, key.clone()));
                    }
                    // (a layer no job can start on is not queued: every poll would try in vain)
                    let startable = !l.switches.adjustment && frame_timing(c, l).is_ok();
                    found.push(((*cid, l.id, g.uid), own || taken.is_some(), key, startable));
                }
            }
        }
        self.amend_skin(&takes);
        for (target, analysed, key, startable) in found {
            let stopped = self.skin.stopped.iter().any(|(t, k)| *t == target && *k == key);
            if stopped && left.is_some() {
                // (another state of the history may have queued its spots just now)
                self.skin.retrack.retain(|x| *x != target);
            }
            if !startable || stopped {
                continue;
            }
            // (the job that runs on it writes what it finds, and queues the spots it was not
            // given when it ends: nothing more to ask for)
            let running = self.skin.job.as_ref().is_some_and(|j| (j.comp, j.layer, j.effect) == target && !j.shared.cancel.load(Ordering::Relaxed));
            if analysed {
                self.skin.pending.retain(|x| *x != target);
                if !running && self.skin_waiting(target) && !self.skin.retrack.contains(&target) {
                    self.skin.retrack.push(target);
                }
            } else if !running && !self.skin.pending.contains(&target) {
                self.skin.pending.push(target);
            }
        }
    }

    /// Block until the running job ends, and write it.
    fn wait_skin_job(&mut self) {
        while self.is_skin_analyzing() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        self.poll_skin_job();
    }

    /// `reuse`: to follow hand-made spots (an add), which a track-only job can do; else a full
    /// analysis. `asked`: by the user (Analyze), not from the queue ([`SkinJob::asked`]). With
    /// `wait` a running job that is another instance's is waited out, and one whose frames or chosen
    /// face an edit changed meanwhile (its result would be dropped) is stopped.
    fn start_skin_job(&mut self, comp: ItemId, layer: LayerId, effect: Uid, wait: bool, reuse: bool, asked: bool) -> Result<usize, String> {
        let target = (comp, layer, effect);
        if let Some((at, key)) = self.skin.job.as_ref().filter(|j| wait && !j.is_finished()).map(|j| ((j.comp, j.layer, j.effect), j.key.clone())) {
            let stale = self.skin_key(at).is_some_and(|k| k != key);
            if stale || at != target {
                if self.skin_holds() {
                    return Err(HELD.into());
                }
                if stale {
                    self.stop_skin();
                }
                self.wait_skin_job();
            }
        }
        if let Some(j) = self.skin.job.as_mut().filter(|j| !j.is_finished()) {
            if (j.comp, j.layer, j.effect) != target {
                return Err("a Skin Retouch analysis is already running".into());
            }
            // (a cancelled job makes nothing: it is waited out below and a new one started)
            if (reuse || !j.track_only) && !j.shared.cancel.load(Ordering::Relaxed) {
                // A full analysis of the instance runs already: it is what was asked for.
                j.asked |= asked && !j.track_only;
                let n = j.frames;
                if wait {
                    self.wait_skin_job();
                }
                return Ok(n);
            }
            // Only following the hand-made spots: it gives way to the full analysis asked for
            // (which follows them too). A cancelled worker ends within about a second. Not while
            // results are held: the new job could not start, and the spots would be left with
            // neither.
            if self.skin_holds() {
                return Err(HELD.into());
            }
            self.stop_skin();
            self.wait_skin_job();
        }
        self.poll_skin_job();
        if self.skin.job.is_some() {
            // (held back by a dialog or a script's render: a new job would drop its result)
            return Err(HELD.into());
        }
        let project = self.project.clone();
        let c = project.comp(comp).ok_or("no composition")?;
        let l = c.layer(layer).ok_or("no layer")?;
        let fx = l.effects().ok_or("the layer has no effects")?;
        let index = fx.groups().position(|g| g.uid == effect).ok_or("no such effect")?;
        fx.groups().nth(index).filter(|g| is_skin(g)).ok_or("not a Skin Retouch")?;
        // Without the models the instance stays queued: it is analysed once they are loaded.
        self.ensure_skin_models(wait)?;
        if let Some(why) = self.skin_analysis_blocked() {
            return Err(why.into());
        }
        let key = spots_key(&project, comp, l, effect).ok_or(SKIN_NEEDS_MODELS)?;
        self.skin.pending.retain(|x| *x != target);
        // Whatever this job is, it follows every hand-made spot the instance has now.
        self.skin.retrack.retain(|x| *x != target);
        if l.switches.adjustment {
            return Err("Skin Retouch's analysis needs footage, not an adjustment layer".into());
        }
        let (times, start, frame_duration) = frame_timing(c, l)?;
        let n = times.len();
        let manual = fx.groups().nth(index).map_or(Vec::new(), |g| choices_of(g).manual);
        let given = manual.clone();
        let picks = fx.groups().nth(index).map_or(Vec::new(), picks_of);
        // A full analysis makes a new pass 1: the kept one goes now, so two are never held at once.
        let kept =
            self.skin.kept.take().filter(|k| reuse && (k.comp, k.layer, k.effect) == target && k.key == key && k.clip.iter().all(|c| c.records.len() == n));
        // An analysis of these very frames is only added to.
        let base = if reuse && analysis_current(&project, target) {
            fx.groups().nth(index).and_then(|g| HealTracks::decode(str_of(g, SPOTS))).filter(|t| t.frames == n)
        } else {
            None
        };
        let kept = kept.filter(|k| k.whole || base.is_some());
        let whole = kept.as_ref().map_or(base.is_none(), |k| k.whole);
        let track_only = base.is_some();
        let work = SkinWork {
            project: project.clone(),
            footage: self.footage.clone(),
            expr: self.expr.clone(),
            cache: self.layer_cache.clone(),
            comp,
            layer,
            effect_index: index,
            linear: effectcraft_render::color::Pipe::of(&project.settings).linear,
            times,
            fps: c.frame_rate.as_f64(),
            start,
            frame_duration,
            manual,
            faces: base.as_ref().map(|b| b.faces.clone()).or_else(|| kept.as_ref().map(|k| k.faces.clone())),
            picks,
            clip: kept.map(|k| k.clip),
            base,
        };
        let shared = Arc::new(SkinShared::default());
        {
            let mut s = lock(&shared.state);
            s.step = 1;
            s.total = n as u64;
            s.track_only = track_only;
        }
        let thread = if wait || cfg!(target_arch = "wasm32") {
            run_guarded(work, &shared);
            None
        } else {
            let sh = shared.clone();
            Some(std::thread::Builder::new().name("skin-analyze".into()).spawn(move || run_guarded(work, &sh)).map_err(|e| e.to_string())?)
        };
        self.skin.last_failure = None;
        self.skin.job = Some(SkinJob { shared, thread, comp, layer, effect, frames: n, key, track_only, whole, given, asked });
        self.events.push(Event::ProjectChanged { revision: self.revision });
        self.poll_skin_job();
        Ok(n)
    }

    /// The place on the face surface of layer pixel `(x, y)` (pixel centres on whole numbers) of
    /// instance `effect` at comp time `t`, as a spot made by hand. The frame is the one the
    /// analysis follows: the layer's input to the effect at full size, looked at by the networks
    /// (one frame, not followed from the previous one). `radius`: layer pixels at that frame
    /// (default: a candidate's at the middle scale, [`UvMap::manual_r`]).
    #[allow(clippy::too_many_arguments)]
    pub fn skin_spot_at(
        &self,
        comp: ItemId,
        layer: LayerId,
        effect: Uid,
        t: Tick,
        x: f64,
        y: f64,
        radius: Option<f64>,
    ) -> Result<(ManualSpot, Option<HealSpot>), String> {
        if let Some(why) = self.skin_analysis_blocked() {
            return Err(why.into());
        }
        let mut there = self.skin_people((comp, layer, effect), t);
        let (who, scene) = if there.is_empty() {
            (0, None)
        } else {
            let scenes: Vec<Scene> = there.iter().map(|(_, s)| s.clone()).collect();
            let k = faces::owner(&scenes, x as f32, y as f32).ok_or("the retouch leaves this face alone: choose it first")?;
            let (who, scene) = there.swap_remove(k);
            (who, Some(scene))
        };
        if !(x.is_finite() && y.is_finite()) || radius.is_some_and(|r| !(r.is_finite() && r > 0.0)) {
            return Err("x, y and radius must be finite numbers, radius above 0".into());
        }
        let project = self.project.clone();
        let c = project.comp(comp).ok_or("no composition")?;
        let l = c.layer(layer).ok_or("no layer")?;
        let fx = l.effects().ok_or("the layer has no effects")?;
        let index = fx.groups().position(|g| g.uid == effect).ok_or("no such effect")?;
        if l.switches.adjustment {
            return Err("Skin Retouch's analysis needs footage, not an adjustment layer".into());
        }
        let mut r = Renderer::new(&project, self.footage.as_ref(), crate::offload::analysis_opts(None));
        r.expr = self.expr.as_deref();
        r.cache = Some(&self.layer_cache);
        let ctx = EvalCtx::new(&project, comp, c, t);
        let ctx = EvalCtx { expr: self.expr.as_deref(), ..ctx };
        let (img, off) = crate::camera_track::input_frame(&r, &ctx, l, index).ok_or_else(|| format!("the layer has no frame at {:.3} s", t.seconds()))?;
        let linear = effectcraft_render::color::Pipe::of(&project.settings).linear;
        let scene = scene.map(|s| s.map([1.0; 2], off));
        let Some((_, look)) = skin_retouch::look_at(&img, linear, scene.as_ref()) else {
            return Err(if skin_retouch::models().1.is_none() { unusable(&img) } else { "no face was found on this frame: try another frame".into() });
        };
        let mut rec = spots::record_of(&look, skin_retouch::segment::selfie::SIZE).ok_or("no face was found on this frame: try another frame")?;
        if rec.mesh.is_none() {
            rec.late = Some(spots::late_mesh(&img, linear, &rec, scene.as_ref()));
        }
        let mesh = rec.any_mesh().ok_or("the face's mesh was not found on this frame (a face turned far away has none): try another frame")?;
        let uv = UvMap::canonical().ok_or("the face layout could not be built")?;
        let (bx, by) = (x + off[0], y + off[1]);
        let ([u, v], _, scale, facing) =
            uv.uv_at(mesh, bx, by).ok_or_else(|| format!("{x:.1}, {y:.1} is not on the face (the skin the face's mesh covers) on this frame"))?;
        // The tracker fades a spot out below this (`smoothstep(0.25, 0.5)` of the facing).
        if facing < 0.3 {
            return Err(format!(
                "{x:.1}, {y:.1} is on a part of the face turned away from the camera on this frame: pick it on a frame that shows it squarely"
            ));
        }
        let r = match radius {
            Some(r) if scale > 0.0 => r / scale,
            _ => f64::from(uv.manual_r()),
        };
        let r = r.clamp(1.0, 4.0 * f64::from(uv.manual_r()));
        let spot = ManualSpot::new(u as f32, v as f32, r as f32).ok_or("the place is outside the face layout")?;
        let spot = ManualSpot { click: Click::new(l.layer_time(t).seconds(), x, y), ..spot };
        // This frame is all it takes to heal the spot here: the user sees it done at once.
        let now = {
            let recs = [Some(rec)];
            let mut f = HandFitter::new(&recs, &uv, [img.width as usize, img.height as usize], &[HandMark { index: 0, spot, click: Some((0, [x, y])) }]);
            f.anchor(0, &img, linear, off);
            f.add(0, 0, &img, linear);
            f.end_pass(0);
            let like = HealTracks { faces: Default::default(), start: 0.0, frame_duration: 1.0, size: [1, 1], frames: 1, spots: f.finish() };
            to_layer(like, &[off], ctx.effect_bounds(l).0).spots
        };
        let spot = ManualSpot { u: spots::person_u(who, spot.u), ..spot };
        Ok((spot, now.into_iter().find(HealSpot::heals).map(|h| HealSpot { uv: spot.uv(), ..h })))
    }

    /// The people instance `target` retouches at comp time `t`, each one's place in the list and their
    /// face among the others (layer pixels): its stored analysis's, or the one clicked on that very
    /// frame while there is none. Empty: a clip that never shows two, or nobody there.
    pub fn skin_people(&self, target: (ItemId, LayerId, Uid), t: Tick) -> Vec<(usize, Scene)> {
        let Some(l) = self.project.comp(target.0).and_then(|c| c.layer(target.1)) else { return Vec::new() };
        let Some(g) = l.props.find_group(target.2) else { return Vec::new() };
        let time = l.layer_time(t).seconds();
        match skin_retouch::heal_tracks_of(str_of(g, SPOTS)) {
            Some(tracks) => tracks.frame_at(time).map_or(Vec::new(), |i| faces::people_at(&tracks.faces, i)),
            None => picks_of(g).into_iter().rev().find(|p| (p.t - time).abs() < 1e-3).map(|p| (0, Scene::alone(p.face))).into_iter().collect(),
        }
    }

    /// The face at layer pixel `(x, y)` of the layer's input to instance `target` at comp time `t`.
    pub fn skin_face_at(&self, target: (ItemId, LayerId, Uid), t: Tick, x: f64, y: f64) -> Result<FacePick, String> {
        if let Some(why) = self.skin_analysis_blocked() {
            return Err(why.into());
        }
        let project = &self.project;
        let c = project.comp(target.0).ok_or("no composition")?;
        let l = c.layer(target.1).ok_or("no layer")?;
        let index = l.effects().and_then(|fx| fx.groups().position(|g| g.uid == target.2)).ok_or("no such effect")?;
        let mut r = Renderer::new(project, self.footage.as_ref(), crate::offload::analysis_opts(None));
        r.expr = self.expr.as_deref();
        r.cache = Some(&self.layer_cache);
        let ctx = EvalCtx { expr: self.expr.as_deref(), ..EvalCtx::new(project, target.0, c, t) };
        let (img, off) = crate::camera_track::input_frame(&r, &ctx, l, index).ok_or_else(|| format!("the layer has no frame at {:.3} s", t.seconds()))?;
        let (bx, by) = ((x + off[0]) as f32, (y + off[1]) as f32);
        skin_retouch::faces_in(&img, effectcraft_render::color::Pipe::of(&project.settings).linear)
            .into_iter()
            .filter(|f| f.distance(bx, by) < 0.8)
            .min_by(|a, b| a.distance(bx, by).total_cmp(&b.distance(bx, by)))
            .and_then(|f| FacePick::new(l.layer_time(t).seconds(), Face { x: (f64::from(f.x) - off[0]) as f32, y: (f64::from(f.y) - off[1]) as f32, h: f.h }))
            .ok_or_else(|| "no face was found at this place: click the middle of a face, on a frame that shows it clearly".into())
    }

    /// The stored analysis of instance `target` with `spot`, healed on its clicked frame, put in
    /// at comp time `t` until a job has followed it (`None`: no analysis of the frames as they are,
    /// or a time it does not hold).
    pub(crate) fn with_pending_spot(&self, target: (ItemId, LayerId, Uid), t: Tick, index: usize, spot: HealSpot) -> Option<String> {
        if !analysis_current(&self.project, target) {
            return None;
        }
        let l = self.project.comp(target.0)?.layer(target.1)?;
        let mut tracks = HealTracks::decode(str_of(l.props.find_group(target.2)?, SPOTS))?;
        let k = tracks.frame_at(l.layer_time(t).seconds())?;
        fn moved<const N: usize>(runs: Vec<(usize, Vec<[f32; N]>)>, k: usize) -> Vec<(usize, Vec<[f32; N]>)> {
            runs.into_iter().map(|(at, v)| (at + k, v)).collect()
        }
        let fit = spot.fit.map(|f| spots::SpotFit { runs: moved(f.runs, k), ..f });
        let at = tracks.spots.iter().take_while(|s| s.manual).count();
        tracks.spots.insert(at, HealSpot { index, manual: true, pending: true, runs: moved(spot.runs, k), fit, ..spot });
        Some(tracks.encode())
    }

    /// Write a finished analysis into its effect, outside the undo history (see the module doc),
    /// and drop the job. A job whose effect was removed is cancelled.
    fn poll_skin_job(&mut self) -> bool {
        let Some(job) = &self.skin.job else { return false };
        let gone = self.project.comp(job.comp).and_then(|c| c.layer(job.layer)).and_then(|l| l.props.find_group(job.effect)).is_none();
        if gone {
            self.stop_skin();
        }
        let Some(job) = &self.skin.job else { return false };
        // (a script's render holds the project still, a dialog may put an earlier one back: the
        // result is written once that is over)
        if !job.is_finished() || self.skin_holds() {
            return false;
        }
        let Some(mut job) = self.skin.job.take() else { return false };
        let st = job.progress();
        if let Some(t) = job.thread.take() {
            let _ = t.join();
        }
        let result = lock(&job.shared.result).take();
        // Pass 1 is kept while it is for the layer's frames as they are now.
        if let Some(clip) = lock(&job.shared.clip).take() {
            let l = self.project.comp(job.comp).and_then(|c| c.layer(job.layer)).filter(|l| l.props.find_group(job.effect).is_some());
            if l.and_then(|l| spots_key(&self.project, job.comp, l, job.effect)).is_some_and(|k| k == job.key)
                && clip.iter().all(|c| c.records.len() == job.frames)
            {
                self.skin.kept = Some(KeptClip {
                    comp: job.comp,
                    layer: job.layer,
                    effect: job.effect,
                    key: job.key.clone(),
                    clip,
                    faces: lock(&job.shared.faces).clone(),
                    whole: job.whole,
                });
            }
        }
        let target = (job.comp, job.layer, job.effect);
        match (result, &st.error) {
            (Some(tracks), None) if !st.cancelled => {
                let (cid, lid, uid) = target;
                let project = self.project.clone();
                let layer = project.comp(cid).and_then(|c| c.layer(lid));
                let g = layer.and_then(|l| l.props.find_group(uid));
                // Written only when it is of the frames as they are now (an edit may have changed
                // them since) and gives the instance more than it has: an analysis where it has
                // none of these frames, or every hand-made spot it has followed and one more (an
                // analysis the user asked for: also when it only differs). A job that ends where
                // its spot is gone (the add was undone) leaves that state as it is.
                let fresh = layer.and_then(|l| spots_key(&project, cid, l, uid)).is_some_and(|k| k == job.key);
                let choices = g.map(choices_of).unwrap_or_default();
                let fit = fitted(&tracks, &choices);
                let text = fit.encode();
                let has = g.filter(|g| project.comp(cid).zip(layer).is_some_and(|(c, l)| holds_analysis(c, l, g, &job.key)));
                let more = match has {
                    Some(g) => {
                        let (all, one_more) = follows(&choices, &fit, skin_retouch::heal_tracks_of(str_of(g, SPOTS)).as_deref());
                        one_more || (all && job.asked && text != str_of(g, SPOTS))
                    }
                    None => true,
                };
                // A lock keeps the layer as it is, as for every other change of it: the result is
                // dropped and the instance queued for when the group is unlocked (as Roto Brush's).
                let locked = fresh && more && project.comp(cid).is_some_and(|c| crate::commands::locked_by_group(c, lid));
                if fresh && more && !locked {
                    self.amend_skin(&[(target, text, job.key.clone())]);
                    self.skin.pending.retain(|x| *x != target);
                    self.bump();
                } else {
                    self.events.push(Event::ProjectChanged { revision: self.revision });
                }
                // What the fit decided for the spots the instance heals (`healed_spots`' count).
                let on = || fit.spots.iter().filter(|h| choices.enabled(h));
                let heal = on().filter(|h| h.heals()).count();
                let alone = match on().filter(|h| !h.heals()).count() {
                    0 => String::new(),
                    k => format!(", {k} left alone"),
                };
                let msg = match () {
                    () if locked => "Skin Retouch: the layer's group was locked while the analysis ran; its result was not saved".to_string(),
                    () if !fresh => "Skin Retouch: the layer changed during the analysis, so its result was not used".to_string(),
                    () if job.track_only => {
                        format!("Skin Retouch: followed your spot through {} frame(s) in {:.1} s, {heal} to heal{alone}", job.frames, st.elapsed)
                    }
                    () if tracks.spots.is_empty() => format!("Skin Retouch: analysed {} frame(s) in {:.1} s, no blemishes found", job.frames, st.elapsed),
                    () => format!("Skin Retouch: analysed {} frame(s) in {:.1} s, {heal} blemish(es) to heal{alone}", job.frames, st.elapsed),
                };
                if locked {
                    self.skin.last_failure = Some(msg.clone());
                }
                self.events.push(Event::Toast { message: msg, error: locked });
                // The spots it was given on these frames and that the instance still does not
                // follow (the tracker lost them, or the result was no gain) are not asked for
                // again by themselves: that would never end. Not under a lock, where the result
                // was not looked at.
                if fresh && !locked {
                    for uv in untracked_places(&self.project, target) {
                        let known = self.skin.skipped.iter().any(|(t, k, s)| *t == target && *k == job.key && *s == uv);
                        if !known && job.given.iter().any(|m| m.uv() == uv) {
                            self.skin.skipped.push((target, job.key.clone(), uv));
                        }
                    }
                }
                let current = analysis_current(&self.project, target);
                if !current {
                    // The frames it looked at are gone, or its layer is locked: analysed again.
                    if (!fresh || locked) && !self.skin.pending.contains(&target) {
                        self.skin.pending.push(target);
                    }
                } else if self.skin_waiting(target) && !self.skin.retrack.contains(&target) {
                    // Spots made by hand while it ran (or shown again by an undo) are followed
                    // next, and so are all of a locked layer's once it is unlocked.
                    self.skin.retrack.push(target);
                }
            }
            _ => {
                let msg = match &st.error {
                    Some(e) => format!("Skin Retouch analysis failed: {e}"),
                    None if gone => "Skin Retouch analysis cancelled: the effect was removed".into(),
                    None => "Skin Retouch analysis cancelled".into(),
                };
                // A job that failed would fail again: its instance waits for the user, like one
                // whose job was cancelled.
                if st.error.is_some() && !gone {
                    self.skin.stop_for(target, job.key.clone());
                }
                self.skin.last_failure = Some(msg.clone());
                self.events.push(Event::Toast { message: msg, error: st.error.is_some() });
                self.bump();
            }
        }
        true
    }

    /// Frontends call this every frame: finishes analyses, clears analyses made with models other
    /// than the loaded ones, and (with `auto`) starts queued (re-)analyses in the background, like
    /// Warp Stabilizer's. Queued instances wait while no models are loaded.
    pub fn poll_skin(&mut self, auto: bool) -> bool {
        let mut changed = self.poll_skin_job();
        let now = loaded_models();
        // No edit of the user's: an empty one runs `invalidate` over the project (it records an
        // undo step only when it cleared something).
        if now.is_some() && now != self.skin.models_seen && self.edit("Skin Retouch: Other Models", None, |_, _| Ok(())).is_ok() {
            self.skin.models_seen = now;
            // With the models the project's analyses can be judged: an opened project's
            // unfinished ones are queued too.
            self.settle_skin(None);
            changed = true;
        }
        // Whatever else put another project in place (a dialog's Cancel back to its checkpoint,
        // a rollback) may have dropped an analysis written meanwhile, with nothing queued: every
        // project not seen yet is looked over. (An address can come back for another project:
        // this is a net, the history's own moves settle at once.)
        let at = Arc::as_ptr(&self.project).addr();
        if now.is_some() && self.skin.settled != at {
            self.settle_skin(None);
            self.skin.settled = at;
        }
        if self
            .skin
            .kept
            .as_ref()
            .is_some_and(|k| self.project.comp(k.comp).and_then(|c| c.layer(k.layer)).and_then(|l| l.props.find_group(k.effect)).is_none())
        {
            self.skin.kept = None;
        }
        // Hand-made spots were asked for by a command: followed without waiting for a frontend.
        if now.is_some() && self.skin.job.is_none() {
            let mut i = 0;
            while let Some((c, l, e)) = self.skin.retrack.get(i).copied() {
                if self.project.comp(c).is_some_and(|cm| crate::commands::locked_by_group(cm, l)) {
                    i += 1;
                    continue;
                }
                self.skin.retrack.remove(i);
                // (followed meanwhile, or the add undone: nothing to do)
                if self.skin_waiting((c, l, e)) && self.track_skin(c, l, e, false).is_ok() {
                    return true;
                }
            }
        }
        if auto && now.is_some() && self.skin.job.is_none() {
            let mut i = 0;
            while let Some((c, l, e)) = self.skin.pending.get(i).copied() {
                // A layer in a locked folder stays queued until the folder is unlocked.
                if self.project.comp(c).is_some_and(|cm| crate::commands::locked_by_group(cm, l)) {
                    i += 1;
                    continue;
                }
                self.skin.pending.remove(i);
                // (analysed meanwhile: by the job that ran, or taken over at an undo)
                if !self.skin_stopped((c, l, e)) && !analysis_current(&self.project, (c, l, e)) && self.start_skin_job(c, l, e, false, false, false).is_ok() {
                    return true;
                }
            }
        }
        changed
    }
}

/// What an instance's stored analysis holds (`None`: not analysed): the blemishes it heals
/// (switched on, and healed by their fit), for Effect Controls' status line. The text is parsed
/// once per text.
pub fn healed_spots(g: &PropGroup) -> Option<usize> {
    spots_where(g, true)
}

/// The followed blemishes switched on that the fit leaves alone (or that are not fitted), for the
/// same line (0: not analysed).
pub fn left_alone_spots(g: &PropGroup) -> usize {
    spots_where(g, false).unwrap_or(0)
}

/// The marks the instance keeps (the soft blemish filter leaves them alone), for the same line and
/// `skin.status`: the followed spots kept (moles by default, the ones the user keeps) and the
/// hand-made spots switched off that are not followed yet.
pub fn kept_spots(g: &PropGroup) -> usize {
    let choices = choices_of(g);
    let tracks = skin_retouch::heal_tracks_of(str_of(g, SPOTS));
    let followed = tracks.as_ref().map_or(0, |t| t.spots.iter().filter(|s| !s.pending && choices.kept(s)).count());
    let waiting = choices.untracked(tracks.as_deref()).into_iter().filter(|&k| choices.manual.get(k).is_some_and(|m| !m.enabled)).count();
    followed + waiting
}

fn spots_where(g: &PropGroup, heals: bool) -> Option<usize> {
    let text = str_of(g, SPOTS);
    if text.is_empty() {
        return None;
    }
    let choices = choices_of(g);
    Some(skin_retouch::heal_tracks_of(text).map_or(0, |t| t.spots.iter().filter(|s| !s.pending && choices.enabled(s) && s.heals() == heals).count()))
}
