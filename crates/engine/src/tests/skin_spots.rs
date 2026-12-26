//! Skin Retouch's clip analysis end to end through the commands: the job, its one undo step,
//! cancelling, what clears it (and what does not), the models it needs, and the time convention
//! between the analysed frames and the rendered ones. The networks are fakes (no trained models in
//! tests): a segmenter that calls every pixel face skin, so the job runs every step but finds no
//! blemish and sees no face mesh; the healing itself is checked with tracks written in, and with a
//! job on a pass 1 put in with a mesh.

use std::sync::Arc;

use effectcraft_effects::skin_retouch::spots::{self, ClipSpots, FrameRecord, HealSpot, HealTracks, LAYOUT_POINTS, SpotFit, UvMap};
use effectcraft_effects::skin_retouch::{self, SPOTS, SPOTS_KEY, SPOTS_MANUAL, segment};
use effectcraft_keyframe::Value as KV;
use effectcraft_project::{LayerId, Uid};
use effectcraft_render::RenderOpts;
use effectcraft_time::Tick;
use segment::selfie::{CLASSES, FACE_SKIN, SIZE, SkinClasses, SkinModel};
use serde_json::{Value, json};

use crate::Session;
use crate::tests::models::hold_skin_slot;
use crate::tests::track::{H, W, setup, texture};

/// Calls every pixel face skin, after `delay_ms` (a slow network, for cancelling); `other`: a
/// model with another id (other models).
struct AllSkin {
    delay_ms: u64,
    other: bool,
}

impl SkinModel for AllSkin {
    fn info(&self) -> &'static segment::ModelInfo {
        if self.other { &segment::FACE_LANDMARKER } else { &segment::SELFIE_MULTICLASS }
    }
    fn classes(&self, _: &[[f32; 3]], _: usize, _: usize, _: [usize; 4]) -> segment::Result<SkinClasses> {
        std::thread::sleep(std::time::Duration::from_millis(self.delay_ms));
        let mut data = vec![0u8; CLASSES * SIZE * SIZE];
        data[FACE_SKIN * SIZE * SIZE..(FACE_SKIN + 1) * SIZE * SIZE].fill(255);
        Ok(SkinClasses { data })
    }
}

fn fake(delay_ms: u64, other: bool) {
    skin_retouch::set_models(None, Some(Arc::new(AllSkin { delay_ms, other })));
}

fn frames(f: u32) -> effectcraft_raster::Image {
    let mut img = effectcraft_raster::Image::new(W, H);
    for y in 0..H {
        for x in 0..W {
            let v = texture(x as f64 + 0.5 + f as f64, y as f64 + 0.5, 5);
            img.set(x, y, [0.8 * v + 0.1, 0.6 * v + 0.1, 0.5 * v + 0.1, 1.0]);
        }
    }
    img
}

/// The synthetic clip with a Skin Retouch: (session, clip, effect uid).
fn clip_with_skin() -> (Session, LayerId, Uid) {
    let (mut s, clip, solid) = setup(frames);
    s.execute("edit.clear", json!({"layers": [solid.0]})).unwrap();
    s.execute("layer.select", json!({"layers": [clip.0]})).unwrap();
    let r = s.execute("effect.apply", json!({"effect": skin_retouch::ID})).unwrap();
    (s, clip, r["effects"][0].as_u64().unwrap())
}

fn status(s: &mut Session, clip: LayerId, fx: Uid) -> Value {
    s.execute_checked("skin.status", json!({"layer": clip.0, "effect": fx})).unwrap()
}

fn param(s: &Session, clip: LayerId, fx: Uid, id: &str) -> String {
    match s.active_comp().unwrap().layer(clip).unwrap().props.find_group(fx).unwrap().get(id).map(|p| &p.value) {
        Some(KV::Str(t)) => t.clone(),
        other => panic!("{id}: {other:?}"),
    }
}

fn wait_done(s: &mut Session) {
    let t0 = std::time::Instant::now();
    while s.skin.job.is_some() {
        assert!(t0.elapsed().as_secs() < 120, "the analysis never ended: {:?}", s.skin_progress());
        std::thread::sleep(std::time::Duration::from_millis(5));
        s.poll_skin(false);
    }
}

fn toast(s: &Session, part: &str) -> bool {
    s.events.iter().any(|e| matches!(e, crate::Event::Toast { message, .. } if message.contains(part)))
}

/// Spot `s` with a fit that heals it at its tracked place in every frame of `frames` it is placed
/// in: a round shape of radius `r` (as the fit grows a mark's), a black mark on grey.
fn healed(s: HealSpot, r: f32, frames: usize) -> HealSpot {
    let half = (1.6 * r + 11.0).ceil() as usize;
    let side = 2 * half + 1;
    let shape = (0..side * side).map(|i| ((i % side) as f32 - half as f32).hypot((i / side) as f32 - half as f32) <= r + 2.0).collect();
    let places: Vec<Option<[f32; 7]>> = (0..frames).map(|i| s.at(i).map(|p| [p[0], p[1], 1.0, 0.0, 0.0, 1.0, p[3]])).collect();
    HealSpot { fit: SpotFit::healed(half, shape, [2.0 * r + 5.0, 0.0], [0.0, 128.0, 128.0], &places), ..s }
}

#[test]
fn skin_analysis_is_no_undo_step_and_follows_its_input() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let (mut s, clip, fx) = clip_with_skin();
    let cid = s.active_comp_id().unwrap();
    assert!(s.skin.pending.contains(&(cid, clip, fx)), "applying queues an analysis");
    let st = status(&mut s, clip, fx);
    assert_eq!((st["analyzed"].as_bool(), st["pending"].as_bool()), (Some(false), Some(true)), "{st}");
    let r = s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    assert_eq!(r["frames"], 25, "{r}");
    let st = &r["status"];
    assert_eq!((st["analyzed"].as_bool(), st["pending"].as_bool(), st["spots"].as_u64()), (Some(true), Some(false), Some(0)), "{st}");
    assert_eq!((st["frames"].as_u64(), st["size"].clone()), (Some(25), json!([W, H])), "the layer's full size, every frame");
    assert!(s.skin.job.is_none() && s.skin.pending.is_empty());
    assert!(!param(&s, clip, fx, SPOTS_KEY).is_empty());
    assert!(toast(&s, "no blemishes found"), "{:?}", s.events);
    // No undo step: the history holds the user's edits only (the project is modified all the
    // same). An undo takes the effect away, a redo brings it back as it was left: analysed.
    assert_eq!(s.history.undo.last().map(|(l, _)| l.as_str()), Some("Apply Skin Retouch"));
    assert!(s.is_dirty());
    assert!(s.undo());
    assert!(s.redo());
    assert!(!param(&s, clip, fx, SPOTS).is_empty() && !param(&s, clip, fx, SPOTS_KEY).is_empty());
    idle(&mut s);
    what_clears_the_analysis(&mut s, clip, fx);

    // Other models clear it and queue it; the same models again do not bring it back.
    fake(0, true);
    s.poll_skin(false);
    let st = status(&mut s, clip, fx);
    assert_eq!((st["analyzed"].as_bool(), st["pending"].as_bool()), (Some(false), Some(true)), "{st}");
    // Without models nothing is judged (they load after start-up) and nothing starts.
    skin_retouch::set_models(None, None);
    s.execute_checked("prop.set", json!({"layer": clip.0, "path": "effects/#1/strength", "value": 30})).unwrap();
    assert!(!s.poll_skin(true) && s.skin.job.is_none(), "no analysis without models");
    assert_eq!(status(&mut s, clip, fx)["pending"], true, "still queued");
    // Frontends start queued analyses in the background once the models are there.
    fake(0, false);
    assert!(s.poll_skin(true));
    assert!(s.skin.job.is_some());
    let t0 = std::time::Instant::now();
    while s.skin.job.is_some() {
        assert!(t0.elapsed().as_secs() < 120);
        if let Some(p) = s.skin_progress() {
            let b = p.banner();
            assert!(b.starts_with("Looking at the faces (step 1 of 5)") || b == "Finding blemishes (step 2 of 5)...", "{b}");
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
        s.poll_skin(true);
    }
    assert_eq!(status(&mut s, clip, fx)["analyzed"], true);
    // An analysis saved with the project is kept while the models stay those it was made with.
    let back = effectcraft_project::Project::from_json(&s.project.to_json()).unwrap();
    let saved = back.comp(cid).unwrap().layer(clip).unwrap().props.find_group(fx).unwrap().clone();
    assert_eq!(&saved, s.active_comp().unwrap().layer(clip).unwrap().props.find_group(fx).unwrap());
}

/// Its own settings and effects below it are not part of what it was made from; footage-side
/// changes (a mask, an effect above it) are. Leaves the analysis in place and nothing queued.
fn what_clears_the_analysis(s: &mut Session, clip: LayerId, fx: Uid) {
    // Its own settings are not part of what it was made from.
    for (id, v) in [("strength", 20.0), ("blemishes", 0.0), ("blemishes", 60.0)] {
        s.execute_checked("prop.set", json!({"layer": clip.0, "path": format!("effects/#1/{id}"), "value": v})).unwrap();
        let st = status(s, clip, fx);
        assert_eq!((st["analyzed"].as_bool(), st["pending"].as_bool()), (Some(true), Some(false)), "{id}: {st}");
    }
    // Nor is an effect below it.
    s.execute_checked("effect.apply", json!({"layers": [clip.0], "effect": "ec.blur.gaussian"})).unwrap();
    assert_eq!(status(s, clip, fx)["analyzed"], true);
    s.execute_checked("edit.undo", json!({})).unwrap();
    // A mask is: drawing one clears the analysis and queues it, undo brings it back.
    s.execute_checked("mask.new", json!({"layer": clip.0, "vertices": [[10, 10], [200, 10], [200, 150]]})).unwrap();
    let st = status(s, clip, fx);
    assert_eq!((st["analyzed"].as_bool(), st["pending"].as_bool()), (Some(false), Some(true)), "{st}");
    s.execute_checked("edit.undo", json!({})).unwrap();
    assert_eq!(status(s, clip, fx)["analyzed"], true);
    // So is an effect above it.
    let blur = s.execute_checked("effect.apply", json!({"layers": [clip.0], "effect": "ec.blur.gaussian"})).unwrap()["effects"][0].as_u64().unwrap();
    s.execute_checked("effect.reorder", json!({"layer": clip.0, "effect": blur, "index": 1})).unwrap();
    assert_eq!(status(s, clip, fx)["analyzed"], false);
    s.execute_checked("edit.undo", json!({})).unwrap();
    s.execute_checked("edit.undo", json!({})).unwrap();
    assert_eq!(status(s, clip, fx)["analyzed"], true);
    s.skin.pending.clear();
}

#[test]
fn skin_analysis_needs_its_models() {
    let _slot = hold_skin_slot();
    let (mut s, clip, fx) = clip_with_skin();
    let e = s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap_err().to_string();
    assert!(e.contains(crate::models::SKIN_NEEDS_MODELS), "{e}");
    let st = status(&mut s, clip, fx);
    assert_eq!((st["analyzed"].as_bool(), st["pending"].as_bool()), (Some(false), Some(true)), "still queued: {st}");
    assert_eq!(st["notice"], crate::models::SKIN_NEEDS_MODELS);
    assert!(s.execute("skin.cancel", json!({})).is_err(), "nothing to cancel");
    // Not a Skin Retouch, an adjustment layer, an absurdly long layer: refused.
    s.execute_checked("effect.apply", json!({"layers": [clip.0], "effect": "ec.blur.gaussian"})).unwrap();
    assert!(s.execute("skin.analyze", json!({"layer": clip.0, "effect": 2})).is_err());
    fake(0, false);
    s.execute_checked("comp.new", json!({"name": "Long", "width": 64, "height": 64, "frameRate": 120, "duration": 2000})).unwrap();
    let long = s.execute_checked("layer.newSolid", json!({"color": "#c09080", "width": 64, "height": 64})).unwrap()["layer"].as_u64().unwrap();
    s.execute_checked("effect.apply", json!({"layers": [long], "effect": skin_retouch::ID})).unwrap();
    let e = s.execute_checked("skin.analyze", json!({"layer": long, "wait": true})).unwrap_err().to_string();
    assert!(e.contains(&crate::skin_spots::MAX_FRAMES.to_string()), "{e}");
    let adj = s.execute_checked("layer.newAdjustment", json!({})).unwrap()["layer"].as_u64().unwrap();
    s.execute_checked("effect.apply", json!({"layers": [adj], "effect": skin_retouch::ID})).unwrap();
    let e = s.execute_checked("skin.analyze", json!({"layer": adj, "wait": true})).unwrap_err().to_string();
    assert!(e.contains("adjustment"), "{e}");
}

#[test]
fn skin_analysis_cancels_and_stops_for_a_removed_effect() {
    let _slot = hold_skin_slot();
    fake(60, false);
    let (mut s, clip, fx) = clip_with_skin();
    let fx2 = s.execute_checked("effect.apply", json!({"layers": [clip.0], "effect": skin_retouch::ID})).unwrap()["effects"][0].as_u64().unwrap();
    let r = s.execute_checked("skin.analyze", json!({"layer": clip.0, "effect": fx})).unwrap();
    assert_eq!(r["running"], true, "{r}");
    assert!(s.execute("skin.analyze", json!({"layer": clip.0, "effect": fx2})).is_err(), "one analysis at a time");
    assert_eq!(s.execute_checked("skin.analyze", json!({"layer": clip.0, "effect": fx})).unwrap()["running"], true, "asking again for the same one is fine");
    let jobs = s.execute_checked("jobs.list", json!({})).unwrap().to_string();
    assert!(jobs.contains("Skin Retouch analysis"), "the Progress panel lists it: {jobs}");
    let t = std::time::Instant::now();
    assert_eq!(s.execute_checked("skin.cancel", json!({})).unwrap()["stopped"], true);
    wait_done(&mut s);
    assert!(t.elapsed().as_secs_f64() < 1.0, "a cancel ends the worker within a second: {:?}", t.elapsed());
    assert!(toast(&s, "Skin Retouch analysis cancelled"));
    assert_eq!(status(&mut s, clip, fx)["analyzed"], false, "nothing is written");
    // Removing the effect being analysed stops the analysis.
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "effect": fx2})).unwrap();
    s.execute_checked("effect.remove", json!({"layer": clip.0, "effect": fx2})).unwrap();
    wait_done(&mut s);
    assert!(toast(&s, "the effect was removed"), "{:?}", s.events);
    // A worker that panics would end as an error too (`run_guarded`): the session is usable.
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "effect": fx})).unwrap();
    wait_done(&mut s);
    assert_eq!(status(&mut s, clip, fx)["analyzed"], true);
}

/// Comp frame `k` heals frame `k`'s spots, for a layer whose start and In point are moved and for
/// a stretched one: a black dot drawn above the Skin Retouch is healed only where its spot is placed.
#[test]
fn spots_are_healed_at_the_comp_frame_they_were_analysed_at() {
    let _slot = hold_skin_slot();
    fake(0, false);
    for (start, inp, stretch) in [(0.3, 0.5, 100.0), (0.0, 0.0, 200.0), (-0.4, 0.2, 50.0)] {
        let mut s = Session::default();
        s.execute_checked("comp.new", json!({"name": "Dot", "width": 96, "height": 96, "frameRate": 30, "duration": 2})).unwrap();
        let l = LayerId(s.execute_checked("layer.newSolid", json!({"color": "#808080", "width": 96, "height": 96})).unwrap()["layer"].as_u64().unwrap());
        s.execute_checked("effect.apply", json!({"layers": [l.0], "effect": "ec.generate.circle"})).unwrap();
        for (path, v) in [("center", json!([48, 48])), ("radius", json!(3)), ("color", json!([0, 0, 0, 1])), ("blendingMode", json!(1))] {
            s.execute_checked("prop.set", json!({"layer": l.0, "path": format!("effects/#1/{path}"), "value": v})).unwrap();
        }
        let fx = s.execute_checked("effect.apply", json!({"layers": [l.0], "effect": skin_retouch::ID})).unwrap()["effects"][0].as_u64().unwrap();
        s.execute_checked("prop.set", json!({"layer": l.0, "path": "effects/#2/strength", "value": 0})).unwrap();
        let cid = s.active_comp_id().unwrap();
        s.edit("timing", None, |p, _| {
            let layer = p.comp_mut(cid).unwrap().layer_mut(l).unwrap();
            layer.start_time = Tick::from_seconds_f64(start);
            layer.in_point = Tick::from_seconds_f64(inp);
            layer.out_point = Tick::from_seconds_f64(1.6);
            layer.stretch = stretch;
            Ok(())
        })
        .unwrap();
        let comp = s.active_comp().unwrap().clone();
        let layer = comp.layer(l).unwrap().clone();
        let (times, t0, step) = crate::skin_spots::frame_timing(&comp, &layer).unwrap();
        let k = 7;
        let mut places = vec![None; times.len()];
        places[k] = Some([48.0, 48.0, 7.0, 1.0]);
        let spot = healed(HealSpot::from_dense(0, &places), 4.0, times.len());
        let tracks = HealTracks { faces: Default::default(), start: t0, frame_duration: step, size: [96, 96], frames: times.len(), spots: vec![spot] };
        let key = crate::skin_spots::spots_key(&s.project, cid, &layer, fx).unwrap();
        s.edit("tracks", None, |p, _| {
            let g = p.comp_mut(cid).unwrap().layer_mut(l).unwrap().props.find_group_mut(fx).unwrap();
            g.get_mut(SPOTS).unwrap().value = KV::Str(tracks.encode());
            g.get_mut(SPOTS_KEY).unwrap().value = KV::Str(key);
            Ok(())
        })
        .unwrap();
        assert_eq!(status(&mut s, l, fx)["analyzed"], true, "written tracks are kept");
        let centre = |f: usize| s.render(cid, times[f], RenderOpts::default()).get(48, 48)[0];
        let (before, at, after) = (centre(k - 1), centre(k), centre(k + 1));
        assert!(before < 0.1 && after < 0.1, "start {start} stretch {stretch}: the dot is there on the other frames ({before}, {after})");
        assert!(at > 0.3, "start {start} stretch {stretch}: the dot is healed on frame {k} ({at})");
    }
}

#[test]
fn spots_found_on_a_grown_buffer_heal_the_same_layer_pixel() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let mut s = Session::default();
    s.execute_checked("comp.new", json!({"name": "Dot", "width": 96, "height": 96, "frameRate": 30, "duration": 1})).unwrap();
    let l = LayerId(s.execute_checked("layer.newSolid", json!({"color": "#808080", "width": 96, "height": 96})).unwrap()["layer"].as_u64().unwrap());
    s.execute_checked("effect.apply", json!({"layers": [l.0], "effect": "ec.generate.circle"})).unwrap();
    for (path, v) in [("center", json!([40, 52])), ("radius", json!(3)), ("color", json!([0, 0, 0, 1])), ("blendingMode", json!(1))] {
        s.execute_checked("prop.set", json!({"layer": l.0, "path": format!("effects/#1/{path}"), "value": v})).unwrap();
    }
    // Channel Blur grows the buffer by its reach on every side, whatever the layer's bounds.
    s.execute_checked("effect.apply", json!({"layers": [l.0], "effect": "ec.blur.channel"})).unwrap();
    for c in ["redBlurriness", "greenBlurriness", "blueBlurriness"] {
        s.execute_checked("prop.set", json!({"layer": l.0, "path": format!("effects/#2/{c}"), "value": 2})).unwrap();
    }
    let fx = s.execute_checked("effect.apply", json!({"layers": [l.0], "effect": skin_retouch::ID})).unwrap()["effects"][0].as_u64().unwrap();
    s.execute_checked("prop.set", json!({"layer": l.0, "path": "effects/#3/strength", "value": 0})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let comp = s.active_comp().unwrap().clone();
    let layer = comp.layer(l).unwrap().clone();
    let (times, t0, step) = crate::skin_spots::frame_timing(&comp, &layer).unwrap();
    // What the job's tracker sees: the input buffer, and the dot in its pixels.
    let r = effectcraft_render::Renderer::new(&s.project, &*s.footage, RenderOpts::default());
    let ctx = effectcraft_render::EvalCtx::new(&s.project, cid, &comp, times[0]);
    let (img, off) = crate::camera_track::input_frame(&r, &ctx, &layer, 2).unwrap();
    assert!(off[0] >= 1.0 && off[1] >= 1.0 && img.width > 96, "the buffer is grown: {off:?} {}", img.width);
    let mut places = vec![None; times.len()];
    places[0] = Some([(40.0 + off[0]) as f32, (52.0 + off[1]) as f32, 7.0, 1.0]);
    let spot = healed(HealSpot::from_dense(0, &places), 4.0, times.len());
    let seen = HealTracks { faces: Default::default(), start: t0, frame_duration: step, size: [img.width, img.height], frames: times.len(), spots: vec![spot] };
    let tracks = crate::skin_spots::to_layer(seen, &vec![off; times.len()], [96.0, 96.0]);
    assert_eq!(tracks.size, [96, 96]);
    let p = tracks.at(0)[0];
    assert!((p.x - 40.0).abs() < 0.2 && (p.y - 52.0).abs() < 0.2, "{p:?}");
    // The fit's exact place moves with the tracker's; its 2×2 does not.
    let f = tracks.fit_at(0, 0).unwrap();
    assert!((f[0] - 40.0).abs() < 0.2 && (f[1] - 52.0).abs() < 0.2 && f[2..6] == [1.0, 0.0, 0.0, 1.0], "{f:?}");
    let key = crate::skin_spots::spots_key(&s.project, cid, &layer, fx).unwrap();
    s.edit("tracks", None, |p, _| {
        let g = p.comp_mut(cid).unwrap().layer_mut(l).unwrap().props.find_group_mut(fx).unwrap();
        g.get_mut(SPOTS).unwrap().value = KV::Str(tracks.encode());
        g.get_mut(SPOTS_KEY).unwrap().value = KV::Str(key);
        Ok(())
    })
    .unwrap();
    let out = s.render(cid, times[0], RenderOpts::default());
    assert!(out.get(40, 52)[0] > 0.3, "the dot is healed where it is ({:?})", out.get(40, 52));
    let none = s.render(cid, times[1], RenderOpts::default());
    assert!(none.get(40, 52)[0] < 0.25, "and only on its frame ({:?})", none.get(40, 52));
}

#[test]
fn an_opened_project_analysed_with_other_models_is_cleared_by_the_poll() {
    let _slot = hold_skin_slot();
    // Analysed with other models, then saved.
    fake(0, true);
    let (mut s1, c1, f1) = clip_with_skin();
    s1.execute_checked("skin.analyze", json!({"layer": c1.0, "wait": true})).unwrap();
    assert_eq!(status(&mut s1, c1, f1)["analyzed"], true);
    let saved = (*s1.project).clone();
    // A session that has already seen this run's models opens it.
    fake(0, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    s.poll_skin(false);
    assert_eq!((c1, f1), (clip, fx));
    s.replace_project(saved, None);
    assert!(!param(&s, clip, fx, SPOTS).is_empty(), "opened as saved");
    s.poll_skin(false);
    let st = status(&mut s, clip, fx);
    assert_eq!((st["analyzed"].as_bool(), st["pending"].as_bool()), (Some(false), Some(true)), "{st}");
    assert_eq!(s.history.undo.last().map(|(l, _)| l.as_str()), Some("Skin Retouch: Other Models"));
}

fn spots(s: &mut Session, clip: LayerId, fx: Uid) -> Vec<Value> {
    s.execute_checked("skin.spots", json!({"layer": clip.0, "effect": fx})).unwrap()["spots"].as_array().unwrap().clone()
}

/// Every job (and every follow-up it queues) done.
fn wait_all(s: &mut Session) {
    let t0 = std::time::Instant::now();
    while s.skin.job.is_some() || !s.skin.retrack.is_empty() {
        assert!(t0.elapsed().as_secs() < 120, "the analysis never ended: {:?}", s.skin_progress());
        std::thread::sleep(std::time::Duration::from_millis(5));
        s.poll_skin(false);
    }
}

fn last_step(s: &Session) -> Option<&str> {
    s.history.undo.last().map(|(l, _)| l.as_str())
}

#[test]
fn spots_made_by_hand_are_added_switched_and_removed_in_undo_steps() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    assert!(s.skin.kept.is_some(), "pass 1 is kept for following new spots");
    // A spot by its face place; the kept pass 1 follows it alone.
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "effect": fx, "u": 500, "v": 400, "wait": true})).unwrap();
    assert_eq!((r["index"].as_u64(), r["started"].as_bool()), (Some(0), Some(true)), "{r}");
    assert!(toast(&s, "followed your spot"), "a track-only job: {:?}", s.events);
    // It is fitted too: with no frame that shows it squarely (no mesh) there is no mark to heal.
    assert!(toast(&s, "0 to heal, 1 left alone"), "{:?}", s.events);
    let st = &r["status"];
    assert_eq!((st["manual"].as_u64(), st["untracked"].as_u64(), st["spots"].as_u64()), (Some(1), Some(0), Some(1)), "{st}");
    assert_eq!((st["healed"].as_u64(), st["leftAlone"].as_u64()), (Some(0), Some(1)), "{st}");
    // The add is one undo step (its tracks are none): one undo takes the spot, one redo brings it
    // back followed.
    assert_eq!(last_step(&s), Some("Add Blemish"));
    let steps = s.history.undo.len();
    assert!(s.undo());
    assert_eq!(last_step(&s), Some("Apply Skin Retouch"), "the analysis is no step");
    let st = status(&mut s, clip, fx);
    assert_eq!((st["manual"].as_u64(), st["spots"].as_u64()), (Some(0), Some(0)), "{st}");
    assert!(s.redo());
    assert_eq!(s.history.undo.len(), steps);
    let l = spots(&mut s, clip, fx);
    assert_eq!(l.len(), 1);
    assert_eq!((l[0]["kind"].as_str(), l[0]["enabled"].as_bool(), l[0]["tracked"].as_bool()), (Some("manual"), Some(true), Some(true)), "{l:?}");
    assert!(l[0]["place"].is_null() && l[0]["track"].is_null(), "the fake networks see no mesh: never placed");
    assert_eq!((l[0]["healed"].as_bool(), l[0]["left"].as_str()), (Some(false), Some("no_mark")), "{l:?}");
    let r = f64::from(UvMap::canonical().unwrap().manual_r());
    assert_eq!((l[0]["uv"][0].as_f64(), l[0]["uv"][1].as_f64()), (Some(500.0), Some(400.0)));
    assert!((l[0]["uv"][2].as_f64().unwrap() - r).abs() <= 1.0 / 16.0, "the default radius: {l:?}");

    // The same mark twice is refused; another is added.
    let e = s.execute("skin.spot.add", json!({"layer": clip.0, "u": 501, "v": 400})).unwrap_err().to_string();
    assert!(e.contains("already (index 0)"), "{e}");
    s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 600, "v": 410, "r": 5, "wait": true})).unwrap();
    assert_eq!(spots(&mut s, clip, fx).len(), 2);
    switch_and_remove(&mut s, clip, fx);
    bad_requests_and_the_cap(&mut s, clip, fx);
}

/// With two hand-made spots in place.
fn switch_and_remove(s: &mut Session, clip: LayerId, fx: Uid) {
    // Switching: one step, no job.
    let steps = s.history.undo.len();
    s.execute_checked("skin.spot.set", json!({"layer": clip.0, "index": 1, "enabled": false})).unwrap();
    assert!(s.skin.job.is_none() && s.skin.retrack.is_empty());
    assert_eq!((s.history.undo.len(), last_step(s)), (steps + 1, Some("Switch Blemish Off")));
    assert_eq!(spots(s, clip, fx)[1]["enabled"], false);
    assert_eq!(status(s, clip, fx)["switchedOff"], 1);
    assert!(s.undo());
    assert_eq!(spots(s, clip, fx)[1]["enabled"], true);
    assert!(s.redo());
    assert_eq!(spots(s, clip, fx)[1]["enabled"], false);

    // Removing: the other spot moves up, and the removed one's tracks go in the same step.
    assert_eq!(status(s, clip, fx)["spots"], 2);
    s.execute_checked("skin.spot.remove", json!({"layer": clip.0, "index": 0})).unwrap();
    assert_eq!(last_step(s), Some("Remove Blemish"));
    let l = spots(s, clip, fx);
    assert_eq!((l.len(), l[0]["uv"][0].as_f64(), l[0]["enabled"].as_bool()), (1, Some(600.0), Some(false)), "{l:?}");
    let st = status(s, clip, fx);
    assert_eq!((st["spots"].as_u64(), st["untracked"].as_u64()), (Some(1), Some(0)), "{st}");
    assert!(s.undo());
    assert_eq!(spots(s, clip, fx).len(), 2);
    assert_eq!(status(s, clip, fx)["untracked"], 0, "undo brings its tracks back");
    assert!(s.redo());
    assert_eq!(spots(s, clip, fx).len(), 1);
}

/// With one hand-made spot (switched off) in place.
fn bad_requests_and_the_cap(s: &mut Session, clip: LayerId, fx: Uid) {
    // Bad requests change nothing.
    let steps = s.history.undo.len();
    for (cmd, p, part) in [
        ("skin.spot.set", json!({"layer": clip.0, "index": 7, "enabled": true}), "no spot 7"),
        ("skin.spot.set", json!({"layer": clip.0, "index": 0}), "enabled"),
        ("skin.spot.set", json!({"layer": clip.0, "index": -1, "enabled": true}), "index"),
        ("skin.spot.remove", json!({"layer": clip.0, "index": 3}), "no spot 3"),
        ("skin.spot.remove", json!({"layer": clip.0}), "index"),
        ("skin.spot.add", json!({"layer": clip.0, "u": 500}), "go together"),
        ("skin.spot.add", json!({"layer": clip.0, "u": -5, "v": 400}), "not a place"),
        ("skin.spot.add", json!({"layer": clip.0, "u": 5, "v": 400, "r": "big"}), "r must be"),
        ("skin.spot.add", json!({"layer": clip.0}), "required"),
        ("skin.spot.add", json!({"layer": clip.0, "x": "here", "y": 3}), "required"),
        ("skin.spot.add", json!({"layer": clip.0, "x": 3, "y": 3, "time": "now"}), "time"),
    ] {
        let e = s.execute(cmd, p.clone()).unwrap_err().to_string();
        assert!(e.contains(part), "{cmd} {p}: {e}");
    }
    assert_eq!(s.history.undo.len(), steps);
    // At most MAX_MANUAL.
    for k in 1..spots::MAX_MANUAL {
        s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 20 * (k % 40) + 50, "v": 100 + 30 * (k / 40)})).unwrap();
    }
    wait_all(s);
    let e = s.execute("skin.spot.add", json!({"layer": clip.0, "u": 900, "v": 900})).unwrap_err().to_string();
    assert!(e.contains("remove one first"), "{e}");
    // The choices survive a re-analysis, which follows them all.
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    let st = status(s, clip, fx);
    assert_eq!((st["manual"].as_u64(), st["untracked"].as_u64(), st["switchedOff"].as_u64()), (Some(40), Some(0), Some(1)), "{st}");
}

#[test]
fn a_spot_needs_the_models_and_a_face_mesh_on_its_frame() {
    let _slot = hold_skin_slot();
    skin_retouch::set_models(None, None);
    let (mut s, clip, fx) = clip_with_skin();
    let e = s.execute("skin.spot.add", json!({"layer": clip.0, "x": 40, "y": 30})).unwrap_err().to_string();
    assert!(e.contains(crate::models::SKIN_NEEDS_MODELS), "{e}");
    // By its face place it is kept, and waits for the models with the instance.
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400})).unwrap();
    assert_eq!((r["started"].as_bool(), r["queued"].as_bool()), (Some(false), Some(true)), "{r}");
    assert_eq!(status(&mut s, clip, fx)["manual"], 1);
    // Clicking there again says what to do with a spot that has no circle yet.
    let e = s.execute("skin.spot.add", json!({"layer": clip.0, "u": 501, "v": 400})).unwrap_err().to_string();
    assert!(e.contains("(index 0), not followed yet: Analyze") && e.contains("skin.spot.remove"), "{e}");
    // Waiting for it refuses at once, adding nothing: it could not be followed.
    let steps = s.history.undo.len();
    let e = s.execute("skin.spot.add", json!({"layer": clip.0, "u": 700, "v": 400, "wait": true})).unwrap_err().to_string();
    assert!(e.contains(crate::models::SKIN_NEEDS_MODELS), "{e}");
    assert_eq!(s.history.undo.len(), steps);
    // The fake segmenter finds a face but no mesh: the click has no place on the face surface.
    fake(0, false);
    let steps = s.history.undo.len();
    let e = s.execute("skin.spot.add", json!({"layer": clip.0, "x": 40, "y": 30, "time": 0.2})).unwrap_err().to_string();
    assert!(e.contains("mesh"), "{e}");
    let e = s.execute("skin.spot.add", json!({"layer": clip.0, "x": 40, "y": 30, "radius": -2})).unwrap_err().to_string();
    assert!(e.contains("radius"), "{e}");
    assert_eq!(s.history.undo.len(), steps);
    // Not on a Skin Retouch.
    s.execute_checked("effect.apply", json!({"layers": [clip.0], "effect": "ec.blur.gaussian"})).unwrap();
    assert!(s.execute("skin.spots", json!({"layer": clip.0, "effect": 2})).is_err());
    assert!(s.execute("skin.spot.add", json!({"layer": clip.0, "effect": 2, "u": 1, "v": 1})).is_err());
}

#[test]
fn clicks_during_a_running_job_are_followed_after_it() {
    let _slot = hold_skin_slot();
    fake(30, false);
    let (mut s, clip, fx) = clip_with_skin();
    // Before any analysis, with the models: the click starts a full one.
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400})).unwrap();
    assert_eq!(r["started"], true, "{r}");
    assert!(!s.skin_progress().unwrap().track_only);
    // Clicks while it runs are queued behind it, not lost.
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 600, "v": 400})).unwrap();
    assert_eq!((r["started"].as_bool(), r["queued"].as_bool(), r["running"].as_bool()), (Some(false), Some(true), Some(true)), "{r}");
    s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 700, "v": 400})).unwrap();
    assert_eq!(s.skin.retrack, vec![(s.active_comp_id().unwrap(), clip, fx)], "queued once");
    assert_eq!(status(&mut s, clip, fx)["queued"], true);
    while s.is_skin_analyzing() {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    // The follow-up starts by itself (headless too: on a status query) and follows the new spots only.
    let st = status(&mut s, clip, fx);
    assert!(toast(&s, "analysed 25 frame(s)"), "{:?}", s.events);
    assert_eq!(st["untracked"], 2, "{st}");
    let p = s.skin_progress().expect("the follow-up runs");
    let b = p.banner();
    assert!(p.track_only && (b.starts_with("Looking at the faces for your spots") || b.starts_with("Following your spots")), "{p:?}");
    wait_all(&mut s);
    assert!(toast(&s, "followed your spot"), "{:?}", s.events);
    assert_eq!(status(&mut s, clip, fx)["untracked"], 0);
    // Cancelling drops the queued follow-up of its instance.
    s.execute_checked("skin.analyze", json!({"layer": clip.0})).unwrap();
    s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 800, "v": 400})).unwrap();
    s.execute_checked("skin.cancel", json!({})).unwrap();
    wait_all(&mut s);
    assert_eq!(status(&mut s, clip, fx)["untracked"], 1);
    // An edit to its frames drops the kept pass 1: the next click needs a full analysis.
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    assert!(s.skin.kept.is_some());
    s.execute_checked("mask.new", json!({"layer": clip.0, "vertices": [[10, 10], [200, 10], [200, 150]]})).unwrap();
    assert!(s.skin.kept.is_none());
    s.skin.pending.clear();
    s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 900, "v": 400})).unwrap();
    assert!(!s.skin_progress().unwrap().track_only);
    wait_all(&mut s);
    assert_eq!(status(&mut s, clip, fx)["untracked"], 0);
}

/// Polls as a frontend does for a while: nothing may start or be queued.
fn idle(s: &mut Session) {
    for _ in 0..20 {
        s.poll_skin(true);
        assert!(s.skin.job.is_none() && s.skin.retrack.is_empty(), "work started by itself: {:?}", s.skin_progress());
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// Toasts of written analyses so far (each job that wrote its result says one).
fn written(s: &Session) -> usize {
    s.events
        .iter()
        .filter(|e| matches!(e, crate::Event::Toast { message, .. } if message.starts_with("Skin Retouch: analysed") || message.starts_with("Skin Retouch: followed")))
        .count()
}

/// Undo, redo and history jumps add no step and lose no following: a state recorded while its
/// spot was still being followed (an edit came in meanwhile) gets the tracks of the state left.
#[test]
fn history_moves_keep_spots_followed_and_add_no_step() {
    let _slot = hold_skin_slot();
    fake(30, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    // Following needs a full analysis: slow enough for an edit to come in meanwhile.
    s.skin.kept = None;
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400})).unwrap();
    assert_eq!(r["started"], true, "{r}");
    s.execute_checked("prop.set", json!({"layer": clip.0, "path": "effects/#1/strength", "value": 30})).unwrap();
    let set = last_step(&s).unwrap().to_string();
    wait_all(&mut s);
    assert_eq!(last_step(&s), Some(set.as_str()), "the job's result is no step");
    let steps = s.history.undo.len();
    // The state before the edit was recorded with the spot unfollowed.
    assert!(s.undo());
    idle(&mut s);
    assert_eq!((s.history.undo.len(), s.history.redo.len(), last_step(&s)), (steps - 1, 1, Some("Add Blemish")));
    let st = status(&mut s, clip, fx);
    assert_eq!((st["manual"].as_u64(), st["untracked"].as_u64(), st["queued"].as_bool()), (Some(1), Some(0), Some(false)), "{st}");
    let before_edit = s.current_state_id();
    assert!(s.redo());
    idle(&mut s);
    assert_eq!((s.history.undo.len(), s.history.redo.len()), (steps, 0));
    assert_eq!(status(&mut s, clip, fx)["untracked"], 0);
    // A jump back there finds the state as the undo left it.
    assert!(s.goto_history(&before_edit));
    idle(&mut s);
    assert_eq!((s.history.undo.len(), s.history.redo.len()), (steps - 1, 1));
    assert_eq!(status(&mut s, clip, fx)["untracked"], 0);
}

/// A job whose add is undone runs on and, ending where its spot is gone, writes nothing: the
/// state is the one the undo showed (a saved one stays unmodified). A redo shows the spot with no
/// tracks to take over, so it is followed then, by itself and in no step. Two adds are two steps.
#[test]
fn a_job_whose_add_was_undone_writes_nothing_and_a_redo_is_followed() {
    let _slot = hold_skin_slot();
    fake(30, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    s.skin.kept = None;
    let analysis = param(&s, clip, fx, SPOTS);
    let steps = s.history.undo.len();
    let was = s.project.clone();
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400})).unwrap();
    assert_eq!(r["started"], true, "{r}");
    assert!(s.skin_progress().unwrap().track_only, "the analysis it has stays: only the spot is followed");
    assert!(s.undo());
    assert!(!s.skin_progress().unwrap().cancelled, "it runs on");
    wait_all(&mut s);
    assert!(!toast(&s, "cancelled"), "{:?}", s.events);
    assert_eq!(param(&s, clip, fx, SPOTS), analysis, "nothing is written");
    assert!(Arc::ptr_eq(&s.project, &was), "the very state the undo showed");
    assert!(s.skin.pending.is_empty() && s.skin.retrack.is_empty(), "nothing is queued");
    assert_eq!((s.history.undo.len(), s.history.redo.len()), (steps, 1));
    idle(&mut s);
    assert!(s.redo());
    wait_all(&mut s);
    assert!(toast(&s, "followed your spot"), "the kept pass 1 follows it: {:?}", s.events);
    let st = status(&mut s, clip, fx);
    assert_eq!((st["manual"].as_u64(), st["untracked"].as_u64(), st["analyzed"].as_bool()), (Some(1), Some(0), Some(true)), "{st}");
    assert_eq!((s.history.undo.len(), s.history.redo.len()), (steps + 1, 0), "no step for the tracks");
    idle(&mut s);
    // Two adds that are waited for: a step each.
    let steps = s.history.undo.len();
    for u in [600, 700] {
        s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": u, "v": 400, "wait": true})).unwrap();
    }
    assert_eq!(s.history.undo.len(), steps + 2);
    assert_eq!(status(&mut s, clip, fx)["untracked"], 0);
    assert!(s.undo());
    let st = status(&mut s, clip, fx);
    assert_eq!((st["manual"].as_u64(), st["untracked"].as_u64()), (Some(2), Some(0)), "the first add and its tracks stay: {st}");
}

/// A full analysis started by a click on an instance with no analysis yet survives an undo of an
/// unrelated edit, and its result is no step: the redo is still there.
#[test]
fn an_undo_of_another_edit_keeps_a_full_analysis_that_follows_an_add() {
    let _slot = hold_skin_slot();
    fake(30, false);
    let (mut s, clip, fx) = clip_with_skin();
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400})).unwrap();
    assert_eq!(r["started"], true, "{r}");
    assert!(!s.skin_progress().unwrap().track_only, "a full analysis");
    s.execute_checked("prop.set", json!({"layer": clip.0, "path": "effects/#1/strength", "value": 30})).unwrap();
    let steps = s.history.undo.len();
    assert!(s.undo());
    assert!(s.skin.job.is_some() && !s.skin_progress().unwrap().cancelled, "still running");
    wait_all(&mut s);
    assert!(toast(&s, "analysed 25 frame(s)"), "{:?}", s.events);
    let st = status(&mut s, clip, fx);
    assert_eq!((st["analyzed"].as_bool(), st["manual"].as_u64(), st["untracked"].as_u64()), (Some(true), Some(1), Some(0)), "{st}");
    assert_eq!((s.history.undo.len(), s.history.redo.len(), last_step(&s)), (steps - 1, 1, Some("Add Blemish")), "no step, the redo intact");
    assert!(s.redo());
    idle(&mut s);
    let st = status(&mut s, clip, fx);
    assert_eq!((st["analyzed"].as_bool(), st["untracked"].as_u64()), (Some(true), Some(0)), "the edited state takes the analysis over: {st}");
}

/// An edit cleared the analysis and queued the instance; a click made the full analysis that took
/// it from the queue; the add is undone: the instance is still analysed by itself (here the job
/// runs on), so it is never left unanalysed with nothing queued.
#[test]
fn an_undone_add_does_not_leave_its_instance_unanalysed() {
    let _slot = hold_skin_slot();
    fake(30, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    s.execute_checked("mask.new", json!({"layer": clip.0, "vertices": [[10, 10], [200, 10], [200, 150]]})).unwrap();
    let cid = s.active_comp_id().unwrap();
    assert!(s.skin.pending.contains(&(cid, clip, fx)) && param(&s, clip, fx, SPOTS).is_empty(), "cleared and queued");
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400})).unwrap();
    assert_eq!(r["started"], true, "{r}");
    assert!(!s.skin.pending.contains(&(cid, clip, fx)), "the job took it from the queue");
    assert!(s.undo());
    // Polled as a headless session is (no frontend starts the queue): analysed all the same.
    wait_all(&mut s);
    let st = status(&mut s, clip, fx);
    assert_eq!((st["analyzed"].as_bool(), st["manual"].as_u64(), st["pending"].as_bool()), (Some(true), Some(0), Some(false)), "{st}");
    assert_eq!((last_step(&s), s.history.redo.len()), (Some("New Mask"), 1), "no step for it: the undone add can be redone");
    assert!(s.redo());
    wait_all(&mut s);
    let st = status(&mut s, clip, fx);
    assert_eq!((st["analyzed"].as_bool(), st["manual"].as_u64(), st["untracked"].as_u64()), (Some(true), Some(1), Some(0)), "{st}");
}

/// Spots added in quick succession while the job that follows the first runs: a step each and
/// nothing else in the history, whatever is edited meanwhile. Each undo takes one spot away and
/// leaves the earlier ones followed (the state shown takes the tracks of the one left).
#[test]
fn quick_adds_are_a_step_each_and_stay_followed_through_undo() {
    let _slot = hold_skin_slot();
    fake(30, false);
    for adds in [2usize, 3] {
        let (mut s, clip, fx) = clip_with_skin();
        s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
        // A full job (no kept pass 1): slow enough for the other clicks to come in while it runs.
        s.skin.kept = None;
        let steps = s.history.undo.len();
        for k in 0..adds {
            s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500 + 100 * k, "v": 400})).unwrap();
        }
        assert!(s.is_skin_analyzing(), "the first job still runs");
        wait_all(&mut s);
        assert_eq!(status(&mut s, clip, fx)["untracked"], 0);
        let labels: Vec<&str> = s.history.undo[steps..].iter().map(|(l, _)| l.as_str()).collect();
        assert_eq!(labels, vec!["Add Blemish"; adds], "{adds} adds: a step each");
        for left in (0..adds as u64).rev() {
            assert!(s.undo());
            let st = status(&mut s, clip, fx);
            assert_eq!((st["manual"].as_u64(), st["untracked"].as_u64()), (Some(left), Some(0)), "{left} left: {st}");
            idle(&mut s);
        }
        // And back: every spot followed again, with no job.
        for _ in 0..adds {
            assert!(s.redo());
        }
        let st = status(&mut s, clip, fx);
        assert_eq!((st["manual"].as_u64(), st["untracked"].as_u64()), (Some(adds as u64), Some(0)), "{st}");
        idle(&mut s);
    }
    // An unrelated edit after the second add changes nothing about that.
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    s.skin.kept = None;
    let steps = s.history.undo.len();
    for u in [500, 600] {
        s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": u, "v": 400})).unwrap();
    }
    s.execute_checked("prop.set", json!({"layer": clip.0, "path": "effects/#1/strength", "value": 30})).unwrap();
    let set = last_step(&s).unwrap().to_string();
    wait_all(&mut s);
    assert_eq!(status(&mut s, clip, fx)["untracked"], 0);
    let labels: Vec<&str> = s.history.undo[steps..].iter().map(|(l, _)| l.as_str()).collect();
    assert_eq!(labels, vec!["Add Blemish", "Add Blemish", set.as_str()], "the user's three edits and nothing else");
}

/// Undoing back to the saved project leaves it unmodified: the state shown is the saved one
/// itself, also when the job that followed the undone add ends afterwards.
#[test]
fn undoing_back_to_the_saved_project_leaves_it_unmodified() {
    let _slot = hold_skin_slot();
    fake(30, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    assert!(s.is_dirty(), "an analysis the file does not have");
    s.mark_saved();
    // Followed, then undone.
    s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400, "wait": true})).unwrap();
    assert!(s.is_dirty());
    assert!(s.undo());
    idle(&mut s);
    assert!(!s.is_dirty(), "the saved state");
    // Undone while its job still runs.
    s.skin.kept = None;
    s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 600, "v": 400})).unwrap();
    assert!(s.is_skin_analyzing());
    assert!(s.undo());
    wait_all(&mut s);
    idle(&mut s);
    assert!(!s.is_dirty(), "the job wrote nothing into the saved state");
    assert_eq!(status(&mut s, clip, fx)["manual"], 0);
}

/// An edit of something else between two quick adds: undoing back through it leaves the first spot
/// followed.
#[test]
fn an_edit_between_quick_adds_keeps_the_first_followed() {
    let _slot = hold_skin_slot();
    fake(30, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    s.skin.kept = None;
    let steps = s.history.undo.len();
    s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400})).unwrap();
    s.execute_checked("prop.set", json!({"layer": clip.0, "path": "effects/#1/strength", "value": 30})).unwrap();
    s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 600, "v": 400})).unwrap();
    assert!(s.is_skin_analyzing(), "the first job still runs");
    wait_all(&mut s);
    assert_eq!(status(&mut s, clip, fx)["untracked"], 0);
    assert_eq!(s.history.undo.len(), steps + 3, "the two adds and the edit");
    for manual in [1, 1, 0] {
        assert!(s.undo());
        let st = status(&mut s, clip, fx);
        assert_eq!((st["manual"].as_u64(), st["untracked"].as_u64()), (Some(manual), Some(0)), "{st}");
        idle(&mut s);
    }
}

/// Let every job and queue run out, as a frontend's polling does.
fn settle(s: &mut Session) {
    let t0 = std::time::Instant::now();
    loop {
        s.poll_skin(true);
        if s.skin.job.is_none() && s.skin.retrack.is_empty() && s.skin.pending.is_empty() {
            break;
        }
        assert!(t0.elapsed().as_secs() < 120, "the work never ended: {:?}", s.skin_progress());
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// The rules of the module doc, whatever the user does and whenever the jobs end. Random runs of
/// adds, removals, other edits, undos and redos, with the jobs left running in between; then, in
/// the state they end in and in every state of the history, shown one by one back to the start
/// and forward again: once the work has run out the instance is analysed and every hand-made
/// spot is followed, the history holds the user's steps and nothing else, and (where the run
/// began with a saved, analysed project) the first state is still the saved one.
#[test]
fn any_run_of_adds_edits_undos_and_redos_ends_followed_with_the_users_steps_only() {
    let _slot = hold_skin_slot();
    for seed in 0..10u64 {
        fake(3, false);
        let (mut s, clip, fx) = clip_with_skin();
        // Half of the runs begin on a finished, saved analysis, half while the first one waits.
        let saved = seed % 2 == 0;
        if saved {
            settle(&mut s);
            s.mark_saved();
        }
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = |n: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % n
        };
        let base = s.history.undo.len();
        // The working line as the manual spots each of its states has; `pos`: the state shown.
        let mut line = vec![0usize];
        let mut pos = 0usize;
        let (mut adds, mut edits) = (0u64, 0u64);
        let mut other = std::collections::BTreeSet::new();
        let mut trace = vec![];
        for _ in 0..16 {
            let act = next(10);
            match act {
                0..=2 => {
                    // (never the same place twice: that is refused)
                    let (u, v) = (150 + 45 * (adds % 16), 250 + 60 * (adds / 16));
                    adds += 1;
                    s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": u, "v": v})).unwrap();
                    line.truncate(pos + 1);
                    line.push(line[pos] + 1);
                    pos += 1;
                    trace.push("add");
                }
                3 if line[pos] > 0 => {
                    s.execute_checked("skin.spot.remove", json!({"layer": clip.0, "index": line[pos] - 1})).unwrap();
                    line.truncate(pos + 1);
                    line.push(line[pos] - 1);
                    pos += 1;
                    trace.push("remove");
                }
                4 => {
                    edits += 1;
                    if edits % 3 == 0 {
                        // Other frames: the analysis is cleared and made again.
                        let x = 150 + 10 * edits;
                        s.execute_checked("mask.new", json!({"layer": clip.0, "vertices": [[10, 10], [x, 10], [x, 150]]})).unwrap();
                        other.insert(last_step(&s).unwrap().to_string());
                    } else {
                        s.execute_checked("prop.set", json!({"layer": clip.0, "path": "effects/#1/strength", "value": 10 + edits})).unwrap();
                    }
                    line.truncate(pos + 1);
                    line.push(line[pos]);
                    pos += 1;
                    trace.push("edit");
                }
                5..=7 if pos > 0 => {
                    assert!(s.undo());
                    pos -= 1;
                    trace.push("undo");
                }
                8 if pos + 1 < line.len() => {
                    assert!(s.redo());
                    pos += 1;
                    trace.push("redo");
                }
                9 => {
                    settle(&mut s);
                    trace.push("settle");
                }
                _ => {}
            }
            // The jobs get on a little, or not at all, before the next action.
            for _ in 0..next(4) {
                s.poll_skin(true);
                std::thread::sleep(std::time::Duration::from_millis(4));
            }
        }
        let check = |s: &mut Session, pos: usize, line: &[usize], at: &str| {
            settle(s);
            let st = status(s, clip, fx);
            let what = format!("seed {seed}, {at}, state {pos} of {line:?} after {trace:?}: {st}");
            assert_eq!((st["analyzed"].as_bool(), st["manual"].as_u64(), st["untracked"].as_u64()), (Some(true), Some(line[pos] as u64), Some(0)), "{what}");
            assert_eq!((s.history.undo.len(), s.history.redo.len()), (base + pos, line.len() - 1 - pos), "{what}");
            let stored = HealTracks::decode(&param(s, clip, fx, SPOTS)).unwrap();
            assert_eq!(stored.spots.iter().filter(|h| h.manual).count(), line[pos], "tracks of the listed spots and no others: {what}");
            let labels: Vec<&str> = s.history.undo[base..].iter().chain(s.history.redo.iter()).map(|(l, _)| l.as_str()).collect();
            assert!(labels.iter().all(|l| ["Add Blemish", "Remove Blemish", "Change Property"].contains(l) || other.contains(*l)), "{labels:?}: {what}");
            idle(s);
        };
        check(&mut s, pos, &line, "at the end");
        while pos > 0 {
            assert!(s.undo());
            pos -= 1;
            check(&mut s, pos, &line, "going back");
        }
        if saved {
            assert!(!s.is_dirty(), "seed {seed}: back at the saved project after {trace:?}");
        }
        while pos + 1 < line.len() {
            assert!(s.redo());
            pos += 1;
            check(&mut s, pos, &line, "going forward");
        }
    }
}

/// The app's path: an add without `wait` (the job runs in the background) on an analysed instance.
/// The add is the step: one undo takes the spot (and shows the analysis as it was), one redo
/// brings it back followed, without starting a job.
#[test]
fn a_background_add_holds_its_tracks() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    assert!(s.skin.kept.is_some());
    let analysis = param(&s, clip, fx, SPOTS);
    let steps = s.history.undo.len();
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400})).unwrap();
    assert_eq!(r["started"], true, "{r}");
    wait_all(&mut s);
    assert!(toast(&s, "followed your spot"), "a track-only job: {:?}", s.events);
    assert_eq!((s.history.undo.len(), last_step(&s)), (steps + 1, Some("Add Blemish")));
    let followed = param(&s, clip, fx, SPOTS);
    assert_ne!(followed, analysis);
    assert_eq!(status(&mut s, clip, fx)["untracked"], 0);
    assert!(s.undo());
    let st = status(&mut s, clip, fx);
    assert_eq!((st["manual"].as_u64(), param(&s, clip, fx, SPOTS)), (Some(0), analysis), "{st}");
    assert!(s.redo());
    idle(&mut s);
    let st = status(&mut s, clip, fx);
    assert_eq!((st["manual"].as_u64(), st["untracked"].as_u64(), param(&s, clip, fx, SPOTS)), (Some(1), Some(0), followed), "{st}");
}

/// Without the models an add waits for them in the follow-up queue. Undone meanwhile, its entry
/// starts nothing once they are there: no job runs for a spot that is gone. With them back the
/// queue is followed.
#[test]
fn an_add_without_models_waits_in_the_follow_up_queue() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    let target = (s.active_comp_id().unwrap(), clip, fx);
    skin_retouch::set_models(None, None);
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400})).unwrap();
    assert_eq!((r["started"].as_bool(), r["queued"].as_bool()), (Some(false), Some(true)), "{r}");
    assert_eq!((s.skin.retrack.clone(), s.skin.pending.clone()), (vec![target], vec![]));
    assert!(s.undo());
    fake(0, false);
    idle(&mut s);
    assert!(s.skin.retrack.is_empty() && s.skin.pending.is_empty(), "nothing left queued");
    // Queued again, it is followed once the models are there, headless too.
    skin_retouch::set_models(None, None);
    s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 600, "v": 400})).unwrap();
    fake(0, false);
    wait_all(&mut s);
    let st = status(&mut s, clip, fx);
    assert_eq!((st["manual"].as_u64(), st["untracked"].as_u64()), (Some(1), Some(0)), "{st}");
}

/// An instance whose job failed or was cancelled by the user is left alone by undo and redo (else
/// every one of them would start the same job again), until Analyze asks for it.
#[test]
fn a_failed_or_cancelled_analysis_does_not_start_again_by_itself() {
    let _slot = hold_skin_slot();
    for cancel in [false, true] {
        fake(30, false);
        let (mut s, clip, fx) = clip_with_skin();
        s.execute_checked("prop.set", json!({"layer": clip.0, "path": "effects/#1/strength", "value": 30})).unwrap();
        assert!(s.poll_skin(true) && s.is_skin_analyzing(), "the queued analysis starts");
        if cancel {
            s.execute_checked("skin.cancel", json!({})).unwrap();
        } else {
            // The models go away under the job: it fails.
            skin_retouch::set_models(None, None);
        }
        wait_done(&mut s);
        assert!(toast(&s, if cancel { "analysis cancelled" } else { "analysis failed" }), "{:?}", s.events);
        fake(30, false);
        for _ in 0..2 {
            assert!(s.undo());
            idle(&mut s);
            assert!(s.redo());
            idle(&mut s);
        }
        assert!(s.skin.pending.is_empty(), "cancel {cancel}: nothing is queued");
        assert_eq!(status(&mut s, clip, fx)["analyzed"], false);
        fake(0, false);
        s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
        assert_eq!(status(&mut s, clip, fx)["analyzed"], true);
        // Asked for again, the instance is looked after again: a state without the analysis
        // takes it over.
        assert!(s.undo());
        assert_eq!(status(&mut s, clip, fx)["analyzed"], true, "cancel {cancel}");
        idle(&mut s);
    }
}

/// Analyze right after Cancel makes an analysis, also while the cancelled worker still winds down.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn analyze_right_after_cancel_starts_again() {
    let _slot = hold_skin_slot();
    // Slow enough that the worker is inside the model when it is cancelled.
    fake(1000, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("skin.analyze", json!({"layer": clip.0})).unwrap();
    while s.skin_progress().is_some_and(|p| p.done == 0 && !p.finished) {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    s.execute_checked("skin.cancel", json!({})).unwrap();
    fake(0, false);
    assert!(s.is_skin_analyzing(), "the worker has not ended yet");
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    assert_eq!(status(&mut s, clip, fx)["analyzed"], true);
}

/// Cancel also takes back the analysis an edit queued while the job ran, and one that undo and redo
/// bring back.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn cancel_takes_back_what_an_edit_queued_meanwhile() {
    let _slot = hold_skin_slot();
    fake(30, false);
    let (mut s, clip, fx) = clip_with_skin();
    let full = s.active_comp().unwrap().layer(clip).unwrap().out_point.seconds();
    s.execute_checked("comp.settings", json!({"duration": full / 2.0})).unwrap();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "effect": fx, "wait": true})).unwrap();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "effect": fx})).unwrap();
    s.execute_checked("comp.settings", json!({"duration": full})).unwrap();
    s.poll_skin(false);
    assert!(s.is_skin_analyzing() && !s.skin.pending.is_empty(), "the edit queued the other frames");
    s.execute_checked("skin.cancel", json!({})).unwrap();
    wait_done(&mut s);
    idle(&mut s);
    assert_eq!(status(&mut s, clip, fx)["analyzed"], false, "nothing started by itself after Cancel");
    // Through the state of before the edit and back, with no poll between.
    assert!(s.undo() && s.redo());
    idle(&mut s);
    assert_eq!(status(&mut s, clip, fx)["analyzed"], false, "nor after an undo and a redo");
    // An analysis that starts by itself for other frames doesn't make the cancelled one wanted.
    s.execute_checked("comp.settings", json!({"duration": full * 0.75})).unwrap();
    settle(&mut s);
    assert_eq!(status(&mut s, clip, fx)["analyzed"], true, "other frames");
    assert!(s.undo());
    idle(&mut s);
    assert_eq!(status(&mut s, clip, fx)["analyzed"], false, "nor by way of other frames");
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "effect": fx, "wait": true})).unwrap();
    assert_eq!(status(&mut s, clip, fx)["analyzed"], true);
}

/// A clip that goes on past its composition's end is analysed up to that end only: making the
/// composition longer shows frames the analysis has not seen.
#[test]
fn a_longer_composition_makes_a_cut_clip_stale() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let (mut s, clip, fx) = clip_with_skin();
    let full = s.active_comp().unwrap().layer(clip).unwrap().out_point.seconds();
    s.execute_checked("comp.settings", json!({"duration": full / 2.0})).unwrap();
    s.execute_checked("layer.select", json!({"layers": [clip.0]})).unwrap();
    assert!(s.active_comp().unwrap().layer(clip).unwrap().out_point > s.active_comp().unwrap().duration, "the clip goes on past the end");
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    assert_eq!(status(&mut s, clip, fx)["analyzed"], true);
    s.execute_checked("comp.settings", json!({"duration": full})).unwrap();
    assert_eq!(status(&mut s, clip, fx)["analyzed"], false, "the second half was never looked at");
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    assert_eq!(status(&mut s, clip, fx)["analyzed"], true);
    // Past the clip's own end the composition's length means nothing to it.
    s.execute_checked("comp.settings", json!({"duration": full * 2.0})).unwrap();
    assert_eq!(status(&mut s, clip, fx)["analyzed"], true);

    // A key saved by an earlier version doesn't say where the composition cut the clip.
    s.execute_checked("comp.settings", json!({"duration": full / 2.0})).unwrap();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "effect": fx, "wait": true})).unwrap();
    let key = param(&s, clip, fx, "spotsKey");
    let (head, rest) = key.split_once('@').expect("the cut is in the key");
    let old = format!("{head}{}", &rest[rest.find(':').unwrap()..]);
    let cid = s.state.active_comp.unwrap();
    let p = Arc::make_mut(&mut s.project);
    let g = p.comp_mut(cid).unwrap().layer_mut(clip).unwrap().props.find_group_mut(fx).unwrap();
    g.get_mut("spotsKey").unwrap().value = KV::Str(old);
    s.execute_checked("comp.settings", json!({"duration": full})).unwrap();
    assert_eq!(status(&mut s, clip, fx)["analyzed"], false, "an old analysis of the first half only");

    // The same made longer by the earlier version (the look-over at opening is an edit too).
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "effect": fx, "wait": true})).unwrap();
    let mut half = HealTracks::decode(&param(&s, clip, fx, "spots")).unwrap();
    let full_frames = half.frames;
    half.frames /= 2;
    let p = Arc::make_mut(&mut s.project);
    let g = p.comp_mut(cid).unwrap().layer_mut(clip).unwrap().props.find_group_mut(fx).unwrap();
    g.get_mut("spots").unwrap().value = KV::Str(half.encode());
    s.execute_checked("prop.set", json!({"layer": clip.0, "path": "effects/#1/strength", "value": 20})).unwrap();
    assert_eq!(status(&mut s, clip, fx)["analyzed"], false, "of fewer frames than the layer has");
    // Undo shows it again: an analysis of all the frames takes its place by itself.
    assert!(s.undo());
    assert_eq!(HealTracks::decode(&param(&s, clip, fx, "spots")).unwrap().frames, half.frames);
    settle(&mut s);
    assert_eq!(status(&mut s, clip, fx)["analyzed"], true);
    assert_eq!(HealTracks::decode(&param(&s, clip, fx, "spots")).unwrap().frames, full_frames);
}

/// A failure or a start that cannot be made mutes the instance only for the frames and models
/// it was for: other models, or other frames, and it is looked after again by itself.
#[test]
fn a_failed_analysis_is_made_again_once_its_models_or_frames_are_others() {
    let _slot = hold_skin_slot();
    fake(30, false);
    let (mut s, clip, fx) = clip_with_skin();
    assert!(s.poll_skin(true) && s.is_skin_analyzing(), "the queued analysis starts");
    skin_retouch::set_models(None, None);
    wait_done(&mut s);
    assert!(toast(&s, "analysis failed"), "{:?}", s.events);
    fake(0, true);
    settle(&mut s);
    assert_eq!(status(&mut s, clip, fx)["analyzed"], true, "other models are loaded: analysed with them");

    // An adjustment layer cannot be analysed: the queue gives up at once, and stays so through
    // edits that leave the frames alone.
    fake(0, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("layer.setSwitch", json!({"layers": [clip.0], "switch": "adjustment", "value": true})).unwrap();
    for v in [20, 30] {
        settle(&mut s);
        let st = status(&mut s, clip, fx);
        assert_eq!((st["analyzed"].as_bool(), st["pending"].as_bool(), st["running"].as_bool()), (Some(false), Some(false), Some(false)), "{st}");
        s.execute_checked("prop.set", json!({"layer": clip.0, "path": "effects/#1/strength", "value": v})).unwrap();
    }
    s.execute_checked("layer.setSwitch", json!({"layers": [clip.0], "switch": "adjustment", "value": false})).unwrap();
    settle(&mut s);
    assert_eq!(status(&mut s, clip, fx)["analyzed"], true, "footage again: analysed by itself");

    // Nor can a layer with no frame inside the composition. Its length is no part of the key:
    // a longer composition is all it takes.
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("layer.timing", json!({"layers": [clip.0], "start": 2})).unwrap();
    for v in [20, 30] {
        settle(&mut s);
        let st = status(&mut s, clip, fx);
        assert_eq!((st["analyzed"].as_bool(), st["pending"].as_bool(), st["running"].as_bool()), (Some(false), Some(false), Some(false)), "{st}");
        s.execute_checked("prop.set", json!({"layer": clip.0, "path": "effects/#1/strength", "value": v})).unwrap();
    }
    s.execute_checked("comp.settings", json!({"duration": 4})).unwrap();
    settle(&mut s);
    assert_eq!(status(&mut s, clip, fx)["analyzed"], true, "the composition reaches the layer: analysed by itself");
}

/// While a frontend holds the results back (a dialog with Cancel is open) a finished job is not
/// written and not dropped: it is written when the hold ends.
#[test]
fn a_finished_job_waits_while_results_are_held() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.skin.hold = true;
    assert!(s.poll_skin(true), "the queued analysis starts");
    let t0 = std::time::Instant::now();
    while s.is_skin_analyzing() {
        assert!(t0.elapsed().as_secs() < 120);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let before = s.project.clone();
    for _ in 0..5 {
        s.poll_skin(true);
    }
    assert!(Arc::ptr_eq(&s.project, &before) && s.skin.job.is_some(), "held: not written, not dropped");
    let e = s.execute("skin.analyze", json!({"layer": clip.0})).unwrap_err().to_string();
    assert!(e.contains("waiting to be written"), "{e}");
    s.skin.hold = false;
    settle(&mut s);
    assert_eq!(status(&mut s, clip, fx)["analyzed"], true);
    idle(&mut s);

    // An analysis asked for while a job only follows a spot and results are held is refused
    // without stopping that job: the spot ends followed once the hold is over.
    fake(30, false);
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400})).unwrap();
    assert_eq!((r["started"].as_bool(), r["progress"]["trackOnly"].as_bool()), (Some(true), Some(true)), "{r}");
    s.skin.hold = true;
    let e = s.execute("skin.analyze", json!({"layer": clip.0})).unwrap_err().to_string();
    assert!(e.contains("waiting to be written"), "{e}");
    s.skin.hold = false;
    wait_all(&mut s);
    assert_eq!(status(&mut s, clip, fx)["untracked"], 0);
    assert!(!toast(&s, "analysis cancelled"), "{:?}", s.events);
    idle(&mut s);
}

/// An analysis written into a state other lines of the history branch from: the branches stay
/// where they were, and a jump onto one (and back onto the other) finds the instance analysed
/// and its spot followed, with no state added to the tree.
#[test]
fn branches_of_a_state_stay_reachable_when_an_analysis_is_written_into_it() {
    let _slot = hold_skin_slot();
    fake(30, false);
    let (mut s, clip, fx) = clip_with_skin();
    // A line that is left behind: an add (its job runs on), undone, then another edit.
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400})).unwrap();
    assert_eq!(r["started"], true, "{r}");
    let add = s.current_state_id();
    assert!(s.undo());
    s.execute_checked("prop.set", json!({"layer": clip.0, "path": "effects/#1/strength", "value": 30})).unwrap();
    let set = s.current_state_id();
    assert!(s.undo());
    let tree = |s: &mut Session| {
        let h = s.execute_checked("edit.history.list", json!({})).unwrap();
        (h["states"].as_array().unwrap().len(), h["branches"].as_u64().unwrap())
    };
    let before = tree(&mut s);
    assert_eq!(before.1, 1, "the add's line is a branch of the state shown");
    assert!(s.skin.job.is_some(), "the job is not written yet");
    // It ends in the state both lines grow from, where its spot is not: an analysis, no spot.
    wait_done(&mut s);
    let st = status(&mut s, clip, fx);
    assert_eq!((st["analyzed"].as_bool(), st["manual"].as_u64()), (Some(true), Some(0)), "{st}");
    assert_eq!(tree(&mut s), before);
    // Onto the branch: the add's state takes the analysis over, and its spot is followed.
    assert!(s.goto_history(&add), "the branch is still reachable");
    settle(&mut s);
    let st = status(&mut s, clip, fx);
    assert_eq!((st["analyzed"].as_bool(), st["manual"].as_u64(), st["untracked"].as_u64()), (Some(true), Some(1), Some(0)), "{st}");
    assert_eq!((tree(&mut s), last_step(&s)), (before, Some("Add Blemish")));
    // And onto the other line.
    assert!(s.goto_history(&set), "the line left is reachable too");
    settle(&mut s);
    let st = status(&mut s, clip, fx);
    assert_eq!((st["analyzed"].as_bool(), st["manual"].as_u64()), (Some(true), Some(0)), "{st}");
    assert_eq!(tree(&mut s), before);
    idle(&mut s);
}

/// A job that ends on a layer whose folder was locked meanwhile writes nothing, and its instance
/// stays queued until the folder is unlocked.
#[test]
fn a_job_ending_on_a_locked_layer_is_done_again_after_the_unlock() {
    let _slot = hold_skin_slot();
    fake(30, false);
    let (mut s, clip, fx) = clip_with_skin();
    let group = s.execute_checked("layer.group", json!({"layers": [clip.0]})).unwrap()["group"].as_u64().unwrap();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    s.skin.kept = None;
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400})).unwrap();
    assert_eq!(r["started"], true, "{r}");
    s.execute_checked("layer.groupUpdate", json!({"group": group, "locked": true})).unwrap();
    wait_done(&mut s);
    assert!(toast(&s, "was locked while the analysis ran"), "{:?}", s.events);
    for _ in 0..10 {
        s.poll_skin(true);
        assert!(s.skin.job.is_none(), "nothing starts on a locked layer");
    }
    let st = status(&mut s, clip, fx);
    assert_eq!((st["untracked"].as_u64(), st["queued"].as_bool()), (Some(1), Some(true)), "{st}");
    s.execute_checked("layer.groupUpdate", json!({"group": group, "locked": false})).unwrap();
    wait_all(&mut s);
    assert_eq!(status(&mut s, clip, fx)["untracked"], 0);
    idle(&mut s);
}

/// `engine.batch` with an analysis written before its first edit: the steps still fold into one,
/// from the analysed project; and a batch that is rolled back does not take the analysis with it.
#[test]
fn a_batch_folds_and_rolls_back_around_an_analysis_written_inside_it() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let (mut s, clip, fx) = clip_with_skin();
    let steps = s.history.undo.len();
    let set = |v: u32| json!({"command": "prop.set", "params": {"layer": clip.0, "path": "effects/#1/strength", "value": v}});
    let analyze = json!({"command": "skin.analyze", "params": {"layer": clip.0, "wait": true}});
    s.execute_checked("engine.batch", json!({"steps": [analyze.clone(), set(30), set(40)]})).unwrap();
    assert_eq!((s.history.undo.len(), last_step(&s)), (steps + 1, Some("Batch")));
    assert!(s.undo());
    assert_eq!(status(&mut s, clip, fx)["analyzed"], true, "the batch's one step takes the edits back, not the analysis");
    idle(&mut s);

    let (mut s, clip, fx) = clip_with_skin();
    let steps = s.history.undo.len();
    let bad = json!({"command": "prop.set", "params": {"layer": clip.0, "path": "effects/#1/noSuchProperty", "value": 1}});
    let e = s.execute("engine.batch", json!({"steps": [analyze, set(30), bad]})).unwrap_err().to_string();
    assert!(e.contains("rolled back"), "{e}");
    assert_eq!(s.history.undo.len(), steps);
    let st = status(&mut s, clip, fx);
    assert_eq!((st["analyzed"].as_bool(), st["pending"].as_bool()), (Some(true), Some(false)), "kept, not queued again: {st}");
    idle(&mut s);
}

/// A project put back by something that is no move of the history (a dialog's Cancel restoring
/// its checkpoint) loses what a job wrote meanwhile, with nothing queued by whoever did it: the
/// next poll queues it again, an analysis and the following of a spot alike.
#[test]
fn a_project_put_back_from_a_checkpoint_gets_what_it_lost() {
    let _slot = hold_skin_slot();
    fake(30, false);
    let (mut s, clip, fx) = clip_with_skin();
    let checkpoint = (s.project.clone(), s.history.clone());
    settle(&mut s);
    assert_eq!(status(&mut s, clip, fx)["analyzed"], true);
    (s.project, s.history) = checkpoint;
    s.bump();
    let st = status(&mut s, clip, fx);
    assert_eq!((st["analyzed"].as_bool(), st["pending"].as_bool()), (Some(false), Some(true)), "{st}");
    settle(&mut s);
    assert_eq!(status(&mut s, clip, fx)["analyzed"], true);

    s.skin.kept = None;
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400})).unwrap();
    assert_eq!(r["started"], true, "{r}");
    let checkpoint = (s.project.clone(), s.history.clone());
    wait_all(&mut s);
    assert_eq!(status(&mut s, clip, fx)["untracked"], 0);
    (s.project, s.history) = checkpoint;
    s.bump();
    // (the poll of `skin.status` queues the following and starts it at once; its job is not
    // written before the next poll, however fast it is)
    let st = status(&mut s, clip, fx);
    assert_eq!((st["untracked"].as_u64(), s.skin.job.is_some()), (Some(1), true), "{st}");
    wait_all(&mut s);
    assert_eq!(status(&mut s, clip, fx)["untracked"], 0);
    idle(&mut s);
}

/// The face layout is `UV_SIZE` pixels wide, one for each person of the clip: a place beyond them is
/// refused by the command, and one no clip could have is left out when read from a project.
#[test]
fn places_off_the_face_layout_are_refused_and_dropped() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.skin.pending.clear();
    let edge = spots::UV_SIZE as f64 - 1.0;
    for (u, v) in [(3000.0, 400.0), (400.0, edge + 2.0)] {
        let e = s.execute("skin.spot.add", json!({"layer": clip.0, "u": u, "v": v})).unwrap_err().to_string();
        assert!(e.contains("not a place"), "{u}, {v}: {e}");
    }
    s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": edge, "v": 400})).unwrap();
    wait_all(&mut s);
    let cid = s.active_comp_id().unwrap();
    s.edit("hand-edited", None, |p, _| {
        let g = p.comp_mut(cid).unwrap().layer_mut(clip).unwrap().props.find_group_mut(fx).unwrap();
        g.get_mut(SPOTS_MANUAL).unwrap().value = KV::Str("9000,400,5;500,4000,5;500,400,5".into());
        Ok(())
    })
    .unwrap();
    let l = spots(&mut s, clip, fx);
    assert_eq!((l.len(), l[0]["uv"][0].as_f64()), (1, Some(500.0)), "{l:?}");
}

/// A hand-edited list with the same spot twice holds it once: it is followed by itself (a spot
/// that no command added is followed like any other), in one job, and following ends.
#[test]
fn a_repeated_spot_is_followed_once() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    let cid = s.active_comp_id().unwrap();
    s.edit("hand-edited", None, |p, _| {
        let g = p.comp_mut(cid).unwrap().layer_mut(clip).unwrap().props.find_group_mut(fx).unwrap();
        g.get_mut(SPOTS_MANUAL).unwrap().value = KV::Str("500,400,5;500,400,5".into());
        Ok(())
    })
    .unwrap();
    let before = written(&s);
    settle(&mut s);
    idle(&mut s);
    assert_eq!(written(&s), before + 1, "{:?}", s.events);
    assert_eq!((spots(&mut s, clip, fx).len(), status(&mut s, clip, fx)["untracked"].as_u64()), (1, Some(0)));
    let before = written(&s);
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    idle(&mut s);
    assert_eq!(written(&s), before + 1, "{:?}", s.events);
    assert_eq!(status(&mut s, clip, fx)["untracked"], 0);
    // A spot added while a job runs is followed after it, once.
    fake(20, false);
    s.execute_checked("skin.analyze", json!({"layer": clip.0})).unwrap();
    s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 700, "v": 400})).unwrap();
    let before = written(&s);
    wait_all(&mut s);
    idle(&mut s);
    assert_eq!(written(&s), before + 2, "the analysis and one follow-up: {:?}", s.events);
    assert_eq!(status(&mut s, clip, fx)["untracked"], 0);
}

/// `skin.spot.add {u, v, wait}` headless ends with the spot followed (a full analysis here: none
/// was made), or fails saying why (see `a_spot_needs_the_models_and_a_face_mesh_on_its_frame`).
#[test]
fn an_add_that_waits_ends_followed() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.skin.pending.clear();
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400, "wait": true})).unwrap();
    let st = &r["status"];
    assert_eq!((st["analyzed"].as_bool(), st["untracked"].as_u64(), st["running"].as_bool()), (Some(true), Some(0), Some(false)), "{r}");
    assert!(s.skin.job.is_none() && s.skin.retrack.is_empty());
    assert_eq!(last_step(&s), Some("Add Blemish"), "its tracks are in its step");
    // Removed, and made again at that place with another radius: followed again, at that radius.
    s.execute_checked("skin.spot.remove", json!({"layer": clip.0, "index": 0})).unwrap();
    s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400, "r": 9, "wait": true})).unwrap();
    let l = spots(&mut s, clip, fx);
    assert_eq!((l.len(), l[0]["tracked"].as_bool(), l[0]["uv"][2].as_f64()), (1, Some(true), Some(9.0)), "{l:?}");
    let t = HealTracks::decode(&param(&s, clip, fx, SPOTS)).unwrap();
    assert_eq!(t.spots.iter().filter(|h| h.manual).map(|h| h.uv[2]).collect::<Vec<_>>(), vec![9.0]);
}

/// `skin.analyze` asked for while a job only follows hand-made spots: the full analysis asked for
/// is what runs (waited for to the end), not that job.
#[test]
fn an_analysis_asked_for_during_a_follow_job_is_made() {
    let _slot = hold_skin_slot();
    fake(20, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400})).unwrap();
    let before = s.events.iter().filter(|e| matches!(e, crate::Event::Toast { message, .. } if message.contains("analysed 25 frame(s)"))).count();
    let r = s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    assert_eq!((r["frames"].as_u64(), r["running"].as_bool()), (Some(25), Some(false)), "{r}");
    let after = s.events.iter().filter(|e| matches!(e, crate::Event::Toast { message, .. } if message.contains("analysed 25 frame(s)"))).count();
    assert_eq!(after, before + 1, "a full analysis ran: {:?}", s.events);
    assert!(s.skin.job.is_none());
    assert_eq!(r["status"]["untracked"], 0, "{r}");
    // Without waiting: the job left running is the full analysis.
    s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 600, "v": 400})).unwrap();
    s.execute_checked("skin.analyze", json!({"layer": clip.0})).unwrap();
    assert!(!s.skin_progress().unwrap().track_only);
    wait_all(&mut s);
    assert_eq!(status(&mut s, clip, fx)["untracked"], 0);
}

/// `skin.status`' `spotIndices` and `here` use `skin.spots`' indices: hand-made spots first.
#[test]
fn status_indices_are_those_of_the_spot_list() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.skin.pending.clear();
    let cid = s.active_comp_id().unwrap();
    let layer = s.active_comp().unwrap().layer(clip).unwrap().clone();
    let places = vec![Some([40.0, 30.0, 6.0, 1.0]); 25];
    let tracks = HealTracks {
        faces: Default::default(),
        start: 0.0,
        frame_duration: 0.04,
        size: [W, H],
        frames: 25,
        spots: vec![
            HealSpot::from_dense(7, &places).on_face(false, [300.0, 300.0, 10.0]),
            HealSpot::from_dense(0, &places).on_face(true, [500.0, 400.0, 12.0]),
        ],
    };
    let key = crate::skin_spots::spots_key(&s.project, cid, &layer, fx).unwrap();
    s.edit("tracks", None, |p, _| {
        let g = p.comp_mut(cid).unwrap().layer_mut(clip).unwrap().props.find_group_mut(fx).unwrap();
        for (m, v) in [(SPOTS, tracks.encode()), (SPOTS_KEY, key), (SPOTS_MANUAL, "500,400,12".to_string())] {
            g.get_mut(m).unwrap().value = KV::Str(v);
        }
        Ok(())
    })
    .unwrap();
    let l = spots(&mut s, clip, fx);
    assert_eq!((l[0]["kind"].as_str(), l[1]["kind"].as_str()), (Some("manual"), Some("auto")));
    let st = status(&mut s, clip, fx);
    assert_eq!(st["spotIndices"], json!([1, 0]), "{st}");
    assert_eq!(st["here"].as_array().unwrap().iter().map(|h| h["index"].clone()).collect::<Vec<_>>(), vec![json!(1), json!(0)], "{st}");
}

/// Saved, closed and opened again in a new session, with the same models loaded a moment after
/// the project: the analysis, a hand-made spot's tracks and a switched-off spot are all kept, and
/// nothing is queued, started or recorded.
#[test]
fn a_reopened_project_keeps_its_analysis_and_choices() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400, "wait": true})).unwrap();
    s.execute_checked("skin.spot.set", json!({"layer": clip.0, "index": 0, "enabled": false})).unwrap();
    let saved = s.project.to_json();
    let texts = |s: &Session| [SPOTS, SPOTS_KEY, SPOTS_MANUAL].map(|m| param(s, clip, fx, m));
    let before = texts(&s);
    skin_retouch::set_models(None, None);
    let mut s2 = Session { footage: s.footage.clone(), ..Default::default() };
    s2.replace_project(effectcraft_project::Project::from_json(&saved).unwrap(), None);
    for _ in 0..3 {
        s2.poll_skin(true);
    }
    fake(0, false);
    for _ in 0..5 {
        s2.poll_skin(true);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(texts(&s2), before);
    let st = status(&mut s2, clip, fx);
    assert_eq!(
        (st["analyzed"].as_bool(), st["pending"].as_bool(), st["manual"].as_u64(), st["untracked"].as_u64(), st["switchedOff"].as_u64()),
        (Some(true), Some(false), Some(1), Some(0), Some(1)),
        "{st}"
    );
    assert!(s2.skin.job.is_none() && s2.skin.retrack.is_empty() && s2.skin.pending.is_empty());
    assert!(s2.history.undo.is_empty(), "{:?}", s2.history.undo.iter().map(|(l, _)| l).collect::<Vec<_>>());
}

/// A 96 × 96 comp: a black dot of radius 3 at (48, 48) on grey, under a Skin Retouch (Strength 0)
/// whose analysis is written in by [`Dot::analyse`].
struct Dot {
    s: Session,
    l: LayerId,
    fx: Uid,
    cid: effectcraft_project::ItemId,
    layer: effectcraft_project::Layer,
    times: Vec<Tick>,
    t0: f64,
    step: f64,
}

impl Dot {
    fn new() -> Dot {
        let mut s = Session::default();
        s.execute_checked("comp.new", json!({"name": "Dot", "width": 96, "height": 96, "frameRate": 30, "duration": 1})).unwrap();
        let l = LayerId(s.execute_checked("layer.newSolid", json!({"color": "#808080", "width": 96, "height": 96})).unwrap()["layer"].as_u64().unwrap());
        s.execute_checked("effect.apply", json!({"layers": [l.0], "effect": "ec.generate.circle"})).unwrap();
        for (path, v) in [("center", json!([48, 48])), ("radius", json!(3)), ("color", json!([0, 0, 0, 1])), ("blendingMode", json!(1))] {
            s.execute_checked("prop.set", json!({"layer": l.0, "path": format!("effects/#1/{path}"), "value": v})).unwrap();
        }
        let fx = s.execute_checked("effect.apply", json!({"layers": [l.0], "effect": skin_retouch::ID})).unwrap()["effects"][0].as_u64().unwrap();
        s.execute_checked("prop.set", json!({"layer": l.0, "path": "effects/#2/strength", "value": 0})).unwrap();
        let cid = s.active_comp_id().unwrap();
        let comp = s.active_comp().unwrap().clone();
        let layer = comp.layer(l).unwrap().clone();
        let (times, t0, step) = crate::skin_spots::frame_timing(&comp, &layer).unwrap();
        Dot { s, l, fx, cid, layer, times, t0, step }
    }

    /// Write an analysis that follows one automatic spot on the dot at face place `uv` (`keep`: a
    /// mole), its fit healing it in every frame.
    fn analyse(&mut self, uv: [f32; 3], keep: bool) {
        let places = vec![Some([48.0, 48.0, 7.0, 1.0]); self.times.len()];
        let spot = HealSpot { keep, ..HealSpot::from_dense(0, &places).on_face(false, uv) };
        let tracks = HealTracks {
            faces: Default::default(),
            start: self.t0,
            frame_duration: self.step,
            size: [96, 96],
            frames: self.times.len(),
            spots: vec![healed(spot, 4.0, self.times.len())],
        };
        let key = crate::skin_spots::spots_key(&self.s.project, self.cid, &self.layer, self.fx).unwrap();
        let (cid, l, fx) = (self.cid, self.l, self.fx);
        self.s
            .edit("tracks", None, |p, _| {
                let g = p.comp_mut(cid).unwrap().layer_mut(l).unwrap().props.find_group_mut(fx).unwrap();
                g.get_mut(SPOTS).unwrap().value = KV::Str(tracks.encode());
                g.get_mut(SPOTS_KEY).unwrap().value = KV::Str(key);
                Ok(())
            })
            .unwrap();
    }

    /// The red of the dot's centre at frame 3: light when healed, dark when not.
    fn centre(&self) -> f32 {
        self.s.render(self.cid, self.times[3], RenderOpts::default()).get(48, 48)[0]
    }

    fn set(&mut self, enabled: bool) -> Value {
        self.s.execute_checked("skin.spot.set", json!({"layer": self.l.0, "index": 0, "enabled": enabled})).unwrap()
    }

    fn spot(&mut self) -> Value {
        let (l, fx) = (self.l, self.fx);
        spots(&mut self.s, l, fx)[0].clone()
    }
}

/// A dot healed by a written analysis, switched off and on by its index, across a new analysis
/// that finds the same mark a little elsewhere.
#[test]
fn a_switched_off_spot_stays_off_after_a_new_analysis() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let mut d = Dot::new();
    let l = d.l;
    d.analyse([400.0, 300.0, 6.0], false);
    assert!(d.centre() > 0.3, "healed");
    let r = d.s.execute_checked("skin.spots", json!({"layer": l.0, "time": d.times[3].seconds()})).unwrap();
    let e = &r["spots"][0];
    assert_eq!((e["kind"].as_str(), e["enabled"].as_bool(), r["frame"].as_u64()), (Some("auto"), Some(true), Some(3)), "{r}");
    assert_eq!((e["mole"].as_bool(), e["action"].as_str()), (Some(false), Some("heal")), "{e}");
    assert!((e["place"]["x"].as_f64().unwrap() - 48.0).abs() < 0.2 && (e["place"]["alpha"].as_f64().unwrap() - 1.0).abs() < 0.01, "{e}");
    assert_eq!((e["healed"].as_bool(), e["left"].is_null(), e["place"]["amount"].as_f64()), (Some(true), true, Some(1.0)), "{e}");
    // Switched off (kept): the rendered frame (and its cache entry) changes with it.
    assert_eq!(d.set(false)["action"], "keep");
    assert!(d.centre() < 0.1, "not healed");
    let e = d.s.execute("skin.spot.remove", json!({"layer": l.0, "index": 0})).unwrap_err().to_string();
    assert!(e.contains("keep it with skin.spot.set"), "{e}");
    // A new analysis finds the mark again, a little elsewhere: still off.
    d.analyse([403.0, 302.0, 5.0], false);
    assert!(d.centre() < 0.1, "still not healed");
    assert_eq!((d.spot()["enabled"].as_bool(), d.spot()["action"].as_str()), (Some(false), Some("keep")));
    let fx = d.fx;
    assert_eq!((status(&mut d.s, l, fx)["kept"].as_u64(), status(&mut d.s, l, fx)["moles"].as_u64()), (Some(1), Some(0)));
    d.set(true);
    assert!(d.centre() > 0.3, "healed again");
    assert_eq!((status(&mut d.s, l, fx)["switchedOff"].as_u64(), status(&mut d.s, l, fx)["kept"].as_u64()), (Some(0), Some(0)));
}

/// A mole the analysis found is kept by default: listed as one, not healed; `skin.spot.set` heals
/// it (remembered in Spots Off) and keeps it again.
#[test]
fn a_mole_is_kept_by_default_and_healed_once_switched() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let mut d = Dot::new();
    let (l, fx) = (d.l, d.fx);
    d.analyse([400.0, 300.0, 6.0], true);
    assert!(d.centre() < 0.1, "kept");
    let e = d.spot();
    assert_eq!(
        (e["kind"].as_str(), e["mole"].as_bool(), e["action"].as_str(), e["enabled"].as_bool()),
        (Some("auto"), Some(true), Some("keep"), Some(false)),
        "{e}"
    );
    let st = status(&mut d.s, l, fx);
    assert_eq!((st["moles"].as_u64(), st["kept"].as_u64(), st["healed"].as_u64(), st["switchedOff"].as_u64()), (Some(1), Some(1), Some(0), Some(0)), "{st}");
    // Healed: one step, remembered as a spot to heal.
    let r = d.set(true);
    assert_eq!((r["mole"].as_bool(), r["action"].as_str()), (Some(true), Some("heal")), "{r}");
    assert!(d.centre() > 0.3, "healed");
    assert_eq!(d.spot()["action"], "heal");
    assert!(param(&d.s, l, fx, skin_retouch::SPOTS_OFF).ends_with(",heal"));
    let st = status(&mut d.s, l, fx);
    assert_eq!((st["kept"].as_u64(), st["healed"].as_u64(), st["switchedOff"].as_u64()), (Some(0), Some(1), Some(0)), "{st}");
    // Kept again: remembered as kept, so that it stays so if a later analysis takes it for no mole.
    d.set(false);
    assert!(d.centre() < 0.1, "kept again");
    let off = param(&d.s, l, fx, skin_retouch::SPOTS_OFF);
    assert!(!off.is_empty() && !off.contains("heal"), "{off}");
    assert_eq!(status(&mut d.s, l, fx)["switchedOff"], 1);
    assert!(d.s.undo() && d.centre() > 0.3, "undo heals it again");
}

/// A mark kept by hand (`keep`) is a hand-made spot switched off: followed like any, never healed.
#[test]
fn a_mark_kept_by_hand_is_followed_and_not_healed() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    let e = s.execute("skin.spot.add", json!({"layer": clip.0, "u": 500, "v": 400, "keep": "yes"})).unwrap_err().to_string();
    assert!(e.contains("keep must be"), "{e}");
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "effect": fx, "u": 500, "v": 400, "keep": true, "wait": true})).unwrap();
    assert_eq!((r["index"].as_u64(), r["action"].as_str()), (Some(0), Some("keep")), "{r}");
    assert_eq!(last_step(&s), Some("Keep Mark"));
    let manual = param(&s, clip, fx, SPOTS_MANUAL);
    assert!(manual.starts_with("500,400,") && manual.ends_with(",off"), "stored switched off: {manual}");
    let l = spots(&mut s, clip, fx);
    assert_eq!(
        (l[0]["kind"].as_str(), l[0]["mole"].as_bool(), l[0]["action"].as_str(), l[0]["enabled"].as_bool(), l[0]["tracked"].as_bool()),
        (Some("manual"), Some(false), Some("keep"), Some(false), Some(true)),
        "{l:?}"
    );
    let st = status(&mut s, clip, fx);
    assert_eq!((st["manual"].as_u64(), st["kept"].as_u64(), st["healed"].as_u64(), st["leftAlone"].as_u64()), (Some(1), Some(1), Some(0), Some(0)), "{st}");
    // A plain add is healed.
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": 600, "v": 400, "keep": false})).unwrap();
    assert_eq!(r["action"], "heal");
}

/// An analysis stored in an older format (the first; the one before moles) reads as none: it is
/// cleared and made again.
#[test]
fn an_analysis_in_the_old_format_is_made_again() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.skin.pending.clear();
    let cid = s.active_comp_id().unwrap();
    let key = crate::skin_spots::spots_key(&s.project, cid, s.active_comp().unwrap().layer(clip).unwrap(), fx).unwrap();
    // Version 1 under analysis version 2, 3 (before moles) under 5, and 4 (before large marks) under 7.
    for (format, analysis) in [(1u8, 2u32), (3, 5), (4, 7)] {
        // "SRH", the format, 16 × 16, 1 frame, start 0, 0.04 s, no spots.
        let mut b = b"SRH".to_vec();
        b.extend_from_slice(&[format, 0x10, 0x10, 0x01]);
        b.extend_from_slice(&0f64.to_le_bytes());
        b.extend_from_slice(&0.04f64.to_le_bytes());
        b.push(0);
        let old = effectcraft_track::roto::rle::base64_encode(&b);
        assert!(HealTracks::decode(&old).is_none());
        let old_key = format!("{}:{analysis}", key.strip_suffix(&format!(":{}", spots::CLIP_ANALYSIS_VERSION)).unwrap());
        s.edit("old", None, |p, _| {
            let g = p.comp_mut(cid).unwrap().layer_mut(clip).unwrap().props.find_group_mut(fx).unwrap();
            g.get_mut(SPOTS).unwrap().value = KV::Str(old.clone());
            g.get_mut(SPOTS_KEY).unwrap().value = KV::Str(old_key.clone());
            Ok(())
        })
        .unwrap();
        let st = status(&mut s, clip, fx);
        assert_eq!((st["analyzed"].as_bool(), st["pending"].as_bool()), (Some(false), Some(true)), "{format}: cleared and queued: {st}");
        assert!(spots(&mut s, clip, fx).is_empty());
        s.skin.pending.clear();
    }
}

/// The face layout shrunk to `FACE` and moved with the skin: where the synthetic face is in frame `f`.
const FACE: f64 = 0.2;

fn face_at(f: u32, p: [f64; 2]) -> [f64; 2] {
    [60.0 + FACE * p[0] + 0.8 * f64::from(f), 10.0 + FACE * p[1] + 0.4 * f64::from(f)]
}

/// The mark: the layout's left cheek.
fn cheek() -> [f64; 2] {
    let p = UvMap::canonical().unwrap().point(205).unwrap();
    [p[0].floor() + 0.5, p[1].floor() + 0.5]
}

/// Textured skin moving with the face, a dark round mark on the cheek.
fn marked_skin(f: u32) -> effectcraft_raster::Image {
    let o = face_at(f, [0.0, 0.0]);
    let m = face_at(f, cheek());
    let mut img = effectcraft_raster::Image::new(W, H);
    for y in 0..H {
        for x in 0..W {
            let (px, py) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
            let t = 0.04 * (texture(px - o[0], py - o[1], 5) - 0.5);
            let g = (-((px - m[0]).powi(2) + (py - m[1]).powi(2)) / (2.0 * 2.0 * 2.0)).exp() as f32;
            let c = [0.78, 0.58, 0.48].map(|v: f32| (v + t - 0.12 * g).clamp(0.0, 1.0));
            img.set(x, y, [c[0], c[1], c[2], 1.0]);
        }
    }
    img
}

/// A job fits every spot it follows and stores the fit; the render then changes the mark's pixels
/// and no other. The fake networks find no face mesh, so pass 1 of these frames is put in with the
/// mesh the frames are drawn with, and the job is the one an add starts on it (step 6).
#[test]
fn a_job_stores_a_fit_that_heals_the_mark_and_nothing_else() {
    heals_the_mark(false);
}

/// The same on the second of two people: the spot is followed on their face (its `u` lies on their
/// layout, beside the first person's), while the first one's has none.
#[test]
fn a_spot_is_followed_on_the_face_of_its_person() {
    heals_the_mark(true);
}

fn heals_the_mark(second: bool) {
    let _slot = hold_skin_slot();
    fake(0, false);
    let (mut s, clip, solid) = setup(marked_skin);
    s.execute("edit.clear", json!({"layers": [solid.0]})).unwrap();
    s.execute("layer.select", json!({"layers": [clip.0]})).unwrap();
    let fx = s.execute("effect.apply", json!({"effect": skin_retouch::ID})).unwrap()["effects"][0].as_u64().unwrap();
    s.execute_checked("prop.set", json!({"layer": clip.0, "path": "effects/#1/strength", "value": 0})).unwrap();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    let n = 25;
    let uv = UvMap::canonical().unwrap();
    let records = (0..n)
        .map(|f| {
            let mesh = (0..LAYOUT_POINTS).map(|i| face_at(f, uv.point(i).unwrap()).map(|v| v as f32)).collect();
            Some(FrameRecord {
                mesh: Some(mesh),
                late: None,
                roi: [0, 0, W as usize, W as usize],
                face_h: (FACE * uv.height()) as f32,
                skin_res: 16,
                skin: vec![255; 256],
                cover: Vec::new(),
            })
        })
        .collect();
    let pass1 = ClipSpots { candidates: vec![], records, uv: uv.clone(), size: [W as usize, H as usize] };
    let mut passes = vec![pass1];
    if second {
        use skin_retouch::faces::{ClipFaces, Face, Scene};
        let first = Face { x: 20.0, y: 20.0, h: 20.0 };
        let mine = |f: u32| {
            let [x, y] = face_at(f, [512.0, 512.0]);
            Face { x: x as f32, y: y as f32, h: (FACE * uv.height()) as f32 }
        };
        let of = |on: bool| ClipFaces {
            frames: (0..n)
                .map(|f| {
                    let (chosen, other) = if on { (mine(f), first) } else { (first, mine(f)) };
                    Some(Scene { chosen, seen: true, others: vec![other] })
                })
                .collect(),
        };
        let cid = s.active_comp_id().unwrap();
        s.edit("people", None, |p, _| {
            let v = &mut p.comp_mut(cid).unwrap().layer_mut(clip).unwrap().props.find_group_mut(fx).unwrap().get_mut(SPOTS).unwrap().value;
            let KV::Str(text) = v else { panic!("no text") };
            let t = HealTracks::decode(text).unwrap();
            *text = HealTracks { faces: vec![of(false), of(true)], ..t }.encode();
            Ok(())
        })
        .unwrap();
        passes.insert(0, ClipSpots { candidates: vec![], records: vec![None; n as usize], uv: uv.clone(), size: [W as usize, H as usize] });
    }
    s.skin.kept.as_mut().expect("pass 1 is kept").set_clip(passes);
    // A radius of 4 frame pixels.
    let c = cheek();
    let u = spots::person_u(usize::from(second), c[0] as f32);
    let r = s.execute_checked("skin.spot.add", json!({"layer": clip.0, "u": u, "v": c[1], "r": 4.0 / FACE, "wait": true})).unwrap();
    assert!(toast(&s, "followed your spot through 25 frame(s)") && toast(&s, "1 to heal"), "{:?}", s.events);
    assert_eq!((r["status"]["healed"].as_u64(), r["status"]["leftAlone"].as_u64()), (Some(1), Some(0)), "{r}");
    let stored = HealTracks::decode(&param(&s, clip, fx, SPOTS)).unwrap();
    let fit = stored.spots[0].fit.as_ref().expect("the fit is stored");
    assert!(fit.left.is_none() && fit.frames() == n as usize, "{:?} in {} frames", fit.left, fit.frames());

    let cid = s.active_comp_id().unwrap();
    for f in [3, 20] {
        let t = f64::from(f) / f64::from(crate::tests::track::FPS);
        let mark = face_at(f, c);
        // skin.spots: healed, at the mark itself.
        let e = s.execute_checked("skin.spots", json!({"layer": clip.0, "time": t})).unwrap()["spots"][0].clone();
        assert_eq!((e["healed"].as_bool(), e["left"].is_null()), (Some(true), true), "{e}");
        let at = [e["place"]["x"].as_f64().unwrap() + 0.5, e["place"]["y"].as_f64().unwrap() + 0.5];
        assert!((at[0] - mark[0]).hypot(at[1] - mark[1]) < 1.0, "frame {f}: at {at:?}, the mark at {mark:?}");
        assert!(e["track"].is_object() && e["place"]["amount"].as_f64().unwrap() > 0.99, "{e}");
        // The render: lighter where the mark is, bit for bit the same further than 16 px from it.
        let render = |s: &mut Session, b: f64| {
            s.execute_checked("prop.set", json!({"layer": clip.0, "path": "effects/#1/blemishes", "value": b})).unwrap();
            s.render(cid, Tick::from_seconds_f64(t), RenderOpts::default())
        };
        let (plain, heal) = (render(&mut s, 0.0), render(&mut s, 100.0));
        let (mx, my) = (mark[0] as i64, mark[1] as i64);
        assert!(heal.get(mx, my)[1] > plain.get(mx, my)[1] + 0.05, "frame {f}: {:?} → {:?}", plain.get(mx, my), heal.get(mx, my));
        let mut changed = 0;
        for y in 0..H {
            for x in 0..W {
                let (a, b) = (plain.get(x.into(), y.into()), heal.get(x.into(), y.into()));
                if a.iter().zip(&b).any(|(p, q)| p.to_bits() != q.to_bits()) {
                    changed += 1;
                    let d = (f64::from(x) + 0.5 - mark[0]).hypot(f64::from(y) + 0.5 - mark[1]);
                    assert!(d < 16.0, "frame {f}: ({x}, {y}) changed, {d:.1} px from the mark");
                }
            }
        }
        assert!(changed > 20, "frame {f}: {changed} pixels");
    }
}

/// Another choice of face is another analysis: it clears the stored one and queues a new one, an
/// undo brings the earlier one back, and forgetting the choice asks for the first one again.
#[test]
fn the_chosen_face_is_part_of_what_the_analysis_is_of() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let (mut s, clip, fx) = clip_with_skin();
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    let first = (param(&s, clip, fx, SPOTS), param(&s, clip, fx, SPOTS_KEY));
    // (the fake networks see no face to choose)
    let e = s.execute("skin.face.choose", json!({"layer": clip.0, "time": 0.2, "x": 40, "y": 40})).unwrap_err().to_string();
    assert!(e.contains("no face was found at this place"), "{e}");
    let r = s.execute_checked("skin.faces", json!({"layer": clip.0})).unwrap();
    assert_eq!((r["faces"].as_array().map(Vec::len), r["picks"].as_u64()), (Some(0), Some(0)), "{r}");
    assert_eq!(s.execute_checked("skin.face.reset", json!({"layer": clip.0})).unwrap()["changed"], false);

    s.execute_checked("prop.set", json!({"layer": clip.0, "path": "effects/#1/faces", "value": "0.2,40,40,30"})).unwrap();
    let st = status(&mut s, clip, fx);
    assert_eq!((st["analyzed"].as_bool(), st["pending"].as_bool()), (Some(false), Some(true)), "{st}");
    s.execute_checked("skin.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    assert!(param(&s, clip, fx, SPOTS_KEY).contains("&0.2,40,40,30:"), "{}", param(&s, clip, fx, SPOTS_KEY));
    assert!(s.undo());
    assert_eq!((param(&s, clip, fx, SPOTS), param(&s, clip, fx, SPOTS_KEY)), first);
    assert!(s.redo());
    assert_eq!(s.execute_checked("skin.face.reset", json!({"layer": clip.0, "wait": true})).unwrap()["status"]["analyzed"], true);
    assert_eq!(param(&s, clip, fx, SPOTS_KEY), first.1);
}

/// A project saved before the Faces parameter gets it, empty, when it is opened: the analyses below
/// that Skin Retouch stay valid, until a face is chosen.
#[test]
fn an_empty_choice_of_faces_does_not_change_the_analyses_below_it() {
    let _slot = hold_skin_slot();
    fake(0, false);
    let (mut s, clip, upper) = clip_with_skin();
    let lower = s.execute("effect.apply", json!({"effect": skin_retouch::ID})).unwrap()["effects"][0].as_u64().unwrap();
    let cid = s.active_comp_id().unwrap();
    let key = |p: &effectcraft_project::Project| crate::skin_spots::spots_key(p, cid, p.comp(cid).unwrap().layer(clip).unwrap(), lower).unwrap();
    let now = key(&s.project);
    let mut old = (*s.project).clone();
    let g = old.comp_mut(cid).unwrap().layer_mut(clip).unwrap().props.find_group_mut(upper).unwrap();
    let n = g.children.len();
    g.children.retain(|c| !matches!(c, effectcraft_project::Node::Prop(p) if p.match_id == skin_retouch::FACES));
    assert_eq!(g.children.len(), n - 1);
    assert_eq!(key(&old), now);
    s.execute_checked("prop.set", json!({"layer": clip.0, "path": "effects/#1/faces", "value": "0.2,40,40,30"})).unwrap();
    assert_ne!(key(&s.project), now);
}

/// `wait` ends with the analysis asked for: a job of the same instance that a new choice made stale
/// is stopped, another instance's is waited out.
#[test]
fn waiting_for_an_analysis_gets_it_whatever_job_runs() {
    let _slot = hold_skin_slot();
    fake(5, false);
    let (mut s, clip, upper) = clip_with_skin();
    let lower = s.execute("effect.apply", json!({"effect": skin_retouch::ID})).unwrap()["effects"][0].as_u64().unwrap();
    let analyze = |s: &mut Session, fx: Uid, wait: bool| s.execute_checked("skin.analyze", json!({"layer": clip.0, "effect": fx, "wait": wait})).unwrap();
    analyze(&mut s, upper, false);
    assert!(s.is_skin_analyzing());
    s.execute_checked("prop.set", json!({"layer": clip.0, "path": "effects/#1/faces", "value": "0.2,40,40,30"})).unwrap();
    let r = analyze(&mut s, upper, true);
    assert_eq!(r["status"]["analyzed"], true, "{r}");
    assert!(param(&s, clip, upper, SPOTS_KEY).contains("&0.2,40,40,30:"));

    analyze(&mut s, lower, false);
    assert!(s.is_skin_analyzing());
    // Without `wait` another instance's job is not disturbed.
    let e = s.execute("skin.analyze", json!({"layer": clip.0, "effect": upper})).unwrap_err().to_string();
    assert!(e.contains("already running"), "{e}");
    let r = s.execute_checked("skin.face.reset", json!({"layer": clip.0, "effect": upper, "wait": true})).unwrap();
    assert_eq!(r["status"]["analyzed"], true, "{r}");
    let r = analyze(&mut s, lower, true);
    assert_eq!(r["status"]["analyzed"], true, "{r}");
    assert_eq!(status(&mut s, clip, upper)["analyzed"], true);
}
