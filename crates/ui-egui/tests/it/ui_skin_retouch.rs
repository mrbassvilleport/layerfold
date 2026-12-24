//! Effect Controls: Skin Retouch's Analyze / Cancel buttons and the status line of its clip
//! analysis, which the UI starts by itself for a new instance and finishes while it keeps drawing
//! frames (egui_kittest; the networks are fakes: no trained models in tests).

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::effects::skin_retouch::{self, segment};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Modifiers, Rect, pos2, vec2};
use egui_kittest::Harness;
use segment::selfie::{CLASSES, FACE_SKIN, SIZE, SkinClasses, SkinModel};
use serde_json::json;

/// Calls every pixel face skin, after this many milliseconds (slowly enough to see a job run).
struct AllSkin(u64);

impl SkinModel for AllSkin {
    fn info(&self) -> &'static segment::ModelInfo {
        &segment::SELFIE_MULTICLASS
    }
    fn classes(&self, _: &[[f32; 3]], _: usize, _: usize, _: [usize; 4]) -> segment::Result<SkinClasses> {
        std::thread::sleep(std::time::Duration::from_millis(self.0));
        let mut data = vec![0u8; CLASSES * SIZE * SIZE];
        data[FACE_SKIN * SIZE * SIZE..(FACE_SKIN + 1) * SIZE * SIZE].fill(255);
        Ok(SkinClasses { data })
    }
}

/// Holds the process-wide model slot for one test (tests run in parallel) and empties it when the
/// test ends, even when it fails.
struct Slot(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

fn hold_slot() -> Slot {
    static SLOT: std::sync::Mutex<()> = std::sync::Mutex::new(());
    Slot(SLOT.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
}

impl Drop for Slot {
    fn drop(&mut self) {
        skin_retouch::set_models(None, None);
    }
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}"));
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let p = rect(h, id).center();
    h.input_mut().events.push(Event::PointerMoved(p));
    h.step();
    for pressed in [true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(2);
}

fn status(h: &Harness<'_, EffectcraftApp>, uid: u64) -> String {
    h.state().auto.find(&format!("effectControls.skin.{uid}.status")).map(|e| e.label.clone()).unwrap_or_default()
}

/// Step until `done` holds (or fail after a while).
fn until(h: &mut Harness<'_, EffectcraftApp>, uid: u64, what: &str, done: impl Fn(&Harness<'_, EffectcraftApp>) -> bool) {
    let t = std::time::Instant::now();
    while !done(h) {
        assert!(t.elapsed().as_secs() < 60, "{what}: {:?}", status(h, uid));
        h.step();
    }
}

#[test]
fn skin_retouch_effect_controls_analyze_and_cancel() {
    let _slot = hold_slot();
    skin_retouch::set_models(None, None);
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Skin", "width": 320, "height": 240, "frameRate": 25, "duration": 2})).unwrap();
    let layer = s.execute("layer.newSolid", json!({"name": "Face", "color": "#c09080", "width": 320, "height": 240})).unwrap()["layer"].as_u64().unwrap();
    let uid = s.execute("effect.apply", json!({"layers": [layer], "effect": skin_retouch::ID})).unwrap()["effects"][0].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [layer]})).unwrap();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1600.0, 1000.0))
        .with_context_setup(effectcraft_ui_egui::framework::install_headless)
        .build_eframe(move |_| EffectcraftApp::new(s));
    h.state_mut().show_panel(PanelKind::EffectControls);
    h.run_steps(3);
    // Without the models the line says what is missing, and nothing starts.
    assert_eq!(status(&h, uid), "Needs two trained models: Settings ▸ Skin Retouch");
    assert!(h.state().auto.find(&format!("effectControls.skin.{uid}.analyze")).is_some());
    assert!(!h.state().session.is_skin_analyzing());
    // With them the new instance is analysed by itself; Cancel shows while it runs.
    skin_retouch::set_models(None, Some(Arc::new(AllSkin(40))));
    until(&mut h, uid, "never started", |h| h.state().session.is_skin_analyzing());
    h.run_steps(2);
    assert!(status(&h, uid).starts_with("Looking at the faces (step 1 of 5)"), "{}", status(&h, uid));
    click(&mut h, &format!("effectControls.skin.{uid}.cancel"));
    until(&mut h, uid, "never cancelled", |h| !h.state().session.is_skin_analyzing() && h.state().session.skin.job.is_none());
    h.run_steps(2);
    assert_eq!(status(&h, uid), "Not analyzed: click Analyze");
    assert!(h.state().auto.find(&format!("effectControls.skin.{uid}.cancel")).is_none());
    // Analyze runs it again, to the end.
    click(&mut h, &format!("effectControls.skin.{uid}.analyze"));
    until(&mut h, uid, "never finished", |h| status(h, uid) == "Analysis complete: no blemishes found");
    // The analysis is no undo step: the last one is still the user's own.
    assert_eq!(h.state().session.history.undo.last().map(|(l, _)| l.as_str()), Some("Apply Skin Retouch"));
}

/// Click at a screen point (a move first, so the hover is known).
fn click_at(h: &mut Harness<'_, EffectcraftApp>, p: egui::Pos2) {
    click_with(h, p, Modifiers::NONE);
}

/// [`click_at`] with `modifiers` held.
fn click_with(h: &mut Harness<'_, EffectcraftApp>, p: egui::Pos2, modifiers: Modifiers) {
    h.input_mut().events.push(Event::ModifiersChanged(modifiers));
    h.input_mut().events.push(Event::PointerMoved(p));
    h.step();
    for pressed in [true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers });
        h.step();
    }
    h.input_mut().events.push(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(2);
}

/// `skin.spots` of the instance at the current time: (kind, enabled) of each.
fn spots(h: &mut Harness<'_, EffectcraftApp>, layer: u64, uid: u64) -> Vec<(String, bool)> {
    let r = h.state_mut().session.execute("skin.spots", json!({"layer": layer, "effect": uid})).unwrap();
    r["spots"].as_array().unwrap().iter().map(|e| (e["kind"].as_str().unwrap().to_string(), e["enabled"].as_bool().unwrap())).collect()
}

/// Edit Spots: the viewer draws a circle at every placed spot (the automation tree has each, where
/// `skin.spots` places it), a click on one switches it, with Alt on a hand-made one deletes it,
/// elsewhere on the layer a click adds one (here refused: the fake networks find no face mesh, which the
/// status line says); Esc ends the mode, after which clicks in the viewer leave the spots alone.
/// A 320 × 240 comp "Skin" whose layer has a Skin Retouch with an analysis written in: a hand-made
/// spot at (200, 120) that the fit leaves alone (lost) and an automatic one at (100, 80) that it
/// heals, placed on every frame; no job runs. Returns (comp, layer, effect uid). Needs the fake
/// models (the analysis key names them).
fn analysed_face(s: &mut Session) -> (u64, u64, u64) {
    analysed_face_with(s, false)
}

/// [`analysed_face`], with `mole`: a third, automatic spot at (250, 180) kept by default (a mole),
/// which its fit would heal.
fn analysed_face_with(s: &mut Session, mole: bool) -> (u64, u64, u64) {
    use effectcraft_engine::effects::skin_retouch::spots::{HealSpot, HealTracks, LeftAlone, SpotFit};
    use effectcraft_engine::effects::skin_retouch::{SPOTS, SPOTS_KEY, SPOTS_MANUAL};
    use effectcraft_engine::keyframe::Value as KV;
    s.execute("comp.new", json!({"name": "Skin", "width": 320, "height": 240, "frameRate": 25, "duration": 2})).unwrap();
    let layer = s.execute("layer.newSolid", json!({"name": "Face", "color": "#c09080", "width": 320, "height": 240})).unwrap()["layer"].as_u64().unwrap();
    let uid = s.execute("effect.apply", json!({"layers": [layer], "effect": skin_retouch::ID})).unwrap()["effects"][0].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [layer]})).unwrap();
    s.skin.pending.clear();
    let cid = s.active_comp_id().unwrap();
    let lid = effectcraft_engine::project::LayerId(layer);
    let at = |x: f32, y: f32| vec![Some([x, y, 8.0, 1.0]); 50];
    // Healed at the tracked place in every frame: a round shape of radius 4.
    let shape = (0..25 * 25).map(|i| ((i % 25) as f32 - 12.0).hypot((i / 25) as f32 - 12.0) <= 6.0).collect();
    let fit = SpotFit::healed(12, shape, [13.0, 0.0], [40.0, 128.0, 128.0], &vec![Some([100.0, 80.0, 1.0, 0.0, 0.0, 1.0, 1.0]); 50]).unwrap();
    let mut spots = vec![
        HealSpot { fit: Some(SpotFit::left_alone(LeftAlone::Lost)), ..HealSpot::from_dense(0, &at(200.0, 120.0)).on_face(true, [500.0, 400.0, 12.0]) },
        HealSpot { fit: Some(fit.clone()), ..HealSpot::from_dense(0, &at(100.0, 80.0)).on_face(false, [300.0, 300.0, 10.0]) },
    ];
    if mole {
        let places = vec![Some([250.0, 180.0, 1.0, 0.0, 0.0, 1.0, 1.0]); 50];
        let fit = SpotFit { runs: SpotFit::healed(fit.half.into(), fit.shape.clone(), fit.grain, fit.skin, &places).unwrap().runs, ..fit };
        spots.push(HealSpot { keep: true, fit: Some(fit), ..HealSpot::from_dense(1, &at(250.0, 180.0)).on_face(false, [600.0, 300.0, 10.0]) });
    }
    let tracks = HealTracks { faces: Default::default(), start: 0.0, frame_duration: 0.04, size: [320, 240], frames: 50, spots };
    let key = effectcraft_engine::skin_spots::spots_key(&s.project, cid, s.project.comp(cid).unwrap().layer(lid).unwrap(), uid).unwrap();
    s.edit("tracks", None, |p, _| {
        let g = p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.find_group_mut(uid).unwrap();
        for (m, v) in [(SPOTS, tracks.encode()), (SPOTS_KEY, key), (SPOTS_MANUAL, "500,400,12".to_string())] {
            g.get_mut(m).unwrap().value = KV::Str(v);
        }
        Ok(())
    })
    .unwrap();
    assert!(s.skin.retrack.is_empty(), "the hand-made spot is followed");
    (cid.0, layer, uid)
}

/// Two clicks on the hand-made spot at `at` switch it off and on, with nothing calculated for it:
/// what the analysis stored stays.
fn switches_with_nothing_calculated(h: &mut Harness<'_, EffectcraftApp>, layer: u64, uid: u64, at: egui::Pos2) {
    let stored = |h: &Harness<'_, EffectcraftApp>| {
        let s = &h.state().session;
        let l = s.project.comp(s.active_comp_id().unwrap()).unwrap().layer(effectcraft_engine::project::LayerId(layer)).unwrap();
        l.props.find_group(uid).unwrap().get(skin_retouch::SPOTS).unwrap().value.clone()
    };
    let before = stored(h);
    for enabled in [false, true] {
        click_at(h, at);
        assert_eq!(spots(h, layer, uid), vec![("manual".into(), enabled), ("auto".into(), true)]);
        let label = h.state().auto.find(&format!("viewer.skinSpots.{uid}.0")).map(|e| e.label.clone());
        assert_eq!(label.as_deref(), Some(if enabled { "manual left:lost" } else { "manual keep left:lost" }));
        let skin = &h.state().session.skin;
        assert!(skin.job.is_none() && skin.retrack.is_empty() && skin.pending.is_empty(), "a switch starts no job");
        assert!(stored(h) == before, "a switch leaves the analysis as it is");
    }
}

#[test]
fn skin_retouch_edit_spots_in_the_viewer() {
    let _slot = hold_slot();
    skin_retouch::set_models(None, Some(Arc::new(AllSkin(0))));
    let mut s = Session::default();
    let (_, layer, uid) = analysed_face(&mut s);
    let mut h = Harness::builder()
        .with_size(egui::vec2(1600.0, 1000.0))
        .with_context_setup(effectcraft_ui_egui::framework::install_headless)
        .build_eframe(move |_| EffectcraftApp::new(s));
    h.state_mut().show_panel(PanelKind::EffectControls);
    h.run_steps(3);
    assert_eq!(status(&h, uid), "Analysis complete, blemishes healed: 1 · left alone: 1 · by hand: 1");
    let circle = |h: &Harness<'_, EffectcraftApp>, i: usize| {
        h.state().auto.find(&format!("viewer.skinSpots.{uid}.{i}")).map(|e| (e.label.clone(), rect(h, &e.id).center()))
    };
    assert!(circle(&h, 0).is_none(), "no circles while the mode is off");

    click(&mut h, &format!("effectControls.skin.{uid}.editSpots"));
    assert!(h.state().auto.find(&format!("viewer.skinSpots.{uid}")).is_some(), "the mode takes the viewer");
    let (l0, c0) = circle(&h, 0).expect("the hand-made spot's circle");
    let (l1, c1) = circle(&h, 1).expect("the automatic spot's circle");
    assert_eq!((l0.as_str(), l1.as_str()), ("manual left:lost", "auto"));
    // Where skin.spots places them: one viewer scale on both axes (100 px across, 40 down).
    let (zx, zy) = ((c0.x - c1.x) / 100.0, (c0.y - c1.y) / 40.0);
    assert!(zx > 0.1 && (zx - zy).abs() < 0.01 * zx, "{c0:?} {c1:?}");
    // The hover over a spot left alone says why first.
    let hint = |h: &Harness<'_, EffectcraftApp>| h.state().auto.find(&format!("viewer.skinSpots.{uid}")).map(|e| e.label.clone()).unwrap_or_default();
    h.input_mut().events.push(Event::PointerMoved(c0));
    h.run_steps(2);
    assert_eq!(hint(&h), "Left alone: lost in a fast move · Your spot · Click: switch it off · Alt+click: delete it");
    h.input_mut().events.push(Event::PointerMoved(c1));
    h.run_steps(2);
    assert_eq!(hint(&h), "Click: switch it off, the mark stays");

    // The automatic one switches off, and on again.
    click_at(&mut h, c1);
    assert_eq!(spots(&mut h, layer, uid), vec![("manual".into(), true), ("auto".into(), false)]);
    assert_eq!(circle(&h, 1).map(|c| c.0).as_deref(), Some("auto keep"));
    assert_eq!(status(&h, uid), "Analysis complete, blemishes healed: 0 · left alone: 1 · by hand: 1 · kept: 1");
    click_at(&mut h, c1);
    assert_eq!(spots(&mut h, layer, uid)[1], ("auto".into(), true));
    switches_with_nothing_calculated(&mut h, layer, uid, c0);
    // Alt on the automatic one deletes nothing.
    click_with(&mut h, c1, Modifiers::ALT);
    assert_eq!(spots(&mut h, layer, uid), vec![("manual".into(), true), ("auto".into(), true)]);
    // Alt on the hand-made one deletes it: the automatic one becomes index 0, at the same place.
    click_with(&mut h, c0, Modifiers::ALT);
    assert_eq!(spots(&mut h, layer, uid), vec![("auto".into(), true)]);
    assert!(circle(&h, 0).is_some_and(|(l, c)| l == "auto" && c.distance(c1) < 0.5));
    // Elsewhere on the layer: an add, refused by the fake networks (no face mesh), said in the status.
    let steps = h.state().session.history.undo.len();
    click_at(&mut h, c1 + vec2(30.0 * zx, 30.0 * zy));
    assert!(h.state().ui.status.contains("mesh"), "{}", h.state().ui.status);
    assert_eq!(h.state().session.history.undo.len(), steps);
    // A hand-made spot that no command added (a pasted or hand-edited list) is followed by the
    // app by itself, in no undo step.
    let cid = h.state().session.active_comp_id().unwrap();
    h.state_mut()
        .session
        .edit("unfollowed", None, |p, _| {
            let g = p.comp_mut(cid).unwrap().layer_mut(effectcraft_engine::project::LayerId(layer)).unwrap().props.find_group_mut(uid).unwrap();
            g.get_mut(skin_retouch::SPOTS_MANUAL).unwrap().value = effectcraft_engine::keyframe::Value::Str("650,450,9".into());
            Ok(())
        })
        .unwrap();
    let steps = h.state().session.history.undo.len();
    let t0 = std::time::Instant::now();
    loop {
        h.run_steps(1);
        let skin = &h.state().session.skin;
        if skin.job.is_none() && skin.retrack.is_empty() && skin.pending.is_empty() {
            break;
        }
        assert!(t0.elapsed().as_secs() < 60, "the spot was never followed");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    h.run_steps(2);
    // (the analysis' own spot stays healed: only the new one is followed)
    assert_eq!(status(&h, uid), "Analysis complete, blemishes healed: 1 · left alone: 1 · by hand: 1");
    assert_eq!(h.state().session.history.undo.len(), steps);
    assert!(h.state_mut().session.undo());
    h.run_steps(2);

    // Esc ends the mode; the viewer's clicks no longer touch the spots.
    h.key_press(egui::Key::Escape);
    h.run_steps(2);
    assert!(h.state().ui.fx_pick.is_none());
    assert!(h.state().auto.find(&format!("viewer.skinSpots.{uid}")).is_none() && circle(&h, 0).is_none());
    click_at(&mut h, c1);
    assert_eq!(spots(&mut h, layer, uid), vec![("auto".into(), true)]);
    // The button toggles it on and off.
    click(&mut h, &format!("effectControls.skin.{uid}.editSpots"));
    assert!(circle(&h, 0).is_some());
    click(&mut h, &format!("effectControls.skin.{uid}.editSpots"));
    assert!(h.state().ui.fx_pick.is_none() && circle(&h, 0).is_none());
}

/// Hover with Alt held over the layer.
fn hover_alt(h: &mut Harness<'_, EffectcraftApp>, p: egui::Pos2) {
    h.input_mut().events.push(Event::ModifiersChanged(Modifiers::ALT));
    h.input_mut().events.push(Event::PointerMoved(p));
    h.run_steps(2);
}

/// Edit Spots with a mole, an ordinary automatic spot and a hand-made one: each circle's hover says
/// what a click does in plain words, a click switches a mole and an ordinary spot between healed and
/// kept (the circle's label says which), and Alt over the layer offers to keep a mark.
#[test]
fn edit_spots_keeps_marks_and_moles() {
    let _slot = hold_slot();
    skin_retouch::set_models(None, Some(Arc::new(AllSkin(0))));
    let mut s = Session::default();
    let (_, layer, uid) = analysed_face_with(&mut s, true);
    let mut h = Harness::builder()
        .with_size(egui::vec2(1600.0, 1000.0))
        .with_context_setup(effectcraft_ui_egui::framework::install_headless)
        .build_eframe(move |_| EffectcraftApp::new(s));
    h.state_mut().show_panel(PanelKind::EffectControls);
    h.run_steps(3);
    assert_eq!(status(&h, uid), "Analysis complete, blemishes healed: 1 · left alone: 1 · by hand: 1 · kept: 1");
    click(&mut h, &format!("effectControls.skin.{uid}.editSpots"));
    assert!(h.state().ui.status.starts_with("Edit Spots is on"), "{}", h.state().ui.status);
    // The legend is open, and folds under the pointer so that it covers no place to click.
    let legend = format!("viewer.skinSpots.{uid}.legend");
    let folded = |h: &Harness<'_, EffectcraftApp>| h.state().auto.find(&legend).map(|e| e.label.clone());
    assert_eq!(folded(&h).as_deref(), Some("open"));
    let over = rect(&h, &legend).center();
    h.input_mut().events.push(Event::PointerMoved(over));
    h.run_steps(2);
    assert_eq!(folded(&h).as_deref(), Some("folded"));
    let circle = |h: &Harness<'_, EffectcraftApp>, i: usize| {
        h.state().auto.find(&format!("viewer.skinSpots.{uid}.{i}")).map(|e| (e.label.clone(), rect(h, &e.id).center())).unwrap()
    };
    let hint = |h: &Harness<'_, EffectcraftApp>| h.state().auto.find(&format!("viewer.skinSpots.{uid}")).map(|e| e.label.clone()).unwrap_or_default();
    let hover = |h: &mut Harness<'_, EffectcraftApp>, p: egui::Pos2| {
        h.input_mut().events.push(Event::PointerMoved(p));
        h.run_steps(2);
        hint(h)
    };
    let ((hand, c0), (auto, c1), (mole, c2)) = (circle(&h, 0), circle(&h, 1), circle(&h, 2));
    assert_eq!((hand.as_str(), auto.as_str(), mole.as_str()), ("manual left:lost", "auto", "auto mole keep"));
    // The mole: kept until clicked, healed after, kept again.
    assert_eq!(hover(&mut h, c2), "Kept: looks like a mole · Click: heal it");
    click_at(&mut h, c2);
    assert_eq!(spots(&mut h, layer, uid)[2], ("auto".into(), true));
    assert_eq!(circle(&h, 2).0, "auto mole");
    assert_eq!(hover(&mut h, c2), "Click: switch it off, the mark stays");
    click_at(&mut h, c2);
    assert_eq!(spots(&mut h, layer, uid)[2], ("auto".into(), false));
    // An ordinary automatic spot: healed, kept once clicked.
    assert_eq!(hover(&mut h, c1), "Click: switch it off, the mark stays");
    click_at(&mut h, c1);
    assert_eq!(circle(&h, 1).0, "auto keep");
    assert_eq!(hover(&mut h, c1), "Switched off · Click: heal this mark");
    hover_alt(&mut h, c1);
    assert_eq!(hint(&h), "Found by the analysis: it cannot be deleted, only switched off with a click");
    hover_alt(&mut h, c0);
    assert_eq!(hint(&h), "Left alone: lost in a fast move · Alt+click: delete your spot");
    h.input_mut().events.push(Event::ModifiersChanged(Modifiers::NONE));
    h.step();
    // A hand-made spot: a click switches it as well.
    assert_eq!(hover(&mut h, c0), "Left alone: lost in a fast move · Your spot · Click: switch it off · Alt+click: delete it");
    h.state_mut().session.execute("skin.spot.set", json!({"layer": layer, "effect": uid, "index": 0, "enabled": false})).unwrap();
    h.run_steps(2);
    assert_eq!(circle(&h, 0).0, "manual keep left:lost");
    assert_eq!(hover(&mut h, c0), "Left alone: lost in a fast move · Your spot, switched off · Click: switch it on · Alt+click: delete it");
    // Elsewhere on the layer: heal, or with Alt keep (here refused: the fake networks find no mesh).
    let empty = c1 + vec2(0.0, (c2.y - c1.y) / 2.0) + vec2(-((c1.x - c0.x).abs() / 3.0), 0.0);
    assert_eq!(hover(&mut h, empty), "Click: heal this place");
    hover_alt(&mut h, empty);
    assert_eq!(hint(&h), "Alt+click: protect this mark, the retouch will not touch it");
    let steps = h.state().session.history.undo.len();
    for pressed in [true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: empty, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::ALT });
        h.step();
    }
    h.run_steps(2);
    h.input_mut().events.push(Event::ModifiersChanged(Modifiers::NONE));
    h.step();
    assert!(h.state().ui.status.contains("mesh"), "{}", h.state().ui.status);
    assert_eq!(h.state().session.history.undo.len(), steps);
}

/// The viewer showing a composition without the armed layer ends the Edit Spots mode, and its hint
/// in the status line with it.
#[test]
fn edit_spots_ends_with_its_hint_when_another_comp_is_shown() {
    let _slot = hold_slot();
    skin_retouch::set_models(None, Some(Arc::new(AllSkin(0))));
    let mut s = Session::default();
    let (_, _, uid) = analysed_face(&mut s);
    let mut h = Harness::builder()
        .with_size(egui::vec2(1600.0, 1000.0))
        .with_context_setup(effectcraft_ui_egui::framework::install_headless)
        .build_eframe(move |_| EffectcraftApp::new(s));
    h.state_mut().show_panel(PanelKind::EffectControls);
    h.run_steps(3);
    click(&mut h, &format!("effectControls.skin.{uid}.editSpots"));
    assert!(h.state().ui.fx_pick.is_some());
    assert!(h.state().ui.status.starts_with("Edit Spots is on"), "{}", h.state().ui.status);
    h.state_mut().session.execute("comp.new", json!({"name": "Other", "width": 320, "height": 240, "frameRate": 25, "duration": 2})).unwrap();
    h.run_steps(3);
    assert!(h.state().ui.fx_pick.is_none(), "the mode ends");
    assert!(!h.state().ui.status.starts_with("Edit Spots is on"), "{}", h.state().ui.status);
}

/// The Edit Spots hook names the comp of the viewer it draws in (the engine's commands otherwise
/// act on the active comp): with another comp active, the circles are still of the viewer's
/// layer, and a click switches that layer's spot.
#[test]
fn edit_spots_works_on_the_viewers_comp() {
    use effectcraft_engine::geom::Mat3;
    use effectcraft_ui_egui::panels::{skin_spots_tool, viewer::ViewerMap};
    let _slot = hold_slot();
    skin_retouch::set_models(None, Some(Arc::new(AllSkin(0))));
    let mut s = Session::default();
    let (skin_comp, layer, uid) = analysed_face(&mut s);
    // Another comp is the active one.
    s.execute("comp.new", json!({"name": "Other", "width": 320, "height": 240, "frameRate": 25, "duration": 2})).unwrap();
    s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080", "width": 320, "height": 240})).unwrap();
    assert_ne!(s.active_comp_id().map(|c| c.0), Some(skin_comp));
    let mut app = EffectcraftApp::new(s);
    let pick = effectcraft_ui_egui::state::FxPick { kind: skin_spots_tool::KIND.into(), layer, prop: uid, name: "Skin Retouch".into() };
    app.ui.fx_pick = Some(pick.clone());
    let ctx = egui::Context::default();
    let area = Rect::from_min_size(pos2(0.0, 0.0), vec2(320.0, 240.0));
    let map = ViewerMap { origin: pos2(0.0, 0.0), zoom: 1.0, comp: [320.0, 240.0], area };
    // One viewer pass over the Skin comp at time 0, its layer's effect space mapped 1:1.
    let pass = |app: &mut EffectcraftApp, events: Vec<Event>| {
        let project = app.session.project.clone();
        let cid = effectcraft_engine::project::ItemId(skin_comp);
        let comp = project.comp(cid).unwrap();
        let l = comp.layer(effectcraft_engine::project::LayerId(layer)).unwrap();
        let ectx = effectcraft_engine::render::EvalCtx::new(&project, cid, comp, effectcraft_engine::time::Tick::ZERO);
        let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(640.0, 480.0))), events, ..Default::default() };
        let mut out = ctx.run_ui(input, |ui| {
            let painter = ui.painter().clone();
            skin_spots_tool::viewer_hook(app, ui, &painter, &map, &ectx, l, &Mat3::IDENTITY, &pick);
        });
        out.textures_delta.clear();
    };
    pass(&mut app, vec![]);
    let circle = |app: &EffectcraftApp, i: usize| {
        app.auto.find(&format!("viewer.skinSpots.{uid}.{i}")).map(|e| (e.label.clone(), pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)))
    };
    let (label, at) = circle(&app, 1).expect("the automatic spot's circle, read from the viewer's comp");
    assert_eq!(label, "auto");
    assert!(at.distance(pos2(100.5, 80.5)) < 1.0, "{at:?}");
    // A click on it switches the Skin comp's spot off.
    pass(&mut app, vec![Event::PointerMoved(at)]);
    for pressed in [true, false] {
        pass(&mut app, vec![Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE }]);
    }
    assert!(app.ui.status.is_empty(), "{}", app.ui.status);
    let r = app.session.execute("skin.spots", json!({"comp": skin_comp, "layer": layer, "effect": uid})).unwrap();
    assert_eq!(r["spots"][1]["enabled"], false, "{r}");
}

/// Edit Spots on a clip that shows two faces: both are outlined. A click on a retouched face
/// adds a spot, one on someone left in the background does nothing. With Ctrl it asks for that face
/// alone (here refused: the fake networks find no face), and on the only one for every face again.
#[test]
fn edit_spots_chooses_between_two_faces() {
    const CTRL: Modifiers = Modifiers { ctrl: true, command: true, ..Modifiers::NONE };
    use skin_retouch::faces::{ClipFaces, Face, Scene};
    let _slot = hold_slot();
    skin_retouch::set_models(None, Some(Arc::new(AllSkin(0))));
    let mut s = Session::default();
    let (_, layer, uid) = analysed_face(&mut s);
    let cid = s.active_comp_id().unwrap();
    s.edit("faces", None, |p, _| {
        let g = p.comp_mut(cid).unwrap().layer_mut(effectcraft_engine::project::LayerId(layer)).unwrap().props.find_group_mut(uid).unwrap();
        let v = &mut g.get_mut(skin_retouch::SPOTS).unwrap().value;
        let effectcraft_engine::keyframe::Value::Str(text) = v else { panic!("no text") };
        let mut t = skin_retouch::spots::HealTracks::decode(text).unwrap();
        let scene = Scene { chosen: Face { x: 100.0, y: 120.0, h: 100.0 }, seen: true, others: vec![Face { x: 250.0, y: 120.0, h: 100.0 }] };
        t.faces = vec![ClipFaces { frames: vec![Some(scene); 50] }];
        *text = t.encode();
        Ok(())
    })
    .unwrap();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1600.0, 1000.0))
        .with_context_setup(effectcraft_ui_egui::framework::install_headless)
        .build_eframe(move |_| EffectcraftApp::new(s));
    h.state_mut().show_panel(PanelKind::EffectControls);
    h.run_steps(3);
    click(&mut h, &format!("effectControls.skin.{uid}.editSpots"));
    let (mine, other) = (rect(&h, &format!("viewer.skinSpots.{uid}.face.0")), rect(&h, &format!("viewer.skinSpots.{uid}.face.alone.0")));
    assert!(mine.max.x < other.min.x && (mine.width() - other.width()).abs() < 1.0, "{mine:?} {other:?}");
    let hover = |h: &mut Harness<'_, EffectcraftApp>, p: egui::Pos2| {
        h.input_mut().events.push(Event::PointerMoved(p));
        h.run_steps(2);
        h.state().auto.find(&format!("viewer.skinSpots.{uid}")).map(|e| e.label.clone()).unwrap_or_default()
    };
    assert_eq!(hover(&mut h, mine.center()), "Click: heal this place");
    assert!(hover(&mut h, other.center()).starts_with("In the background, left as it is"));
    let steps = h.state().session.history.undo.len();
    click_at(&mut h, other.center());
    assert_eq!(h.state().session.history.undo.len(), steps);
    click_with(&mut h, other.center(), CTRL);
    assert!(h.state().ui.status.contains("face was found at this place"), "{}", h.state().ui.status);
    assert_eq!(h.state().session.history.undo.len(), steps);
    let ctrl = |h: &mut Harness<'_, EffectcraftApp>, on: bool| {
        h.input_mut().events.push(Event::ModifiersChanged(if on { CTRL } else { Modifiers::NONE }));
        h.run_steps(1);
    };
    ctrl(&mut h, true);
    assert_eq!(hover(&mut h, mine.center()), "Ctrl+click: retouch this face alone");
    // Chosen by hand (the analysis put back as it was), the same click goes back to every face.
    {
        let s = &mut h.state_mut().session;
        let p = Arc::make_mut(&mut s.project);
        let g = p.comp_mut(cid).unwrap().layer_mut(effectcraft_engine::project::LayerId(layer)).unwrap().props.find_group_mut(uid).unwrap();
        g.get_mut(skin_retouch::FACES).unwrap().value = effectcraft_engine::keyframe::Value::Str("0,100,120,100".into());
        s.revision += 1;
    }
    assert_eq!(hover(&mut h, mine.center()), "Ctrl+click: retouch every face again");
    ctrl(&mut h, false);
    assert_eq!(hover(&mut h, other.center()), "Another face, left as it is · Click: retouch this face instead");
    // Off every known face Ctrl adds no spot.
    let steps = h.state().session.history.undo.len();
    click_with(&mut h, egui::pos2(mine.center().x, mine.max.y + 0.4 * mine.height()), CTRL);
    assert_eq!(h.state().session.history.undo.len(), steps);
    click_with(&mut h, mine.center(), CTRL);
    assert!(h.state().ui.status.contains("Every face is retouched again"), "{}", h.state().ui.status);
    ctrl(&mut h, false);
}
