//! Skin Retouch's clip analysis commands (Effect Controls' Analyze / Cancel), its status query,
//! and the spots chosen by hand: added at a frame point (healed or kept), switched between healed
//! and kept, removed, listed.
//! The spot commands are what a viewer overlay and an agent both work with: `skin.spots` gives
//! every spot's index and place at a time, the others take that index.

use effectcraft_effects::skin_retouch::spots::{HealTracks, LeftAlone, MAX_MANUAL, ManualSpot, UV_SIZE, UvMap, list_spots, person_of, same_mark};
use effectcraft_effects::skin_retouch::{self, FACES, SPOTS, SPOTS_MANUAL, SPOTS_OFF, faces};
use effectcraft_project::{ItemId, Layer, LayerId, Uid};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::{CommandSpec, b_p, bad, f_p, has_comp};
use crate::skin_spots::{choices_of, is_skin, picks_of, str_of, untracked};
use crate::{EngineError, Result, Session, cmd, query};

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "skin.analyze",
            "Analyze",
            [],
            None,
            "{layer?, effect?: uid|name|index, wait?: block until done} — five steps: the faces, the blemishes, following them, checking them twice (each blemish healed in every frame or left alone)",
            has_comp,
            skin_analyze
        ),
        cmd!("skin.cancel", "Cancel", [], None, "{}", is_analyzing, |s, _| Ok(json!({"stopped": s.cancel_skin()}))),
        query!(
            "skin.status",
            "Skin Retouch Analysis Status",
            "{layer?, effect?} — progress, and the stored analysis: spots, healed (enabled and healed), leftAlone (enabled and left alone), kept (marks the retouch leaves alone: moles by default, and those the user keeps), moles (spots kept by default because they look like moles), switchedOff (spots the user keeps: hand-made and automatic ones)",
            skin_status
        ),
        query!(
            "skin.spots",
            "Skin Retouch Spots",
            "{layer?, effect?, time?: comp seconds} — every spot: index, kind (auto or manual), mole (an automatic spot kept by default because it looks like a mole), action (heal: the retouch heals it; keep: the retouch leaves it alone, the soft filter included), enabled (action is heal), uv, tracked, healed (the analysis heals it where its action is heal), pending (made by hand and not followed through the clip yet: healed on the clicked frame alone), left (why it is left alone in every frame: no_mark, lost, edge; or null), place (x, y, r in layer px, alpha and amount at that time, or null: the mark's exact place where it is healed then, else the tracker's), track (the tracker's place: x, y, r, alpha, or null)",
            spots_list
        ),
        cmd!(
            "skin.spot.add",
            "Add Blemish",
            [],
            None,
            "{layer?, effect?, time?: comp seconds, x?: layer px on that frame, y?, radius?: layer px, u?: face layout UV px instead of x and y, v?, r?, keep?: true to keep the mark (the retouch leaves it alone) instead of healing it, wait?} — healed (or kept) through the clip once a background job has followed it",
            has_comp,
            spot_add
        ),
        cmd!(
            "skin.spot.set",
            "Switch Blemish",
            [],
            None,
            "{layer?, effect?, index, enabled} — any spot of skin.spots: enabled true heals it, false keeps it (the retouch leaves it alone); a mole is kept by default",
            has_comp,
            spot_set
        ),
        query!(
            "skin.faces",
            "Skin Retouch Faces",
            "{layer?, effect?, time?: comp seconds} — in a clip that shows several faces at once: the faces at that time (x, y, height in layer px; chosen: the retouch works on it, on every one unless one was chosen by hand; seen: false where it is only the face's last known place), and picks, how many clicks chose one. No faces: the clip shows one at a time, or is not analysed yet",
            faces_list
        ),
        cmd!(
            "skin.face.choose",
            "Choose Face",
            [],
            None,
            "{layer?, effect?, time?: comp seconds, x, y: layer px of a face on that frame, wait?} — the retouch works on this face alone in its shot, and on the same place's face or the most prominent one in the others, instead of on every face; the clip is analysed again",
            has_comp,
            face_choose
        ),
        cmd!(
            "skin.face.reset",
            "Retouch All Faces",
            [],
            None,
            "{layer?, effect?, wait?} — forget the faces chosen by hand and retouch every one",
            has_comp,
            face_reset
        ),
        cmd!("skin.spot.remove", "Remove Blemish", [], None, "{layer?, effect?, index} — a spot made by hand", has_comp, spot_remove),
    ]
}

fn is_analyzing(s: &Session) -> std::result::Result<(), String> {
    if s.is_skin_analyzing() { Ok(()) } else { Err("no Skin Retouch analysis is running".into()) }
}

/// (comp, layer, effect uid) of a Skin Retouch: `layer` / `effect` (uid, name or 1-based index
/// among the layer's effects), else a selected one, else the layer's first.
fn skin_p(s: &Session, p: &Value, cmd: &str) -> Result<(ItemId, LayerId, Uid)> {
    let cid = super::comp_id(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let candidates: Vec<LayerId> = match p.get("layer") {
        Some(v) => vec![super::resolve_layer(comp, v).ok_or_else(|| bad(cmd, format!("no layer {v}")))?],
        None => {
            let mut v: Vec<LayerId> = s.state.selected_props.iter().map(|(l, _)| *l).collect();
            v.extend(s.state.selected_layers.iter().copied());
            v.extend(comp.layers.iter().map(|l| l.id));
            v
        }
    };
    for lid in candidates {
        let Some(fx) = comp.layer(lid).and_then(Layer::effects) else { continue };
        let g = match p.get("effect") {
            Some(Value::Number(n)) => {
                let n = n.as_u64().unwrap_or(0);
                fx.groups().find(|g| g.uid == n).or_else(|| fx.groups().nth((n as usize).saturating_sub(1)))
            }
            Some(Value::String(name)) => fx.groups().find(|g| &g.name == name),
            _ => s
                .state
                .selected_props
                .iter()
                .find_map(|(l, u)| (*l == lid).then(|| fx.groups().find(|g| g.uid == *u && is_skin(g))).flatten())
                .or_else(|| fx.groups().find(|g| is_skin(g))),
        };
        if let Some(g) = g.filter(|g| is_skin(g)) {
            return Ok((cid, lid, g.uid));
        }
        if p.get("layer").is_some() {
            break;
        }
    }
    Err(bad(cmd, "no Skin Retouch found (apply Effect ▸ Blur & Sharpen ▸ Skin Retouch first)"))
}

fn skin_analyze(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, lid, uid) = skin_p(s, p, "skin.analyze")?;
    super::group_unlocked(s, cid, vec![lid], "skin.analyze")?;
    let wait = b_p(p, "wait").unwrap_or(false);
    let n = s.start_skin(cid, lid, uid, wait).map_err(EngineError::Other)?;
    if wait && s.skin_result_held() {
        return Err(bad("skin.analyze", crate::skin_spots::HELD));
    }
    let mut out = json!({"layer": lid.0, "effect": uid, "frames": n, "running": s.is_skin_analyzing(), "progress": s.skin_progress()});
    if wait {
        out["status"] = skin_status(s, &json!({"layer": lid.0, "effect": uid, "comp": cid.0}))?;
    }
    Ok(out)
}

fn skin_status(s: &mut Session, p: &Value) -> Result<Value> {
    s.poll_skin(false);
    let progress = s.skin_progress();
    let mut out = json!({"running": s.is_skin_analyzing(), "progress": progress, "banner": progress.as_ref().map(|p| p.banner())});
    out["notice"] = json!(s.skin_analysis_blocked());
    let Ok((cid, lid, uid)) = skin_p(s, p, "skin.status") else { return Ok(out) };
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let layer = comp.layer(lid).ok_or(EngineError::NoComp)?;
    let g = layer.props.find_group(uid).ok_or(EngineError::NoComp)?;
    let text = match g.get(SPOTS).map(|pr| &pr.value) {
        Some(effectcraft_keyframe::Value::Str(t)) => t.as_str(),
        _ => "",
    };
    out["layer"] = json!(lid.0);
    out["effect"] = json!(uid);
    out["analyzed"] = json!(!text.is_empty());
    out["pending"] = json!(s.skin.pending.contains(&(cid, lid, uid)));
    out["analyzing"] = json!(s.is_skin_analyzing() && s.skin_target() == Some((cid, lid, uid)));
    let choices = choices_of(g);
    let queued = s.skin.retrack.contains(&(cid, lid, uid));
    out["manual"] = json!(choices.manual.len());
    // Spots the user keeps (a mole the user heals is no such switch: see `healed`).
    out["switchedOff"] = json!(choices.manual.iter().filter(|m| !m.enabled).count() + choices.off.len());
    out["kept"] = json!(crate::skin_spots::kept_spots(g));
    // Hand-made spots not followed yet: the running job or a queued one follows them, unless the
    // tracker could not (then they stay so) or the user cancelled (until skin.analyze or an add).
    out["untracked"] = json!(untracked(g).len());
    out["queued"] = json!(queued);
    if queued && !s.is_skin_analyzing() {
        out["banner"] = json!("Waiting to follow the new blemishes");
    }
    if text.is_empty() {
        return Ok(out);
    }
    let Some(t) = HealTracks::decode(text) else {
        out["error"] = json!("the stored analysis cannot be read: analyse again");
        return Ok(out);
    };
    let lt = layer.layer_time(s.time_of(cid)).seconds();
    // skin.spots' indices of the followed spots (null: tracks of a hand-made spot removed since).
    let listed = list_spots(Some(&t), &choices);
    let index_of = |k: usize| listed.iter().position(|e| e.track == Some(k));
    out["spots"] = json!(t.spots.len());
    out["moles"] = json!(t.spots.iter().filter(|h| h.keep).count());
    // Switched on and healed by their fit; the others switched on are left alone in every frame.
    out["healed"] = json!(t.spots.iter().filter(|h| !h.pending && choices.enabled(h) && h.heals()).count());
    out["leftAlone"] = json!(t.spots.iter().filter(|h| choices.enabled(h) && !h.heals()).count());
    out["spotIndices"] = json!((0..t.spots.len()).map(index_of).collect::<Vec<_>>());
    out["frames"] = json!(t.frames);
    out["size"] = json!(t.size);
    out["placedFrames"] = json!(t.places());
    out["start"] = json!(t.start);
    out["frameDuration"] = json!(t.frame_duration);
    out["bytes"] = json!(text.len());
    if let Some(i) = t.frame_at(lt) {
        out["frame"] = json!(i);
        let here =
            t.spots.iter().enumerate().filter_map(|(k, s)| s.at(i).map(|q| json!({"index": index_of(k), "x": q[0], "y": q[1], "r": q[2], "alpha": q[3]})));
        out["here"] = json!(here.collect::<Vec<_>>());
    }
    Ok(out)
}

/// The Skin Retouch group of an instance.
fn group(s: &Session, cid: ItemId, lid: LayerId, uid: Uid) -> Result<&effectcraft_project::PropGroup> {
    s.project.comp(cid).and_then(|c| c.layer(lid)).and_then(|l| l.props.find_group(uid)).ok_or(EngineError::NoComp)
}

/// Set hidden string parameters of an instance as one undo step (`merge`: see `Session::edit`).
fn set_texts(s: &mut Session, label: &str, merge: Option<&str>, cid: ItemId, lid: LayerId, uid: Uid, texts: Vec<(&'static str, String)>) -> Result<()> {
    s.edit(label, merge, |p, _| {
        let g = super::layer_mut(p, cid, lid)?.props.find_group_mut(uid).ok_or_else(|| EngineError::Other("the Skin Retouch was removed".into()))?;
        for (m, v) in texts {
            let pr = g.get_mut(m).ok_or_else(|| EngineError::Other(format!("this Skin Retouch has no {m} parameter: save and reopen the project")))?;
            pr.value = effectcraft_keyframe::Value::Str(v);
            pr.keys.clear();
        }
        Ok(())
    })
}

/// The comp time of `time` (seconds), else the comp's current time.
fn time_p(s: &Session, p: &Value, cid: ItemId, cmd: &str) -> Result<Tick> {
    match p.get("time") {
        None => Ok(s.time_of(cid)),
        Some(v) => {
            v.as_f64().filter(|t| t.is_finite() && t.abs() < 1e9).map(Tick::from_seconds_f64).ok_or_else(|| bad(cmd, "time must be a number of seconds"))
        }
    }
}

fn index_p(p: &Value, cmd: &str) -> Result<usize> {
    p.get("index").and_then(Value::as_u64).and_then(|i| usize::try_from(i).ok()).ok_or_else(|| bad(cmd, "index (a whole number from skin.spots) is required"))
}

/// `skin.spots`' name of why a spot is left alone.
fn left_name(l: LeftAlone) -> &'static str {
    match l {
        LeftAlone::NoMark => "no_mark",
        LeftAlone::Lost => "lost",
        LeftAlone::Edge => "edge",
    }
}

/// What the user's choice asks for a spot: healed (`enabled`) or kept.
fn action(enabled: bool) -> &'static str {
    if enabled { "heal" } else { "keep" }
}

fn spots_list(s: &mut Session, p: &Value) -> Result<Value> {
    s.poll_skin(false);
    let (cid, lid, uid) = skin_p(s, p, "skin.spots")?;
    let t = time_p(s, p, cid, "skin.spots")?;
    let layer = s.project.comp(cid).and_then(|c| c.layer(lid)).ok_or(EngineError::NoComp)?;
    let g = group(s, cid, lid, uid)?;
    let tracks = skin_retouch::heal_tracks_of(str_of(g, SPOTS));
    let choices = choices_of(g);
    let frame = tracks.as_ref().and_then(|tr| tr.frame_at(layer.layer_time(t).seconds()));
    let list: Vec<Value> = list_spots(tracks.as_deref(), &choices)
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let spot = e.track.and_then(|k| tracks.as_ref()?.spots.get(k));
            let track = spot.and_then(|s| s.at(frame?));
            // Where it is healed, the patch sits on the mark itself, not on the tracker's guess.
            let exact = spot.filter(|s| s.heals()).and_then(|s| s.fit.as_ref()?.at(frame?));
            let place = track.map(|q| {
                let (x, y, amount) = exact.map_or((q[0], q[1], 0.0), |f| (f[0], f[1], f[6]));
                json!({"x": x, "y": y, "r": q[2], "alpha": q[3], "amount": amount})
            });
            json!({
                "index": i,
                "kind": if e.manual { "manual" } else { "auto" },
                "mole": e.mole,
                "action": action(e.enabled),
                "enabled": e.enabled,
                "uv": e.uv,
                "tracked": spot.is_some_and(|s| !s.pending),
                "pending": spot.is_none_or(|s| s.pending),
                "healed": e.heals(),
                "left": e.left.map(left_name),
                "place": place,
                "track": track.map(|q| json!({"x": q[0], "y": q[1], "r": q[2], "alpha": q[3]})),
            })
        })
        .collect();
    Ok(json!({"layer": lid.0, "effect": uid, "analyzed": !str_of(g, SPOTS).is_empty(), "frame": frame, "spots": list}))
}

fn faces_list(s: &mut Session, p: &Value) -> Result<Value> {
    s.poll_skin(false);
    let (cid, lid, uid) = skin_p(s, p, "skin.faces")?;
    let t = time_p(s, p, cid, "skin.faces")?;
    let picks = picks_of(group(s, cid, lid, uid)?).len();
    let one = |f: &faces::Face, chosen: bool, seen: bool| json!({"x": f.x, "y": f.y, "height": f.h, "chosen": chosen, "seen": seen});
    let scenes: Vec<faces::Scene> = s.skin_people((cid, lid, uid), t).into_iter().map(|(_, c)| c).collect();
    let alone = faces::left_alone(&scenes);
    let list: Vec<Value> = scenes.iter().map(|c| one(&c.chosen, true, c.seen)).chain(alone.iter().map(|f| one(f, false, true))).collect();
    Ok(json!({"layer": lid.0, "effect": uid, "faces": list, "picks": picks}))
}

/// Set the instance's chosen faces (its analysis goes, inside the same step, and is queued).
fn set_faces(s: &mut Session, p: &Value, label: &str, target: (ItemId, LayerId, Uid), picks: &[faces::FacePick]) -> Result<Value> {
    let (cid, lid, uid) = target;
    set_texts(s, label, None, cid, lid, uid, vec![(FACES, faces::encode_picks(picks))])?;
    if b_p(p, "wait").unwrap_or(false) {
        return skin_analyze(s, &json!({"comp": cid.0, "layer": lid.0, "effect": uid, "wait": true}));
    }
    Ok(json!({"layer": lid.0, "effect": uid, "picks": picks.len(), "changed": true}))
}

fn face_choose(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "skin.face.choose";
    let target @ (cid, lid, uid) = skin_p(s, p, CMD)?;
    super::group_unlocked(s, cid, vec![lid], CMD)?;
    let (Some(x), Some(y)) = (f_p(p, "x"), f_p(p, "y")) else { return Err(bad(CMD, "x and y (layer pixels) are required")) };
    let t = time_p(s, p, cid, CMD)?;
    s.ensure_skin_models(b_p(p, "wait").unwrap_or(false)).map_err(|e| bad(CMD, e))?;
    let pick = s.skin_face_at(target, t, x, y).map_err(|e| bad(CMD, e))?;
    let chosen = !picks_of(group(s, cid, lid, uid)?).is_empty();
    if chosen && s.skin_people(target, t).iter().any(|(_, c)| c.is_chosen(&pick.face)) {
        // (chosen by an earlier call whose analysis was not made: `wait` still means it)
        if b_p(p, "wait").unwrap_or(false) && !crate::skin_spots::analysis_current(&s.project, target) {
            return skin_analyze(s, &json!({"comp": cid.0, "layer": lid.0, "effect": uid, "wait": true}));
        }
        return Ok(json!({"layer": lid.0, "effect": uid, "changed": false}));
    }
    let mut picks = picks_of(group(s, cid, lid, uid)?);
    picks.push(pick);
    set_faces(s, p, "Choose Face", target, &picks)
}

fn face_reset(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "skin.face.reset";
    let target @ (cid, lid, uid) = skin_p(s, p, CMD)?;
    super::group_unlocked(s, cid, vec![lid], CMD)?;
    if str_of(group(s, cid, lid, uid)?, FACES).is_empty() {
        return Ok(json!({"layer": lid.0, "effect": uid, "changed": false}));
    }
    set_faces(s, p, "Retouch All Faces", target, &[])
}

fn spot_add(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "skin.spot.add";
    let (cid, lid, uid) = skin_p(s, p, CMD)?;
    super::group_unlocked(s, cid, vec![lid], CMD)?;
    let wait = b_p(p, "wait").unwrap_or(false);
    let keep = match p.get("keep") {
        None | Some(Value::Null) => false,
        Some(v) => v.as_bool().ok_or_else(|| bad(CMD, "keep must be true or false"))?,
    };
    let mut at_once = None;
    let spot = if p.get("u").is_some() || p.get("v").is_some() {
        let (Some(u), Some(v)) = (f_p(p, "u"), f_p(p, "v")) else { return Err(bad(CMD, "u and v (face layout UV pixels) go together")) };
        let r = match p.get("r") {
            None => UvMap::canonical().map_or(12.0, |m| m.manual_r()),
            Some(r) => r.as_f64().ok_or_else(|| bad(CMD, "r must be a number"))? as f32,
        };
        // (every person after the first has a layout beside the last one's)
        let people = skin_retouch::heal_tracks_of(str_of(group(s, cid, lid, uid)?, SPOTS)).map_or(1, |t| t.faces.len().max(1));
        ManualSpot::new(u as f32, v as f32, r)
            .filter(|m| person_of(m.u).0 < people)
            .ok_or_else(|| bad(CMD, format!("u, v, r is not a place on the face layout (u 0..{}, v 0..{UV_SIZE}, r above 0)", people * UV_SIZE)))?
    } else {
        let (Some(x), Some(y)) = (f_p(p, "x"), f_p(p, "y")) else { return Err(bad(CMD, "x and y (layer pixels), or u and v (face layout), are required")) };
        let radius = match p.get("radius") {
            None => None,
            Some(r) => Some(r.as_f64().ok_or_else(|| bad(CMD, "radius must be a number"))?),
        };
        let t = time_p(s, p, cid, CMD)?;
        s.ensure_skin_models(wait).map_err(|e| bad(CMD, e))?;
        let (spot, now) = s.skin_spot_at(cid, lid, uid, t, x, y, radius).map_err(|e| bad(CMD, e))?;
        at_once = now.map(|n| (t, n));
        spot
    };
    let g = group(s, cid, lid, uid)?;
    let mut choices = choices_of(g);
    if choices.manual.len() >= MAX_MANUAL {
        return Err(bad(CMD, format!("this Skin Retouch has {MAX_MANUAL} spots made by hand already: remove one first")));
    }
    if let Some(k) = choices.manual.iter().position(|m| same_mark(m.uv(), spot.uv())) {
        // One not followed has no circle in the viewer: say how to get at it.
        if untracked(g).contains(&k) {
            return Err(bad(
                CMD,
                format!(
                    "there is a spot made by hand there already (index {k}), not followed yet: Analyze (skin.analyze) follows it, after which its circle (or skin.spot.remove) removes it"
                ),
            ));
        }
        return Err(bad(CMD, format!("there is a spot made by hand there already (index {k})")));
    }
    // Waiting: the models are made ready first (as for a frame point), so a spot that cannot be
    // followed now is not added.
    if wait {
        s.ensure_skin_models(true).map_err(|e| bad(CMD, e))?;
        if let Some(why) = s.skin_analysis_blocked() {
            return Err(bad(CMD, why));
        }
    }
    // A kept mark is a hand-made spot switched off: followed all the same, never patched.
    choices.manual.push(ManualSpot { enabled: !keep, ..spot });
    let index = choices.manual.len() - 1;
    let mut texts = vec![(SPOTS_MANUAL, choices.manual_text())];
    // Healed on the clicked frame right away; the job then does the clip.
    if let Some(t) = at_once.and_then(|(t, n)| s.with_pending_spot((cid, lid, uid), t, index, n)) {
        texts.push((SPOTS, t));
    }
    // The add is the whole undo step: the tracks its job writes are no step (see `skin_spots`).
    set_texts(s, if keep { "Keep Mark" } else { "Add Blemish" }, None, cid, lid, uid, texts)?;
    let mut out = json!({"layer": lid.0, "effect": uid, "index": index, "uv": spot.uv(), "action": action(!keep)});
    // The spot is added either way; following it may wait (models) or fail (the layer).
    match s.follow_skin_spots(cid, lid, uid, wait) {
        Ok(started) => out["started"] = json!(started),
        Err(e) if wait => return Err(bad(CMD, format!("the spot was added (index {index}; undo removes it) but cannot be followed: {e}"))),
        Err(e) => out["followError"] = json!(e),
    }
    // Waited for (the job ran here), the spot ends followed or the answer says why not.
    if wait && untracked(group(s, cid, lid, uid)?).contains(&index) {
        let held = s.skin_result_held().then(|| crate::skin_spots::HELD.to_string());
        let why = held.or_else(|| s.skin.last_failure.clone()).unwrap_or_else(|| "the tracker could not follow it through the clip".into());
        return Err(bad(CMD, format!("the spot was added (index {index}; undo removes it) but was not followed: {why}")));
    }
    out["queued"] = json!(s.skin.retrack.contains(&(cid, lid, uid)) || s.skin.pending.contains(&(cid, lid, uid)));
    out["running"] = json!(s.is_skin_analyzing());
    out["progress"] = json!(s.skin_progress());
    if wait {
        out["status"] = skin_status(s, &json!({"layer": lid.0, "effect": uid, "comp": cid.0}))?;
    }
    Ok(out)
}

fn spot_set(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "skin.spot.set";
    let (cid, lid, uid) = skin_p(s, p, CMD)?;
    super::group_unlocked(s, cid, vec![lid], CMD)?;
    let index = index_p(p, CMD)?;
    let enabled = b_p(p, "enabled").ok_or_else(|| bad(CMD, "enabled (true or false) is required"))?;
    let g = group(s, cid, lid, uid)?;
    let tracks = skin_retouch::heal_tracks_of(str_of(g, SPOTS));
    let mut choices = choices_of(g);
    let list = list_spots(tracks.as_deref(), &choices);
    let e = *list.get(index).ok_or_else(|| bad(CMD, format!("no spot {index}: this Skin Retouch has {} (see skin.spots)", list.len())))?;
    // Switching is a render-time choice: nothing is followed again.
    let text = if e.manual {
        if let Some(m) = choices.manual.get_mut(index) {
            m.enabled = enabled;
        }
        (SPOTS_MANUAL, choices.manual_text())
    } else {
        choices.set_auto(e.uv, e.mole, enabled);
        (SPOTS_OFF, choices.off_text())
    };
    set_texts(s, if enabled { "Switch Blemish On" } else { "Switch Blemish Off" }, None, cid, lid, uid, vec![text])?;
    Ok(
        json!({"layer": lid.0, "effect": uid, "index": index, "kind": if e.manual { "manual" } else { "auto" }, "mole": e.mole, "action": action(enabled), "enabled": enabled}),
    )
}

fn spot_remove(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "skin.spot.remove";
    let (cid, lid, uid) = skin_p(s, p, CMD)?;
    super::group_unlocked(s, cid, vec![lid], CMD)?;
    let index = index_p(p, CMD)?;
    let g = group(s, cid, lid, uid)?;
    let mut choices = choices_of(g);
    let total = list_spots(skin_retouch::heal_tracks_of(str_of(g, SPOTS)).as_deref(), &choices).len();
    if index >= total {
        return Err(bad(CMD, format!("no spot {index}: this Skin Retouch has {total} (see skin.spots)")));
    }
    if index >= choices.manual.len() {
        return Err(bad(CMD, format!("spot {index} was found by the analysis: keep it with skin.spot.set (enabled false) instead")));
    }
    // Its tracks go with it, in the same step: left in the analysis they would be taken for a spot
    // made again at that place (and size) later, which then would not be followed afresh.
    let mut texts = vec![];
    if let Some(mut t) = HealTracks::decode(str_of(g, SPOTS)) {
        let n = t.spots.len();
        t.spots.retain(|h| choices.manual_of(h) != Some(index));
        if t.spots.len() != n {
            texts.push((SPOTS, t.encode()));
        }
    }
    choices.manual.remove(index);
    texts.push((SPOTS_MANUAL, choices.manual_text()));
    set_texts(s, "Remove Blemish", None, cid, lid, uid, texts)?;
    Ok(json!({"layer": lid.0, "effect": uid, "removed": index, "manual": choices.manual.len()}))
}
