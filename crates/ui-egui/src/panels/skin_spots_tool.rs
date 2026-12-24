//! Skin Retouch's Edit Spots mode in the Composition viewer. The Edit Spots button of the effect's
//! Effect Controls editor arms it ([`toggle`]: an [`FxPick`] of [`KIND`] naming the instance, as
//! the Cryptomatte eyedropper arms its own pick). While it is armed and the instance's layer is in
//! the viewer at the current time, the viewer draws a circle at every spot `skin.spots` places on
//! the shown frame. Two looks, told apart at a glance by line and colour: a spot the retouch heals
//! is a solid circle (automatic ones white, hand-made ones in the accent colour), a mark it keeps
//! (leaves alone: a mole the analysis found, or a mark the user keeps) a dashed light-blue one.
//! Light blue is the colour skin has least of, so the dashes read on a dark mole and on pale skin
//! alike, over a dark edge like every circle; a kept circle is never dimmed (the dimmed dashes
//! of switched-off spots all but vanished on a mole). Hand-made ones carry a dot in the middle;
//! healed ones the analysis leaves alone in every frame are faint, their reason in the hover's
//! hint. A healed spot's circle sits on the mark's exact place (the fit's), not on the tracker's
//! guess. A click with the Selection tool:
//! - on a circle switches the spot between healed and kept (`skin.spot.set`; a mole is kept until
//!   clicked). Nothing is calculated for that, so the mark can be compared with and without;
//! - on a hand-made spot's circle with Alt held deletes it (`skin.spot.remove`); the analysis' own
//!   spots can only be switched off;
//! - elsewhere on the layer adds a spot there, on the frame shown (`skin.spot.add`): healed, or kept
//!   with Alt held (`keep`).
//!
//! In a clip that shows several faces at once the retouched ones are outlined, those left alone with
//! dashes. A click with Ctrl held on a face leaves only that one (`skin.face.choose`), the same on
//! the only one goes back to every face (`skin.face.reset`). While one is chosen, a click on another
//! face makes that the one.
//!
//! The chip at the viewer's top left says what a click at the pointer does (the circle highlighted)
//! and how far the following of a new spot is; the list at the bottom left what every click does
//! ([`legend`]). The mode
//! stays armed until Esc or the button again. Space, the Hand and Zoom tools and every other tool
//! keep the viewer's clicks (the circles stay drawn); the middle button pans and the right one opens
//! the viewer's menu.
//!
//! Places are in the instance's layer pixels (effect space, as effect points are; pixel centres on
//! whole numbers, as `skin.spots` reports them and `skin.spot.add` takes them), mapped through the
//! viewer's layer → comp matrix, so layer transforms, the 3D view and effects that move the
//! effect space are taken into account.

use effectcraft_engine::effects::skin_retouch::FACES;
use effectcraft_engine::effects::skin_retouch::faces::{self, Face, Scene};
use effectcraft_engine::geom::Mat3;
use effectcraft_engine::project::{GroupKind, Layer};
use effectcraft_engine::render::EvalCtx;
use effectcraft_engine::time::Tick;
use egui::{Color32, Pos2, Rect, Sense, Stroke, pos2, vec2};
use serde_json::{Value, json};

use super::fx_widgets as fw;
use crate::EffectcraftApp;
use crate::i18n::{tr, tr_args};
use crate::state::{FxPick, Tool};
use crate::theme::Tokens;

/// [`FxPick::kind`] of the Edit Spots mode; its `prop` is the effect instance's uid.
pub const KIND: &str = "skinSpots";

/// The status line's hint while the mode is armed.
const ARMED: &str = "Edit Spots is on: what the clicks do is written in the viewer · Esc: finish";

/// What every click does: the click, and what comes of it.
const LEGEND: [(&str, &str); 7] = [
    ("Click on skin", "heal this place"),
    ("Click a circle", "switch the spot off or on, at once"),
    ("Alt+click your circle", "delete your spot"),
    ("Alt+click on skin", "protect a mole or mark from the retouch"),
    ("Solid circle", "healed"),
    ("Dashed circle", "switched off, left as it is"),
    ("Esc", "finish"),
];

/// The list's first line where the frame shows several faces.
const FACE_LEGEND: (&str, &str) = ("Ctrl+click a face", "retouch this face alone; again: every face");

/// Why a click does nothing: Ctrl held where no face is known, no Ctrl on someone in the background.
const NO_FACE: &str = "Ctrl+click chooses a face in a clip that shows several, once it is analyzed";
const BACKGROUND: &str = "In the background, left as it is · Ctrl+click: retouch this face alone";

/// The outline of a face around the middle of its mesh, in face heights.
const OUTLINE: [f64; 2] = [0.42, 0.56];

/// Points around a circle within which a click is the circle's.
const SLACK: f32 = 2.0;

/// The smallest circle drawn: one can be seen dashed, and clicked, in a viewer zoomed out.
const SMALLEST: f32 = 6.0;

/// The colour of a kept mark's dashed circle.
const KEPT: Color32 = Color32::from_rgb(120, 205, 255);

/// One spot placed on the shown frame.
#[derive(Clone, Debug)]
struct Spot {
    index: usize,
    manual: bool,
    /// An automatic spot kept by default (it looks like a mole).
    mole: bool,
    /// Healed (`skin.spots`' action `heal`); `false`: kept.
    enabled: bool,
    /// Why the analysis heals it in no frame (`skin.spots`' `left`, "unchecked" when it is not
    /// fitted); `None`: healed.
    left: Option<String>,
    /// Added just now: healed on the clicked frame, not followed through the clip yet.
    pending: bool,
    /// Centre (the mark's exact place where it is healed) and radius in layer pixels.
    at: [f64; 2],
    r: f64,
}

/// The short reason shown for a spot left alone.
fn reason(left: &str) -> &'static str {
    match left {
        "edge" => tr("Left alone: too close to the face's edge or hair"),
        "lost" => tr("Left alone: lost in a fast move"),
        "no_mark" => tr("Left alone: no mark found here"),
        _ => tr("Not checked yet: click Analyze"),
    }
}

/// The spots of the frame shown, kept until the project, the time or the instance changes.
#[derive(Clone, Default)]
struct Cache {
    key: Option<(u64, Tick, u64, u64, u64)>,
    spots: Vec<Spot>,
    /// The people retouched in the frame, in a clip that shows several faces.
    scenes: Vec<Scene>,
    /// One of them was chosen by hand.
    picked: bool,
}

/// What a click at the pointer does.
#[derive(Clone, Copy, PartialEq)]
enum Click {
    /// Add a spot at this layer pixel: healed, or kept (`true`, Alt held).
    Add([f64; 2], bool),
    /// Make spot `index` healed (`true`) or kept.
    Switch(usize, bool),
    /// Delete the hand-made spot `index` (Alt held).
    Remove(usize),
    /// Alt on the analysis' own spot `index`: nothing to delete.
    Fixed(usize),
    /// Work on the face at this layer pixel alone.
    Face([f64; 2]),
    /// Work on every face again.
    Everyone,
    /// Off the layer: nothing.
    Outside,
    /// Nothing, and why.
    Nothing(&'static str),
}

impl Click {
    /// The spot whose circle it is on.
    fn spot(self) -> Option<usize> {
        match self {
            Click::Switch(i, _) | Click::Remove(i) | Click::Fixed(i) => Some(i),
            Click::Add(..) | Click::Face(_) | Click::Everyone | Click::Outside | Click::Nothing(_) => None,
        }
    }
}

/// Whether the Edit Spots mode is armed for instance `effect` of `layer`.
pub fn armed(app: &EffectcraftApp, layer: u64, effect: u64) -> bool {
    app.ui.fx_pick.as_ref().is_some_and(|p| p.kind == KIND && p.layer == layer && p.prop == effect)
}

/// Arm the mode for an instance (any other pick ends), or end it when it is armed for it.
pub fn toggle(app: &mut EffectcraftApp, layer: &Layer, effect: u64, name: &str) {
    if armed(app, layer.id.0, effect) {
        end(app);
    } else {
        app.ui.fx_pick = Some(FxPick { kind: KIND.into(), layer: layer.id.0, prop: effect, name: name.to_string() });
        app.ui.text_color_pick = None;
        app.ui.status = tr(ARMED).to_string();
    }
}

/// End the mode, and its hint in the status line with it.
pub fn end(app: &mut EffectcraftApp) {
    app.ui.fx_pick = None;
    app.ui.status.clear();
}

/// The spots `skin.spots` places on the frame at comp time `time` (none when it fails). Every
/// command names the viewer's comp: the active one may be another.
fn placed(app: &mut EffectcraftApp, comp: u64, layer: u64, effect: u64, time: f64) -> Vec<Spot> {
    let Ok(v) = app.session.execute("skin.spots", json!({"comp": comp, "layer": layer, "effect": effect, "time": time})) else { return vec![] };
    let list = v.get("spots").and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
    list.iter()
        .filter_map(|e| {
            let p = e.get("place").filter(|p| p.is_object())?;
            Some(Spot {
                index: usize::try_from(e.get("index")?.as_u64()?).ok()?,
                manual: e.get("kind").and_then(Value::as_str) == Some("manual"),
                mole: e.get("mole").and_then(Value::as_bool).unwrap_or(false),
                enabled: e.get("enabled").and_then(Value::as_bool).unwrap_or(true),
                left: match e.get("healed").and_then(Value::as_bool) {
                    Some(false) => Some(e.get("left").and_then(Value::as_str).unwrap_or("unchecked").to_string()),
                    _ => None,
                },
                pending: e.get("pending").and_then(Value::as_bool).unwrap_or(false),
                at: [p.get("x")?.as_f64()?, p.get("y")?.as_f64()?],
                r: p.get("r")?.as_f64()?,
            })
        })
        .filter(|s| s.at.iter().all(|v| v.is_finite()) && s.r.is_finite())
        .collect()
}

/// A dashed circle (kept marks).
fn dashed_circle(painter: &egui::Painter, c: Pos2, r: f32, stroke: Stroke) {
    let n = ((r * std::f32::consts::TAU / 4.0).round() as usize).clamp(8, 96) & !1;
    let pts: Vec<Pos2> = (0..=n).map(|k| c + egui::Vec2::angled(k as f32 / n as f32 * std::f32::consts::TAU) * r).collect();
    for seg in pts.windows(2).step_by(2) {
        painter.line_segment([seg[0], seg[1]], stroke);
    }
}

/// The mode's part of the viewer, for the armed `pick`. `m` maps the layer's effect space to the
/// comp (the viewer's matrix, 3D view included).
#[allow(clippy::too_many_arguments)]
pub fn viewer_hook(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    map: &super::viewer::ViewerMap,
    ectx: &EvalCtx,
    layer: &Layer,
    m: &Mat3,
    pick: &FxPick,
) {
    let ctx = ui.ctx().clone();
    let uid = pick.prop;
    // The instance gone (deleted, undone): the mode ends with it.
    let is_skin =
        |g: &effectcraft_engine::project::PropGroup| matches!(&g.kind, GroupKind::Effect { effect } if effect == effectcraft_engine::effects::skin_retouch::ID);
    if !layer.effects().and_then(|f| f.groups().find(|g| g.uid == uid)).is_some_and(is_skin) {
        return end(app);
    }
    if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
        return end(app);
    }
    // Not on this frame: nothing to draw or click (the mode stays armed for the frames it is on).
    if !layer.is_active_at(ectx.time) {
        return;
    }
    let cid = egui::Id::unique(("viewer-skin-spots", uid));
    let key = (app.session.revision, ectx.time, ectx.comp_id.0, layer.id.0, uid);
    let mut cache: Cache = ctx.data(|d| d.get_temp(cid)).unwrap_or_default();
    if cache.key != Some(key) {
        let spots = placed(app, ectx.comp_id.0, layer.id.0, uid, ectx.time.seconds());
        let scenes: Vec<Scene> = app.session.skin_people((ectx.comp_id, layer.id, uid), ectx.time).into_iter().map(|(_, s)| s).collect();
        let picks = layer.props.find_group(uid).and_then(|g| g.get(FACES)).map(|p| &p.value);
        let picked = matches!(picks, Some(effectcraft_engine::keyframe::Value::Str(t)) if !t.is_empty());
        let scenes = if !picked && scenes.iter().all(|s| s.others.is_empty()) { vec![] } else { scenes };
        cache = Cache { key: Some(key), spots, scenes, picked };
    }
    let to_screen = |p: [f64; 2]| map.to_screen(fw::layer_to_comp(m, [p[0] + 0.5, p[1] + 0.5]));
    let circles: Vec<(Spot, Pos2, f32)> = cache
        .spots
        .iter()
        .map(|s| {
            let c = to_screen(s.at);
            (s.clone(), c, to_screen([s.at[0] + s.r, s.at[1]]).distance(c).max(SMALLEST))
        })
        .collect();
    let (scenes, picked) = (cache.scenes.clone(), cache.picked);
    let alone = faces::left_alone(&scenes);
    ctx.data_mut(|d| d.insert_temp(cid, cache));

    // Space and the tools other than Selection keep the viewer's clicks.
    let yields = super::space_hand(&ctx) || app.ui.tool != Tool::Selection;
    // Drags too: a click that drifts must not move the layer under it.
    let resp = (!yields).then(|| ui.interact(map.area, egui::Id::unique(("viewer-skin-spots-area", uid)), Sense::click_and_drag()));
    let size = ectx.effect_bounds(layer).0;
    let (alt, ctrl) = ui.input(|i| (i.modifiers.alt, i.modifiers.command));
    let what = |pos: Pos2| -> Click {
        let at = fw::comp_to_layer(m, map.to_comp(pos)).map(|p| [p[0] - 0.5, p[1] - 0.5]);
        // (never a spot: a face not known here is no place to heal)
        if ctrl {
            return match at.and_then(|p| Some((p, face_at(&scenes, &alone, p)?))) {
                Some((_, true)) if picked => Click::Everyone,
                Some((p, _)) => Click::Face(p),
                None if picked && scenes.is_empty() => Click::Everyone,
                None => Click::Nothing(NO_FACE),
            };
        }
        // The circle nearest the pointer that holds it.
        let hit =
            circles.iter().filter(|(_, c, r)| c.distance(pos) <= r + SLACK).min_by(|a, b| a.1.distance(pos).total_cmp(&b.1.distance(pos))).map(|(s, _, _)| s);
        match hit {
            Some(s) if alt && s.manual => Click::Remove(s.index),
            Some(s) if alt => Click::Fixed(s.index),
            Some(s) => Click::Switch(s.index, !s.enabled),
            None => match at {
                Some(p) if (0.0..=size[0]).contains(&(p[0] + 0.5)) && (0.0..=size[1]).contains(&(p[1] + 0.5)) => match face_at(&scenes, &alone, p) {
                    Some(false) if picked => Click::Face(p),
                    Some(false) => Click::Nothing(BACKGROUND),
                    _ => Click::Add(p, alt),
                },
                _ => Click::Outside,
            },
        }
    };
    let hovered = resp.as_ref().and_then(egui::Response::hover_pos).map(|p| (p, what(p)));

    // The faces, the ones worked on last.
    let t = app.tokens;
    let to = match hovered {
        Some((_, Click::Face(p))) => Some(p),
        _ => None,
    };
    draw_faces(app, painter, uid, &scenes, &alone, to, &to_screen);

    // The circles: thin, with a dark edge so they read on light and dark skin alike.
    for (s, c, r) in &circles {
        let hot = hovered.is_some_and(|(_, w)| w.spot() == Some(s.index));
        let colour = if !s.enabled {
            KEPT
        } else if s.manual {
            t.accent
        } else {
            Color32::from_gray(235)
        };
        // Healed but left alone by the analysis: faint, so the circles that heal stand out. A kept
        // mark is left alone either way: its circle stays clear.
        let faint = s.enabled && s.left.is_some();
        let colour = if faint { colour.gamma_multiply(0.45) } else { colour };
        let width = if hot {
            2.0
        } else if s.enabled {
            1.0
        } else {
            1.5
        };
        let shadow = Stroke::new(width + 2.0, Color32::from_black_alpha(if faint { 70 } else { 120 }));
        if s.enabled {
            painter.circle_stroke(*c, *r, shadow);
            painter.circle_stroke(*c, *r, Stroke::new(width, colour));
        } else {
            dashed_circle(painter, *c, *r, shadow);
            dashed_circle(painter, *c, *r, Stroke::new(width, colour));
        }
        if s.manual {
            painter.circle_filled(*c, 1.5, colour);
        }
        let left = s.left.as_deref().map_or(String::new(), |l| format!(" left:{l}"));
        let label = format!("{}{}{}{left}", if s.manual { "manual" } else { "auto" }, if s.mole { " mole" } else { "" }, if s.enabled { "" } else { " keep" });
        app.auto.add(&format!("viewer.skinSpots.{uid}.{}", s.index), Rect::from_center_size(*c, vec2(2.0 * r, 2.0 * r)), &label);
    }

    let on = hovered.and_then(|(_, w)| w.spot()).and_then(|i| circles.iter().find(|(s, _, _)| s.index == i)).map(|(s, _, _)| s);
    let action = match hovered.map(|(_, w)| w) {
        Some(Click::Add(_, false)) => tr("Click: heal this place"),
        Some(Click::Add(_, true)) => tr("Alt+click: protect this mark, the retouch will not touch it"),
        Some(Click::Remove(_)) => tr("Alt+click: delete your spot"),
        Some(Click::Fixed(_)) => tr("Found by the analysis: it cannot be deleted, only switched off with a click"),
        Some(Click::Switch(_, on_next)) => match (on.is_some_and(|s| s.manual), on_next) {
            (true, false) => tr("Your spot · Click: switch it off · Alt+click: delete it"),
            (true, true) => tr("Your spot, switched off · Click: switch it on · Alt+click: delete it"),
            (false, false) => tr("Click: switch it off, the mark stays"),
            (false, true) if on.is_some_and(|s| s.mole) => tr("Kept: looks like a mole · Click: heal it"),
            (false, true) => tr("Switched off · Click: heal this mark"),
        },
        Some(Click::Face(_)) if ctrl => tr("Ctrl+click: retouch this face alone"),
        Some(Click::Face(_)) => tr("Another face, left as it is · Click: retouch this face instead"),
        Some(Click::Everyone) => tr("Ctrl+click: retouch every face again"),
        Some(Click::Nothing(why)) => tr(why),
        Some(Click::Outside) => tr("Click on the face to heal a place"),
        None => tr("Edit Spots: move the pointer over the face"),
    };
    // A circle left alone says why first (switching it is still remembered for later analyses).
    let why = on.filter(|s| !s.pending).and_then(|s| s.left.as_deref());
    let hint = why.map_or_else(|| action.to_string(), |l| format!("{} · {action}", reason(l)));
    if let Some(resp) = &resp {
        app.auto.add(&format!("viewer.skinSpots.{uid}"), map.area, &hint);
        crate::panels::crypto_pick::viewer_pan_and_secondary(app, &ctx, resp);
        match hovered.map(|(_, w)| w) {
            Some(Click::Add(..)) => ctx.set_cursor_icon(egui::CursorIcon::Crosshair),
            Some(Click::Switch(..) | Click::Remove(_) | Click::Face(_) | Click::Everyone) => ctx.set_cursor_icon(egui::CursorIcon::PointingHand),
            _ => {}
        }
        if let Some((p, _)) = hovered {
            let c = map.to_comp(p);
            app.pointer_comp = Some([c[0] as f32, c[1] as f32]);
        }
        if resp.clicked()
            && let Some(pos) = resp.interact_pointer_pos()
        {
            click(app, &ctx, ectx.comp_id.0, layer.id.0, uid, ectx.time.seconds(), what(pos));
        }
    }
    let pointer = hovered.map(|(p, _)| p);
    let progress = following(app, layer.id, uid);
    legend(app, painter, map, uid, pointer, &hint, progress.as_deref(), picked || !scenes.is_empty());
}

/// Outline the frame's faces: those left `alone` with dashes, the retouched ones solid (only where
/// they are seen), the one a click at layer pixel `to` would choose bolder.
fn draw_faces(
    app: &mut EffectcraftApp,
    painter: &egui::Painter,
    uid: u64,
    scenes: &[Scene],
    alone: &[Face],
    to: Option<[f64; 2]>,
    to_screen: &dyn Fn([f64; 2]) -> Pos2,
) {
    let outline = |f: &Face| -> Vec<Pos2> {
        let (x, y, h) = (f64::from(f.x), f64::from(f.y), f64::from(f.h));
        let turn = |k: u32| f64::from(k) / 120.0 * std::f64::consts::TAU;
        (0..=120).map(|k| to_screen([x + OUTLINE[0] * h * turn(k).cos(), y + OUTLINE[1] * h * turn(k).sin()])).collect()
    };
    let all = scenes.iter().map(|s| &s.chosen).chain(alone);
    let target = to.and_then(|p| {
        let far = |f: &Face| f.distance(p[0] as f32, p[1] as f32);
        all.min_by(|a, b| far(a).total_cmp(&far(b)))
    });
    let extra = |f: &Face| if target == Some(f) { 1.0 } else { 0.0 };
    for (i, f) in alone.iter().enumerate() {
        let width = 1.5 + extra(f);
        let pts = outline(f);
        for stroke in [Stroke::new(width + 1.5, Color32::from_black_alpha(110)), Stroke::new(width, KEPT)] {
            for seg in pts.windows(2).step_by(2) {
                painter.line_segment([seg[0], seg[1]], stroke);
            }
        }
        app.auto.add(&format!("viewer.skinSpots.{uid}.face.alone.{i}"), Rect::from_points(&pts), "face left alone");
    }
    for (i, s) in scenes.iter().enumerate().filter(|(_, s)| s.seen) {
        let width = 1.5 + extra(&s.chosen);
        let pts = outline(&s.chosen);
        painter.line(pts.clone(), Stroke::new(width + 1.5, Color32::from_black_alpha(110)));
        painter.line(pts.clone(), Stroke::new(width, app.tokens.accent));
        app.auto.add(&format!("viewer.skinSpots.{uid}.face.{i}"), Rect::from_points(&pts), "retouched face");
    }
}

/// Whether layer pixel `p` is on a face that is retouched (`Some(false)`: on one left `alone`;
/// `None`: on no face).
fn face_at(scenes: &[Scene], alone: &[Face], p: [f64; 2]) -> Option<bool> {
    let far = |f: &Face| f.distance(p[0] as f32, p[1] as f32);
    let near = scenes.iter().map(|s| (far(&s.chosen), true)).chain(alone.iter().map(|f| (far(f), false)));
    near.min_by(|a, b| a.0.total_cmp(&b.0)).filter(|(d, _)| *d < 0.7).map(|(_, own)| own)
}

/// The command a click runs (`None`: nothing).
fn request(comp: u64, layer: u64, effect: u64, time: f64, what: Click) -> Option<(&'static str, Value)> {
    Some(match what {
        Click::Add(p, keep) => ("skin.spot.add", json!({"comp": comp, "layer": layer, "effect": effect, "time": time, "x": p[0], "y": p[1], "keep": keep})),
        Click::Switch(index, enabled) => ("skin.spot.set", json!({"comp": comp, "layer": layer, "effect": effect, "index": index, "enabled": enabled})),
        Click::Remove(index) => ("skin.spot.remove", json!({"comp": comp, "layer": layer, "effect": effect, "index": index})),
        Click::Face(p) => ("skin.face.choose", json!({"comp": comp, "layer": layer, "effect": effect, "time": time, "x": p[0], "y": p[1]})),
        Click::Everyone => ("skin.face.reset", json!({"comp": comp, "layer": layer, "effect": effect})),
        Click::Fixed(_) | Click::Outside | Click::Nothing(_) => return None,
    })
}

/// Run what a click does; a command's error goes to the status line, as the viewer's picks say theirs.
fn click(app: &mut EffectcraftApp, ctx: &egui::Context, comp: u64, layer: u64, effect: u64, time: f64, what: Click) {
    let Some((id, params)) = request(comp, layer, effect, time, what) else { return };
    match crate::menus::invoke(app, ctx, id, params) {
        Ok(r) if id == "skin.spot.add" => {
            let msg = match r.get("followError").and_then(Value::as_str) {
                Some(e) => crate::panels::crypto_pick::shown_error(e),
                None if r.get("action").and_then(Value::as_str) == Some("keep") => tr("Mark protected: the retouch will not touch it").to_string(),
                None => tr("Healed on this frame; now the spot is being followed through the rest of the clip").to_string(),
            };
            app.say(ctx, msg);
        }
        Ok(_) if id == "skin.face.choose" => app.say(ctx, tr("Only this face is retouched now: the clip is analyzed again").to_string()),
        Ok(_) if id == "skin.face.reset" => app.say(ctx, tr("Every face is retouched again: the clip is analyzed again").to_string()),
        Ok(_) => {}
        Err(e) => app.say(ctx, crate::panels::crypto_pick::shown_error(&e)),
    }
}

/// How far the following of this instance's new spots is, in words (`None`: nothing to follow).
fn following(app: &EffectcraftApp, layer: effectcraft_engine::project::LayerId, uid: u64) -> Option<String> {
    let s = &app.session;
    let mine = s.is_skin_analyzing() && s.skin_target().is_some_and(|(_, l, u)| l == layer && u == uid);
    match s.skin_progress().filter(|_| mine) {
        Some(p) if p.track_only && p.step == 6 => Some(tr_args("Following your spots through the clip: {}%", &[&p.percent()])),
        Some(p) if p.track_only => Some(tr_args("Looking at the faces for your spots: {}%", &[&p.percent()])),
        Some(_) => Some(tr("The clip is being analyzed...").to_string()),
        None => s.skin.retrack.iter().any(|(_, l, u)| *l == layer && *u == uid).then(|| tr("Waiting to follow your spots...").to_string()),
    }
}

/// The chip at the viewer's top left (what a click at the pointer does, how far the following is)
/// and at its bottom left, where a face seldom is, what every click does ([`LEGEND`]). The list
/// folds away under the pointer, so it hides no place that is to be clicked. `several`: the
/// frame shows several faces.
#[allow(clippy::too_many_arguments)]
fn legend(
    app: &mut EffectcraftApp,
    painter: &egui::Painter,
    map: &super::viewer::ViewerMap,
    uid: u64,
    pointer: Option<Pos2>,
    hint: &str,
    progress: Option<&str>,
    several: bool,
) {
    let t = app.tokens;
    let max = (map.area.width() - 44.0).clamp(40.0, 560.0);
    let line = |text: &str, colour: Color32, max: f32| {
        let mut job = egui::text::LayoutJob::simple_singleline(text.to_string(), Tokens::ui(11.5), colour);
        job.wrap = egui::text::TextWrapping { max_width: max, max_rows: 1, break_anywhere: true, overflow_character: Some('…') };
        painter.layout_job(job)
    };
    let mut head = vec![line(hint, t.text, max)];
    head.extend(progress.map(|p| line(p, t.accent, max)));
    let row = head.first().map_or(16.0, |g| g.size().y) + 3.0;
    let size = |n: usize, w: f32| vec2(w + 24.0, n as f32 * row + 9.0);
    let top = Rect::from_min_size(map.area.min + vec2(10.0, 10.0), size(head.len(), head.iter().map(|g| g.size().x).fold(0.0, f32::max)));
    painter.rect_filled(top, 8.0, Color32::from_black_alpha(190));
    for (i, g) in head.into_iter().enumerate() {
        painter.galley(pos2(top.min.x + 12.0, top.min.y + 6.0 + i as f32 * row), g, t.text);
    }
    let lines: Vec<(&str, &str)> = several.then_some(FACE_LEGEND).into_iter().chain(LEGEND).collect();
    let keys: Vec<_> = lines.iter().map(|(k, _)| line(tr(k), t.text, max)).collect();
    let column = keys.iter().map(|g| g.size().x).fold(0.0, f32::max) + 14.0;
    let rows: Vec<_> = keys.into_iter().zip(lines).map(|(k, (_, what))| (k, line(tr(what), t.text_dim, (max - column).max(20.0)))).collect();
    let s = size(rows.len(), column + rows.iter().map(|(_, w)| w.size().x).fold(0.0, f32::max));
    let r = Rect::from_min_size(pos2(map.area.min.x + 10.0, map.area.max.y - 10.0 - s.y), s);
    let open = r.min.y > top.max.y && !pointer.is_some_and(|p| r.contains(p));
    if open {
        painter.rect_filled(r, 8.0, Color32::from_black_alpha(190));
        for (i, (k, w)) in rows.into_iter().enumerate() {
            let y = r.min.y + 6.0 + i as f32 * row;
            painter.galley(pos2(r.min.x + 12.0, y), k, t.text);
            painter.galley(pos2(r.min.x + 12.0 + column, y), w, t.text_dim);
        }
    }
    app.auto.add(&format!("viewer.skinSpots.{uid}.legend"), r, if open { "open" } else { "folded" });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alt_click_asks_to_keep_the_mark() {
        let add = |alt: bool| request(1, 2, 3, 0.5, Click::Add([10.0, 20.0], alt)).unwrap();
        let (id, p) = add(true);
        assert_eq!((id, &p["keep"], &p["x"], &p["y"]), ("skin.spot.add", &json!(true), &json!(10.0), &json!(20.0)));
        assert_eq!(add(false).1["keep"], false);
        assert!(request(1, 2, 3, 0.5, Click::Outside).is_none() && request(1, 2, 3, 0.5, Click::Fixed(0)).is_none());
    }
}
