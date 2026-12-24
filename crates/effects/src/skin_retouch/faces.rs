//! Whose faces the effect works on in a clip with several people.
//!
//! The networks see one frame at a time and know no person: asked for "the" face of a frame with
//! two, they answer with either, another one from frame to frame. So the clip analysis notes every
//! face it sees ([`FaceWatch`]), links them into tracks by place and size, and deals the tracks out
//! to people ([`FaceWatch::finish`]). Without a choice everybody is retouched, except someone small
//! in the background ([`BACKGROUND`]); a click on a face ([`FacePick`]) leaves that one person. The
//! result, one [`ClipFaces`] a person, says for every frame where that face is and where the others
//! are ([`Scene`]); the clip analysis and the render of a frame both look at every person's place
//! apart, and skin nearer to another face is not that person's ([`Scene::share`]).
//!
//! A clip that never shows two faces at once has no [`ClipFaces`] and is looked at exactly as if
//! this module did not exist.
//!
//! Tracks know places, not people: they end at a cut and when a face is not seen for
//! [`GAP`] frames. A person goes on with the face that is where theirs was, or, when none is, with
//! the most prominent of the next shot (that nobody before them in the list has); the user can click
//! another one there. A face seen at the same time as a person's own is never taken for it.

use effectcraft_segment::selfie::{self, BODY_SKIN, FACE_SKIN, SkinClasses};

use super::face_height;
use crate::util::smoothstep;

/// Frames a face may go unseen (a turn away, a hand in front) with its track going on.
const GAP: usize = 24;
/// The furthest a face moves between two frames it is seen in, in its heights, and how much more
/// for each frame it was not seen (up to [`FAR`]).
const STEP: f32 = 0.5;
const STEP_UNSEEN: f32 = 0.05;
/// The furthest apart the ends of two tracks of one person may be, in face heights.
const FAR: f32 = 1.2;
/// The size change (smaller over larger) within which two faces may be one person.
const SIZE: f32 = 0.55;
/// Two faces of one frame closer than this (heights) are one, seen twice.
const TWICE: f32 = 0.35;
/// A track seen in fewer frames than this is a false alarm (a hand, a pattern).
const FEWEST: usize = 3;
/// Tracks of one person may overlap by this many frames.
const OVERLAP: usize = 2;
/// Tracks that begin this close to each other compete for the continuation.
const TOGETHER: usize = 24;
/// Frames past its ends a face that is not the chosen one is still taken to be there.
const LINGER: usize = 48;
/// Frames past its ends the chosen face still counts as seen.
const HELD: usize = 12;
/// Mean luma change of the coarse picture that is a cut.
const CUT: f32 = 0.12;
const CELLS: usize = 16;
/// Most other faces kept per frame (the nearest to the chosen one).
pub const MAX_OTHERS: usize = 5;
/// Most clicks remembered; the oldest is forgotten past it.
pub const MAX_PICKS: usize = 20;
const MAX_TEXT: usize = 4 << 10;
/// Half a face's width, in its heights.
const HALF_WIDTH: f32 = 0.37;
/// How far a face that is not seen may reach out past the chosen one's side (the chosen one's
/// heights) to be taken for hidden behind it.
const BEHIND: f32 = 0.24;
/// ... and how large it may be beside the chosen one: someone further away.
const SMALLER: f32 = 0.7;
/// Without a choice: someone this small beside the largest face of the frame (heights) is in the
/// background and not retouched.
const BACKGROUND: f32 = 0.4;
/// Without a choice: how near (heights) a face that is seen comes to where someone was last seen in
/// the shot for them to be gone. Held on that near they would take the skin of its cheek.
const VACATED: f32 = 1.0;
/// Most people retouched in one clip, the most prominent.
pub const MAX_PEOPLE: usize = MAX_OTHERS + 1;
/// Half the width of the border between two faces, as a difference of distances in face heights.
const BORDER: f32 = 0.06;

/// A face's place: the mean of its mesh's points and its height (forehead top to chin).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face {
    pub x: f32,
    pub y: f32,
    pub h: f32,
}

impl Face {
    /// The place of a mesh found in a `w × h` frame.
    pub fn of(mesh: &[[f32; 3]], w: usize, h: usize) -> Option<Face> {
        let height = face_height(mesh, w, h)?;
        let n = mesh.len() as f32;
        let sum = mesh.iter().fold([0f32; 2], |s, p| [s[0] + p[0], s[1] + p[1]]);
        Some(Face { x: sum[0] / n, y: sum[1] / n, h: height as f32 })
    }

    /// Distance of a point from the face's centre, in its heights.
    pub fn distance(&self, x: f32, y: f32) -> f32 {
        (x - self.x).hypot(y - self.y) / self.h.max(1.0)
    }

    /// Distance of two faces in heights of the larger one.
    pub(super) fn apart(&self, o: &Face) -> f32 {
        (o.x - self.x).hypot(o.y - self.y) / self.h.max(o.h).max(1.0)
    }

    fn sized_like(&self, o: &Face) -> bool {
        self.h.min(o.h) >= SIZE * self.h.max(o.h)
    }

    fn map(&self, k: [f64; 2], offset: [f64; 2]) -> Face {
        Face {
            x: ((f64::from(self.x) + 0.5) * k[0] + offset[0] - 0.5) as f32,
            y: ((f64::from(self.y) + 0.5) * k[1] + offset[1] - 0.5) as f32,
            h: (f64::from(self.h) * (k[0] + k[1]) / 2.0) as f32,
        }
    }

    /// Whole pixels, as stored: the analysis and the render work with the same numbers.
    fn rounded(self) -> Face {
        Face { x: self.x.round(), y: self.y.round(), h: self.h.round().max(1.0) }
    }
}

/// The faces of one frame: the one a person has (the chosen one) and the others.
#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    pub chosen: Face,
    /// Whether the chosen face was seen around this frame (`false`: its last known place).
    pub seen: bool,
    pub others: Vec<Face>,
}

impl Scene {
    /// One known face and nothing about others.
    pub fn alone(chosen: Face) -> Scene {
        Scene { chosen, seen: true, others: Vec::new() }
    }

    /// As stored: whole pixels, the nearest others.
    fn of(chosen: Face, seen: bool, mut others: Vec<Face>) -> Scene {
        others.sort_by(|a, b| chosen.apart(a).total_cmp(&chosen.apart(b)));
        others.truncate(MAX_OTHERS);
        Scene { chosen: chosen.rounded(), seen, others: others.into_iter().map(Face::rounded).collect() }
    }

    /// The same in a buffer that holds the frame scaled by `k` and shifted by `offset`.
    pub fn map(&self, k: [f64; 2], offset: [f64; 2]) -> Scene {
        Scene { chosen: self.chosen.map(k, offset), seen: self.seen, others: self.others.iter().map(|f| f.map(k, offset)).collect() }
    }

    /// Whether a face found in this frame is the chosen one.
    pub fn is_chosen(&self, f: &Face) -> bool {
        let d = self.chosen.apart(f);
        d < FAR / 2.0 && self.chosen.sized_like(f) && self.others.iter().all(|o| o.apart(f) > d)
    }

    /// How much of the point belongs to the chosen face, 0..1: nearer to it than to any other
    /// face, distances in each face's own heights, with a soft border.
    pub fn share(&self, x: f32, y: f32) -> f32 {
        let own = self.chosen.distance(x, y);
        self.others.iter().map(|o| smoothstep(-BORDER, BORDER, o.distance(x, y) - own)).fold(1.0, f32::min)
    }

    /// Take the other faces' skin out of the segmenter's classes of the square `roi`.
    pub(super) fn cut(&self, classes: &mut SkinClasses, roi: [usize; 4]) {
        if self.others.is_empty() {
            return;
        }
        let n = selfie::SIZE;
        let cell = roi[2].saturating_sub(roi[0]) as f32 / n as f32;
        for i in 0..n * n {
            let share = self.share(roi[0] as f32 + ((i % n) as f32 + 0.5) * cell, roi[1] as f32 + ((i / n) as f32 + 0.5) * cell);
            if share >= 1.0 {
                continue;
            }
            for class in [FACE_SKIN, BODY_SKIN] {
                if let Some(v) = classes.data.get_mut(class * n * n + i) {
                    *v = (f32::from(*v) * share).round() as u8;
                }
            }
        }
    }

    pub(super) fn hash(&self, mix: impl Fn(u64, u64) -> u64, h: u64) -> u64 {
        std::iter::once(&self.chosen)
            .chain(&self.others)
            .flat_map(|f| [f.x, f.y, f.h])
            .fold(mix(h, self.others.len() as u64 + 1), |h, v| mix(h, u64::from(v.to_bits())))
    }
}

/// One person's face through a clip, one entry per frame (layer pixels; `None`: not there).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClipFaces {
    pub frames: Vec<Option<Scene>>,
}

impl ClipFaces {
    pub fn at(&self, i: usize) -> Option<&Scene> {
        self.frames.get(i)?.as_ref()
    }
}

/// The people in frame `i` of a clip: each one's place in the list and their scene.
pub fn people_at(people: &[ClipFaces], i: usize) -> Vec<(usize, Scene)> {
    people.iter().enumerate().filter_map(|(k, p)| Some((k, p.at(i)?.clone()))).collect()
}

/// How frame `i` is looked at for person `who`: at their face, or (`Some(None)`, the first person
/// only) at whatever face the frame has, where nobody is known to be. `None`: not in this frame.
pub fn view(people: &[ClipFaces], who: usize, i: usize) -> Option<Option<&Scene>> {
    match people.get(who).and_then(|p| p.at(i)) {
        Some(s) => Some(Some(s)),
        None => (who == 0 && people.iter().all(|p| p.at(i).is_none())).then_some(None),
    }
}

/// Which of `scenes` has most of the point `(x, y)` (the first of equals).
pub fn nearest<'a>(scenes: impl IntoIterator<Item = &'a Scene>, x: f32, y: f32) -> Option<usize> {
    let shares = scenes.into_iter().map(|s| s.share(x, y)).enumerate();
    shares.fold(None, |b: Option<(usize, f32)>, (k, s)| b.filter(|b| b.1 >= s).or(Some((k, s)))).map(|b| b.0)
}

/// Whose skin the point `(x, y)` is (`None`: nobody's, a face left alone is nearer).
pub fn owner(scenes: &[Scene], x: f32, y: f32) -> Option<usize> {
    nearest(scenes, x, y).filter(|k| scenes[*k].share(x, y) >= 0.5)
}

/// The faces of a frame that are nobody's of `scenes`: left as they are.
pub fn left_alone(scenes: &[Scene]) -> Vec<Face> {
    let mut out: Vec<Face> = Vec::new();
    for f in scenes.iter().flat_map(|s| &s.others) {
        if scenes.iter().all(|s| s.chosen != *f) && !out.contains(f) {
            out.push(*f);
        }
    }
    out
}

/// The user's click on a face: the layer time (seconds) and layer pixel, and the height of the
/// face found there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FacePick {
    pub t: f64,
    pub face: Face,
}

impl FacePick {
    /// Rounded as stored; `None` for what no layer has.
    pub fn new(t: f64, face: Face) -> Option<FacePick> {
        let ok = t.is_finite() && t.abs() <= 1e6 && [face.x, face.y, face.h].iter().all(|v| v.is_finite() && v.abs() <= 1e6) && face.h >= 1.0;
        ok.then(|| FacePick { t: (t * 1e5).round() / 1e5, face: face.rounded() })
    }
}

/// The clicks of a hidden parameter's text, oldest first: `t,x,y,h` separated by `;`. Entries that
/// cannot be used are skipped.
pub fn decode_picks(text: &str) -> Vec<FacePick> {
    if text.len() > MAX_TEXT {
        return Vec::new();
    }
    let one = |e: &str| {
        let v: Vec<f64> = e.split(',').map(|v| v.trim().parse().ok()).collect::<Option<_>>()?;
        let [t, x, y, h] = v.try_into().ok()?;
        FacePick::new(t, Face { x: x as f32, y: y as f32, h: h as f32 })
    };
    let mut picks: Vec<FacePick> = text.split(';').filter_map(one).collect();
    picks.drain(..picks.len().saturating_sub(MAX_PICKS));
    picks
}

pub fn encode_picks(picks: &[FacePick]) -> String {
    let last = &picks[picks.len().saturating_sub(MAX_PICKS)..];
    last.iter().map(|p| format!("{},{},{},{}", p.t, p.face.x, p.face.y, p.face.h)).collect::<Vec<_>>().join(";")
}

/// One face followed over consecutive frames of one shot.
#[derive(Clone, Debug)]
struct Track {
    shot: usize,
    seen: Vec<(usize, Face)>,
}

impl Track {
    fn seen_in(&self, i: usize) -> bool {
        self.seen.binary_search_by_key(&i, |(f, _)| *f).is_ok()
    }
    fn first(&self) -> (usize, Face) {
        self.seen[0]
    }
    fn last(&self) -> (usize, Face) {
        self.seen[self.seen.len() - 1]
    }
    /// Large and long-seen faces first.
    fn weight(&self) -> f64 {
        self.seen.iter().map(|(_, f)| f64::from(f.h)).sum()
    }
    /// The place in frame `i`, between the frames it was seen in; held outside them.
    fn at(&self, i: usize) -> Face {
        let k = self.seen.partition_point(|(f, _)| *f <= i);
        if k == 0 {
            return self.first().1;
        }
        let (a, fa) = self.seen[k - 1];
        let Some((b, fb)) = self.seen.get(k) else { return fa };
        let s = (i - a) as f32 / (b - a) as f32;
        let mid = |p: f32, q: f32| p + (q - p) * s;
        Face { x: mid(fa.x, fb.x), y: mid(fa.y, fb.y), h: mid(fa.h, fb.h) }
    }
    /// Frames from `i` to the nearest one the track spans.
    fn away(&self, i: usize) -> usize {
        self.first().0.saturating_sub(i).max(i.saturating_sub(self.last().0))
    }
    fn overlap(&self, o: &Track) -> usize {
        (self.last().0.min(o.last().0) + 1).saturating_sub(self.first().0.max(o.first().0))
    }
}

/// Notes the faces of a clip's frames, in order.
#[derive(Clone, Debug, Default)]
pub struct FaceWatch {
    /// How many frames the clip has.
    total: usize,
    frames: Vec<Vec<Face>>,
    /// The shot of every frame.
    shots: Vec<usize>,
    coarse: Vec<f32>,
    crowded: usize,
    /// The faces seen last and for how many frames each has not been (frame pixels).
    recent: Vec<(Face, usize)>,
}

impl FaceWatch {
    /// For a clip of `total` frames.
    pub fn new(total: usize) -> FaceWatch {
        FaceWatch { total, ..FaceWatch::default() }
    }

    /// The next frame: its pixels (straight sRGB-encoded 0..1) and its faces, both in frame
    /// pixels; `offset`: where the layer's corner is in the frame (the faces are kept in layer
    /// pixels).
    pub fn add(&mut self, rgb: &[[f32; 3]], w: usize, h: usize, faces: &[Face], offset: [f64; 2]) {
        let coarse = coarse(rgb, w, h);
        let change = self.coarse.iter().zip(&coarse).map(|(a, b)| (a - b).abs()).sum::<f32>() / coarse.len() as f32;
        let shot = self.shots.last().copied().unwrap_or(0) + usize::from(change > CUT);
        self.coarse = coarse;
        self.shots.push(shot);
        let mut kept: Vec<Face> = Vec::new();
        for f in faces {
            if kept.iter().all(|k| k.apart(f) > TWICE) {
                kept.push(*f);
            }
        }
        self.crowded += usize::from(kept.len() > 1);
        let gone = |f: &Face| kept.iter().all(|k| k.apart(f) > STEP);
        let missed = self.recent.iter().filter(|(f, n)| *n < GAP && gone(f)).map(|(f, n)| (*f, n + 1));
        self.recent = missed.chain(kept.iter().map(|f| (*f, 0))).collect();
        self.frames.push(kept.into_iter().map(|f| f.map([1.0; 2], [-offset[0], -offset[1]])).collect());
    }

    /// Where faces were seen last (frame pixels): the detector misses one now and then that the
    /// mesh model still finds at its place.
    pub fn recent(&self) -> Vec<Face> {
        self.recent.iter().map(|(f, _)| *f).collect()
    }

    /// Whether enough frames showed two faces for [`finish`](Self::finish) to tell them apart. Once
    /// true it stays true: the caller stops recording frames then.
    pub fn crowded(&self) -> bool {
        self.crowded >= FEWEST.min(self.total.max(1))
    }

    fn tracks(&self) -> Vec<Track> {
        let mut tracks: Vec<Track> = Vec::new();
        for (i, faces) in self.frames.iter().enumerate() {
            let shot = self.shots.get(i).copied().unwrap_or(0);
            let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
            for (t, tr) in tracks.iter().enumerate() {
                let (at, last) = tr.last();
                if tr.shot != shot || i - at > GAP {
                    continue;
                }
                let reach = (STEP + STEP_UNSEEN * (i - at - 1) as f32).min(FAR);
                pairs.extend(faces.iter().enumerate().map(|(k, f)| (last.apart(f), t, k)).filter(|(d, _, k)| *d <= reach && last.sized_like(&faces[*k])));
            }
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut taken = vec![false; faces.len()];
            for (_, t, k) in pairs {
                if !taken[k] && tracks[t].last().0 != i {
                    taken[k] = true;
                    tracks[t].seen.push((i, faces[k]));
                }
            }
            tracks.extend(faces.iter().zip(taken).filter(|(_, t)| !t).map(|(f, _)| Track { shot, seen: vec![(i, *f)] }));
        }
        let fewest = FEWEST.min(self.frames.len());
        tracks.retain(|t| t.seen.len() >= fewest);
        tracks
    }

    /// The people of the clip, everyone's face and the others in every frame. With the user's
    /// `picks` (frame and place, oldest first; a later one wins where two exclude each other) that
    /// one person at the place they have among everybody (nobody before them), else everybody but the
    /// [`BACKGROUND`], the most prominent first. Empty when no two
    /// faces are ever seen together.
    pub fn finish(&self, picks: &[(usize, Face)]) -> Vec<ClipFaces> {
        // (tracks span the frames their face was not seen in: they can overlap without that)
        if !self.crowded() {
            return Vec::new();
        }
        let tracks = self.tracks();
        let together = OVERLAP.min(self.frames.len().saturating_sub(1));
        if !tracks.iter().enumerate().any(|(i, a)| tracks.iter().skip(i + 1).any(|b| a.overlap(b) > together)) {
            return Vec::new();
        }
        let free = |mine: &[usize], t: usize| mine.iter().all(|&m| m != t && tracks[m].overlap(&tracks[t]) <= together);
        let prominent = |t: &usize| tracks[*t].weight();
        let mut mine: Vec<usize> = Vec::new();
        for (at, place) in picks.iter().rev() {
            let shot = self.shots.get(*at);
            let hit = (0..tracks.len())
                .filter(|&t| Some(&tracks[t].shot) == shot && tracks[t].first().0 <= at + GAP && tracks[t].last().0 + GAP >= *at)
                .map(|t| (tracks[t].at(*at).apart(place), t))
                .filter(|(d, _)| *d < FAR / 2.0)
                .min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((_, t)) = hit.filter(|(_, t)| free(&mine, *t)) {
                mine.push(t);
            }
        }
        let far: Vec<bool> = (0..tracks.len()).map(|t| background(&tracks, t)).collect();
        let mut left: Vec<usize> = (0..tracks.len()).filter(|&t| !far[t]).collect();
        let mut people: Vec<Vec<usize>> = Vec::new();
        while people.len() < MAX_PEOPLE
            && let Some(first) = left.iter().copied().max_by(|a, b| prominent(a).total_cmp(&prominent(b)))
        {
            let mut own = vec![first];
            while let Some(t) = next_of(&tracks, &own, |own, t| left.contains(&t) && free(own, t)) {
                own.push(t);
            }
            left.retain(|t| !own.contains(t));
            people.push(own);
        }
        let frames = 0..self.frames.len();
        if picks.is_empty() {
            return people.iter().map(|own| ClipFaces { frames: frames.clone().map(|i| self.scene_among(&tracks, &far, own, i)).collect() }).collect();
        }
        if mine.is_empty() {
            mine.extend((0..tracks.len()).max_by(|a, b| prominent(a).total_cmp(&prominent(b))));
        }
        // The person keeps their place in everybody's list: the choices about their marks go by it.
        let who = mine.last().and_then(|t| people.iter().position(|own| own.contains(t))).unwrap_or(people.len()).min(MAX_PEOPLE - 1);
        while let Some(t) = next_of(&tracks, &mine, free) {
            mine.push(t);
        }
        mine.sort_by_key(|t| tracks[*t].first().0);
        let mut out = vec![ClipFaces { frames: vec![None; self.frames.len()] }; who];
        out.push(ClipFaces { frames: frames.map(|i| self.scene(&tracks, &mine, i)).collect() });
        out
    }

    /// [`scene`](Self::scene) of one of several people who are all retouched. Someone not seen (in
    /// profile, behind a hand) stays where they were for the rest of the shot, unless a face that is
    /// seen is there now: then they are behind it, gone or it is them, and the place is that face's.
    fn scene_among(&self, tracks: &[Track], far: &[bool], own: &[usize], i: usize) -> Option<Scene> {
        let shot = self.shots.get(i).copied().unwrap_or(0);
        let here: Vec<(usize, &Track)> = tracks.iter().enumerate().filter(|(_, t)| t.shot == shot).collect();
        let covered = |t: &Track| {
            // (someone in the background is not retouched and wins nothing by the place)
            let reach = |u: usize| if t.away(i) > 0 && !far[u] { VACATED } else { STEP };
            !t.seen_in(i) && here.iter().any(|(k, u)| u.seen_in(i) && u.at(i).apart(&t.at(i)) < reach(*k))
        };
        let near = own.iter().map(|&t| &tracks[t]).filter(|t| t.shot == shot).min_by_key(|t| t.away(i)).filter(|t| !covered(t))?;
        // Everybody long gone: the frame is looked at afresh.
        if here.iter().all(|(_, t)| t.away(i) > GAP) {
            return None;
        }
        let others = here.iter().filter(|(k, t)| !own.contains(k) && !covered(t)).map(|(_, t)| t.at(i)).collect();
        Some(Scene::of(near.at(i), near.away(i) <= HELD, others))
    }

    fn scene(&self, tracks: &[Track], mine: &[usize], i: usize) -> Option<Scene> {
        let shot = self.shots.get(i).copied().unwrap_or(0);
        let near = mine.iter().map(|&t| &tracks[t]).min_by_key(|t| (t.away(i), t.shot != shot))?;
        let others: Vec<&Track> =
            tracks.iter().enumerate().filter(|(k, t)| !mine.contains(k) && t.shot == shot && t.away(i) <= LINGER).map(|(_, t)| t).collect();
        // Nobody else about and the chosen one long gone: the frame is looked at afresh.
        if others.is_empty() && (near.shot != shot || near.away(i) > GAP) {
            return None;
        }
        let chosen = near.at(i);
        // Someone hidden behind the chosen face takes none of its skin. Only a smaller
        // face, covered nearly whole: the detector also misses a neighbour cheek to cheek or in a
        // kiss, who is in sight and whose skin must stay untouched.
        let covered = |f: Face| f.h <= SMALLER * chosen.h && (f.x - chosen.x).hypot(f.y - chosen.y) + HALF_WIDTH * f.h <= (HALF_WIDTH + BEHIND) * chosen.h;
        let hidden = |t: &Track| near.seen_in(i) && !t.seen_in(i) && covered(t.at(i));
        let others = others.into_iter().filter(|t| !hidden(t)).map(|t| t.at(i)).collect();
        Some(Scene::of(chosen, near.shot == shot && near.away(i) <= HELD, others))
    }
}

/// Whether track `t` is someone small in the background in most of its frames.
fn background(tracks: &[Track], t: usize) -> bool {
    let larger = |i: usize, f: &Face| tracks.iter().any(|o| o.shot == tracks[t].shot && o.away(i) == 0 && f.h < BACKGROUND * o.at(i).h);
    let small = tracks[t].seen.iter().filter(|(i, f)| larger(*i, f)).count();
    2 * small > tracks[t].seen.len()
}

/// The track the person of `mine` goes on in, in the first stretch of the clip that has one.
fn next_of(tracks: &[Track], mine: &[usize], free: impl Fn(&[usize], usize) -> bool) -> Option<usize> {
    let open: Vec<usize> = (0..tracks.len()).filter(|&t| free(mine, t)).collect();
    // Forward from every chosen track up to the next one, then back from the first.
    let mut order: Vec<usize> = mine.to_vec();
    order.sort_by_key(|t| tracks[*t].first().0);
    let forward = order.iter().enumerate().map(|(k, &m)| {
        let until = order.get(k + 1).map_or(usize::MAX, |&n| tracks[n].first().0);
        (tracks[m].last(), true, tracks[m].last().0, until)
    });
    let back = order.first().map(|&m| (tracks[m].first(), false, 0, tracks[m].first().0));
    for ((_, from), ahead, lo, hi) in forward.chain(back) {
        let begins = |t: usize| if ahead { tracks[t].first() } else { tracks[t].last() };
        // A face that is where someone else of its shot was a moment ago is that someone (after a
        // cut a place says nothing).
        let stranger = |t: usize, d: f32, met: &[usize]| {
            let (at, f) = begins(t);
            (0..tracks.len()).any(|o| {
                let (end, place) = if ahead { tracks[o].last() } else { tracks[o].first() };
                let other = !mine.contains(&o) && (met.contains(&o) || !open.contains(&o));
                tracks[o].shot == tracks[t].shot && o != t && other && end.abs_diff(at) <= 2 * GAP && place.apart(&f) < d.min(STEP)
            })
        };
        let distance = |t: usize| from.apart(&begins(t).1);
        let mut within: Vec<usize> =
            open.iter().copied().filter(|&t| tracks[t].first().0 + OVERLAP >= lo && tracks[t].last().0 <= hi.saturating_add(OVERLAP)).collect();
        // Strangers go first: one that comes back must not hide who comes after it. In the order
        // they are met, as one who comes back twice is known by the time before.
        within.sort_by_key(|&t| if ahead { begins(t).0 } else { usize::MAX - begins(t).0 });
        let mut met: Vec<usize> = Vec::new();
        within.retain(|&t| {
            let known = stranger(t, distance(t), &met);
            if known {
                met.push(t);
            }
            !known
        });
        let Some(edge) = within.iter().map(|&t| begins(t).0).reduce(|a, b| if ahead { a.min(b) } else { a.max(b) }) else { continue };
        let known: Vec<usize> = within.into_iter().filter(|&t| begins(t).0.abs_diff(edge) <= TOGETHER).collect();
        let nearest =
            known.iter().copied().filter(|&t| distance(t) <= FAR && from.sized_like(&begins(t).1)).min_by(|a, b| distance(*a).total_cmp(&distance(*b)));
        let next = nearest.or_else(|| known.into_iter().max_by(|a, b| tracks[*a].weight().total_cmp(&tracks[*b].weight())));
        if next.is_some() {
            return next;
        }
    }
    None
}

/// The frame's luma on a coarse grid.
fn coarse(rgb: &[[f32; 3]], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0f32; CELLS * CELLS];
    if w == 0 || h == 0 || rgb.len() < w * h {
        return out;
    }
    const PER: usize = 4;
    for (i, o) in out.iter_mut().enumerate() {
        for k in 0..PER * PER {
            let x = ((i % CELLS * PER + k % PER) * w + w / 2) / (CELLS * PER);
            let y = ((i / CELLS * PER + k / PER) * h + h / 2) / (CELLS * PER);
            let c = rgb.get(y.min(h - 1) * w + x.min(w - 1)).copied().unwrap_or([0.0; 3]);
            *o += (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) / (PER * PER) as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 64;
    const H: usize = 36;

    fn face(x: f32) -> Face {
        Face { x, y: 18.0, h: 10.0 }
    }

    /// A clip from each frame's grey level (a change of it is a cut) and faces.
    fn watch(frames: &[(f32, Vec<Face>)]) -> FaceWatch {
        let mut w = FaceWatch::new(frames.len());
        for (g, f) in frames {
            w.add(&vec![[*g; 3]; W * H], W, H, f, [0.0; 2]);
        }
        w
    }

    /// The one person of a clip with a choice.
    fn one(w: &FaceWatch, picks: &[(usize, Face)]) -> ClipFaces {
        let mut people = w.finish(picks);
        let last = people.pop().unwrap();
        assert!(people.iter().all(|p| p.frames.iter().all(Option::is_none)));
        last
    }

    fn xs(c: &ClipFaces) -> Vec<f32> {
        c.frames.iter().map(|s| s.as_ref().map_or(-1.0, |s| s.chosen.x)).collect()
    }

    #[test]
    fn one_face_at_a_time_needs_no_choice() {
        let w = watch(&(0..20).map(|i| (0.5, vec![face(if i < 10 { 10.0 } else { 50.0 })])).collect::<Vec<_>>());
        assert!(!w.crowded() && w.finish(&[]).is_empty());
    }

    #[test]
    fn a_choice_holds_whatever_order_the_faces_come_in() {
        let two = |i: usize| if i.is_multiple_of(3) { vec![face(50.0), face(10.0)] } else { vec![face(10.0), face(50.0)] };
        // The left one is not seen in a few frames: the choice does not go over to the right one.
        let w = watch(&(0..30).map(|i| (0.5, if (10..16).contains(&i) { vec![face(50.0)] } else { two(i) })).collect::<Vec<_>>());
        assert!(w.crowded());
        assert!(xs(&one(&w, &[(3, face(10.0))])).iter().all(|x| *x == 10.0));
        let right = one(&w, &[(3, face(10.0)), (20, face(50.0))]);
        assert!(xs(&right).iter().all(|x| *x == 50.0), "the later click wins: {:?}", xs(&right));
        assert!(right.frames.iter().all(|s| s.as_ref().is_some_and(|s| s.others == [face(10.0)])));
    }

    #[test]
    fn a_long_absence_leaves_the_other_face_alone() {
        let w = watch(&(0..120).map(|i| (0.5, if (20..90).contains(&i) { vec![face(50.0)] } else { vec![face(10.0), face(50.0)] })).collect::<Vec<_>>());
        let c = one(&w, &[(0, face(10.0))]);
        assert!(xs(&c).iter().all(|x| *x == 10.0), "{:?}", xs(&c));
        assert!(!c.at(60).unwrap().seen && c.at(110).unwrap().seen);
    }

    #[test]
    fn a_cut_goes_on_with_the_prominent_face_and_can_be_chosen_apart() {
        let big = Face { h: 16.0, ..face(30.0) };
        let mut f: Vec<_> = (0..20).map(|_| (0.2, vec![face(10.0), face(50.0)])).collect();
        f.extend((0..20).map(|_| (0.8, vec![big, face(56.0)])));
        let w = watch(&f);
        let c = xs(&one(&w, &[(0, face(10.0))]));
        assert!(c[..20].iter().all(|x| *x == 10.0) && c[20..].iter().all(|x| *x == 30.0), "{c:?}");
        let c = xs(&one(&w, &[(0, face(10.0)), (30, face(56.0))]));
        assert!(c[..20].iter().all(|x| *x == 10.0) && c[20..].iter().all(|x| *x == 56.0), "{c:?}");
    }

    #[test]
    fn a_close_up_after_a_cut_is_not_the_other_face_of_the_shot_before() {
        // The close-up is nearer the other face's old place than the chosen one's.
        let mut f: Vec<_> = (0..20).map(|_| (0.2, vec![face(10.0), face(50.0)])).collect();
        f.extend((0..20).map(|_| (0.8, vec![face(47.0)])));
        f.extend((0..20).map(|_| (0.2, vec![face(10.0), face(50.0)])));
        let c = xs(&one(&watch(&f), &[(0, face(10.0))]));
        assert!(c[..20].iter().chain(&c[40..]).all(|x| *x == 10.0) && c[20..40].iter().all(|x| *x == 47.0), "{c:?}");
    }

    #[test]
    fn the_chosen_face_is_found_again_after_the_other_one_came_and_went() {
        // The left face leaves; the right one is lost for 30 frames and is back long before it.
        let w = watch(
            &(0..160)
                .map(|i| {
                    let left = (!(20..120).contains(&i)).then(|| face(10.0));
                    let right = (!(40..70).contains(&i)).then(|| face(50.0));
                    (0.5, left.into_iter().chain(right).collect())
                })
                .collect::<Vec<_>>(),
        );
        let c = one(&w, &[(0, face(10.0))]);
        assert!(c.at(130).is_some_and(|s| s.seen && s.chosen.x == 10.0), "{:?}", c.at(130));
        assert!(c.frames.iter().flatten().all(|s| s.chosen.x == 10.0), "{:?}", xs(&c));
    }

    #[test]
    fn a_neighbour_who_is_lost_twice_is_still_the_neighbour() {
        // The left face leaves for good (or comes late); the right one is lost for 30 frames, twice.
        let right = |i: usize| (!(40..70).contains(&i) && !(125..155).contains(&i)).then(|| face(50.0));
        let clip = |left: std::ops::Range<usize>| {
            watch(&(0..200).map(|i| (0.5, left.contains(&i).then(|| face(10.0)).into_iter().chain(right(i)).collect())).collect::<Vec<_>>())
        };
        for (left, at) in [(0..20, 0), (180..200, 190)] {
            let c = one(&clip(left), &[(at, face(10.0))]);
            assert!(c.frames.iter().flatten().all(|s| s.chosen.x == 10.0), "{:?}", xs(&c));
        }
    }

    #[test]
    fn someone_hidden_behind_the_chosen_face_takes_none_of_its_skin() {
        // Someone further away walks past behind the chosen face, unseen while covered.
        let chosen = face(30.0);
        let w = watch(
            &(0..160)
                .map(|i| {
                    let x = 10.0 + 0.25 * i as f32;
                    let other = ((x - 30.0).abs() > 2.5).then(|| Face { h: 5.0, ..face(x) });
                    (0.5, std::iter::once(chosen).chain(other).collect())
                })
                .collect::<Vec<_>>(),
        );
        let c = one(&w, &[(0, chosen)]);
        assert!(c.at(80).is_some_and(|s| s.others.is_empty() && s.chosen == chosen), "{:?}", c.at(80));
        assert!([10, 150].iter().all(|&i| c.at(i).is_some_and(|s| s.others.len() == 1)));
    }

    #[test]
    fn a_neighbour_the_detector_misses_keeps_its_skin() {
        // Two heads come together (a kiss) and the other one is not detected any more.
        let other = face(30.0);
        let mine = |i: usize| face((18.0 + 0.2 * i as f32).min(28.5));
        let w = watch(&(0..60).map(|i| (0.5, if i < 30 { vec![mine(i), other] } else { vec![mine(i)] })).collect::<Vec<_>>());
        let c = one(&w, &[(0, mine(0))]);
        assert!((0..60).all(|i| c.at(i).is_some_and(|s| s.others == [other])), "{:?}", c.at(59));
    }

    #[test]
    fn a_short_insert_of_someone_else_is_no_second_face() {
        let w = watch(&(0..40).map(|i| (0.5, vec![face(if (15..23).contains(&i) { 50.0 } else { 10.0 })])).collect::<Vec<_>>());
        assert!(!w.crowded() && w.finish(&[]).is_empty());
    }

    #[test]
    fn a_crowd_is_not_judged_by_the_frames_so_far() {
        let mut w = FaceWatch::new(30);
        let mut was = false;
        for i in 0..30 {
            w.add(&vec![[0.5; 3]; W * H], W, H, &if i < 2 { vec![face(10.0), face(50.0)] } else { vec![face(10.0)] }, [0.0; 2]);
            assert!(!was || w.crowded(), "frame {i}");
            was = w.crowded();
        }
        assert!(!was);
    }

    #[test]
    fn a_false_alarm_is_no_second_face() {
        let w = watch(&(0..30).map(|i| (0.5, if i == 7 { vec![face(10.0), face(50.0)] } else { vec![face(10.0)] })).collect::<Vec<_>>());
        assert!(w.finish(&[]).is_empty());
    }

    #[test]
    fn skin_belongs_to_the_nearer_face() {
        let s = Scene { chosen: face(10.0), seen: true, others: vec![face(30.0)] };
        assert_eq!((s.share(10.0, 18.0), s.share(30.0, 18.0)), (1.0, 0.0));
        assert!((s.share(20.0, 18.0) - 0.5).abs() < 1e-3);
        assert!(s.is_chosen(&face(12.0)) && !s.is_chosen(&face(28.0)));
        let n = selfie::SIZE;
        let mut c = SkinClasses { data: vec![255; selfie::CLASSES * n * n] };
        s.cut(&mut c, [0, 0, 40, 40]);
        let at = |x: usize| c.data[FACE_SKIN * n * n + (18 * n / 40) * n + x * n / 40];
        assert_eq!((at(8), at(32)), (255, 0));
    }

    #[test]
    fn without_a_choice_everybody_is_retouched() {
        // A two-shot, a close-up of one, the two-shot again; the detector lists them in any order.
        let two = |i: usize| if i.is_multiple_of(3) { vec![face(50.0), face(10.0)] } else { vec![face(10.0), face(50.0)] };
        let mut f: Vec<_> = (0..20).map(|i| (0.2, two(i))).collect();
        f.extend((0..20).map(|_| (0.8, vec![face(30.0)])));
        f.extend((0..20).map(|i| (0.2, two(i))));
        let people = watch(&f).finish(&[]);
        assert_eq!(people.len(), 2);
        for i in 0..60 {
            let mut at: Vec<f32> = people_at(&people, i).iter().map(|(_, s)| s.chosen.x).collect();
            at.sort_by(f32::total_cmp);
            assert_eq!(at, if (20..40).contains(&i) { vec![30.0] } else { vec![10.0, 50.0] }, "frame {i}");
            let scenes: Vec<Scene> = people_at(&people, i).into_iter().map(|(_, s)| s).collect();
            assert!(left_alone(&scenes).is_empty() && scenes.iter().all(|s| s.others.len() + 1 == scenes.len()));
        }
        // Each keeps their place through a shot, and nobody is looked for where they are not.
        assert!(people.iter().all(|p| (1..20).all(|i| p.at(i).map(|s| s.chosen) == p.at(0).map(|s| s.chosen))));
        assert!(view(&people, 0, 30).is_some_and(|v| v.is_some()) != view(&people, 1, 30).is_some_and(|v| v.is_some()));
    }

    #[test]
    fn someone_small_in_the_background_is_left_alone() {
        let far = Face { h: 3.0, ..face(56.0) };
        let w = watch(&(0..30).map(|_| (0.5, vec![face(10.0), face(30.0), far])).collect::<Vec<_>>());
        let people = w.finish(&[]);
        let scenes: Vec<Scene> = people_at(&people, 15).into_iter().map(|(_, s)| s).collect();
        assert_eq!((people.len(), left_alone(&scenes)), (2, vec![far]));
        assert_eq!((owner(&scenes, 31.0, 18.0).map(|k| scenes[k].chosen), owner(&scenes, 56.0, 18.0)), (Some(face(30.0)), None));
        // Clicked, they are the one retouched.
        assert_eq!(one(&w, &[(3, far)]).at(15).map(|s| s.chosen), Some(far));
    }

    #[test]
    fn people_who_cross_do_not_share_a_face() {
        // The right one walks to the left, unseen while behind the other.
        let x = |i: usize| 50.0 - 0.5 * i as f32;
        let w =
            watch(&(0..100).map(|i| (0.5, std::iter::once(face(25.0)).chain(((x(i) - 25.0).abs() > 4.0).then(|| face(x(i)))).collect())).collect::<Vec<_>>());
        let people = w.finish(&[]);
        for i in 0..100 {
            let s = people_at(&people, i);
            let apart = (x(i) - 25.0).abs() > 4.0;
            assert!(s.iter().filter(|(_, s)| s.chosen == face(25.0)).count() == 1 && s.len() == 1 + usize::from(apart), "frame {i}: {s:?}");
        }
    }

    #[test]
    fn someone_turned_away_stays_in_their_shot() {
        let w = watch(&(0..150).map(|i| (0.5, if i < 20 { vec![face(10.0), face(50.0)] } else { vec![face(10.0)] })).collect::<Vec<_>>());
        let people = w.finish(&[]);
        assert!((0..150).all(|i| people_at(&people, i).len() == 2), "{people:?}");
        assert!(!people[1].at(140).unwrap().seen && people[0].at(140).unwrap().others.len() == 1);
    }

    #[test]
    fn a_vacated_place_takes_nothing_from_who_stays() {
        // The right one leaves, the left one moves over and stops 0.6 heights from the empty place.
        let x = |i: usize| (10.0 + 0.5 * i.saturating_sub(40) as f32).min(44.0);
        let w = watch(&(0..200).map(|i| (0.5, if i < 40 { vec![face(x(i)), face(50.0)] } else { vec![face(x(i))] })).collect::<Vec<_>>());
        let people = w.finish(&[]);
        for i in 120..200 {
            let s = people_at(&people, i);
            assert!(s.len() == 1 && s[0].1.others.is_empty() && s[0].1.chosen.x == 44.0, "frame {i}: {s:?}");
        }
        assert_eq!(people_at(&people, 60).len(), 2, "still held while nobody is near");
    }

    #[test]
    fn who_leaves_does_not_pass_the_retouch_to_the_background() {
        let far = Face { h: 3.0, ..face(38.0) };
        let w = watch(&(0..100).map(|i| (0.5, if i < 60 { vec![face(30.0), far] } else { vec![far] })).collect::<Vec<_>>());
        let people = w.finish(&[]);
        assert!((0..100).all(|i| people_at(&people, i).iter().all(|(_, s)| s.chosen == face(30.0) && s.others == [far])));
        assert_eq!(people_at(&people, 90).len(), 1);
    }

    #[test]
    fn a_chosen_person_keeps_their_place_in_the_list() {
        let big = Face { h: 12.0, ..face(10.0) };
        let w = watch(&(0..30).map(|_| (0.5, vec![big, face(50.0)])).collect::<Vec<_>>());
        let all = w.finish(&[]);
        for (who, f) in [(0, big), (1, face(50.0))] {
            assert_eq!(all[who].at(9).map(|s| s.chosen), Some(f));
            let one = w.finish(&[(5, f)]);
            assert_eq!(people_at(&one, 9).iter().map(|(k, s)| (*k, s.chosen)).collect::<Vec<_>>(), [(who, f)]);
        }
    }

    #[test]
    fn picks_survive_their_text() {
        let p = [FacePick::new(1.25, face(10.0)).unwrap(), FacePick::new(2.0, face(50.0)).unwrap()];
        assert_eq!(decode_picks(&encode_picks(&p)), p);
        assert!(decode_picks("x;1,2;1,2,3,0;nan,1,1,5").is_empty());
        assert_eq!(decode_picks(&encode_picks(&[p[0]; 30])).len(), MAX_PICKS);
    }
}
