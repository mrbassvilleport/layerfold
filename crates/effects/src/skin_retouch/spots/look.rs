//! What the networks see in the frames of a clip, frame after frame (the input of both passes).
//!
//! Unlike the stateless [`look`](super::super::look) of a single frame, a clip's look carries
//! state from frame to frame, as a video analysis does:
//! - the mesh is followed from the previous frame's mesh while it holds (the landmarker's
//!   tracking mode) and looked for afresh otherwise;
//! - with a mesh, `H` is the mesh's face height and the square is [`roi_around`] the mesh's mean;
//!   when the segmenter sees a face-skin blob there, `ratio` (face height over the square root of
//!   the blob's area, starting at 1.2) moves a fifth of the way towards this frame's value, and the
//!   blob's centre and `H` are remembered;
//! - without a mesh, the square around the remembered blob is segmented (three squares along the
//!   frame's longer axis when nothing is remembered); the largest blob wins, `H = ratio·√area`,
//!   followed slowly (`H ← H_prev + 0.15·(H − H_prev)`) when a blob was remembered, and remembered;
//!   no blob: no face, and nothing is remembered.

use effectcraft_raster::Image;
use effectcraft_segment::selfie::SkinClasses;

use super::super::faces::{Face, Scene};
use super::super::{
    BLOB_AGREES, Eyes, FrameLook, Installed, agrees, blob, face_height, faces_with, frame_size, is_chosen, look_chosen, models, network_rgb, roi_around,
    segment,
};

/// The starting face height over the square root of the face-skin area, and how fast the
/// measured ratio and the area-based face height are followed.
const RATIO: f64 = 1.2;
const RATIO_RATE: f64 = 0.2;
const H_RATE: f64 = 0.15;

/// A second look for the mesh of a frame that [`ClipLook`] found none in, around the face skin the
/// segmenter saw there (record `r`): the model's best guess where it vouches for none (glasses and
/// hair over the face bring its score to nothing with the features still in place), of the skin's
/// size. Good enough to carry a hand-made spot, whose place the picture then confirms
/// ([`HandFitter`](super::HandFitter)). Empty: none.
/// `scene`: the frame's faces, when the clip shows several.
pub fn late_mesh(img: &Image, working_linear: bool, r: &super::FrameRecord, scene: Option<&Scene>) -> Vec<[f32; 2]> {
    let (face, Some(skin)) = models() else { return Vec::new() };
    let Some((w, h, n)) = frame_size(img) else { return Vec::new() };
    let rgb = network_rgb(img, working_linear, n);
    late_mesh_with(&Installed { face, skin }, &rgb, w, h, r.roi, f64::from(r.face_h))
        .filter(|m| is_chosen(scene, m, w, h))
        .map(|m| m.iter().map(|p| [p[0], p[1]]).collect())
        .unwrap_or_default()
}

pub(in crate::skin_retouch) fn late_mesh_with(eyes: &dyn Eyes, rgb: &[[f32; 3]], w: usize, h: usize, roi: [usize; 4], face_h: f64) -> Option<Vec<[f32; 3]>> {
    let roi = roi.map(|v| v as f32);
    let fits = |p: &Vec<[f32; 3]>| agrees(p, face_h, w, h, BLOB_AGREES) && super::usable_mesh(Some(p)).is_some();
    eyes.mesh_in(rgb, w, h, roi).filter(fits).or_else(|| eyes.unsure_mesh_in(rgb, w, h, roi).filter(fits))
}

/// The state of a clip's analysis; feed it the frames in order.
#[derive(Clone, Debug)]
pub struct ClipLook {
    ratio: f64,
    /// Centre (frame pixels) and face height of the last face-skin blob.
    prev: Option<([f64; 2], f64)>,
    /// The last frame's mesh, followed into the next frame.
    mesh: Option<Vec<[f32; 3]>>,
}

impl Default for ClipLook {
    fn default() -> Self {
        ClipLook { ratio: RATIO, prev: None, mesh: None }
    }
}

impl ClipLook {
    pub fn new() -> ClipLook {
        ClipLook::default()
    }

    /// The next frame of the clip (premultiplied RGBA in the working space) with the installed
    /// models: its straight sRGB-encoded 0..1 pixels and what the networks see (`None`: no face).
    /// `None` without a skin model or for a frame too small or too large (the state is kept).
    pub fn look(&mut self, img: &Image, working_linear: bool) -> Option<(Vec<[f32; 3]>, Option<FrameLook>)> {
        let (face, skin) = models();
        let eyes = Installed { face, skin: skin? };
        let (w, h, n) = frame_size(img)?;
        let rgb = network_rgb(img, working_linear, n);
        let got = self.look_with(&eyes, &rgb, w, h);
        Some((rgb, got))
    }

    /// What the installed models see in the next frame, given as [`pixels`](Self::pixels): the chosen
    /// face of `scene` when the clip shows several, else the frame's.
    pub fn see(&mut self, rgb: &[[f32; 3]], w: usize, h: usize, scene: Option<&Scene>) -> Option<FrameLook> {
        let (face, skin) = models();
        let eyes = Installed { face, skin: skin? };
        match scene {
            Some(scene) => self.chosen_with(&eyes, rgb, w, h, scene),
            None => self.look_with(&eyes, rgb, w, h),
        }
    }

    /// The places of the faces in the frame [`look`](Self::look) has just given the pixels of,
    /// `seen` being what it saw (its mesh is not looked for again); `expected`: where faces were
    /// a moment ago.
    pub fn faces(rgb: &[[f32; 3]], w: usize, h: usize, seen: Option<&FrameLook>, expected: &[Face]) -> Vec<Face> {
        let (face, Some(skin)) = models() else { return Vec::new() };
        faces_with(&Installed { face, skin }, rgb, w, h, seen.and_then(|l| l.mesh.as_deref()), expected)
    }

    pub(in crate::skin_retouch) fn chosen_with(&mut self, eyes: &dyn Eyes, rgb: &[[f32; 3]], w: usize, h: usize, scene: &Scene) -> Option<FrameLook> {
        let mine = |m: &Vec<[f32; 3]>| is_chosen(Some(scene), m, w, h);
        let followed = self.mesh.as_ref().and_then(|prev| eyes.follow(rgb, w, h, prev)).filter(mine);
        self.mesh = followed.or_else(|| eyes.mesh_at(rgb, w, h, &scene.chosen).filter(mine));
        let look = look_chosen(eyes, rgb, w, h, scene, self.mesh.clone())?;
        self.prev = blob(&look.classes, look.roi).map(|(x, y, _)| ([x, y], look.face_h));
        Some(look)
    }

    /// A frame's straight sRGB-encoded 0..1 pixels as [`look`](Self::look) gives them, without the
    /// networks (pass 2 needs only the pixels). `None` for a frame too small or too large.
    pub fn pixels(img: &Image, working_linear: bool) -> Option<Vec<[f32; 3]>> {
        let (_, _, n) = frame_size(img)?;
        Some(network_rgb(img, working_linear, n))
    }

    pub(in crate::skin_retouch) fn look_with(&mut self, eyes: &dyn Eyes, rgb: &[[f32; 3]], w: usize, h: usize) -> Option<FrameLook> {
        let found = match &self.mesh {
            Some(prev) => eyes.follow(rgb, w, h, prev),
            None => eyes.mesh(rgb, w, h),
        };
        let found = found.and_then(|pts| face_height(&pts, w, h).map(|fh| (pts, fh)));
        self.mesh = found.as_ref().map(|(p, _)| p.clone());
        match found {
            Some((pts, face_h)) => self.with_mesh(eyes, rgb, w, h, pts, face_h),
            None => self.without_mesh(eyes, rgb, w, h),
        }
    }

    fn with_mesh(&mut self, eyes: &dyn Eyes, rgb: &[[f32; 3]], w: usize, h: usize, pts: Vec<[f32; 3]>, face_h: f64) -> Option<FrameLook> {
        let n = pts.len() as f64;
        let cx = pts.iter().map(|p| f64::from(p[0])).sum::<f64>() / n;
        let cy = pts.iter().map(|p| f64::from(p[1])).sum::<f64>() / n;
        let roi = roi_around(cx, cy, face_h, w, h)?;
        let classes = segment(eyes, rgb, w, h, roi)?;
        if let Some((bx, by, area)) = blob(&classes, roi) {
            let r = face_h / area.sqrt();
            if r.is_finite() {
                self.ratio += RATIO_RATE * (r - self.ratio);
            }
            self.prev = Some(([bx, by], face_h));
        }
        Some(FrameLook { mesh: Some(pts), roi, face_h, classes })
    }

    fn without_mesh(&mut self, eyes: &dyn Eyes, rgb: &[[f32; 3]], w: usize, h: usize) -> Option<FrameLook> {
        let rois: Vec<[usize; 4]> = match self.prev {
            None => {
                let side = w.min(h);
                let long = w.max(h) - side;
                let mut starts = vec![0, long / 2, long];
                starts.dedup();
                starts.into_iter().map(|s| if h >= w { [0, s, side, s + side] } else { [s, 0, s + side, side] }).collect()
            }
            Some((c, fh)) => roi_around(c[0], c[1], fh, w, h).into_iter().collect(),
        };
        let mut best: Option<([usize; 4], SkinClasses, [f64; 2], f64)> = None;
        for roi in rois {
            let Some(classes) = segment(eyes, rgb, w, h, roi) else { continue };
            let Some((bx, by, area)) = blob(&classes, roi) else { continue };
            if best.as_ref().is_none_or(|b| area > b.3) {
                best = Some((roi, classes, [bx, by], area));
            }
        }
        let Some((roi, classes, centre, area)) = best else {
            self.prev = None;
            return None;
        };
        let mut face_h = (self.ratio * area.sqrt()).min(4.0 * w.max(h) as f64);
        if let Some((_, ph)) = self.prev {
            face_h = ph + H_RATE * (face_h - ph);
        }
        if !(face_h.is_finite() && face_h > 0.0) {
            self.prev = None;
            return None;
        }
        self.prev = Some((centre, face_h));
        Some(FrameLook { mesh: None, roi, face_h, classes })
    }
}
