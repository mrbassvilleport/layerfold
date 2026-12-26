# What Layerfold changes in EffectCraft

Layerfold is based on [EffectCraft](https://github.com/storytold/effectcraft) 0.27.0, tag `v0.27.0`,
commit `f34b176a0ced3c852ecc5be9addffcfdbbdc1573`. This file lists how it differs. It also serves as
the notice of modified files that the Apache-2.0 license asks for. To see every changed line, compare
this repository with that tag. Most of the changes are in `crates/ui-egui/`, `crates/engine/`,
`crates/project/` and `editor/`.

## Layer groups

- Layers can be grouped, and groups can be nested. The commands are `layer.group`, `layer.ungroup`,
  `layer.groupAdd`, `layer.groupRemove` and `layer.groupUpdate`, and they work from scripts as well.
- Each group has Video, Audio and Lock switches that act on everything inside it. A group's Video
  works like the eye of each layer inside: the layers leave the picture, but effects can still read
  them and a track matte inside still works.
- Layers go in and out of groups by dragging, and whole groups can be moved the same way.
- Each group's row has a read-only hatched bar: the union of its layers' spans, with thin lines across
  the gaps. Clicking it selects the group's layers, and a double click collapses or expands the group.
- A group's icon on the timeline is filled, so groups stand out from layers.
- A locked group protects its layers from commands as well as from the mouse: paste, delete,
  precompose, analysis jobs (tracking, Roto Brush, Warp Stabilizer and others) and layers created from
  other layers. A layer can't be removed while a layer in a locked group depends on it through a parent,
  a matte or an expression.
- Rendering, solo, export (layered frames, Lottie, FCP XML, FCPXML, OTIO) and the `active`, `hasVideo`
  and `audioActive` values in expressions and scripts take groups into account.
- AAF, OMF and EDL can't mark a clip as disabled, so an export to them leaves out the sound of muted
  layers and, in AAF and EDL, the picture of hidden ones, by their own switch or a group's. A hidden
  layer's sound is written like any other layer's. EffectCraft exports hidden and muted layers there as
  ordinary clips, which show and play. (OMF never holds a picture.)
- The camera tools' pivot under the cursor and scene centre, and the check that decides whether a frozen
  Object Matte is out of date, skip layers in a group with Video off, track matte sources included.
- Precompose takes layers from one group level only, and the new layer takes their place in the group.
- Un-precompose puts the unpacked layers in the pre-comp layer's groups. It refuses a locked group, and
  warns before dropping groups inside the nested composition that hide, mute or lock layers.
- Create 3D Layer Instance puts the copy of a model that sits in a group at the top of that group, so
  the group's switches apply to it.
- Roto Brush and Object Matte that finish while the layer's group is locked keep the layer unchanged;
  tracking that couldn't be saved runs again once the group is unlocked.

## Timeline editing

- Alt+drag on a clip slips the video inside it (`layer.slip` with the new `holdKeys` parameter). The
  clip and its keyframes stay, and layer markers move with the video. Without `holdKeys` the command
  behaves as in After Effects, for scripts.
- Clip edges stick to the start and end of the source within 8 pixels and go past them into a frozen
  frame if you keep pulling.
- Layer ▸ Time ▸ Trim to Source (`layer.trimToSource`) stretches a clip to the whole source.
- A thin, faint line along the track shows how far the source reaches past the clip.
- Video and image layers show frames on their tracks (`panels/filmstrip.rs`). They are off for nested
  compositions and layers with Time Remap. The header button `timeline.switch.layerFrames` turns them off
  for the timeline, and the layer switch `frames` turns them off for one layer. The second is saved in
  the project and is part of Undo.
- Shift snaps keyframes and layer edges to the playhead, other keyframes, layer edges and group edges
  within 8 pixels, with a line and a label for the target. EffectCraft 0.24 snaps a dragged layer bar
  with Shift too; group edges and the label are Layerfold's, and here only targets on screen count. In
  the graph editor it works with the Snap button off.
- The middle mouse button pans the timeline through time and through the rows.
- Alt+click picks the active layer of a selection, in the timeline and in the viewer. A new group
  gathers around it (`layer.setActive`).
- Group rows have the same separator line as layer rows.
- A text layer's bar repeats its text faintly along its whole length: the text of its first frame or
  first non-empty key that isn't muted, or the layer's name when an expression decides the text or
  there is none.
- The graph editor no longer hangs on very large values (around `1e20`), and a stored value range it
  can't use gives way to the automatic one (`crates/ui-egui/src/panels/graph.rs`).

## Playback

- A group's Audio switch can be changed during playback, as EffectCraft 0.24 allows for a layer's own
  Audio and Solo switches.

## Effects

- Skin Retouch (`ec.blur.skinretouch`, in Blur & Sharpen) smooths skin and evens its colour with one
  Strength slider. Hair, beard, brows, eyes, lips and glasses stay as they are. The mask is made on
  the CPU once per frame and kept, so the slider doesn't repeat that work; the smoothing runs on the GPU
  (`crates/effects/src/skin_retouch.rs`, `crates/gpu/src/fx_skin.rs`).
- The effect finds skin with two trained models that the program doesn't ship: MediaPipe Multiclass
  Selfie Segmentation and the MediaPipe Face Landmarker. Settings ▸ Skin Retouch downloads them when
  you ask, or installs them from a file. Until both are installed the effect leaves the picture
  unchanged, and Effect Controls says why. The commands are `skin.models`, `skin.model.download`,
  `skin.model.install` and `skin.model.remove`.
- For this, `crates/segment` gained the selfie segmenter (`selfie.rs`), the TFLite operations it needs,
  and 3D mesh points and detection thresholds for the Face Landmarker.
- Skin Retouch also removes pimples, with a Blemishes slider. An analysis of the whole clip unwraps
  the face of its frames onto one surface, finds round red marks there and follows each through every
  frame, also while the face mesh is lost. Dark marks such as moles are not patched. In a fast head
  turn the image tracking can fall behind a mark or settle on a clearer one nearby (a scratch on the
  neck next to a faint spot on the jaw): where the face mesh is steady and shows the mark's skin
  squarely, it puts the mark back at its own place (`spots/track.rs`).
- The analysis then checks every followed mark through the clip twice more (`spots/fit.rs`). It
  finds the mark itself in each frame by its look, so the patch sits on the mark and not on the
  tracker's guess, and gives the mark one shape for the whole clip. Each mark is healed in every
  frame that shows it or left alone in all of them, never in some frames only: a patch that shows,
  flickers, appears or disappears is worse than a mark left as it is. The exception is a large mark (see
  below) that comes under hair for a while: its patch gives way to the hair and
  comes back after it. A small mark is left alone when it comes close to the face's edge or to hair in several frames,
  and any mark when it moves away from where it was followed (a fast move) or when no mark is found at its
  place. Edit Spots draws such marks faint and says why when the pointer is over one; switching it off or
  on is still kept for later analyses. The status line counts the marks healed and those left alone.
- At render time the patch is filled from the skin around it, keeps the skin's fine grain and
  continues a line that crosses it, on the CPU and on the GPU (`crates/effects/src/skin_retouch/spots.rs`
  and `spots/`, `crates/gpu/src/fx_skin.rs`). What is not skin next to the patch stays as it is.
- A large mark (16 pixels across or more on the frame, as on a close-up) gets a patch whose every distance
  grows with the mark (`spots/wide.rs`, `spots/donor.rs`). The hole takes in the highlight of a glossy pimple. The
  tone under it is the smoothest surface held by the skin at its edge, and the pores and fine creases come
  from clean skin beside it, one place chosen for the whole clip. Smaller marks are filled as before.
- A large pimple is healed through the whole turn of the head, in profile too. At the face's contour each
  pixel is taken as a mix of skin and background, and only its skin part is filled, so the contour keeps its
  place and its softness, and the pimple's bump stays on it without its colour. In a fast turn back the patch
  is placed from the first frame that shows the mark clearly, backwards, so it no longer lags behind. Where
  the turned pimple no longer looks like itself, its redness says where it is and how large its patch has to be
  (`spots/seen.rs`), so it does not show through for a few frames.
- A glossy pimple's highlight no longer counts as the hard edge of a piercing, so such pimples are healed by
  themselves on close-ups too; what shows unlit grey, as metal does, is still left alone. A large mark clicked
  in Edit Spots is measured and followed by its own size: its red rim goes with it, and the patch no longer
  falls behind in a turn of the head.
- The stored analysis changed with this: a project analysed by an earlier version has its analysis
  made again in the background once it is opened with the models loaded, and its pimples are not
  healed until then. Marks chosen by hand and switched off are kept.
- The analysis runs in the background as soon as the effect is applied and the models are loaded,
  like Warp Stabilizer's, with Analyze and Cancel in Effect Controls. Its result is saved in the
  project but is no step of the history: Undo takes back what you did, never the analysis. It runs
  again when the footage, the layer's masks or the effects above change
  (`crates/engine/src/analysis/skin_spots.rs`). The commands are `skin.analyze`, `skin.cancel`
  and `skin.status`.
- Single marks can be chosen by hand. Edit Spots in Effect Controls draws a circle on every mark in
  the viewer: a click on the skin heals that place, a click on a circle switches the mark off or on at
  once (nothing is calculated, so it can be compared with and without), and Alt+click on a hand-made
  circle deletes it. A list in the viewer says what every click does.
- A place chosen by hand is healed whatever is there: the mark under the pointer, or a small disc of
  plain skin. The clicked frame is healed right away, and a background job follows the place through
  the clip (`spots/hand.rs`): by the picture around it from frame to frame, by the face mesh, and by
  how the mark itself looked where it was clicked. It holds in profile and behind a strand of hair, and
  fades only in the frames where the place is turned away or covered. The rest of the analysis stays
  as it is. Analyses stored by an earlier version are made again once.
- Each added mark is one step of Undo, however quickly the marks are added and whatever else is edited
  meanwhile; undoing one leaves the earlier ones healed, and a mark brought back by Redo is healed again
  by itself. The choices are kept when the clip is analysed again. The commands are `skin.spots`,
  `skin.spot.add`, `skin.spot.set` and `skin.spot.remove` (`spots/choice.rs`,
  `crates/ui-egui/src/panels/skin_spots_tool.rs`).
- In a clip that shows several people one Skin Retouch works on all of them. The analysis notes every
  face, links them from frame to frame and gives each person a square, a mask and an analysis of their
  own (`crates/effects/src/skin_retouch/faces.rs`), up to six people. Someone small in the background is
  left alone. A Ctrl+click on a face in Edit Spots, or `skin.face.choose`, leaves that one person: the
  others' skin is taken out of the retouch, also cheek to cheek. `skin.face.reset` goes back to everybody,
  `skin.faces` lists the faces. A clip that shows one face at a time is analysed as before.
- Analyses (Skin Retouch's, Warp Stabilizer's and others) of footage that a command imported with forward
  slashes on Windows are kept when the project is reopened (`crates/engine/src/analysis/frames_key.rs`).
- The face surface layout for that analysis is derived from MediaPipe's canonical face model (see
  `ATTRIBUTION.md`).
- Blemishes also runs a soft blemish filter on every frame that has a face, with no analysis needed
  (`spots/soften.rs`). Each small round dark dip of the skin is lightened and each small round red
  or yellow bump flattened, by an amount that follows the frame continuously, so a mark the analysis
  did not list still fades and nothing switches on and off from one frame to the next. A mark counts
  as small and round when it is shorter than 3.6 % of the face height in every direction, so creases,
  folds, hair, shadow edges and broad blush stay. A dip as deep as a mole is left whole. The eyes and
  the nose base are kept out by zones around the face mesh's points (the end of a lid's crease in a
  blink is a small round dip too), and nostrils by their depth. The Blemishes slider sets its
  strength; it runs after the patches, on the CPU, and its result is cached per frame, so dragging
  Strength does not repeat it.
- Marks can be kept. Alt+click in Edit Spots adds a mark that the retouch leaves alone, the filter
  included; it is followed through the clip like any mark added by hand (`skin.spot.add` with
  `keep: true`). An automatic mark switched off is kept the same way: the filter leaves its tracked
  place alone in every frame. A kept mark has a dashed light-blue circle, and the hover says what a
  click does.
- The analysis keeps moles by itself. The filter's own depth rule works frame by frame, so in a
  blurred frame, or with the head turned away, a mole can fall under it and fade. The analysis
  measures every dark mark once with that rule on the clip's mean face texture; a deep one is a mole
  (at most 12, the deepest), followed through the clip and kept by default, so the filter leaves it
  alone in every frame. The depth was set on two clips, between their dark pimples and their moles;
  a dark pimple taken for a mole gets a dashed circle like any kept mark. It is checked like the other marks, so one click heals it without a new
  analysis, and another keeps it again. `skin.spots` says which marks are moles and what happens to
  each (`mole`, `action`: `heal` or `keep`), and `skin.status` counts the marks kept. Analyses stored
  by an earlier version are made again.
- Skin Retouch finds the face mesh more reliably (`FaceLandmarker::find_settled` in
  `crates/segment/src/mediapipe.rs`; the search of the face tracker and the other face features is
  unchanged). The face detector's best box is not always the face (a hand or a curl of hair can win),
  so the mesh model reads up to four of the best boxes and keeps the first unless a later one is
  clearly surer. A mesh read from a badly turned or badly
  sized crop can land askew over the face while still passing the presence threshold, so the crop is
  taken again from the mesh's own points until it settles (up to four times); a mesh that never settles
  counts as no face. When the whole frame gives no mesh (a small or blurred face, as in a fast move on
  4K footage), Skin Retouch looks again inside the skin's own square and takes a mesh found there if its
  face height agrees with the skin's (`crates/effects/src/skin_retouch.rs`), so the eyes, brows and
  lips keep their protection in that frame.
- Skin Retouch no longer recolours an eye in frames where glasses or hair over the face make the mesh
  model unsure (`FaceLandmarker::find_unsure`). A mesh that settles in place but scores too low now
  still protects the eyes, brows and lips, when its height is near the skin's and the face is turned no more
  than 30°. Otherwise it only helps to follow marks chosen by hand.

## Windows

- An MSI installer (`editor/packaging/windows/`, `editor/scripts/package-msi.ps1`) that installs beside
  the official EffectCraft. It isn't code-signed.
- A build setup that doesn't need Visual Studio: a local Rust and LLVM-MinGW in `editor/.tools/`.
- Fixes for failures specific to this toolchain: posterize rounding in `crates/effects/src/misc.rs`,
  which made CPU and GPU results differ, and path and rounding assumptions in tests.
- Debug builds and tests link a Common Controls 6 manifest (`editor/scripts/dev-manifest/`), without which
  they stop at startup on this toolchain. Release builds don't need it.
- Interface tests share one copy of the system fallback fonts per process instead of copying them for
  every test window, which ran out of memory in a single test process (`crates/ui-egui/src/theme.rs`).
- An export no longer leaves an empty `.effectcraft-cleanup-…` folder beside its output
  (`crates/export/src/out/storage.rs`).
- Two cleanups of the same disk cache folder running at once both finish
  (`remove_folder` and `remove_owned_folder` in `disk_cache.rs`).
- Invalid (NaN) values in HLG footage read as 0 on the GPU, also on AMD drivers
  (`shaders/kernels.wgsl`).
- The control channel's connection is no longer inherited by child processes such as the crash
  reporter, which kept a client from seeing the connection close (`apps/effectcraft/src/control_server.rs`).

## Name and identity

- The product is called Layerfold, with its own icon, window title and settings folder
  (`%APPDATA%\Layerfold`). On first run it copies settings from `%APPDATA%\EffectCraft` once.
- ArtCraft logos and brand files are removed, as their terms require for modified versions.
- Removed: the update check, the links to Discord, the ArtCraft site and sibling apps, and upstream's
  release, packaging and CI files. Help and About link to this repository and to the original project.
- Internal names stay: crates are `effectcraft-*`, programs are `effectcraft.exe` and
  `effectcraft-cli.exe`, and projects are `.ecproj`, so EffectCraft projects open here and later
  EffectCraft versions can be merged.

## Security

These close some gaps inherited from EffectCraft, not all of them. **Open projects and run scripts only
from people you trust:** a project can still name a file or an output path outside these checks, and
a script can still write and read files through other commands, even with its permission off.

- Proxy paths stored in a project, and footage paths in an imported template or timeline, now follow
  the same rule as a project's own footage.
- `ui.set` on the control channel no longer accepts a timeline zoom that would hang the program.
- With Allow Scripts to Write Files and Access Network off, a script can no longer write a file it
  names through commands such as `file.saveCopy`. It can still save a project as `.ecproj`.
- The switch in the ArtCraft Launcher that lets agents control EffectCraft doesn't apply to Layerfold:
  that permission is for another program. Agents connect through `effectcraft-cli mcp`, with
  `--bridge` for a window started with `--control`.
- `editor/scripts/setup.ps1` checks the hash of the Rust installer it downloads.
- Layer ▸ Create (Shapes from Vector, Editable Text) no longer reads footage marked missing, and follows
  stored paths by the same rule as the rest of the project. Images it extracts from a vector file take
  a free name beside the source instead of replacing a file there.

## Added files

- `editor/` holds our build scripts, installer and demo filming.
- `docs/images/demo/` holds the animations in the README. `editor/scripts/demo/` films them from
  synthetic clips with the `snapshot` example, which gained step-by-step pointer gestures for this.
- `docs/skin-retouch.md` explains Skin Retouch. Its pictures in `docs/images/skin-retouch/` show AI-generated
  people; `editor/scripts/demo/skin.py` makes them.

## Known limits

- Tested on one Windows computer, mostly with synthetic input. The installer hasn't been tried on
  another computer. Linux, macOS and the web version are not tested here.
- Keyframes made by tracking stay in place during a slip, so tracking has to be repeated afterwards.
- All expressions share one JavaScript environment (from `crates/expr`). An expression that deliberately
  redefines a shared function can get around the locked group check. The result is an allowed delete,
  which Undo reverses.
- Skin Retouch has one Strength and one Blemishes for everybody in the clip; different amounts take two
  effects on the same layer with one face chosen in each. Until the analysis of a clip with several faces
  is done only one of them is smoothed, and the smoothing can jump between them. Faces are told apart by
  place, not by likeness, which matters when one person was chosen: after a cut the face at the same
  place is taken, else the most prominent one, and people who cross in front of each other can be mixed
  up. A Ctrl+click on the right face in that shot corrects it. Two faces that almost touch can be seen as
  one, and the second one's eyes then lose their protection. Checked on two real clips with two people
  each and on generated ones; people crossing and faces in the background only in automated tests.
- Skin Retouch looks at every frame on its own: about 0.2 s of CPU work for a new 1080×1920 frame, so
  frames that aren't cached yet play slowly. A face turned far from the camera can get no face mesh, and
  then eyes, brows and lips are protected only by the rougher segmentation mask. Checked on two clips.
- Skin Retouch's pimple removal needs its analysis first, and the analysis reads every frame up to
  four times: 46 seconds for a five-second 24 fps clip of 1280×704 (15 to 20 seconds for every second
  of a 60 fps 1080×1920 clip before the check of the marks was added; not measured since). Marks on
  the neck or on a side of the face seen only briefly are not found. A small pimple that comes close to the
  face's contour or to hair in several frames, or any that is lost in a fast move, stays as it is in the
  whole clip. A large one goes in profile, but its bump stays on the contour. The distances of that check are in frame pixels
  and were set on faces 430 to 610 pixels tall (1080×1920 clips). The
  patch of a very large pimple can be a little smoother than the skin around it. Close-ups were checked on
  generated people only. The fill was not checked with a blurring effect above Skin Retouch. In a
  preview at half or quarter resolution a patch is coarser than in the full-size render. Checked on four clips.
- The soft blemish filter takes about 0.1 s of CPU per frame for a face 860 pixels tall (1280×704) and
  for a 4K portrait, on 12 threads, and runs on every frame not yet cached. Moles are found only inside
  the area searched for pimples: a mole near the hair or the face's edge outside it gets no circle, and
  the filter's own depth rule is all that keeps it, and a light mole there can fade when the head
  turns (Alt+click keeps it). Checked on two clips.
- A mark added by hand needs a face mesh on the frame it is clicked on, and the click runs the two
  networks on that frame, so the window pauses for a moment. Its circle appears once it has been
  followed. After the project is reopened, the first added mark starts a full analysis. Checked on
  one clip.
- Interface translations are incomplete.
- Building the MSI needs a licence bundle in `editor/output/share-windows/`, which isn't in this
  repository and no script here creates. The program itself builds without it.
