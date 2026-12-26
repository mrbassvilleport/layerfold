# Skin Retouch

Skin Retouch is an effect for video of people. It smooths skin and evens its colour, takes pimples out of
the whole clip, and leaves moles, eyes, brows, lips and hair as they are. It works on your computer: no
frame is sent anywhere.

![A turning face, with a line moving between the original and the retouched picture](images/skin-retouch/before-after.webp)

Nothing was picked by hand here. The effect was applied with its default settings, found the two pimples,
followed them while the head turned, and kept the mole on the other cheek. Close up:

![Two pimples before and after, and a mole that stays](images/skin-retouch/closeup.webp)

The people on this page don't exist. Both clips are AI-generated; [how they were made](#about-the-pictures) is below.

## Trying it

1. Open Settings ▸ Skin Retouch and download the two face models. This is needed once. Layerfold doesn't
   include them and never downloads them by itself.
2. Select a video layer and choose Effect ▸ Blur & Sharpen ▸ Skin Retouch.
3. Smoothing shows at once. Pimples go when the analysis of the clip is done; it runs in the background,
   and its progress is in Effect Controls. The five-second clip above (1280×704) took about a minute on an
   RTX 3060.

| Control | What it does |
|---|---|
| Strength | How much the skin is smoothed and its colour evened. 0 to 100, 50 to start with |
| Blemishes | How much pimples and small dark or red dots are removed. 0 to 100, 100 to start with |
| Analyze | Looks through the clip again |
| Edit Spots | Lets you choose single marks in the viewer |

## Choosing marks yourself

The analysis can be wrong. In the second clip it took a pimple above the eyebrow for a mole and kept it.
Edit Spots shows a circle on every mark, and a click changes what happens to it:

![Healing a mark with one click in the viewer, then switching it off and on](images/skin-retouch/edit-spots.webp)

| In the viewer | Result |
|---|---|
| Click on skin | That place is healed, whatever is there |
| Click on a circle | The mark is switched off or on. Nothing is calculated again, so you can compare |
| Alt+click on a circle you added | The mark is deleted |
| Alt+click on skin | That mark is protected: the retouch won't touch it |
| Ctrl+click on a face | Only that person is retouched. Again on the same face: everybody |
| Esc | Done |

In a clip that shows several people, every one of them is retouched, except someone small in the
background. Edit Spots outlines the faces: solid ones are retouched, dashed ones are not. To retouch one
person alone, hold Ctrl and click their face; do it again to go back to everybody. The clip is analysed
again each time.

A solid circle is healed, a dashed one is left alone. When you click on skin, the frame you are looking at
changes first and the rest of the clip follows in the background. Your choices are saved in the project,
and Undo takes them back one at a time.

## How it works

```mermaid
flowchart TB
  subgraph clip [Once for the clip, in the background]
    A[Find marks on the face] --> B{Pimple or mole?}
    B -->|pimple| C[Follow it through the clip]
    B -->|mole| D[Follow it and keep it]
  end
  subgraph frame [On every frame]
    E[Find the face and the skin] --> F[Patch the pimples]
    F --> G[Fade small dots]
    G --> H[Smooth the skin, even its colour]
  end
  C --> F
  D --> G
```

- One model finds the face as a mesh of 478 points, the other says which pixels are skin. Together they
  keep the eyes, brows, lips and hair out of the retouch.
- A patch is filled from the skin around the pimple and keeps the skin's grain. A large pimple on a close-up is
  replaced whole, highlight included, with the pores and fine creases of clean skin beside it.
- A pimple is patched in every frame that shows it, or not at all. If the patch would show in some frames,
  the pimple is left alone in the whole clip and Edit Spots says why. A large pimple on a close-up is
  patched through the whole turn of the head, in profile too; only next to hair does its patch give way for a while.
- The soft filter needs no analysis. It fades small round dots that the analysis didn't list, and leaves
  folds, creases and broad blush.

## What it can't do yet

- Strength and Blemishes are the same for everybody. To give two people different amounts, put Skin Retouch
  on the layer twice and choose one face in each. In an edited clip, choose again after every cut that
  brings a new view.
- It tells faces apart by where they are, not by who they are. This matters only when you chose one person:
  after a cut, or when people cross, it can go on with the wrong one. Click the right face in that shot.
- Until the analysis has finished, only one face of several is smoothed.
- It retouches at most six people in a clip. Two faces that almost touch can be taken for one.
- The analysis can take a pimple for a mole, or a mole for a pimple. A click in Edit Spots corrects it.
- It heals marks on the face. The neck and the ears are skin to the smoothing, but marks there can't be chosen.
- With the head turned far away the face mesh can be lost. The eyes and lips are then protected only by the
  coarser skin map.
- In profile the redness of a big pimple goes, but its bump stays on the edge of the face. The patch of a very
  big pimple can be a little smoother than the skin around it.
- Small dark dots and freckles fade along with the pimples. Lower Blemishes, or protect the ones you want with Alt+click.
- Frames that aren't cached play slowly, at a few frames per second.
- Pimples aren't analysed on adjustment layers or on layers played backwards.

## About the pictures

The stills were generated with MOSS-Image and animated with LTX-2.5. The generator drew pimples far too
large, so they were scaled down to a natural size on the stills. The retouch in the pictures is
Layerfold's own output, and the editing view is the program itself; the dividing line, the captions,
the enlarged inset and the cursor were added on top. The script is
[editor/scripts/demo/skin.py](../editor/scripts/demo/skin.py).
