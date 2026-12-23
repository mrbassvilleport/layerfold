"""Make the pictures of docs/skin-retouch.md from two clips of invented people.

The clips are AI-generated (stills by MOSS-Image, animated by LTX-2.5) and are not stored in the repository.
Put them at editor/output/skin-demo/A.mp4 and B.mp4, and the two face models Settings downloads into
editor/output/skin-demo/cfg/models. The retouch is what Layerfold renders and the window is the real app;
only the divider, the captions and the cursor are drawn on top.

Usage: python editor/scripts/demo/skin.py [prepare] [before-after] [closeup] [edit-spots]
"""
import json
import math
import os
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

import capture
import common
from common import CLI, REPO, cmd

WORK = REPO / "editor" / "output" / "skin-demo"
OUT = REPO / "docs" / "images" / "skin-retouch"
os.environ["EFFECTCRAFT_CONFIG_DIR"] = str(WORK / "cfg")
FONT = REPO / "assets/fonts/Inter-Medium.ttf"
NOTE = "AI-generated person"


def run(steps, target, project=None):
    script = WORK / "steps.json"
    script.write_text(json.dumps([{"command": c, "params": p} for c, p in steps]), encoding="utf-8")
    source = ["--project", str(project)] if project else []
    subprocess.run([str(CLI), "run", "--commands", str(script), *source, "--save-as", str(target), "--json"], check=True, stdout=subprocess.DEVNULL)


def render(project, folder):
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(CLI), "render", "--project", str(project), "--gpu", "--format", "png", "--out", str(folder / "f[####].png"), "--audio", "off"], check=True)


def prepare():
    for clip in "AB":
        home = WORK / clip
        home.mkdir(parents=True, exist_ok=True)
        plain, retouched = home / "plain.ecproj", home / "retouched.ecproj"
        run([("file.newProject", {}), ("file.import", {"paths": [str(WORK / f"{clip}.mp4")], "newComp": True})], plain)
        run([("effect.apply", {"effect": "ec.blur.skinretouch", "layers": ["#1"]}), ("skin.analyze", {"layer": "#1", "wait": True})], retouched, plain)
    render(WORK / "A" / "plain.ecproj", WORK / "A" / "before")
    render(WORK / "A" / "retouched.ecproj", WORK / "A" / "after")


def frame(kind, k):
    return Image.open(WORK / "A" / kind / f"f{k:04}.png").convert("RGB")


def label(img, xy, text, size=15, anchor="la"):
    font = ImageFont.truetype(str(FONT), size)
    d = ImageDraw.Draw(img, "RGBA")
    x0, y0, x1, y1 = d.textbbox(xy, text, font=font, anchor=anchor)
    d.rounded_rectangle((x0 - 9, y0 - 6, x1 + 9, y1 + 6), 6, fill=(16, 18, 26, 190))
    d.text(xy, text, font=font, fill=(255, 255, 255, 255), anchor=anchor)


def animation(frames, name, ms):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0, quality=80, method=6)
    print(name, f"{path.stat().st_size / 1e6:.2f} MB, {len(frames)} frames, {frames[0].width}x{frames[0].height}")


def before_after():
    box, size = (250, 0, 1030, 585), (720, 540)
    frames = []
    for k in range(0, 120, 2):
        a, b = (frame(kind, k).crop(box).resize(size, Image.LANCZOS) for kind in ("before", "after"))
        # The divider crosses the face once each way, and the loop closes where it began.
        x = round(size[0] * (0.5 + 0.3 * math.sin(2 * math.pi * k / 120)))
        img = b.copy()
        img.paste(a.crop((0, 0, x, size[1])), (0, 0))
        ImageDraw.Draw(img).line((x, 0, x, size[1]), fill=(255, 255, 255), width=2)
        label(img, (18, 16), "Before")
        label(img, (size[0] - 18, 16), "After", anchor="ra")
        label(img, (18, size[1] - 14), NOTE, 12, "ld")
        frames.append(img)
    animation(frames, "before-after.webp", 83)


def closeup():
    k, half, side = 0, 62, 300
    places = [("Pimple: removed", 487, 288), ("Pimple: removed", 584, 476), ("Mole: kept", 802, 355)]
    img = Image.new("RGB", (3 * side + 2 * 8, 2 * side + 8 + 64), (255, 255, 255))
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(FONT), 17)
    for i, (title, x, y) in enumerate(places):
        left = i * (side + 8)
        d.text((left + side // 2, 16), title, font=font, fill=(30, 32, 40), anchor="mm")
        for row, (kind, word) in enumerate((("before", "Before"), ("after", "After"))):
            tile = frame(kind, k).crop((x - half, y - half, x + half, y + half)).resize((side, side), Image.LANCZOS)
            label(tile, (16, 14), word)
            img.paste(tile, (left, 34 + row * (side + 8)))
    small = ImageFont.truetype(str(FONT), 13)
    d.text((img.width // 2, img.height - 15), NOTE + ", one frame of the clip above, enlarged", font=small, fill=(90, 94, 104), anchor="mm")
    OUT.mkdir(parents=True, exist_ok=True)
    img.save(OUT / "closeup.webp", quality=88, method=6)


MARK = (856, 277)  # the pimple of clip B in the window


class SpotsFilm(capture.Film):
    """The viewer of the app on clip B at 100 %, with Edit Spots on."""

    def __init__(self):
        super().__init__("edit-spots", (307, 95, 1133, 660), start=(1010, 600))
        project = WORK / "B" / "retouched.ecproj"
        status = subprocess.run([str(CLI), "exec", "skin.status", "--params", '{"layer": "#1"}', "--project", str(project), "--json"],
                                check=True, capture_output=True, text=True, encoding="utf-8").stdout
        effect = json.loads(status)["effect"]
        self.steps = [
            cmd("prefs.set", key="general.language", value="en"),
            cmd("file.open", path=str(project)),
            cmd("layer.select", layers=["#1"]),
            {"method": "ui.click", "params": {"id": "panel.tab.EffectControls"}},
            {"method": "ui.click", "params": {"id": f"effectControls.skin.{effect}.editSpots"}},
            cmd("view.zoomIn"),
            cmd("view.zoomIn"),
            {"method": "ui.drag", "params": {"from": {"x": 900, "y": 300}, "to": {"x": 960, "y": 430}, "button": "middle"}},
            {"method": "pointer", "params": {"x": self.pos[0], "y": self.pos[1], "settle": 4.0}},
        ]

    def assemble(self):
        frames, (x0, y0, _, _) = [], self.crop
        for path, pos, down, hint in self.frames:
            img = Image.open(path).convert("RGB").crop(self.crop)
            # The mark is ten pixels wide: an enlarged copy shows what each click does to it.
            x, y, half, side = MARK[0] - x0, MARK[1] - y0, 19, 152
            zoom = img.crop((x - half, y - half, x + half, y + half)).resize((side, side), Image.LANCZOS)
            ImageDraw.Draw(zoom).rectangle((0, 0, side - 1, side - 1), outline=(255, 255, 255), width=2)
            img.paste(zoom, (20, 96))
            label(img, (30, 96 + side - 9), "4x", 12, "ld")
            if hint:
                label(img, (img.width - 18, 20), hint, 16, "ra")
            label(img, (img.width - 18, img.height - 14), NOTE, 12, "rd")
            capture.draw_cursor(img, (pos[0] - x0, pos[1] - y0), down)
            frames.append(img)
        animation(frames, "edit-spots.webp", round(1000 / capture.FPS))


def edit_spots():
    capture.snapshot = lambda steps, settle: common.snapshot(steps, size=(1440, 1200), settle=settle)
    f = SpotsFilm()
    f.begin(0.8)
    f.say("This pimple was taken for a mole and kept")
    f.go(MARK, 1.0)
    f.shot()
    f.hold(1.6)
    f.say("One click heals it in the whole clip")
    f.click()
    f.hold(1.8)
    f.say("Click again: off and on, to compare")
    for wait in (1.1, 1.3):
        f.click()
        f.hold(wait)
    f.say(None)
    f.go((1010, 600), 0.8)
    f.shot()
    f.hold(1.0)
    f.film()


JOBS = {"prepare": prepare, "before-after": before_after, "closeup": closeup, "edit-spots": edit_spots}

if __name__ == "__main__":
    for job in sys.argv[1:] or JOBS:
        JOBS[job]()
