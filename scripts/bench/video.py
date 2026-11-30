"""The Sidestep study video (about two minutes, 1920 x 1080, 25 frames per second, captions instead of narration).

Built from films of traced benchmark episodes (``scripts/bench/film.py`` of ``run.py --replay --trace`` runs: the
logged runs replayed exactly), the models' views at their decisions in those runs, the paper's numbers
(``paper/sidestep_bench/numbers/macros.tex``, so that the video states what the paper states), its teaser figure, and
the render/transfer strips of the realism study. Sections: title, the benchmark, a failure, the interface, the same
episode with the interface, results, what does not work, future work.

Usage (from the repository root, Isaac Lab environment for imageio's ffmpeg; Ghostscript for the teaser figure):
    python scripts/bench/video.py --out sidestep_video.mp4 [--preview DIR]
"""

import argparse
import json
import os
import re
import subprocess
import sys

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
PAPER = os.path.join(PROJECT, "paper", "sidestep_bench")
FILM = os.path.join(PROJECT, "logs", "bench_film")
W, H, FPS = 1920, 1080, 25
COL = {"text": (246, 247, 249), "dim": (188, 195, 208), "accent": (84, 172, 255), "red": (242, 84, 84),
       "green": (84, 205, 128), "amber": (255, 196, 61), "bg": (13, 16, 22), "panel": (24, 29, 38)}

# the episodes: films (film.py) and the traced runs they come from (views and decisions of the filmed robot)
CLIPS = {
    "fail": ("final/gemma_plain_c1r5_side.mp4", "gemma-4-31b-vlmnav_f000000/crossing-goal-s1", 5),
    "pai": ("final/gemma_pai_c1r5_side.mp4", "gemma-4-31b-vlmnav_f111111/crossing-goal-s1", 5),
    "walk_in": ("final/gemma_pai_c1r4_chase.mp4", "gemma-4-31b-vlmnav_f111111/crossing-goal-s1", 4),
    "title": ("final/gemma_pai_c1r27_side.mp4", "gemma-4-31b-vlmnav_f111111/crossing-goal-s1", 27),
    "plaza": ("final/gemma_pai_c1r27_drone.mp4", "gemma-4-31b-vlmnav_f111111/crossing-goal-s1", 27),
    "sidewalk": ("final/qwen_pai_s3r6_chase.mp4", "qwen3.5-27b-vlmnav_f111111/sidewalk-goal-s3", 6),
    "crosswalk": ("final/gemma_pai_c1r9_side.mp4", "gemma-4-31b-vlmnav_f111111/crossing-goal-s1", 9),
    "future": ("final/gemma_pai_c1r27_side.mp4", "gemma-4-31b-vlmnav_f111111/crossing-goal-s1", 27),
}
COSMOS = os.path.join(PROJECT, "logs", "bench_realism_sim", "controls")
COSMOS_CLIP = "clip_633884540_1793458461785642840"
MODELS = [("QwenMid", "Qwen3.5-27B"), ("Gemma", "Gemma 4 31B"), ("QwenLarge", "Qwen3.5-122B-A10B"),
          ("QwenSmall", "Qwen3.5-9B"), ("QwenNew", "Qwen3.8-27B"), ("Unifolm", "UnifoLM-ER-1-4B"),
          ("EmbodiedRone", "Embodied-R1.5-8B"), ("QwenFlash", "Qwen3.8-Flash-Next"), ("Mimo", "MiMo-Embodied-7B"),
          ("HyEmbodied", "Hy-Embodied-VLM-1.0")]
FACTORS = [("Prompt", "Avoidance prompt"), ("Rate", "0.5 s decisions"), ("Anticipation", "Anticipation"),
           ("Clearance", "Clearance"), ("Map", "Roadway map"), ("Moves", "Steps")]


def font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(os.path.join(HERE, "video_fonts", f"IBMPlexSans-{weight}.ttf"), size)


def macros() -> dict:
    """The paper's numbers, as printed (LaTeX markup removed)."""
    out = {}
    for name, value in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*?)\\xspace\}",
                                  open(os.path.join(PAPER, "numbers", "macros.tex")).read()):
        v = value.replace("$-$", "\u2212").replace("$<$", "<").replace("\\%", "%").replace("{,}", ",")
        out[name] = re.sub(r"[${}]|\\,", "", v)
    return out


M = macros()


def number(name: str) -> float:
    return float(M[name].replace("%", "").replace("\u2212", "-").replace("+", ""))


# drawing ----------------------------------------------------------------------------------------------------------

def ramp(t: float, dur: float, fade_in: float = 0.35, fade_out: float = 0.35) -> float:
    """Opacity of an element shown from 0 to ``dur`` (s) with fades."""
    if t < 0 or t > dur:
        return 0.0
    a = min(1.0, t / fade_in) if fade_in > 0 else 1.0
    b = min(1.0, (dur - t) / fade_out) if fade_out > 0 else 1.0
    return max(0.0, min(a, b))


def wrap(draw: ImageDraw.ImageDraw, text: str, fnt, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        trial = (line + " " + word).strip()
        if draw.textlength(trial, font=fnt) <= width:
            line = trial
        else:
            lines.append(line)
            line = word
    return lines + ([line] if line else [])


def overlay(base: Image.Image, fn) -> Image.Image:
    """Draw with alpha on a transparent layer over ``base``."""
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    fn(ImageDraw.Draw(layer))
    return Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")


def caption(img: Image.Image, text: str, alpha: float, top: bool = False, size: int = 40) -> Image.Image:
    """A caption on a translucent band (bottom, or top)."""
    if alpha <= 0 or not text:
        return img
    fnt = font("Medium", size)

    def fn(d):
        lines = wrap(d, text, fnt, W - 360)
        lh = int(size * 1.32)
        band = len(lines) * lh + 52
        y0 = 70 if top else H - band - 58
        d.rounded_rectangle((150, y0, W - 150, y0 + band), radius=18, fill=(10, 13, 18, int(196 * alpha)))
        for k, line in enumerate(lines):
            tw = d.textlength(line, font=fnt)
            d.text(((W - tw) / 2, y0 + 26 + k * lh), line, font=fnt, fill=(*COL["text"], int(255 * alpha)))

    return overlay(img, fn)


def tag(img: Image.Image, text: str, alpha: float, color=COL["accent"]) -> Image.Image:
    """The section's tag, top left."""
    if alpha <= 0:
        return img
    fnt = font("SemiBold", 26)

    def fn(d):
        tw = d.textlength(text, font=fnt)
        d.rounded_rectangle((48, 44, 48 + tw + 40, 44 + 52), radius=10, fill=(10, 13, 18, int(170 * alpha)))
        d.rectangle((48, 44, 54, 96), fill=(*color, int(255 * alpha)))
        d.text((72, 54), text, font=fnt, fill=(*COL["text"], int(255 * alpha)))

    return overlay(img, fn)


def stamp(img: Image.Image, text: str, color, alpha: float) -> Image.Image:
    """A large outcome stamp (contact, goal) with a colored frame."""
    if alpha <= 0:
        return img
    fnt = font("SemiBold", 76)

    def fn(d):
        tw = d.textlength(text, font=fnt)
        x, y = (W - tw) / 2, 120
        d.rounded_rectangle((x - 40, y - 18, x + tw + 40, y + 104), radius=16, fill=(*color, int(225 * alpha)))
        d.text((x, y), text, font=fnt, fill=(255, 255, 255, int(255 * alpha)))
        for k in range(10):
            d.rectangle((k, k, W - 1 - k, H - 1 - k), outline=(*color, int(alpha * (220 - 20 * k))))

    return overlay(img, fn)


LUT = np.clip(255.0 * (np.arange(256) / 255.0) ** (1 / 1.3) * 1.04, 0, 255).astype(np.uint8)


def grade(frame: np.ndarray) -> np.ndarray:
    """Lift the renders' shadows (the street tiles are mostly in the buildings' shade)."""
    return LUT[frame]


SKIP = {"fail": 40, "pai": 40}
"""Frames left out at a clip's start (a person who steps into view from a doorway in the distance, 1.5 s in)."""


class Clip:
    """A film with its frame times, and the filmed robot's views and decisions from the traced run."""

    def __init__(self, key: str):
        path, run, robot = CLIPS[key]
        self.path = os.path.join(FILM, path)
        meta = json.load(open(os.path.splitext(self.path)[0] + ".json"))
        skip = SKIP.get(key, 0)
        self.t, self.episode = np.asarray(meta["t"])[skip:], meta["episode"]
        self.frames = [grade(f) for k, f in enumerate(imageio.get_reader(self.path)) if k >= skip]
        views = os.path.join(FILM, run, "views")
        self.views = sorted((float(f[len(f"r{robot}_t"):-4]), os.path.join(views, f)) for f in os.listdir(views)
                            if f.startswith(f"r{robot}_t") and f.endswith(".jpg") and not f.endswith("_plain.jpg"))
        self.decisions = [(d["t"], d.get("action") or "") for d in map(json.loads, open(os.path.join(FILM, run, "decisions.jsonl")))
                          if d["env"] == robot]
        self._cache = {}

    def __len__(self):
        return len(self.frames)

    def frame(self, k: int) -> Image.Image:
        return Image.fromarray(self.frames[min(max(k, 0), len(self.frames) - 1)])

    def view(self, k: int):
        """The model's latest view (its image with the options drawn) and its choice, at frame ``k``."""
        t = self.t[min(max(k, 0), len(self.t) - 1)]
        past = [v for v in self.views if v[0] <= t + 1e-6]
        if not past:
            return None, None
        tv, path = past[-1]
        if path not in self._cache:
            self._cache[path] = Image.open(path).convert("RGB")
        choice = next((a for td, a in self.decisions if abs(td - tv) < 1e-6), "")
        return self._cache[path], choice


def choice_text(action: str) -> str:
    token = action.split(" (")[0]
    if token in ("", "0"):
        return "stop"
    return {"L": "step left", "R": "step right", "B": "step back", "Q": "turn left", "E": "turn right"}.get(
        token, f"arrow {token}")


def pip(img: Image.Image, view: Image.Image, label: str, choice: str, alpha: float = 1.0) -> Image.Image:
    """The model's view, top right, with what it chose."""
    if view is None or alpha <= 0:
        return img
    w, h = 640, 360
    x, y = W - w - 48, 44
    small = font("SemiBold", 24)
    fnt = font("Medium", 26)
    img = img.copy()
    framed = Image.new("RGB", (w + 8, h + 8), (255, 255, 255))
    framed.paste(view.resize((w, h), Image.LANCZOS), (4, 4))
    img.paste(framed, (x - 4, y - 4))

    def fn(d):
        d.rounded_rectangle((x - 4, y + h + 8, x + w + 4, y + h + 92), radius=10, fill=(10, 13, 18, 200))
        d.text((x + 16, y + h + 14), label, font=small, fill=(*COL["dim"], 255))
        d.text((x + 16, y + h + 48), f"Model's choice: {choice_text(choice)}", font=fnt, fill=(*COL["text"], 255))

    return overlay(img, fn)


def fade_to(img: Image.Image, alpha: float, color=(0, 0, 0)) -> Image.Image:
    """Blend towards a color (alpha 1: fully the color)."""
    if alpha <= 0:
        return img
    return Image.blend(img, Image.new("RGB", img.size, color), min(1.0, alpha))


def card(lines, title: str | None = None, bg: Image.Image | None = None, alpha: float = 1.0, size: int = 42,
         line_alphas=None) -> Image.Image:
    """A text card over a darkened, blurred background."""
    base = bg.filter(ImageFilter.GaussianBlur(10)) if bg is not None else Image.new("RGB", (W, H), COL["bg"])
    base = fade_to(base, 0.62)
    fnt, tfnt = font("Medium", size), font("SemiBold", 54)

    def fn(d):
        y = 250 if title else 300
        if title:
            d.text((200, 150), title, font=tfnt, fill=(*COL["accent"], int(255 * alpha)))
        for k, line in enumerate(lines):
            a = alpha * (line_alphas[k] if line_alphas else 1.0)
            for j, part in enumerate(wrap(d, line, fnt, W - 440)):
                if j == 0:
                    d.ellipse((200, y + size * 0.45, 214, y + size * 0.45 + 14), fill=(*COL["accent"], int(255 * a)))
                d.text((236, y), part, font=fnt, fill=(*COL["text"], int(255 * a)))
                y += int(size * 1.3)
            y += int(size * 0.75)

    return overlay(base, fn)


# sections ---------------------------------------------------------------------------------------------------------

def section_title(clips):
    clip, dur = clips["title"], 6.5
    for k in range(int(dur * FPS)):
        t = k / FPS
        img = fade_to(clip.frame(k).filter(ImageFilter.GaussianBlur(2)), 0.55)
        a = ramp(t, dur, 0.8, 0.8)

        def fn(d, a=a):
            f1, f2, f3 = font("SemiBold", 92), font("Medium", 44), font("Regular", 30)
            title = "Seeing Is Not Anticipating"
            sub = "A Predictive Affordance Interface for Foundation Models Walking Among People"
            for text, fnt, y, col in ((title, f1, 380, COL["text"]), (sub, f2, 510, COL["dim"]),
                                      ("Anonymous CVPR 2027 submission", f3, 640, COL["dim"])):
                tw = d.textlength(text, font=fnt)
                d.text(((W - tw) / 2, y), text, font=fnt, fill=(*col, int(255 * a)))
            d.rectangle((W / 2 - 60, 600, W / 2 + 60, 604), fill=(*COL["accent"], int(255 * a)))

        yield overlay(fade_to(img, 1 - min(1.0, t / 0.8)), fn)


def section_benchmark(clips):
    shots = [("plaza", 7.0, 4.6, "Sidestep: a simulated Unitree G1 humanoid walks New York City sidewalks, crosswalks "
                                 "and plazas among pedestrians."),
             ("sidewalk", 1.0, 4.6, f"{M['numControllers']} foundation-model controllers drive it from its head camera, "
                                    "on the same seeded episodes as reinforcement-learning policies."),
             ("crosswalk", 1.4, 4.6, "Touching anyone or anything, or entering the roadway, ends the episode.")]
    for n, (key, at, dur, text) in enumerate(shots):
        clip = clips[key]
        start = max(0, min(len(clip) - int(dur * FPS), int(at * FPS)))
        for k in range(int(dur * FPS)):
            t = k / FPS
            img = clip.frame(start + k)
            img = tag(img, "THE BENCHMARK", 1.0)
            img = caption(img, text, ramp(t, dur, 0.4, 0.4))
            if n == 0:
                img = fade_to(img, 1 - min(1.0, t / 0.5))
            yield img


def section_failure(clips):
    clip = clips["fail"]
    n = len(clip)
    label = "MODEL'S VIEW \u00b7 VLMnav's arrows: clear now"
    for k in range(n):
        t = k / FPS
        view, choice = clip.view(k)
        img = pip(clip.frame(k), view, label, choice)
        img = tag(img, "WHAT FAILS", 1.0, COL["red"])
        img = caption(img, "Gemma 4 chooses among VLMnav's arrows: directions that are clear in the depth image now.",
                      ramp(t, n / FPS, 0.4, 0.3))
        yield img
    last = clip.frame(n - 1)
    view, choice = clip.view(n - 1)
    hold = 1.6
    for k in range(int(hold * FPS)):
        t = k / FPS
        img = pip(last, view, label, choice)
        img = stamp(img, "CONTACT", COL["red"], min(1.0, t / 0.15))
        img = caption(img, "It walks into a person it can see.", ramp(t, hold, 0.2, 0.3))
        yield img
    lines = [f"With these arrows, {M['numVLMnavPedTop']} of the {M['numVLMnavModels']} models that can use them fail "
             "most often through contact with pedestrians.",
             f"Yet Qwen3.5-27B and Gemma 4 name the side of the nearest person correctly in "
             f"{M['perceivePreSideQwen']} and {M['perceivePreSideGemma']} of the last views before a contact "
             "(33% by chance).",
             "They perceive pedestrians but do not reliably anticipate their motion; neither an avoidance prompt nor "
             "Qwen3.5-27B's reasoning mode significantly changes this."]
    dur = 8.0
    for k in range(int(dur * FPS)):
        t = k / FPS
        la = [ramp(t - 0.3, dur, 0.5, 0.4), ramp(t - 2.3, dur, 0.5, 0.4), ramp(t - 4.6, dur, 0.5, 0.4)]
        yield card(lines, "Seeing is not anticipating", bg=last, alpha=ramp(t, dur, 0.4, 0.4), line_alphas=la)


def section_interface(clips):
    pai = clips["pai"]
    run = os.path.join(FILM, CLIPS["pai"][1], "views")
    stem = os.path.join(run, "r5_t004.0")
    plain, ours = Image.open(stem + "_plain.jpg").convert("RGB"), Image.open(stem + ".jpg").convert("RGB")
    warning = json.load(open(stem + ".json"))["text"][-1]
    warn = warning[warning.find("Warning:"):].split(" Current")[0] if "Warning:" in warning else ""
    bg = fade_to(pai.frame(0).filter(ImageFilter.GaussianBlur(14)), 0.7)
    dur = 9.0
    f1, f2, f3 = font("SemiBold", 36), font("Medium", 30), font("Medium", 28)
    for k in range(int(dur * FPS)):
        t = k / FPS
        img = bg.copy()
        w, h = 832, 468
        for x, im, title, col in ((112, plain, "VLMnav: clear in the depth image now", COL["dim"]),
                                  (W - 112 - w, ours, "PAI: clear for the next 2 s", COL["accent"])):
            framed = Image.new("RGB", (w + 8, h + 8), col)
            framed.paste(im.resize((w, h), Image.LANCZOS), (4, 4))
            img.paste(framed, (x - 4, 236))

        def fn(d):
            for x, title, col in ((112, "VLMnav: clear in the depth image now", COL["dim"]),
                                  (W - 112 - w, "PAI: clear for the next 2 s", COL["accent"])):
                d.text((x, 176), title, font=f1, fill=(*col, 255))
            if warn and t > 2.0:
                a = int(255 * min(1.0, (t - 2.0) / 0.4))
                x0, y0 = W - 112 - w, 236 + h + 24
                rows = wrap(d, warn, f3, w - 36)
                d.rounded_rectangle((x0, y0, x0 + w, y0 + 24 + 38 * len(rows)), radius=10,
                                    fill=(*COL["amber"], int(a * 0.92)))
                for j, row in enumerate(rows):
                    d.text((x0 + 18, y0 + 12 + 38 * j), row, font=f3, fill=(20, 20, 20, a))
            d.text((112, 236 + h + 34), "A man walks straight at the robot.", font=f2, fill=(*COL["dim"], 255))

        img = overlay(img, fn)
        img = tag(img, "THE INTERFACE", 1.0)
        img = caption(img, "The predictive affordance interface (PAI) draws each candidate motion only as far as it "
                           "stays clear over the next two seconds.", ramp(t, dur, 0.4, 0.4))
        img = fade_to(img, 1 - min(1.0, t / 0.4))
        yield img
    # the clear distance from above (the teaser's right panel)
    teaser = teaser_panel()
    dur = 7.5
    for k in range(int(dur * FPS)):
        t = k / FPS
        img = Image.new("RGB", (W, H), (250, 250, 250))
        s = min(1.0, 860 / teaser.height)
        tw, th = int(teaser.width * s), int(teaser.height * s)
        img.paste(teaser.resize((tw, th), Image.LANCZOS), ((W - tw) // 2, 70))
        img = tag(img, "THE INTERFACE", 1.0)
        img = caption(img, "Each motion is checked against a constant-velocity forecast of the tracked people "
                           "(and a lidar and a roadway map); the model still chooses, without training.",
                      ramp(t, dur, 0.4, 0.4))
        img = fade_to(img, 1 - min(1.0, t / 0.4))
        img = fade_to(img, max(0.0, (t - (dur - 0.4)) / 0.4))
        yield img


def teaser_panel() -> Image.Image:
    """The right panel of the paper's Fig. 1 (the clear distances from above), rasterized."""
    out = os.path.join(FILM, "video_teaser.png")
    if not os.path.exists(out):
        gs = os.environ.get("GS", "gs")
        subprocess.run([gs, "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=png16m", "-r600", "-dTextAlphaBits=4",
                        "-dGraphicsAlphaBits=4", "-dUseCropBox", f"-sOutputFile={out}",
                        os.path.join(PAPER, "figures", "teaser.pdf")], check=True)
    im = Image.open(out).convert("RGB")
    return im.crop((int(im.width * 0.648), 0, int(im.width * 0.965), im.height))


def section_pai(clips):
    clip = clips["pai"]
    n = len(clip)
    label = "MODEL'S VIEW \u00b7 PAI's arrows: clear for the next 2 s"
    for k in range(n):
        t = k / FPS
        view, choice = clip.view(k)
        img = pip(clip.frame(k), view, label, choice)
        img = tag(img, "THE SAME EPISODE WITH PAI", 1.0, COL["green"])
        text = ("Same episode, same model. With PAI, Gemma 4 stops when no direction stays clear, steps back and "
                "aside while the people pass, then walks on to the far side.")
        img = caption(img, text, ramp(t, n / FPS, 0.4, 0.3))
        if k < 10:
            img = fade_to(img, 1 - k / 10)
        yield img
    last = clip.frame(n - 1)
    view, choice = clip.view(n - 1)
    for k in range(int(1.6 * FPS)):
        t = k / FPS
        img = pip(last, view, label, choice)
        img = stamp(img, "GOAL REACHED", COL["green"], min(1.0, t / 0.15))
        yield fade_to(img, max(0.0, (t - 1.2) / 0.4))


def chart_frame(t: float, kind: str) -> Image.Image:
    img = Image.new("RGB", (W, H), COL["bg"])
    grow = min(1.0, max(0.0, (t - 0.3) / 1.6))
    grow = 1 - (1 - grow) ** 3

    def fn(d):
        if kind == "models":
            d.text((140, 96), "Success on the test episodes: VLMnav's arrows \u2192 with PAI", font=font("SemiBold", 46),
                   fill=(*COL["text"], 255))
            d.ellipse((1240, 186, 1262, 208), outline=(*COL["dim"], 255), width=4)
            d.text((1276, 178), "VLMnav's arrows", font=font("Regular", 30), fill=(*COL["dim"], 255))
            d.ellipse((1530, 184, 1556, 210), fill=(*COL["accent"], 255))
            d.text((1570, 178), "with PAI", font=font("Regular", 30), fill=(*COL["dim"], 255))
            x0, x1, y0, rh = 720, 1760, 250, 54
            for v in range(0, 101, 20):
                x = x0 + (x1 - x0) * v / 100
                d.line((x, y0 - 16, x, y0 + rh * len(MODELS)), fill=(60, 66, 78, 255), width=2)
                d.text((x - 22, y0 + rh * len(MODELS) + 4), f"{v}%", font=font("Regular", 26), fill=(*COL["dim"], 255))
            for r, (key, name) in enumerate(MODELS):
                y = y0 + r * rh + rh / 2
                a, b = number(f"numPlain{key}"), number(f"numFull{key}")
                xa, xb = x0 + (x1 - x0) * a / 100, x0 + (x1 - x0) * (a + (b - a) * grow) / 100
                d.text((140, y - 20), name, font=font("Medium", 32), fill=(*COL["text"], 255))
                col = COL["accent"] if b >= a else COL["red"]
                d.line((xa, y, xb, y), fill=(*col, 255), width=6)
                d.ellipse((xa - 11, y - 11, xa + 11, y + 11), outline=(*COL["dim"], 255), width=4)
                d.ellipse((xb - 13, y - 13, xb + 13, y + 13), fill=(*col, 255))
        elif kind == "factorial":
            d.text((140, 96), "Which component matters? Main effects over 16 configurations (goal track)",
                   font=font("SemiBold", 44), fill=(*COL["text"], 255))
            for p, (out, title) in enumerate((("Succ", "Success (points)"), ("Ped", "Pedestrian contact (points)"))):
                x0 = 600 + p * 640
                xmid, scale = x0 + 280, 12.0
                d.text((x0 + 130, 180), title, font=font("Medium", 32), fill=(*COL["dim"], 255))
                d.line((xmid, 236, xmid, 236 + 6 * 92), fill=(90, 96, 110, 255), width=2)
                for r, (key, name) in enumerate(FACTORS):
                    y = 236 + r * 92 + 46
                    if p == 0:
                        d.text((140, y - 22), name, font=font("Medium", 34),
                               fill=(*(COL["accent"] if key == "Anticipation" else COL["text"]), 255))
                    v = number(f"fact{key}{out}") * grow
                    lo, hi = (float(x.replace("\u2212", "-").replace("+", "")) for x in
                              M[f"fact{key}{out}CI"].strip("[]").split(", "))
                    col = COL["accent"] if key == "Anticipation" else (120, 130, 148)
                    d.rectangle((min(xmid, xmid + v * scale), y - 22, max(xmid, xmid + v * scale), y + 22),
                                fill=(*col, 255))
                    if grow >= 1.0:
                        d.line((xmid + lo * scale, y, xmid + hi * scale, y), fill=(230, 230, 235, 255), width=3)
                    label = M[f"fact{key}{out}"]
                    lw = d.textlength(label, font=font("Regular", 28))
                    full = number(f"fact{key}{out}")
                    lx = xmid + max(full, hi) * scale + 14 if full >= 0 else xmid + min(full, lo) * scale - lw - 14
                    d.text((lx, y - 18), label, font=font("Regular", 28), fill=(*COL["text"], int(255 * grow)))
        elif kind == "contacts":
            d.text((140, 96), "Contacts in which the robot closed the gap (goal track)", font=font("SemiBold", 46),
                   fill=(*COL["text"], 255))
            big, arrow = font("SemiBold", 150), font("SemiBold", 100)
            for c, (key, name) in enumerate((("Qwen", "Qwen3.5-27B"), ("Gemma", "Gemma 4"))):
                x = 220 + c * 820
                d.text((x, 290), name, font=font("Medium", 44), fill=(*COL["dim"], 255))
                plain, full = M[f"contactRobot{key}Plain"], M[f"contactRobot{key}Full"]
                d.text((x, 370), plain, font=big, fill=(*COL["red"], 255))
                xa = x + d.textlength(plain, font=big) + 36
                d.text((xa, 400), "\u2192", font=arrow, fill=(*COL["dim"], int(255 * grow)))
                d.text((xa + d.textlength("\u2192", font=arrow) + 36, 370), full, font=big,
                       fill=(*COL["green"], int(255 * grow)))
                d.text((x, 580), "of episodes: VLMnav's arrows \u2192 with PAI", font=font("Regular", 32),
                       fill=(*COL["dim"], 255))

    return overlay(img, fn)


def section_results(clips):
    texts = {"models": f"PAI significantly raises the success of {M['numModelsLifted']} of {M['numModelsWithInterface']} "
                       f"open vision-language models (Qwen3.5-27B {M['numLiftQwenMid']} points, Gemma 4 "
                       f"{M['numLiftGemma']}); the exception answers mostly with the offered steps.",
             "factorial": f"Anticipation has the largest estimated effect on success ({M['factAnticipationSucc']} "
                          f"points) and halves pedestrian contacts ({M['factAnticipationPedOff']} \u2192 "
                          f"{M['factAnticipationPedOn']}).",
             "contacts": "With PAI, contacts that the robot causes become rare; contacts in which a person walks into "
                         "the robot remain (below)."}
    for kind, dur in (("models", 7.0), ("factorial", 7.0), ("contacts", 5.5)):
        for k in range(int(dur * FPS)):
            t = k / FPS
            img = chart_frame(t, kind)
            img = tag(img, "WHAT WORKS", 1.0, COL["green"])
            img = caption(img, texts[kind], ramp(t - 0.5, dur - 0.5, 0.4, 0.3), size=36)
            img = fade_to(img, max(1 - t / 0.35, (t - (dur - 0.35)) / 0.35, 0.0))
            yield img


def section_limits(clips):
    clip = clips["walk_in"]
    n = len(clip)
    label = "MODEL'S VIEW \u00b7 PAI's arrows"
    start = max(0, n - int(6.0 * FPS))
    for k in range(start, n):
        t = (k - start) / FPS
        view, choice = clip.view(k)
        img = pip(clip.frame(k), view, label, choice)
        img = tag(img, "WHAT DOES NOT WORK", 1.0, COL["amber"])
        img = caption(img, "Remaining contacts: people who have not noticed the robot walk into it while it barely "
                           "moves, often from outside its view.", ramp(t, (n - start) / FPS, 0.4, 0.3))
        if k - start < 8:
            img = fade_to(img, 1 - (k - start) / 8)
        yield img
    last = clip.frame(n - 1)
    for k in range(int(1.2 * FPS)):
        yield stamp(pip(last, *clip.view(n - 1), label), "CONTACT", COL["red"], min(1.0, k / 4))
    lines = ["A fixed rule given the same interface: pedestrian contacts equivalent to the models' within the planned "
             "\u00b110 points.",
             f"A dynamic-window planner with the same lidar, map and tracks but no camera succeeds in {M['dwaSucc']} "
             f"of episodes; neither model succeeds significantly more often ({M['numFullQwenMid']}, "
             f"{M['numFullGemma']}).",
             f"Reinforcement-learning policies that see only the robot's lidar or depth camera ({M['studentLidarSucc']}, "
             f"{M['studentDepthSucc']} of goal-track episodes; privileged: {M['teacherGoalSucc']}) succeed more often "
             "than the models with an onboard camera tracker."]
    dur = 10.5
    for k in range(int(dur * FPS)):
        t = k / FPS
        la = [ramp(t - 0.3, dur, 0.5, 0.4), ramp(t - 3.0, dur, 0.5, 0.4), ramp(t - 5.9, dur, 0.5, 0.4)]
        yield tag(card(lines, "Controllers without a foundation model are competitive", bg=last, alpha=ramp(t, dur, 0.4, 0.4),
                       size=38, line_alphas=la), "WHAT DOES NOT WORK", 1.0, COL["amber"])
    # realism: the transfer regenerates a person facing the camera as facing away
    panels = [("out_street", 0, "Render"), ("out_street", 2, "Depth control"), ("edge_street", 2, "Edge control"),
              ("blur_street", 2, "Blur control")]
    tiles = []
    for d, idx, name in panels:
        s = Image.open(os.path.join(COSMOS, d, f"{COSMOS_CLIP}_strip.png")).convert("RGB")
        pw = s.width // 3
        tiles.append((s.crop((idx * pw + int(0.04 * pw), 0, idx * pw + int(0.62 * pw), s.height)), name))
    dur = 7.0
    for k in range(int(dur * FPS)):
        t = k / FPS
        img = Image.new("RGB", (W, H), COL["bg"])
        tw = 405
        th = int(tiles[0][0].height * tw / tiles[0][0].width)
        for c, (tile, name) in enumerate(tiles):
            x = 120 + c * (tw + 30)
            a = min(1.0, max(0.0, (t - 0.4 * c) / 0.5))
            if a <= 0:
                continue
            img.paste(fade_to(tile.resize((tw, th), Image.LANCZOS), 1 - a, COL["bg"]), (x, 270))

        def fn(d, t=t):
            for c, (_, name) in enumerate(tiles):
                a = min(1.0, max(0.0, (t - 0.4 * c) / 0.5))
                col = COL["red"] if c in (1, 2) else COL["dim"]
                d.text((120 + c * (tw + 30), 212), name, font=font("SemiBold", 34), fill=(*col, int(255 * a)))
            d.text((120, 110), "World-model transfer to realistic video (Cosmos3-Nano-Sim-Transfer)",
                   font=font("SemiBold", 44), fill=(*COL["text"], 255))

        img = overlay(img, fn)
        img = tag(img, "WHAT DOES NOT WORK", 1.0, COL["amber"])
        img = caption(img, "Under depth or edge control, the woman walking towards the camera is regenerated walking "
                           "away: the transfer alters a cue that the models can perceive.", ramp(t - 1.2, dur - 1.2))
        img = fade_to(img, max(1 - t / 0.35, (t - (dur - 0.35)) / 0.35, 0.0))
        yield img


def section_future(clips):
    clip = clips["future"]
    lines = ["Scenes in which geometry and social norms disagree: queues, groups, traffic signals, "
             "landmark-referenced instructions.",
             "Learned, multimodal forecasts and data-driven crowds instead of a constant-velocity model.",
             "Onboard 360\u00b0 people tracking, latency in the loop, and tests on the real robot."]
    dur = 9.5
    for k in range(int(dur * FPS)):
        t = k / FPS
        la = [ramp(t - 0.3, dur, 0.5, 0.4), ramp(t - 2.2, dur, 0.5, 0.4), ramp(t - 4.1, dur, 0.5, 0.4)]
        img = card(lines, "Future work", bg=clip.frame(int(9 * FPS) + k), alpha=ramp(t, dur, 0.4, 0.4),
                   line_alphas=la)
        yield tag(img, "NEXT", 1.0)
    dur = 4.5
    for k in range(int(dur * FPS)):
        t = k / FPS
        img = Image.new("RGB", (W, H), COL["bg"])
        a = ramp(t, dur, 0.6, 0.8)

        def fn(d, a=a):
            for text, fnt, y, col in (("Sidestep", font("SemiBold", 96), 380, COL["text"]),
                                      ("Code, scenes and logs will be released.", font("Medium", 40), 520, COL["dim"]),
                                      ("Anonymous CVPR 2027 submission", font("Regular", 30), 620, COL["dim"])):
                tw = d.textlength(text, font=fnt)
                d.text(((W - tw) / 2, y), text, font=fnt, fill=(*col, int(255 * a)))

        yield overlay(img, fn)


SECTIONS = [section_title, section_benchmark, section_failure, section_interface, section_pai, section_results,
            section_limits, section_future]


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--preview", default=None, help="Also save every 2 s's frame here (PNG).")
    parser.add_argument("--sections", type=int, nargs="*", default=None, help="Only these sections (indices).")
    args = parser.parse_args(argv)
    clips = {key: Clip(key) for key in CLIPS  # (a film is complete once its frame times are written)
             if os.path.exists(os.path.join(FILM, os.path.splitext(CLIPS[key][0])[0] + ".json"))}
    writer = imageio_ffmpeg.write_frames(args.out, (W, H), fps=FPS, codec="libx264", pix_fmt_out="yuv420p", macro_block_size=8,
                                         output_params=["-crf", "17", "-preset", "slow", "-movflags", "+faststart"])
    writer.send(None)
    count = 0
    for s, section in enumerate(SECTIONS):
        if args.sections is not None and s not in args.sections:
            continue
        first = count
        for img in section(clips):
            frame = np.asarray(img.convert("RGB"), dtype=np.uint8)
            assert frame.shape == (H, W, 3), frame.shape
            writer.send(np.ascontiguousarray(frame))
            if args.preview and count % (2 * FPS) == 0:
                os.makedirs(args.preview, exist_ok=True)
                img.save(os.path.join(args.preview, f"f{count:05d}_{section.__name__}.jpg"), quality=88)
            count += 1
        print(f"[video] {section.__name__}: {(count - first) / FPS:.1f} s", flush=True)
    writer.close()
    print(f"[video] {args.out}: {count / FPS:.1f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
