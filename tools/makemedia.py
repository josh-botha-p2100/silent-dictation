"""Renders the README images: docs/capsule.gif (the capsule going through a dictation) and
docs/states.png (every state, labelled). No camera, no face.

    .venv\\Scripts\\python.exe tools\\makemedia.py
"""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from PIL import Image, ImageDraw  # noqa: E402

from sd.pill import SIZES, Renderer, Tween, _font  # noqa: E402
from tools.pilldemo import history, talking  # noqa: E402

PASTED = "How can we make this more accurate?"

DOCS = os.path.join(ROOT, "docs")
SCALE = 2.0
BG_TOP, BG_BOTTOM = (34, 38, 48), (22, 24, 30)


def backdrop(size):
    w, h = size
    bg = Image.new("RGB", size)
    d = ImageDraw.Draw(bg)
    for y in range(h):
        k = y / max(1, h - 1)
        d.line([(0, y), (w, y)], fill=tuple(int(a + (b - a) * k) for a, b in zip(BG_TOP, BG_BOTTOM)))
    return bg.convert("RGBA")


def gif():
    r = Renderer(SCALE)
    fps = 25
    timeline = [("idle", 0.8), ("listen", 3.2), ("think", 2.2), ("done", 1.4), ("idle", 0.8)]
    tw, th = Tween(SIZES["idle"][0]), Tween(SIZES["idle"][1])
    content = Tween(0.0)
    frames, t, level, hist = [], 0.0, 0.0, []
    bg = backdrop((r.W, r.H))
    pasted = r.fit(PASTED)
    for state, dur in timeline:
        w, h = SIZES[state]
        if state == "done":
            w = r.done_width(pasted)
        grow = state != "idle"
        tw.to(w, 0.46 if grow else 0.32, t)
        th.to(h, 0.46 if grow else 0.32, t)
        if grow and content.b == 0.0:
            content.a = 0.0
            content.to(1.0, 0.26, t, delay=0.14)
        elif not grow:
            content.to(0.0, 0.12, t)
        start = t
        for _ in range(int(dur * fps)):
            if state == "listen":  # lively speech: syllables with a short pause between phrases
                phrase = 0.15 if (t % 1.7) > 1.45 else 1.0
                target = (0.25 + 0.75 * abs(math.sin(t * 6.3))) * (0.75 + 0.25 * math.sin(t * 1.9)) * phrase
            else:
                target = 0.0
            level += (target - level) * (1 - math.exp(-(1 / fps) * 22))
            hist = [level] + hist[:15]  # one sample a frame = every 40 ms, as the capsule does
            img = r.render(state, tw.value(t), th.value(t), 1.0, content.value(t), t, level,
                           pasted if state == "done" else "", min(1.0, (t - start) / 0.28), True,
                           hist=hist, voice=0.0)
            frame = bg.copy()
            frame.alpha_composite(img)
            frames.append(frame.convert("RGB"))
            t += 1 / fps
    pal = [f.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
    path = os.path.join(DOCS, "capsule.gif")
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=int(1000 / fps), loop=0, optimize=True)
    print("saved", path, f"{len(frames)} frames, {os.path.getsize(path) / 1e6:.1f} MB")


def states():
    r = Renderer(SCALE)
    shots = [  # state, label, t, word, level, hist, voice
        ("idle", "Idle", 0.0, "", 0.0, None, 0), ("starting", "Starting", 0.2, "", 0.0, None, 0),
        ("listen", "Reading lips", 0.9, "", 0.8, history(0.9), 0),
        ("listen", "Hearing you", 0.55, "", 0.7, history(0.55, 0.9), 1),
        ("think", "Thinking", 0.8, "", 0.0, None, 0), ("done", "Pasted", 0.0, r.fit(PASTED), 0.0, None, 0),
        ("warn", "Head turned", 0.4, "Face the camera", 0.0, None, 0),
        ("note", "Too short", 0.0, "Too short", 0.0, None, 0)]
    label_font = _font(int(13 * SCALE))
    cw, ch = r.W, r.H + int(26 * SCALE)
    sheet = backdrop((cw * 4, ch * 2))
    d = ImageDraw.Draw(sheet)
    for i, (state, label, t, word, level, hist, voice) in enumerate(shots):
        w, h = SIZES[state]
        if state == "done":
            w = r.done_width(word)
        img = r.render(state, w, h, 1.0, 0.0 if state == "idle" else 1.0, t, level, word, 1.0, state != "starting",
                       hist=hist, voice=voice)
        x, y = (i % 4) * cw, (i // 4) * ch
        sheet.alpha_composite(img, dest=(x, y))
        tw = d.textlength(label, font=label_font)
        d.text((x + (cw - tw) / 2, y + r.H - int(4 * SCALE)), label, font=label_font, fill=(150, 156, 166))
    path = os.path.join(DOCS, "states.png")
    sheet.convert("RGB").save(path, optimize=True)
    print("saved", path)


if __name__ == "__main__":
    os.makedirs(DOCS, exist_ok=True)
    states()
    gif()
