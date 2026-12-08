"""The always-on dictation capsule (the Wispr Flow idea), in liquid glass.

It sits at the bottom centre of whichever screen you are working on (the monitor holding the
foreground window) and moves there when you start a take.

Idle it is a small drop of glass with two eyes: they blink now and then and glance toward the
pointer when it comes near (Josh, 8 Dec: "a small liquid glass pill with 2 eyes", the start of
a small agent you can ask about your memory). Hover it and it opens: the eyes, the hint and a
record button, and a round bubble splits off to its right (a neck of glass stretches and
snaps). Clicking the capsule or the bubble opens the text box to its right (sd/notepad.py): a
pad that takes your dictations while it has the keyboard, and your recent dictations to copy
or add; the record button starts a take. While a take runs:
- listening: a coral camera icon (reading your lips) or mic icon (hearing your voice) and
  bars showing the real input over the last half second, newest in the middle. Hovering, or
  a take started by click or double tap, shows an X (cancel) and a stop button (paste);
- thinking: a 3x3 grid of small squares lit by a diagonal wave, and the word "Thinking" with a
  band of light running through its letters (the Grok look), then the seconds so far;
- done: a green check that draws itself and the start of the text it pasted;
- warnings ("Face the camera", "No face") in amber.

The glass is real: the window is left out of screen capture, so it can copy the desktop
behind itself, blur it and bend it at the rim (sd/glass.py). Light or dark follows Windows'
own light/dark setting ("pill_tone": "system", the default), or what is behind it
("backdrop", glass only). With "pill_glass": false it is a see-through tint instead, and shows
up in screen recordings. "pill_size" and "pill_opacity" make it smaller and more see-through.

Drawn with PIL and numpy into a per-pixel-alpha layered window. It never takes focus: clicks
go to it only while the pointer is over the capsule, and the app you are typing in keeps the
keyboard. Motion follows the house laws: ease-out quint for size changes, frame-time
normalised smoothing, nothing animates while idle, and with Windows animations turned off it
parks on the finished frame.
"""
import ctypes
import math
import os
import time
from ctypes import wintypes

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import glass

try:
    import winreg
except ImportError:  # not Windows
    winreg = None

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
kernel32 = ctypes.windll.kernel32

# Logical sizes (multiplied by the display scale).
CANVAS = (460, 84)  # wide enough for a pasted sentence; the rest is transparent, click-through
BOTTOM_PAD = 16  # space under the capsule for its shadow
SIZES = {
    "idle": (58, 16),  # a small drop of glass, thick enough to bend what is behind it
    "hover": (176, 32),  # the width is fitted to the hint (Renderer.size)
    "starting": (232, 40),
    "listen": (232, 40),
    "warn": (208, 40),
    "think": (172, 40),
    "done": (140, 40),  # grows to fit the pasted text (Renderer.done_width)
    "note": (156, 40),
}
DONE_MAX = 440  # widest the capsule gets when showing pasted text
BUBBLE = 30  # the notepad bubble that splits off the open capsule: its diameter
BUBBLE_GAP = 9  # space between capsule and bubble once they have parted
MELT = 11  # parts closer than this are joined by a neck of glass (smaller than the gap: they part)

WHITE = (255, 255, 255)
CORAL = (255, 92, 80)
GREY = (154, 160, 166)
SQ_CELL, SQ_GAP, SQ_PERIOD = 3.6, 1.8, 1.2  # thinking squares: side and gap in px, wave in s
SWEEP = (178, 188, 255)  # the one light that passes over the capsule while it thinks
BAR_GLOW = (196, 186, 255)
# Status colours, dark glass then light glass (the light ones hold contrast on white).
AMBER = ((245, 177, 76), (178, 104, 0))
GREEN = ((74, 222, 128), (22, 150, 70))
HINT = "Click or hold Ctrl+Alt"


def _font(size, bold=True):
    fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    names = ("seguisb.ttf", "segoeui.ttf", "arial.ttf") if bold else ("segoeui.ttf", "arial.ttf")
    for name in names:
        p = os.path.join(fonts, name)
        if os.path.isfile(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def windows_light():
    """True if Windows is in light mode, False if dark, None if it cannot tell. The taskbar's
    setting first (the capsule sits on it), then the apps' setting."""
    if winreg is None:
        return None
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as key:
            for name in ("SystemUsesLightTheme", "AppsUseLightTheme"):
                try:
                    return bool(winreg.QueryValueEx(key, name)[0])
                except OSError:
                    continue
    except OSError:
        return None
    return None


def ease_out(t):
    """Close to cubic-bezier(.22, 1, .36, 1), the house entrance curve."""
    t = min(1.0, max(0.0, t))
    return 1 - (1 - t) ** 5


def animations_on():
    v = ctypes.c_int(1)
    user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(v), 0)  # SPI_GETCLIENTAREAANIMATION
    return bool(v.value)


def lerp(a, b, t):
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


def inside(rect, x, y, pad=0.0):
    return rect is not None and rect[0] - pad <= x <= rect[2] + pad and rect[1] - pad <= y <= rect[3] + pad


def ago(ts, now=None):
    s = max(0, (now or time.time()) - ts)
    if s < 60:
        return "now"
    if s < 3600:
        return f"{int(s // 60)} min"
    if s < 86400:
        return f"{int(s // 3600)} h"
    return f"{int(s // 86400)} d"


class Tween:
    def __init__(self, v):
        self.a = self.b = float(v)
        self.t0, self.d = 0.0, 0.0

    def to(self, v, dur, now, delay=0.0):
        if float(v) == self.b and self.done(now):
            return
        self.a, self.b = self.value(now), float(v)
        self.t0, self.d = now + delay, max(1e-3, dur)

    def value(self, now):
        if self.d <= 0:
            return self.b
        if now <= self.t0:
            return self.a
        return self.a + (self.b - self.a) * ease_out((now - self.t0) / self.d)

    def done(self, now):
        return now >= self.t0 + self.d


class Surface:
    """Glass body + shadow for one shape on a canvas: a rounded box, or several melted
    together (the capsule and its notepad bubble). Geometry is cached per shape."""

    def __init__(self, scale, w, h):
        self.S, self.W, self.H = scale, w, h
        self._geo = {}
        self._body_key, self._body = None, None

    def region(self, parts):
        """The part of the canvas the shape and its shadow can touch: (col0, row0, col1, row1)."""
        pad = 18 * self.S
        return (max(0, int(min(p[0][0] for p in parts) - pad)), max(0, int(min(p[0][1] for p in parts) - pad)),
                min(self.W, int(max(p[0][2] for p in parts) + pad) + 1),
                min(self.H, int(max(p[0][3] for p in parts) + pad) + 1))

    @staticmethod
    def _key(parts, k):
        return tuple(round(v, 1) for box, r in parts for v in (*box, r)) + (round(k, 1),)

    def geometry(self, parts, k=0.0):
        """Mask, shadow, rim and lens for a shape, computed only round it. Cached.
        parts: [(box, radius)] in canvas pixels; k: how far apart parts still melt together."""
        key = self._key(parts, k)
        hit = self._geo.get(key)
        if hit:
            return hit
        S = self.S
        c0, r0, c1, r1 = self.region(parts)
        rw, rh = c1 - c0, r1 - r0
        local = [((b[0] - c0, b[1] - r0, b[2] - c0, b[3] - r0), r) for b, r in parts]
        d, nx, ny = glass.shape_field((rh, rw), local, max(k, 1e-3))
        mf = np.clip(d + 0.5, 0, 1).astype(np.float32)  # anti-aliased by the exact distance
        ring = (mf * np.clip(S + 0.5 - d, 0, 1)).astype(np.float32)  # a 1 px line inside the edge
        mr = Image.fromarray((mf * 255).astype(np.uint8), "L")
        sh = mr.filter(ImageFilter.GaussianBlur(8 * S)).transform((rw, rh), Image.AFFINE, (1, 0, 0, 0, 1, -3 * S))
        m = Image.new("L", (self.W, self.H), 0)  # full-canvas mask, for masking the content
        m.paste(mr, (c0, r0))
        hit = ((c0, r0, c1, r1), m, mf, np.asarray(sh, np.float32) / 255, ring,
               glass.Lens((rh, rw), None, None, S, offset=(c0, r0), field=(d, nx, ny)))
        if len(self._geo) > 60:
            self._geo.pop(next(iter(self._geo)))
        self._geo[key] = hit
        return hit

    def body(self, parts, alpha, frosted, tone, opaque=0.0, k=0.0, strength=0.6, veil_k=1.0):
        """RGBA image of shadow + glass for the shape, and its mask. Only the area round it is
        computed, and the last result is reused while nothing it depends on changed.
        strength: how bright the rim and top highlight are."""
        (c0, r0, c1, r1), m, mf, shadow, ring, lens = self.geometry(parts, k)
        key = (self._key(parts, k), round(alpha, 2), round(tone, 2), id(frosted), opaque, round(strength, 2),
               round(veil_k, 2))
        if key == self._body_key:
            return self._body.copy(), m
        g = glass.compose(frosted, mf, lens, tone, alpha, strength=strength, opaque=opaque, veil_k=veil_k)
        # Shadow under the glass: ink-tinted and light on light glass, deeper on dark.
        sh_rgb = np.array([34, 29, 40], np.float32) * tone
        sh_a = shadow * (0.20 * tone + 0.45 * (1 - tone)) * alpha * (1 - mf)
        out = np.zeros(mf.shape + (4,), np.float32)
        out[..., :3] = sh_rgb
        out[..., 3] = sh_a * 255
        ga = g[..., 3:4] / 255
        oa = out[..., 3:4] / 255
        a = ga + oa * (1 - ga)
        rgb = (g[..., :3] * ga + out[..., :3] * oa * (1 - ga)) / np.maximum(a, 1e-6)
        # Hairline outer edge so the glass holds its shape on a plain white or black page.
        edge = ring * (0.10 * tone + 0.16 * (1 - tone)) * alpha
        edge_rgb = np.array([0, 0, 0], np.float32) * tone + 255 * (1 - tone)
        rgb = rgb * (1 - edge[..., None]) + edge_rgb * edge[..., None]
        a = np.maximum(a, edge[..., None])
        part = np.concatenate([np.clip(rgb, 0, 255), np.clip(a * 255, 0, 255)], axis=2).astype(np.uint8)
        img = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        img.paste(Image.fromarray(part, "RGBA"), (c0, r0))
        self._body_key, self._body = key, img
        return img.copy(), m


class Renderer:
    """Pure drawing: state + numbers in, RGBA image out. Testable without a window."""

    def __init__(self, scale):
        self.S = scale
        self.W, self.H = int(CANVAS[0] * scale), int(CANVAS[1] * scale)
        self.font = _font(max(10, round(13 * scale)))
        self.body = _font(max(10, round(13 * scale)), bold=False)
        self.small = _font(max(9, round(11.5 * scale)), bold=False)
        self.surface = Surface(scale, self.W, self.H)
        self.opacity = 1.0  # < 1: more see-through (the tint lets the desktop show; glass thins its veil)
        self.eyes = True
        self.blink = 0.0  # 0 open .. 1 shut
        self.gaze = (0.0, 0.0)  # logical px the eyes look off centre

    # -- geometry ---------------------------------------------------------------------------
    def box(self, w, h):
        S = self.S
        w, h = w * S, h * S
        cx = self.W / 2
        bottom = self.H - BOTTOM_PAD * S
        return cx - w / 2, bottom - h, cx + w / 2, bottom

    def size(self, state):
        """Logical (w, h) a state opens to. The open capsule fits its hint."""
        if state == "hover":
            tw = self.text_px(getattr(self, "hint", HINT), self.small) / self.S
            lead = 34 if self.eyes else 14  # the eyes sit before the hint
            return float(max(120, round(lead + tw + 8 + 30))), float(SIZES["hover"][1])
        return SIZES[state]

    def bubble(self, w, h, split):
        """The notepad bubble at split 0..1 (0 = still inside the capsule's right end, 1 = parted):
        (box, radius) in canvas pixels, or None."""
        if split <= 0.01:
            return None
        S = self.S
        x0, y0, x1, y1 = self.box(w, h)
        cy = (y0 + y1) / 2
        e = ease_out(min(1.0, split))
        r = BUBBLE / 2 * S * (0.5 + 0.5 * e)
        start, end = x1 - r - 2 * S, x1 + BUBBLE_GAP * S + BUBBLE / 2 * S
        cx = start + (end - start) * e
        return (cx - r, cy - r, cx + r, cy + r), r

    def buttons(self, state, w, h, controls=False, split=0.0):
        """Clickable parts, in canvas pixels: name -> (x0, y0, x1, y1)."""
        S = self.S
        x0, y0, x1, y1 = self.box(w, h)
        cy = (y0 + y1) / 2
        r = 14 * S

        def at(cx, r=r):
            return cx - r, cy - r, cx + r, cy + r

        out = {}
        b = self.bubble(w, h, split) if split > 0.6 else None
        if b:
            out["notes"] = b[0]
        if state == "hover":
            out["start"] = at(x1 - 16 * S, 12 * S)  # record, at the right end
            return out
        if state in ("listen", "starting") and controls:
            out.update(cancel=at(x0 + 21 * S), stop=at(x1 - 21 * S))
        return out

    # -- text that fits ---------------------------------------------------------------------
    def text_px(self, text, font=None):
        bb = (font or self.font).getbbox(text)
        return bb[2] - bb[0]

    def fit(self, text, max_logical=DONE_MAX - 58, font=None):
        """The text, or its first words plus an ellipsis, so it fits max_logical wide."""
        text = " ".join(str(text).split())
        limit = max_logical * self.S
        if self.text_px(text, font) <= limit:
            return text
        words = text.split(" ")
        while len(words) > 1 and self.text_px(" ".join(words) + "…", font) > limit:
            words.pop()
        out = " ".join(words)
        while out and self.text_px(out + "…", font) > limit:  # one very long word
            out = out[:-1]
        return out + "…"

    def done_width(self, text):
        """Logical capsule width for the check plus this text."""
        tw = self.text_px(text or "Pasted", self.body) / self.S
        return float(min(DONE_MAX, max(SIZES["done"][0], 18 + 14 + 8 + tw + 20)))

    # -- the frame --------------------------------------------------------------------------
    def render(self, state, w, h, alpha, content, t, level=0.0, word="", done_p=1.0, live=True,
               hist=None, voice=0.0, frosted=None, tone=None, controls=False, hot=None, split=0.0,
               notes_open=False):
        """hist: recent input levels, newest first (0..1), for the listening bars.
        voice: 0 = reading lips (camera icon) to 1 = hearing you (mic icon).
        frosted: the blurred backdrop (canvas-sized RGB float), None for the plain tint.
        tone: 0 dark glass .. 1 light glass. controls: show cancel and stop while listening.
        hot: the name of the button under the pointer.
        split: 0..1, how far the notepad bubble has come out. notes_open: the notepad is up."""
        S = self.S
        if alpha <= 0.01:
            return Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        if tone is None:
            tone = 1.0
        x0, y0, x1, y1 = self.box(w, h)
        parts = [((x0, y0, x1, y1), (y1 - y0) / 2)]
        bub = self.bubble(w, h, split)
        if bub:
            parts.append(bub)
        # The smaller the drop, the more of it is rim: brighter light makes it read as glass.
        hl = h if h else 1
        strength = 0.6 + 0.5 * min(1.0, max(0.0, (24 - hl) / 8))
        see = min(1.0, max(0.1, self.opacity))
        img, m = self.surface.body(parts, alpha * (see if frosted is None else 1.0), frosted, tone, k=MELT * S,
                                   strength=strength, veil_k=see if frosted is not None else 1.0)
        if self.eyes and state in ("idle", "hover"):
            # Centred on the drop, sliding to the left end as it opens.
            open_k = content if state == "hover" else 0.0
            ex = (x0 + x1) / 2 + ((x0 + 18 * S) - (x0 + x1) / 2) * open_k
            self._eyes(img, ex, (y0 + y1) / 2, open_k, glass.content_colour(tone), alpha)
        if state == "idle" or content <= 0.01:
            if bub and split > 0.6:  # the bubble keeps its icon while the capsule folds
                self._notes_icon_on(img, m, bub, split, tone, hot == "notes", notes_open)
            return img
        fg = glass.content_colour(tone)
        # Animated content is drawn in a small local layer around the capsule, then masked in.
        pad = int(6 * S)
        ox, oy = max(0, int(x0) - pad), max(0, int(y0) - pad)
        ex, ey = min(self.W, int(x1) + pad + 1), min(self.H, int(y1) + pad + 1)
        layer = Image.new("RGBA", (ex - ox, ey - oy), (0, 0, 0, 0))
        box = (x0 - ox, y0 - oy, x1 - ox, y1 - oy)
        lx0, ly0, lx1, ly1 = box
        cy = (ly0 + ly1) / 2
        if bub:  # the layer must reach the bubble too
            ex2 = min(self.W, int(bub[0][2]) + pad + 1)
            if ex2 > ex:
                ex = ex2
                layer = Image.new("RGBA", (ex - ox, ey - oy), (0, 0, 0, 0))
        btns = {k: (a - ox, b - oy, c - ox, d - oy) for k, (a, b, c, d) in
                self.buttons(state, w, h, controls, split).items()}
        if "notes" in btns:
            self._notes_button(layer, btns["notes"], fg, min(1.0, (split - 0.6) / 0.4), hot == "notes", notes_open)
        if state == "hover":
            self._record_button(layer, btns["start"], fg, tone, hot == "start")
            self._text(layer, getattr(self, "hint", HINT), lx0 + (34 if self.eyes else 14) * S, cy, fg, 0.86,
                       font=self.small)
        elif state in ("listen", "starting"):
            self._listen(layer, box, cy, t, level, live and state == "listen", hist, voice, fg, tone, btns, hot)
        elif state == "warn":
            amber = lerp(AMBER[0], AMBER[1], tone)
            self._dot(layer, lx0 + 18 * S, cy, amber, 0.0)
            self._text(layer, word, lx0 + 30 * S, cy, fg, 0.92)
        elif state == "think":
            self._thinking(layer, box, cy, t, fg, word)
        elif state == "done":
            tw = self.text_px(word or "Pasted", self.body)
            left = (lx0 + lx1) / 2 - (14 * S + 8 * S + tw) / 2
            self._check(layer, left, cy, done_p, fg)
            self._text(layer, word or "Pasted", left + 22 * S, cy, fg, 0.94, font=self.body)
        elif state == "note":
            self._text(layer, word, (lx0 + lx1) / 2, cy, fg, 0.8, center=True, font=self.body)
        lm = np.asarray(m.crop((ox, oy, ex, ey)), np.float32) / 255
        a = np.asarray(layer.getchannel("A"), np.float32) * lm * content * alpha
        layer.putalpha(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "L"))
        img.alpha_composite(layer, dest=(ox, oy))
        return img

    # -- pieces -----------------------------------------------------------------------------
    @staticmethod
    def solid(size, rgb, alpha_l):
        layer = Image.new("RGBA", size, tuple(rgb) + (0,))
        layer.putalpha(alpha_l)
        return layer

    @staticmethod
    def scale_alpha(l_img, k):
        a = np.asarray(l_img, dtype=np.float32) * k
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "L")

    def _aa(self, layer, draw_fn, rgb, a=1.0, ss=4):
        """Draw at 4x and scale down, for clean small shapes."""
        big = Image.new("L", (layer.size[0] * ss, layer.size[1] * ss), 0)
        draw_fn(ImageDraw.Draw(big), ss)
        m = big.resize(layer.size, Image.LANCZOS)
        layer.alpha_composite(self.solid(layer.size, rgb, self.scale_alpha(m, a)))
        return m

    def _dot(self, layer, x, y, rgb, glow):
        S = self.S
        if glow > 0.01:
            halo = Image.new("L", layer.size, 0)
            r = 7 * S
            ImageDraw.Draw(halo).ellipse([x - r, y - r, x + r, y + r], fill=int(150 * glow))
            layer.alpha_composite(self.solid(layer.size, rgb, halo.filter(ImageFilter.GaussianBlur(4 * S))))
        r = 3.6 * S
        self._aa(layer, lambda d, ss: d.ellipse([(x - r) * ss, (y - r) * ss, (x + r) * ss, (y + r) * ss], fill=255),
                 rgb)

    def _eyes(self, img, cx, cy, open_k, rgb, alpha):
        """Two soft upright ovals, drawn straight onto the frame (the shape never covers them).
        open_k 0..1 grows them a little as the capsule opens; blink and gaze come from the
        renderer's own fields, set by the Pill each frame."""
        S = self.S
        ew = (3.0 + 0.4 * open_k) * S
        eh = (6.0 + 1.0 * open_k) * S * (1 - 0.86 * min(1.0, max(0.0, self.blink)))
        half = (4.6 + 0.6 * open_k) * S  # from the middle to each eye
        gx, gy = self.gaze[0] * S, self.gaze[1] * S
        pad = int(4 * S)
        ox, oy = int(cx - half - ew - pad), int(cy - eh - pad)
        size = (int(2 * (half + ew + pad)) + 2, int(2 * (eh + pad)) + 2)
        layer = Image.new("RGBA", size, (0, 0, 0, 0))

        def draw(d, ss):
            for side in (-1, 1):
                x, y = cx - ox + side * half + gx, cy - oy + gy
                d.rounded_rectangle([(x - ew / 2) * ss, (y - eh / 2) * ss, (x + ew / 2) * ss, (y + eh / 2) * ss],
                                    radius=min(ew, eh) / 2 * ss, fill=255)

        self._aa(layer, draw, rgb, 0.94 * alpha)
        img.alpha_composite(layer, dest=(max(0, ox), max(0, oy)))

    def _circle(self, layer, rect, rgb, a):
        x0, y0, x1, y1 = rect
        inset = 3 * self.S
        self._aa(layer, lambda d, ss: d.ellipse([(x0 + inset) * ss, (y0 + inset) * ss, (x1 - inset) * ss,
                                                 (y1 - inset) * ss], fill=255), rgb, a)

    def _record_button(self, layer, rect, fg, tone, hot):
        """A solid disc in the content colour with the mic cut out in the glass colour."""
        self._circle(layer, rect, fg, 1.0 if hot else 0.9)
        cx, cy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
        self._icon(layer, "mic", cx, cy, glass.content_colour(1 - tone), 1.0, 0.0, size=0.72)

    def _stop_button(self, layer, rect, fg, tone, hot):
        self._circle(layer, rect, fg, 1.0 if hot else 0.9)
        S = self.S
        cx, cy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
        q = 3.8 * S
        self._aa(layer, lambda d, ss: d.rounded_rectangle([(cx - q) * ss, (cy - q) * ss, (cx + q) * ss,
                                                           (cy + q) * ss], radius=1.4 * S * ss, fill=255),
                 glass.content_colour(1 - tone))

    def _cancel_button(self, layer, rect, fg, hot):
        self._circle(layer, rect, fg, 0.16 if hot else 0.08)
        S = self.S
        cx, cy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
        q = 4.2 * S

        def x(d, ss):
            w = max(1, round(1.9 * S * ss))
            d.line([((cx - q) * ss, (cy - q) * ss), ((cx + q) * ss, (cy + q) * ss)], fill=255, width=w)
            d.line([((cx - q) * ss, (cy + q) * ss), ((cx + q) * ss, (cy - q) * ss)], fill=255, width=w)

        self._aa(layer, x, fg, 0.9)

    def _notes_button(self, layer, rect, fg, a, hot, open_):
        """A note page: a rounded sheet with three lines of writing. Filled faintly while the
        notepad is open or under the pointer."""
        if a <= 0.01:
            return
        if hot or open_:
            self._circle(layer, rect, fg, (0.16 if hot else 0.10) * a)
        S = self.S
        cx, cy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2

        def page(d, ss):
            w = max(1, round(1.6 * S * ss))
            hw, hh = 5.2 * S, 6.4 * S
            d.rounded_rectangle([(cx - hw) * ss, (cy - hh) * ss, (cx + hw) * ss, (cy + hh) * ss],
                                radius=1.8 * S * ss, outline=255, width=w)
            for i, f in enumerate((0.62, 0.62, 0.38)):
                y = cy - 2.6 * S + i * 2.7 * S
                d.line([((cx - 2.6 * S) * ss, y * ss), ((cx - 2.6 * S + 5.2 * S * f / 0.62) * ss, y * ss)],
                       fill=255, width=max(1, round(1.3 * S * ss)))

        self._aa(layer, page, fg, (0.95 if hot or open_ else 0.78) * a)

    def _notes_icon_on(self, img, m, bub, split, tone, hot, open_):
        """The bubble's icon drawn straight on a finished frame (the capsule itself is empty)."""
        S = self.S
        (bx0, by0, bx1, by1), _ = bub
        pad = int(4 * S)
        ox, oy = max(0, int(bx0) - pad), max(0, int(by0) - pad)
        ex, ey = min(self.W, int(bx1) + pad + 1), min(self.H, int(by1) + pad + 1)
        layer = Image.new("RGBA", (ex - ox, ey - oy), (0, 0, 0, 0))
        self._notes_button(layer, (bx0 - ox, by0 - oy, bx1 - ox, by1 - oy), glass.content_colour(tone),
                           min(1.0, (split - 0.6) / 0.4), hot, open_)
        lm = np.asarray(m.crop((ox, oy, ex, ey)), np.float32) / 255
        a = np.asarray(layer.getchannel("A"), np.float32) * lm
        layer.putalpha(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "L"))
        img.alpha_composite(layer, dest=(ox, oy))

    @staticmethod
    def boost(level):
        """Quiet mouthing still has to move the bars: lift low levels (0.1 -> 0.25)."""
        return min(1.0, max(0.0, level)) ** 0.6

    def _listen(self, layer, box, cy, t, level, live, hist, voice, fg, tone, btns, hot):
        """Mode icon (camera = reading lips, mic = hearing you) or the cancel button, thin level
        bars, and the stop button. The bars are the real input over the last half second,
        newest in the middle, spreading outwards. One colour, no glow."""
        S = self.S
        x0, y0, x1, y1 = box
        if "cancel" in btns:
            self._cancel_button(layer, btns["cancel"], fg, hot == "cancel")
            self._stop_button(layer, btns["stop"], fg, tone, hot == "stop")
            left, right = x0 + 44 * S, x1 - 44 * S
        else:
            ix = x0 + 21 * S
            a = 0.85 if live else 0.4
            if voice < 0.99:
                self._icon(layer, "camera", ix, cy, fg, a * (1.0 - voice), 0.0)
            if voice > 0.01:
                self._icon(layer, "mic", ix, cy, fg, a * voice, 0.0)
            left, right = x0 + 40 * S, x1 - 22 * S
        bw, gap = 2 * S, 4 * S
        n = max(9, int((right - left + gap) // (bw + gap)))
        n -= (n + 1) % 2  # odd, so one bar sits in the centre
        span = n * (bw + gap) - gap
        start = left + (right - left - span) / 2
        max_h, min_h = (y1 - y0) * 0.56, 2 * S
        half = n // 2
        levels = list(hist) if hist is not None and len(hist) else [level]
        ss = 3
        big = Image.new("L", (layer.size[0] * ss, layer.size[1] * ss), 0)
        d = ImageDraw.Draw(big)
        for i in range(n):
            dist = abs(i - half) / max(1, half)  # 0 in the centre, 1 at the ends
            k = min(len(levels) - 1, int(round(dist * (len(levels) - 1))))
            amp = self.boost(levels[k]) * (1 - 0.45 * dist * dist) if live else 0.0
            h = min_h + (max_h - min_h) * amp
            x = start + i * (bw + gap)
            d.rounded_rectangle([x * ss, (cy - h / 2) * ss, (x + bw) * ss, (cy + h / 2) * ss],
                                radius=bw * ss / 2, fill=255)
        bars = big.resize(layer.size, Image.LANCZOS)
        layer.alpha_composite(self.solid(layer.size, fg, self.scale_alpha(bars, 0.9 if live else 0.35)))

    def _icon(self, layer, kind, cx, cy, rgb, a, glow, size=1.0):
        """16 px line icon, 2 px stroke: a video camera or a microphone."""
        S = self.S * size

        def p(x, y, ss):
            return (cx + x * S) * ss, (cy + y * S) * ss

        def draw(d, ss):
            sw = max(1, round(1.8 * self.S * ss))
            if kind == "camera":  # body and lens
                d.rounded_rectangle([*p(-7.5, -4.5, ss), *p(2.5, 4.5, ss)], radius=2 * S * ss, outline=255, width=sw)
                d.line([p(3.8, -1.2, ss), p(7.5, -3.6, ss), p(7.5, 3.6, ss), p(3.8, 1.2, ss)], fill=255, width=sw,
                       joint="curve")
            else:  # capsule, cradle, stand
                d.rounded_rectangle([*p(-3, -7.5, ss), *p(3, 2, ss)], radius=3 * S * ss, outline=255, width=sw)
                d.arc([*p(-6, -4, ss), *p(6, 5, ss)], start=20, end=160, fill=255, width=sw)
                d.line([p(0, 5, ss), p(0, 7.5, ss)], fill=255, width=sw)

        if glow > 0:
            big = Image.new("L", (layer.size[0] * 4, layer.size[1] * 4), 0)
            draw(ImageDraw.Draw(big), 4)
            halo = big.resize(layer.size, Image.LANCZOS).filter(ImageFilter.GaussianBlur(3 * self.S))
            layer.alpha_composite(self.solid(layer.size, rgb, self.scale_alpha(halo, 0.9 * glow * a)))
        self._aa(layer, draw, rgb, a)

    def _thinking(self, layer, box, cy, t, fg, elapsed=""):
        """Grok-style: thinking squares, then the word "Thinking" at half strength with a
        narrow band of full light running through its letters every 1.4 s, then the seconds
        so far, muted."""
        S = self.S
        x0, y0, x1, y1 = box
        word = "Thinking"
        tw = self.text_px(word, self.font)
        ew = self.text_px(elapsed, self.body) + 6 * S if elapsed else 0
        gw = 3 * SQ_CELL * S + 2 * SQ_GAP * S + 9 * S  # the squares and the space after them
        left = (x0 + x1) / 2 - (gw + tw + ew) / 2
        self._squares(layer, left, cy, t, fg)
        left += gw
        p = (t % 1.4) / 1.4
        band_x = left - tw * 0.3 + p * tw * 1.6
        bb = self.font.getbbox(word)
        m = Image.new("L", layer.size, 0)
        ImageDraw.Draw(m).text((left - bb[0], cy - (bb[1] + bb[3]) / 2), word, font=self.font, fill=255)
        xs = np.arange(layer.size[0], dtype=np.float32)
        light = 0.38 + 0.62 * np.exp(-((xs - band_x) ** 2) / (2 * (tw * 0.10) ** 2))
        a = np.asarray(m, np.float32) * light[None, :]
        layer.alpha_composite(self.solid(layer.size, fg, Image.fromarray(a.astype(np.uint8), "L")))
        if elapsed:
            self._text(layer, elapsed, left + tw + 6 * S, cy, fg, 0.45, font=self.body)

    def _squares(self, layer, left, cy, t, fg):
        """A 3x3 grid of rounded squares. A wave of light runs corner to corner every 1.2 s,
        so each square brightens a beat after its neighbour; the rest sit at a low glow."""
        S, ss = self.S, 4
        cell, gap = SQ_CELL * S, SQ_GAP * S
        size = 3 * cell + 2 * gap
        top = cy - size / 2
        ox, oy = int(math.floor(left)), int(math.floor(top))
        w, h = int(math.ceil(size)) + 2, int(math.ceil(size)) + 2
        m = Image.new("L", (w * ss, h * ss), 0)
        d = ImageDraw.Draw(m)
        for i in range(3):
            for j in range(3):
                phase = (t / SQ_PERIOD - (i + j) * 0.13) % 1.0
                lit = math.sin(math.pi * min(1.0, phase / 0.55)) ** 2 if phase < 0.55 else 0.0
                a = 0.16 + 0.84 * lit
                gx = (left - ox + j * (cell + gap)) * ss
                gy = (top - oy + i * (cell + gap)) * ss
                d.rounded_rectangle([gx, gy, gx + cell * ss, gy + cell * ss], radius=cell * 0.28 * ss,
                                    fill=int(255 * a))
        m = m.resize((w, h), Image.LANCZOS)
        cut = Image.new("L", layer.size, 0)
        cut.paste(m, (ox, oy))
        layer.alpha_composite(self.solid(layer.size, fg, cut))

    def _text(self, layer, text, x, cy, rgb, a, center=False, font=None):
        if not text:
            return
        font = font or self.font
        bb = font.getbbox(text)
        tx = x - (bb[2] - bb[0]) / 2 - bb[0] if center else x - bb[0]
        ty = cy - (bb[1] + bb[3]) / 2
        m = Image.new("L", layer.size, 0)
        ImageDraw.Draw(m).text((tx, ty), text, font=font, fill=int(255 * a))
        layer.alpha_composite(self.solid(layer.size, rgb, m))

    def _check(self, layer, left, cy, p, rgb):
        S = self.S
        pts = [(left, cy), (left + 4.5 * S, cy + 4.5 * S), (left + 13 * S, cy - 5 * S)]
        seg1 = math.dist(pts[0], pts[1])
        seg2 = math.dist(pts[1], pts[2])
        drawn = (seg1 + seg2) * min(1.0, max(0.0, p))
        path = [pts[0]]
        if drawn <= seg1:
            f = drawn / seg1
            path.append((pts[0][0] + (pts[1][0] - pts[0][0]) * f, pts[0][1] + (pts[1][1] - pts[0][1]) * f))
        else:
            f = (drawn - seg1) / seg2
            path += [pts[1], (pts[1][0] + (pts[2][0] - pts[1][0]) * f, pts[1][1] + (pts[2][1] - pts[1][1]) * f)]
        self._aa(layer, lambda d, ss: d.line([(x * ss, y * ss) for x, y in path], fill=255,
                                             width=round(2.2 * S * ss), joint="curve"), rgb)


# ---- the window --------------------------------------------------------------------------
LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("style", wintypes.UINT), ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HICON), ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH),
                ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR), ("hIconSm", wintypes.HICON)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", ctypes.c_long),
                ("biYPelsPerMeter", ctypes.c_long), ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD)]


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]


user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.DefWindowProcW.restype = LRESULT
user32.CreateWindowExW.restype = wintypes.HWND
user32.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
user32.GetDC.restype = wintypes.HDC
user32.GetDC.argtypes = [wintypes.HWND]
user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
user32.UpdateLayeredWindow.argtypes = [wintypes.HWND, wintypes.HDC, ctypes.POINTER(wintypes.POINT),
                                       ctypes.POINTER(wintypes.SIZE), wintypes.HDC, ctypes.POINTER(wintypes.POINT),
                                       wintypes.COLORREF, ctypes.POINTER(BLENDFUNCTION), wintypes.DWORD]
user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, wintypes.UINT]
user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
user32.DestroyWindow.argtypes = [wintypes.HWND]
user32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
user32.LoadCursorW.restype = wintypes.HANDLE
user32.LoadCursorW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
user32.SetCursor.argtypes = [wintypes.HANDLE]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateDIBSection.restype = wintypes.HBITMAP
gdi32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p),
                                   wintypes.HANDLE, wintypes.DWORD]
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
gdi32.DeleteDC.argtypes = [wintypes.HDC]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE

WM_SETCURSOR, WM_MOUSEACTIVATE, WM_LBUTTONUP = 0x0020, 0x0021, 0x0202
WS_EX_TRANSPARENT = 0x00000020
GWL_EXSTYLE = -20
_class_registered = False
_handlers = {}  # hwnd -> fn(msg, lparam) returning a result, or None for the default


@WNDPROC
def _wndproc(hwnd, msg, wparam, lparam):
    fn = _handlers.get(hwnd)
    if fn is not None:
        try:
            out = fn(msg, lparam)
        except Exception as e:  # never let a drawing bug take the message loop down
            print(f"[pill] {type(e).__name__}: {e}")
            out = None
        if out is not None:
            return out
    return user32.DefWindowProcW(hwnd, msg, wparam, lparam)


class LayeredWindow:
    """A borderless, never-focused window drawn from an RGBA image. Click-through until
    clickable(True) (only while the pointer is over the capsule)."""

    def __init__(self, x, y, w, h):
        global _class_registered
        hinst = kernel32.GetModuleHandleW(None)
        if not _class_registered:
            wc = WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
            wc.lpfnWndProc = _wndproc
            wc.hInstance = hinst
            wc.lpszClassName = "SilentDictationCapsule"
            user32.RegisterClassExW(ctypes.byref(wc))
            _class_registered = True
        ex = 0x00080000 | WS_EX_TRANSPARENT | 0x00000080 | 0x00000008 | 0x08000000  # layered, click-through, tool, top, no-activate
        self.hwnd = user32.CreateWindowExW(ex, "SilentDictationCapsule", "Silent Dictation", 0x80000000,
                                           x, y, w, h, None, None, hinst, None)
        self.x, self.y, self.w, self.h = x, y, w, h
        self.click = False
        self.screen_dc = user32.GetDC(None)
        self.mem_dc = gdi32.CreateCompatibleDC(self.screen_dc)
        bmi = BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
        self.bits = ctypes.c_void_p()
        self.hbmp = gdi32.CreateDIBSection(self.mem_dc, ctypes.byref(bmi), 0, ctypes.byref(self.bits), None, 0)
        gdi32.SelectObject(self.mem_dc, self.hbmp)
        user32.ShowWindow(self.hwnd, 8)  # SW_SHOWNA: show without activating

    def update(self, img):
        a = np.asarray(img, dtype=np.uint16)
        alpha = a[..., 3:4]
        rgb = (a[..., :3] * alpha + 127) // 255  # premultiplied, as UpdateLayeredWindow wants
        bgra = np.ascontiguousarray(np.concatenate([rgb[..., 2:3], rgb[..., 1:2], rgb[..., 0:1], alpha], axis=2)
                                    .astype(np.uint8))
        ctypes.memmove(self.bits, bgra.ctypes.data, bgra.nbytes)
        dst, src = wintypes.POINT(self.x, self.y), wintypes.POINT(0, 0)
        size = wintypes.SIZE(self.w, self.h)
        blend = BLENDFUNCTION(0, 0, 255, 1)  # AC_SRC_OVER, per-pixel alpha
        user32.UpdateLayeredWindow(self.hwnd, self.screen_dc, ctypes.byref(dst), ctypes.byref(size), self.mem_dc,
                                   ctypes.byref(src), 0, ctypes.byref(blend), 2)

    def clickable(self, on):
        if on == self.click:
            return
        self.click = on
        ex = user32.GetWindowLongPtrW(self.hwnd, GWL_EXSTYLE)
        ex = ex & ~WS_EX_TRANSPARENT if on else ex | WS_EX_TRANSPARENT
        user32.SetWindowLongPtrW(self.hwnd, GWL_EXSTYLE, ex)

    def keep_on_top(self):
        user32.SetWindowPos(self.hwnd, wintypes.HWND(-1), 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010)

    def close(self):
        _handlers.pop(self.hwnd, None)
        user32.DestroyWindow(self.hwnd)
        gdi32.DeleteObject(self.hbmp)
        gdi32.DeleteDC(self.mem_dc)
        user32.ReleaseDC(None, self.screen_dc)


def work_area():
    r = wintypes.RECT()
    user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(r), 0)
    return r


def cursor():
    pt = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y


class Pill:
    """show(kind, word, hide_after_ms) and hide() drive it. on_action(name, data) hears clicks:
    "start", "stop", "cancel", "paste" (data = text) and "copy" (data = text)."""

    KINDS = {"starting": "starting", "watching": "listen", "noface": "warn", "reading": "think",
             "pasted": "done", "quiet": "note"}
    LEAVE_S = 0.35  # the pointer may leave this long before the hover folds away
    BACKDROP_S = 0.10  # glass refreshes what is behind it at most this often while animating
    IDLE_S = 1.0  # and this often while idle

    def __init__(self, root, camera=None, scale=1.0, fps=40, glass_on=True, hint=HINT, size=1.0, opacity=1.0,
                 tone_mode="system", eyes=True):
        self.root, self.camera = root, camera
        self.hint = hint
        self.want_glass = glass_on
        self.size_k = min(1.5, max(0.5, float(size)))
        self.opacity = min(1.0, max(0.1, float(opacity)))
        self.tone_mode = tone_mode if tone_mode in ("system", "backdrop") else "system"
        self.eyes = bool(eyes)
        self.show_mode = "always"  # "always", "dictating" or "never": see set_show
        self.blink_t0, self.blink_next = -1.0, 0.0
        self.gaze, self.gaze_target = (0.0, 0.0), (0.0, 0.0)
        self.motion = animations_on()
        self.dt_ms = int(1000 / fps)
        now = time.perf_counter()
        self.state, self.word, self.live = "idle", "", False
        iw, ih = SIZES["idle"]
        self.tw, self.th = Tween(iw), Tween(ih)
        self.alpha, self.content = Tween(1.0), Tween(0.0)
        self.level, self.t_last, self.t_done = 0.0, now, now
        self.hist, self.hist_acc = [], 0.0  # input level every 40 ms, newest first
        self.voice = 0.0  # 0 camera icon .. 1 mic icon, eased so it never flickers
        self.voice_on, self.heard_s, self.quiet_s = False, 0.0, 0.0
        self._job = self._hide_job = None
        self.level_fn = None  # optional: () -> 0..1 for the waveform (voice or lips)
        self.source_fn = None  # optional: () -> "voice" or "lips", for the mode icon
        self.on_action = None  # optional: (name, data) for clicks
        self.recent_fn = None  # optional: () -> [(text, unix time)], newest first
        self.ask_fn = None  # optional: (question, callback(result)) for the box's Ask tab
        self.locked = False  # a hands-free take: cancel and stop stay on show
        self.hover, self.hot, self.left_at = False, None, None
        self.tone, self.tone_target = 1.0, 1.0
        self._follow_theme()
        self.tone = self.tone_target
        self.blink_next = now + 3.0
        self.frosted, self.bd_at, self.bd_sum = None, 0.0, None
        self.split = Tween(0.0)  # the notepad bubble: 0 inside the capsule .. 1 parted
        self.notepad = None  # made the first time it opens
        self.win = self.grabber = None
        self.monitor = None
        self.scale = self.S = scale
        self.x = self.y = 0
        self._build(scale)
        self._place(force=True)
        self._frame()
        self.root.after(2000, self._top)
        self.root.after(50, self._poll)
        self.root.after(int(self.IDLE_S * 1000), self._idle_tick)

    # -- API ---------------------------------------------------------------------------------
    def top(self):
        """Screen y just above the capsule's open size (for the camera view to sit on)."""
        x0, y0, x1, y1 = self.r.box(*self.r.size("listen"))
        return self.y + int(y0)

    def anchor(self):
        """(centre x, top y) on screen, for windows that sit above the capsule."""
        return self.x + self.r.W // 2, self.top()

    def show(self, kind, word="", hide_after_ms=None):
        state = self.KINDS.get(kind, "note")
        if state in ("listen", "think", "starting"):
            word = ""  # the animation says it; "Thinking" is drawn by the renderer
        if state == "done":
            word = self.r.fit(word or "Pasted", font=self.r.body)  # cut at a word if it is long
        if state == "starting" and self.state not in ("listen", "starting"):
            if not self.notes_open:
                self._place()  # appear on the screen you are working on
            self.hist, self.hist_acc = [], 0.0
            self.voice_on = bool(self.source_fn and self.source_fn() == "voice")
            self.voice, self.heard_s, self.quiet_s = float(self.voice_on), 0.0, 0.0
        self._set(state, word, live=(kind == "watching"))
        if self._hide_job:
            self.root.after_cancel(self._hide_job)
            self._hide_job = None
        if hide_after_ms:
            self._hide_job = self.root.after(hide_after_ms, self.hide)

    def hide(self):
        self._hide_job = None
        self._set("hover" if self.hover or self.notes_open else "idle", "")

    def set_show(self, mode):
        """"always", "dictating" (only while a take runs and its result shows) or "never"."""
        mode = mode if mode in ("always", "dictating", "never") else "always"
        if mode == self.show_mode:
            return
        self.show_mode = mode
        if self.hidden():
            self.hover, self.hot, self.left_at = False, None, None
            if self.state == "hover" and not self.notes_open:
                self.state = "idle"
        self._fade(time.perf_counter())
        self._kick()

    def hidden(self, state=None):
        state = state or self.state
        if self.show_mode == "never":
            return True
        return self.show_mode == "dictating" and state in ("idle", "hover") and not self.notes_open

    def _fade(self, now):
        self.alpha.to(0.0 if self.hidden() else 1.0, 0.25 if self.motion else 0.0, now)

    # -- the notepad ---------------------------------------------------------------------------
    @property
    def notes_open(self):
        return bool(self.notepad and self.notepad.visible)

    def notes_has_keyboard(self):
        """True while the notepad is open and is the window you are typing in."""
        return bool(self.notepad and self.notepad.has_keyboard())

    def notes_insert(self, text):
        self.notepad.insert(text)

    def notes_refresh(self):
        if self.notes_open:
            self.notepad.refresh()

    def _toggle_notes(self):
        if self.notes_open:
            self.notepad.hide()
            return
        light = self.tone_target > 0.5
        if (self.notepad is None or abs(self.notepad.S - self.S) > 0.01
                or getattr(self.notepad, "light", light) != light):
            from .notepad import Notepad
            if self.notepad is not None:
                self.notepad.win.destroy()
            self.notepad = Notepad(self.root, self.S, self.recent_fn, on_close=self._notes_closed, light=light,
                                   ask_fn=self.ask_fn)
        w, h = self.r.size("hover")
        (bx0, by0, bx1, by1), _ = self.r.bubble(w, h, 1.0)
        cap_top = self.r.box(w, h)[1]
        area = self.monitor[0] if self.monitor else None
        self.notepad.show(self.x + bx1 + 4 * self.S, self.y + cap_top - 10 * self.S, area)
        self._fade(time.perf_counter())  # a hidden capsule shows beside its open box
        self._kick()

    def open_ask(self):
        """Open the box on its Ask tab with the question ready to type (the ask shortcut)."""
        if not self.notes_open:
            self._toggle_notes()
        if self.notepad is not None:
            self.notepad.show_view("ask")
            self.notepad.focus()

    def _notes_closed(self):
        if self.state == "hover" and not self.hover:
            self._set("idle", "")
        self._fade(time.perf_counter())
        self._kick()

    def close(self):
        if self.notepad is not None:
            self.notepad.hide()
            self.notepad.win.destroy()
        if self.grabber:
            self.grabber.close()
        self.win.close()

    # -- placement ----------------------------------------------------------------------------
    def _build(self, scale):
        """Renderer, window and screen grabber for one display scale."""
        if self.win is not None:
            self.win.close()
        if self.grabber is not None:
            self.grabber.close()
            self.grabber = None
        self.scale = self.S = scale
        self.r = Renderer(scale * self.size_k)  # the capsule only: the notepad keeps the display scale
        self.r.hint = self.hint
        self.r.opacity, self.r.eyes = self.opacity, self.eyes
        self.h = self.r.H
        self.win = LayeredWindow(self.x, self.y, self.r.W, self.r.H)
        hwnd = getattr(self.win, "hwnd", None)
        if hwnd:
            _handlers[hwnd] = self._on_msg
        self.glass = bool(self.want_glass and hwnd and glass.exclude_from_capture(hwnd))
        if self.glass:
            self.grabber = glass.Grabber(self.r.W, self.r.H)
        self.frosted, self.bd_at, self.bd_sum = None, 0.0, None

    def _own(self):
        out = [getattr(self.win, "hwnd", None)]
        if self.notes_open:
            out.append(self.notepad.hwnd())
        return tuple(h for h in out if h)

    def _place(self, force=False):
        """Bottom centre of the monitor you are working on. A new display scale rebuilds."""
        try:
            mon = glass.active_monitor(self._own())
        except Exception:
            mon = None
        if mon is None:
            r = work_area()
            mon = ((r.left, r.top, r.right, r.bottom), self.scale)
        if mon == self.monitor and not force:
            return False
        self.monitor = mon
        (left, top, right, bottom), scale = mon
        if abs(scale - self.scale) > 0.01:
            self._build(scale)
        self.x = left + (right - left - self.r.W) // 2
        self.y = bottom - self.r.H - int(4 * self.S)
        self.win.x, self.win.y = self.x, self.y
        self.frosted, self.bd_at, self.bd_sum = None, 0.0, None
        self._kick()
        return True

    # -- glass ----------------------------------------------------------------------------------
    def _backdrop(self, now, force=False):
        """Re-read what is behind the capsule. Returns True if it changed enough to redraw."""
        if not self.glass or not self.grabber:
            return False
        if not force and now - self.bd_at < self.BACKDROP_S:
            return False
        self.bd_at = now
        rgb = self.grabber.grab(self.x, self.y)
        if rgb is None:
            return False
        small = rgb[::8, ::8].astype(np.int32)
        changed = (self.bd_sum is None or self.bd_sum.shape != small.shape
                   or np.abs(small - self.bd_sum).mean() > 1.5)
        self.bd_sum = small
        if not changed and self.frosted is not None:
            return False
        self.frosted = glass.frost(rgb, self.S)
        mask = np.zeros(self.frosted.shape[:2], np.float32)
        x0, y0, x1, y1 = (int(v) for v in self.r.box(*self.r.size("listen")))
        mask[max(0, y0):y1, max(0, x0):x1] = 1
        if self.tone_mode == "backdrop":
            lum = glass.luminance(self.frosted, mask)
            # Hysteresis: switch to dark glass below 0.42, back to light above 0.56.
            if self.tone_target > 0.5 and lum < 0.42:
                self.tone_target = 0.0
            elif self.tone_target < 0.5 and lum > 0.56:
                self.tone_target = 1.0
        return True

    def _follow_theme(self):
        """Light or dark from Windows' own setting. Returns True if it changed."""
        if self.tone_mode != "system":
            return False
        light = windows_light()
        target = 1.0 if light is None else float(light)
        if target == self.tone_target:
            return False
        self.tone_target = target
        return True

    # -- the eyes -------------------------------------------------------------------------------
    BLINK_S = 0.16

    def _blink_value(self, now):
        p = (now - self.blink_t0) / self.BLINK_S
        return 1 - abs(2 * p - 1) if 0.0 <= p <= 1.0 else 0.0

    def _maybe_blink(self, now):
        """A blink every 3 to 7 s while idle or open; now and then two in a row."""
        if not (self.eyes and self.motion and self.state in ("idle", "hover")) or self.hidden():
            return False
        if now < self.blink_next:
            return False
        import random
        self.blink_t0 = now
        self.blink_next = now + (0.34 if random.random() < 0.15 else random.uniform(3.0, 7.0))
        return True

    def _look_at(self, cx, cy):
        """Where the eyes look: toward the pointer, a pixel or so, in 0.25 px steps."""
        if not (self.eyes and self.motion and self.state in ("idle", "hover")) or self.hidden():
            target = (0.0, 0.0)
        elif self.notes_open:
            target = (1.25, -0.25)  # watching its box
        else:
            mx = self.x + self.r.W / 2
            my = self.y + (self.r.box(*self.r.size("idle"))[1] + self.r.box(*self.r.size("idle"))[3]) / 2
            dx, dy = cx - mx, cy - my
            gx = max(-1.0, min(1.0, dx / 260.0)) * 1.3
            gy = max(-1.0, min(1.0, dy / 160.0)) * 0.9
            target = (round(gx * 4) / 4, round(gy * 4) / 4)
        if target != self.gaze_target:
            self.gaze_target = target
            return True
        return False

    # -- the pointer ------------------------------------------------------------------------------
    def _hit(self, x, y):
        """Local point -> ("capsule" | None, button name or None)."""
        if self.hidden():
            return None, None  # nothing on screen to point at
        now = time.perf_counter()
        w, h = self.tw.value(now), self.th.value(now)
        S = self.S
        for name, rect in self.r.buttons(self.state, w, h, self._controls(), self.split.value(now)).items():
            if inside(rect, x, y):
                return "capsule", name
        box = self.r.box(w, h)
        # A generous target round the small idle sliver; the open capsule is its own target.
        pad = 10 * S if self.state == "idle" else 2 * S
        if inside(box, x, y, pad) or (self.state == "idle" and inside(self.r.box(*self.r.size("hover")), x, y)
                                      and self.hover):
            return "capsule", None
        return None, None

    def _poll(self):
        try:
            self._pointer()
        finally:
            self.root.after(50, self._poll)

    def _pointer(self):
        cx, cy = cursor()
        if self._look_at(cx, cy):
            self._kick()
        lx, ly = cx - self.x, cy - self.y
        where, hot = self._hit(lx, ly)
        now = time.perf_counter()
        over = where is not None
        self.win.clickable(where == "capsule")
        if over:
            self.left_at = None
            if not self.hover:
                self.hover = True
                if self.state == "idle":
                    self._set("hover", "")
                self._kick()
        elif self.hover:
            if self.left_at is None:
                self.left_at = now
            elif now - self.left_at >= self.LEAVE_S:
                self.hover, self.left_at = False, None
                if self.state == "hover" and not self.notes_open:  # the open notepad keeps it open
                    self._set("idle", "")
                self._kick()
        hot = hot if where == "capsule" else None
        if hot != self.hot:
            self.hot = hot
            self._kick()

    def _controls(self):
        return self.state in ("listen", "starting") and (self.hover or self.locked)

    def _on_msg(self, msg, lparam):
        if msg == WM_MOUSEACTIVATE:
            return 3  # MA_NOACTIVATE: the app you are typing in keeps the keyboard
        if msg == WM_SETCURSOR:
            if self.hot or self.state == "hover":
                user32.SetCursor(user32.LoadCursorW(None, ctypes.c_void_p(32649)))  # IDC_HAND
                return 1
            return None
        if msg == WM_LBUTTONUP:
            x = ctypes.c_short(lparam & 0xFFFF).value
            y = ctypes.c_short((lparam >> 16) & 0xFFFF).value
            self._click(x, y)
            return 0
        return None

    def _click(self, x, y):
        where, name = self._hit(x, y)
        if where is None:
            return
        if name == "notes":
            self._toggle_notes()
            return
        if name is None and self.state == "hover":
            self._toggle_notes()  # the open capsule opens the text box; its record button starts a take
            return
        if name in ("start", "stop", "cancel"):
            self._act(name)

    def _act(self, name, data=None):
        if self.on_action:
            self.on_action(name, data)

    # -- internals ---------------------------------------------------------------------------
    def _set(self, state, word, live=False):
        if (state, word, live) == (self.state, self.word, self.live):
            return
        now = time.perf_counter()
        prev = self.state
        self.state, self.word, self.live = state, word, live
        w, h = self.r.size(state)
        if state == "done":
            w = self.r.done_width(word)
        grow = state != "idle"
        dur = (0.46 if grow else 0.32) if self.motion else 0.0
        if state == "hover" or prev == "hover":
            dur = (0.30 if grow else 0.24) if self.motion else 0.0
        self.tw.to(w, dur, now)
        self.th.to(h, dur, now)
        if grow:
            if prev == "idle":
                self.content.a = 0.0
                self.content.to(1.0, 0.22 if self.motion else 0.0, now, delay=0.10 if self.motion else 0.0)
            else:
                self.content.b = 1.0
        else:
            self.content.to(0.0, 0.12 if self.motion else 0.0, now)
        if state == "done":
            self.t_done = now
        if state == "think" and prev != "think":
            self.t_think = now
        self._fade(now)
        # The notepad bubble splits off the open capsule, and melts back in when it closes.
        want = 1.0 if state == "hover" else 0.0
        if want != self.split.b:
            self.split.to(want, (0.42 if want else 0.24) if self.motion else 0.0, now,
                          delay=0.08 if want and self.motion else 0.0)
        self._kick()

    def _kick(self):
        if not self._job:
            self._job = self.root.after(0, self._frame)

    def _frame(self):
        self._job = None
        now = time.perf_counter()
        dt = min(0.1, now - self.t_last)
        self.t_last = now
        target = 0.0
        if self.state == "listen" and self.live:
            if self.level_fn is not None:
                target = float(self.level_fn() or 0.0)
            elif self.camera is not None:
                target = float(getattr(self.camera, "mouth", 0.0) or 0.0)
        self.level += (target - self.level) * (1 - math.exp(-dt * 14))  # frame-time normalised
        if self.state == "listen" and self.live:
            # Sample on the clock, not per frame, so the bars move at the same speed at any fps.
            self.hist_acc += dt
            while self.hist_acc >= 0.04:
                self.hist_acc -= 0.04
                self.hist = [self.level] + self.hist[:15]
            if self.source_fn is not None:
                # Mic icon after 0.15 s of voice, camera again after 1.2 s of quiet, so pauses
                # between words never flick it; the swap itself is a quick cross-fade.
                heard = self.source_fn() == "voice"
                self.heard_s = self.heard_s + dt if heard else 0.0
                self.quiet_s = 0.0 if heard else self.quiet_s + dt
                if self.heard_s >= 0.15:
                    self.voice_on = True
                elif self.quiet_s >= 1.2:
                    self.voice_on = False
                self.voice += ((1.0 if self.voice_on else 0.0) - self.voice) * (1 - math.exp(-dt * 12))
        self._backdrop(now)
        self.tone = glass.ease_tone(self.tone, self.tone_target, dt) if self.motion else self.tone_target
        gx, gy = self.gaze
        tx, ty = self.gaze_target
        k = 1 - math.exp(-dt * 12)
        self.gaze = (gx + (tx - gx) * k, gy + (ty - gy) * k)
        self.r.gaze = self.gaze
        self.r.blink = self._blink_value(now)
        t = now if self.motion else 0.0
        done_p = min(1.0, (now - self.t_done) / 0.28) if self.motion else 1.0
        voice = self.voice if self.motion else round(self.voice)
        word = self.word
        if self.state == "think":  # the seconds so far, once there is a second to show
            secs = now - getattr(self, "t_think", now)
            word = f"{secs:.0f}s" if secs >= 1 else ""
        img = self.r.render(self.state, self.tw.value(now), self.th.value(now), self.alpha.value(now),
                            self.content.value(now), t, self.level, word, done_p, self.live,
                            hist=self.hist, voice=voice, frosted=self.frosted if self.glass else None,
                            tone=self.tone, controls=self._controls(), hot=self.hot,
                            split=self.split.value(now), notes_open=self.notes_open)
        self.win.update(img)
        settled = all(x.done(now) for x in (self.tw, self.th, self.content, self.split, self.alpha))
        settled = settled and now - self.blink_t0 > self.BLINK_S
        settled = settled and abs(self.gaze[0] - self.gaze_target[0]) + abs(self.gaze[1] - self.gaze_target[1]) < 0.03
        toned = abs(self.tone - self.tone_target) < 0.01
        still = self.state in ("idle", "hover") or (not self.motion and self.state != "listen")
        if not (settled and still and toned):
            self._job = self.root.after(self.dt_ms, self._frame)

    def _idle_tick(self):
        """While nothing animates: follow the screen you work on and keep the glass current."""
        try:
            now = time.perf_counter()
            if self._follow_theme():
                self._kick()
            if self._job is None and self.state in ("idle", "hover"):
                moved = self.state == "idle" and not self.notes_open and self._place()
                if moved or self._backdrop(now, force=True) or self._maybe_blink(now):
                    self._kick()
        finally:
            self.root.after(int(self.IDLE_S * 1000), self._idle_tick)

    def _top(self):
        try:
            self.win.keep_on_top()
        finally:
            self.root.after(2000, self._top)
