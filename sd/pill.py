"""The always-on dictation capsule, bottom centre of the screen (the Wispr Flow idea).

Idle it is a small dark sliver. When you press Ctrl+Alt it opens up:
- listening: a white waveform that moves with your mouth (lip gap from the face mesh), a
  coral live dot, so you can see it is really reading you;
- thinking: a slow blue / violet / cyan aurora (the Grok voice-mode feel) and "Thinking";
- done: a green check that draws itself, "Pasted", then it folds back to the sliver;
- warnings ("Face the camera", "No face") in amber.

Drawn with PIL into a real per-pixel-alpha layered window (UpdateLayeredWindow), so the
rounded edges, glow and shadow blend cleanly over whatever is behind it. It never takes
focus or clicks. Motion follows the house laws: ease-out quint for size changes, frame-time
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

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
kernel32 = ctypes.windll.kernel32

# Logical sizes (multiplied by the display scale).
CANVAS = (280, 76)
BOTTOM_PAD = 16  # space under the capsule for its shadow
SIZES = {
    "idle": (48, 10),
    "starting": (208, 40),
    "listen": (208, 40),
    "warn": (208, 40),
    "think": (168, 40),
    "done": (140, 40),
    "note": (156, 40),
}

BODY = (13, 14, 17)
WHITE = (255, 255, 255)
CORAL = (255, 92, 80)
AMBER = (245, 177, 76)
GREEN = (74, 222, 128)
GREY = (154, 160, 166)
AURORA = [(92, 132, 255), (186, 112, 255), (48, 226, 246), (255, 120, 196)]


def _font(size):
    fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    for name in ("seguisb.ttf", "segoeui.ttf", "arial.ttf"):
        p = os.path.join(fonts, name)
        if os.path.isfile(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def ease_out(t):
    """Close to cubic-bezier(.22, 1, .36, 1), the house entrance curve."""
    t = min(1.0, max(0.0, t))
    return 1 - (1 - t) ** 5


def animations_on():
    v = ctypes.c_int(1)
    user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(v), 0)  # SPI_GETCLIENTAREAANIMATION
    return bool(v.value)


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


class Renderer:
    """Pure drawing: state + numbers in, RGBA image out. Testable without a window."""

    def __init__(self, scale):
        self.S = scale
        self.W, self.H = int(CANVAS[0] * scale), int(CANVAS[1] * scale)
        self.font = _font(max(10, round(12.5 * scale)))
        self.phases = np.random.default_rng(7).uniform(0, 2 * math.pi, 64)
        self._cache = {}

    # -- geometry ---------------------------------------------------------------------------
    def box(self, w, h):
        S = self.S
        w, h = w * S, h * S
        cx = self.W / 2
        bottom = self.H - BOTTOM_PAD * S
        return cx - w / 2, bottom - h, cx + w / 2, bottom

    def mask(self, box, ss=3):
        """Anti-aliased capsule mask (drawn 3x and scaled down)."""
        x0, y0, x1, y1 = box
        big = Image.new("L", (self.W * ss, self.H * ss), 0)
        r = (y1 - y0) / 2 * ss
        ImageDraw.Draw(big).rounded_rectangle([x0 * ss, y0 * ss, x1 * ss, y1 * ss], radius=r, fill=255)
        return big.resize((self.W, self.H), Image.LANCZOS)

    def ring(self, box, ss=3):
        x0, y0, x1, y1 = box
        big = Image.new("L", (self.W * ss, self.H * ss), 0)
        r = (y1 - y0) / 2 * ss
        ImageDraw.Draw(big).rounded_rectangle([x0 * ss, y0 * ss, x1 * ss, y1 * ss], radius=r, outline=255,
                                              width=max(1, round(self.S * ss)))
        return big.resize((self.W, self.H), Image.LANCZOS)

    @staticmethod
    def solid(size, rgb, alpha_l):
        layer = Image.new("RGBA", size, rgb + (0,))
        layer.putalpha(alpha_l)
        return layer

    @staticmethod
    def scale_alpha(l_img, k):
        a = np.asarray(l_img, dtype=np.float32) * k
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "L")

    # -- the frame --------------------------------------------------------------------------
    def chrome(self, w, h, alpha, idle):
        """Shadow, body, sheen and rim for one capsule size. Cached: while the size is steady
        only the animated content is redrawn each frame."""
        key = (round(w, 1), round(h, 1), round(alpha, 2), idle)
        hit = self._cache.get(key)
        if hit:
            return hit
        hit = self._chrome(w, h, alpha, idle)
        if len(self._cache) > 48:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = hit
        return hit

    def render(self, state, w, h, alpha, content, t, level=0.0, word="", done_p=1.0, live=True):
        S = self.S
        if alpha <= 0.01:
            return Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        idle = state == "idle"
        base, m = self.chrome(w, h, alpha, idle)
        img = base.copy()
        if idle or content <= 0.01:
            return img
        # Animated content is drawn in a small local layer around the capsule, then masked in.
        x0, y0, x1, y1 = self.box(w, h)
        pad = int(6 * S)
        ox, oy = max(0, int(x0) - pad), max(0, int(y0) - pad)
        ex, ey = min(self.W, int(x1) + pad + 1), min(self.H, int(y1) + pad + 1)
        layer = Image.new("RGBA", (ex - ox, ey - oy), (0, 0, 0, 0))
        box = (x0 - ox, y0 - oy, x1 - ox, y1 - oy)
        lx0, ly0, lx1, ly1 = box
        cy = (ly0 + ly1) / 2
        if state in ("listen", "starting"):
            self._listen(layer, box, cy, t, level, live and state == "listen")
        elif state == "warn":
            self._dot(layer, lx0 + 18 * S, cy, AMBER, 0.6 + 0.4 * math.sin(t * 4))
            self._text(layer, word, lx0 + 30 * S, cy, AMBER, 1.0)
        elif state == "think":
            self._aurora(layer, box, cy, t)
            self._shimmer_text(layer, word or "Thinking", (lx0 + lx1) / 2, cy, t)
        elif state == "done":
            tw = self.font.getbbox(word or "Pasted")[2]
            left = (lx0 + lx1) / 2 - (14 * S + 8 * S + tw) / 2
            self._check(layer, left, cy, done_p)
            self._text(layer, word or "Pasted", left + 22 * S, cy, WHITE, 0.92)
        elif state == "note":
            self._text(layer, word, (lx0 + lx1) / 2, cy, (205, 209, 215), 0.9, center=True)
        lm = np.asarray(m.crop((ox, oy, ex, ey)), np.float32) / 255
        a = np.asarray(layer.getchannel("A"), np.float32) * lm * content * alpha
        layer.putalpha(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "L"))
        img.alpha_composite(layer, dest=(ox, oy))
        return img

    def _chrome(self, w, h, alpha, idle):
        S, size = self.S, (self.W, self.H)
        img = Image.new("RGBA", size, (0, 0, 0, 0))
        box = self.box(w, h)
        m = self.mask(box)
        # shadow, body, top sheen, hairline rim
        sh = m.filter(ImageFilter.GaussianBlur(7 * S))
        sh = sh.transform(size, Image.AFFINE, (1, 0, 0, 0, 1, -2 * S))
        img.alpha_composite(self.solid(size, (0, 0, 0), self.scale_alpha(sh, 0.5 * alpha)))
        img.alpha_composite(self.solid(size, BODY, self.scale_alpha(m, (0.72 if idle else 0.92) * alpha)))
        x0, y0, x1, y1 = box
        grad = np.zeros((self.H, self.W), np.float32)
        ys = np.arange(self.H, dtype=np.float32)
        top_h = max(1.0, (y1 - y0) * 0.55)
        col = np.clip(1 - (ys - y0) / top_h, 0, 1) * (ys >= y0)
        grad[:] = col[:, None]
        sheen = Image.fromarray((np.asarray(m, np.float32) * grad * 0.07 * alpha).astype(np.uint8), "L")
        img.alpha_composite(self.solid(size, WHITE, sheen))
        img.alpha_composite(self.solid(size, WHITE, self.scale_alpha(self.ring(box), (0.10 if idle else 0.14) * alpha)))
        return img, m

    # -- pieces -----------------------------------------------------------------------------
    def _dot(self, layer, x, y, rgb, glow):
        S = self.S
        halo = Image.new("L", layer.size, 0)
        r = 7 * S
        ImageDraw.Draw(halo).ellipse([x - r, y - r, x + r, y + r], fill=int(150 * glow))
        halo = halo.filter(ImageFilter.GaussianBlur(4 * S))
        layer.alpha_composite(self.solid(layer.size, rgb, halo))
        ss = 4
        big = Image.new("L", (layer.size[0] * ss, layer.size[1] * ss), 0)
        r = 3.6 * S * ss
        ImageDraw.Draw(big).ellipse([x * ss - r, y * ss - r, x * ss + r, y * ss + r], fill=255)
        layer.alpha_composite(self.solid(layer.size, rgb, big.resize(layer.size, Image.LANCZOS)))

    def _listen(self, layer, box, cy, t, level, live):
        S = self.S
        x0, y0, x1, y1 = box
        self._dot(layer, x0 + 18 * S, cy, CORAL if live else GREY,
                  (0.55 + 0.45 * level) if live else 0.35 + 0.25 * math.sin(t * 3))
        left, right = x0 + 32 * S, x1 - 18 * S
        bw, gap = 3 * S, 2.6 * S
        n = max(8, int((right - left + gap) // (bw + gap)))
        span = n * (bw + gap) - gap
        start = left + (right - left - span) / 2
        max_h, min_h = (y1 - y0) * 0.58, 2.6 * S
        ss = 3
        big = Image.new("L", (layer.size[0] * ss, layer.size[1] * ss), 0)
        d = ImageDraw.Draw(big)
        for i in range(n):
            u = (i + 0.5) / n
            env = math.exp(-((u - 0.5) ** 2) / (2 * 0.22 ** 2))
            wobble = 0.55 + 0.45 * math.sin(t * 7.0 + self.phases[i % 64] + u * 6.0)
            amp = (0.10 + 0.90 * level) * env * wobble if live else 0.0
            h = min_h + (max_h - min_h) * amp
            x = start + i * (bw + gap)
            d.rounded_rectangle([x * ss, (cy - h / 2) * ss, (x + bw) * ss, (cy + h / 2) * ss],
                                radius=bw * ss / 2, fill=255)
        bars = big.resize(layer.size, Image.LANCZOS)
        glow = bars.filter(ImageFilter.GaussianBlur(3.5 * S))
        layer.alpha_composite(self.solid(layer.size, (196, 186, 255), self.scale_alpha(glow, 0.9 if live else 0.3)))
        layer.alpha_composite(self.solid(layer.size, WHITE, self.scale_alpha(bars, 0.95 if live else 0.45)))

    def _aurora(self, layer, box, cy, t):
        S = self.S
        x0, y0, x1, y1 = box
        h = y1 - y0
        cx, reach = (x0 + x1) / 2, (x1 - x0) / 2 - h * 0.35
        blobs = Image.new("RGBA", layer.size, (0, 0, 0, 0))
        for i, rgb in enumerate(AURORA):
            bx = cx + reach * math.sin(t * (0.85 + 0.3 * i) + i * 1.7)
            by = cy + h * 0.18 * math.sin(t * (1.2 + 0.25 * i) + i)
            r = h * (0.62 + 0.14 * math.sin(t * 1.6 + i * 1.3))
            m = Image.new("L", layer.size, 0)
            ImageDraw.Draw(m).ellipse([bx - r, by - r * 0.75, bx + r, by + r * 0.75], fill=255)
            blobs.alpha_composite(self.solid(layer.size, rgb, m))
        blobs = blobs.filter(ImageFilter.GaussianBlur(h * 0.30))
        a = blobs.getchannel("A")
        blobs.putalpha(self.scale_alpha(a, 0.95))
        layer.alpha_composite(blobs)

    def _text(self, layer, text, x, cy, rgb, a, center=False):
        if not text:
            return
        bb = self.font.getbbox(text)
        tx = x - (bb[2] - bb[0]) / 2 - bb[0] if center else x - bb[0]
        ty = cy - (bb[1] + bb[3]) / 2
        m = Image.new("L", layer.size, 0)
        ImageDraw.Draw(m).text((tx, ty), text, font=self.font, fill=int(255 * a))
        layer.alpha_composite(self.solid(layer.size, rgb, m))

    def _shimmer_text(self, layer, text, cx, cy, t):
        bb = self.font.getbbox(text)
        tw = bb[2] - bb[0]
        tx, ty = cx - tw / 2 - bb[0], cy - (bb[1] + bb[3]) / 2
        m = Image.new("L", layer.size, 0)
        ImageDraw.Draw(m).text((tx, ty), text, font=self.font, fill=255)
        xs = np.arange(layer.size[0], dtype=np.float32)
        band_x = cx - tw * 0.9 + ((t * 0.75) % 1.0) * tw * 1.8
        band = 0.62 + 0.38 * np.exp(-((xs - band_x) ** 2) / (2 * (tw * 0.16) ** 2))
        a = np.asarray(m, np.float32) * band[None, :]
        layer.alpha_composite(self.solid(layer.size, WHITE, Image.fromarray(a.astype(np.uint8), "L")))

    def _check(self, layer, left, cy, p):
        S, ss = self.S, 4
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
        big = Image.new("L", (layer.size[0] * ss, layer.size[1] * ss), 0)
        ImageDraw.Draw(big).line([(x * ss, y * ss) for x, y in path], fill=255, width=round(2.2 * S * ss),
                                 joint="curve")
        layer.alpha_composite(self.solid(layer.size, GREEN, big.resize(layer.size, Image.LANCZOS)))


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
user32.UpdateLayeredWindow.argtypes = [wintypes.HWND, wintypes.HDC, ctypes.POINTER(wintypes.POINT),
                                       ctypes.POINTER(wintypes.SIZE), wintypes.HDC, ctypes.POINTER(wintypes.POINT),
                                       wintypes.COLORREF, ctypes.POINTER(BLENDFUNCTION), wintypes.DWORD]
user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, wintypes.UINT]
user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
user32.DestroyWindow.argtypes = [wintypes.HWND]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateDIBSection.restype = wintypes.HBITMAP
gdi32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p),
                                   wintypes.HANDLE, wintypes.DWORD]
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE

_class_registered = False


@WNDPROC
def _wndproc(hwnd, msg, wparam, lparam):
    return user32.DefWindowProcW(hwnd, msg, wparam, lparam)


class LayeredWindow:
    """A borderless, click-through, never-focused window drawn from an RGBA image."""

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
        ex = 0x00080000 | 0x00000020 | 0x00000080 | 0x00000008 | 0x08000000  # layered, click-through, tool, top, no-activate
        self.hwnd = user32.CreateWindowExW(ex, "SilentDictationCapsule", "Silent Dictation", 0x80000000,
                                           x, y, w, h, None, None, hinst, None)
        self.x, self.y, self.w, self.h = x, y, w, h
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

    def keep_on_top(self):
        user32.SetWindowPos(self.hwnd, wintypes.HWND(-1), 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010)

    def close(self):
        user32.DestroyWindow(self.hwnd)


def work_area():
    r = wintypes.RECT()
    user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(r), 0)
    return r


class Pill:
    """Same calls as the old status band: show(kind, word, hide_after_ms) and hide()."""

    KINDS = {"starting": "starting", "watching": "listen", "noface": "warn", "reading": "think",
             "pasted": "done", "quiet": "note"}

    def __init__(self, root, camera=None, scale=1.0, fps=40):
        self.root, self.camera, self.S = root, camera, scale
        self.r = Renderer(scale)
        work = work_area()
        self.x = work.left + (work.right - work.left - self.r.W) // 2
        self.y = work.bottom - self.r.H - int(4 * scale)
        self.win = LayeredWindow(self.x, self.y, self.r.W, self.r.H)
        self.motion = animations_on()
        self.dt_ms = int(1000 / fps)
        now = time.perf_counter()
        self.state, self.word, self.live = "idle", "", False
        iw, ih = SIZES["idle"]
        self.tw, self.th = Tween(iw), Tween(ih)
        self.alpha, self.content = Tween(1.0), Tween(0.0)
        self.level, self.t_last, self.t_done = 0.0, now, now
        self._job = self._hide_job = None
        self.level_fn = None  # optional: () -> 0..1 for the waveform (voice or lips)
        self.scale = scale
        self.h = self.r.H
        self._frame()
        self.root.after(2000, self._top)

    # -- API ---------------------------------------------------------------------------------
    def top(self):
        """Screen y just above the capsule's open size (for the camera view to sit on)."""
        x0, y0, x1, y1 = self.r.box(*SIZES["listen"])
        return self.y + int(y0)

    def show(self, kind, word="", hide_after_ms=None):
        state = self.KINDS.get(kind, "note")
        if state in ("listen", "think", "starting"):
            word = ""  # the animation says it; "Thinking" is drawn by the renderer
        self._set(state, word, live=(kind == "watching"))
        if self._hide_job:
            self.root.after_cancel(self._hide_job)
            self._hide_job = None
        if hide_after_ms:
            self._hide_job = self.root.after(hide_after_ms, self.hide)

    def hide(self):
        self._hide_job = None
        self._set("idle", "")

    def close(self):
        self.win.close()

    # -- internals ---------------------------------------------------------------------------
    def _set(self, state, word, live=False):
        if (state, word, live) == (self.state, self.word, self.live):
            return
        now = time.perf_counter()
        prev = self.state
        self.state, self.word, self.live = state, word, live
        w, h = SIZES[state]
        grow = state != "idle"
        dur = (0.46 if grow else 0.32) if self.motion else 0.0
        self.tw.to(w, dur, now)
        self.th.to(h, dur, now)
        if grow:
            if prev == "idle":
                self.content.a = 0.0
                self.content.to(1.0, 0.26 if self.motion else 0.0, now, delay=0.14 if self.motion else 0.0)
            else:
                self.content.b = 1.0
        else:
            self.content.to(0.0, 0.12 if self.motion else 0.0, now)
        if state == "done":
            self.t_done = now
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
        t = now if self.motion else 0.0
        done_p = min(1.0, (now - self.t_done) / 0.28) if self.motion else 1.0
        img = self.r.render(self.state, self.tw.value(now), self.th.value(now), self.alpha.value(now),
                            self.content.value(now), t, self.level, self.word, done_p, self.live)
        self.win.update(img)
        settled = all(x.done(now) for x in (self.tw, self.th, self.content))
        still = self.state == "idle" or (not self.motion and self.state != "listen")
        if not (settled and still):
            self._job = self.root.after(self.dt_ms, self._frame)

    def _top(self):
        try:
            self.win.keep_on_top()
        finally:
            self.root.after(2000, self._top)
