"""Liquid glass for the capsule and its panel, drawn with numpy over what is really behind it.

The window is excluded from screen capture (SetWindowDisplayAffinity, WDA_EXCLUDEFROMCAPTURE),
so a GDI grab of its own rectangle returns the desktop underneath. That backdrop is blurred,
saturated, bent at the rim like a lens, tinted, and lit with an inner rim and a top specular
edge. The tint follows the backdrop: light glass with ink content over light apps, dark glass
with white content over dark ones, eased so it never flickers.

Trade-off: a window excluded from capture is also left out of screen recordings and screen
shares. Config "pill_glass": false keeps the capsule recordable (frosted tint, no backdrop).
"""
import ctypes
import math
from ctypes import wintypes

import cv2
import numpy as np

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
try:
    shcore = ctypes.windll.shcore
except OSError:  # very old Windows
    shcore = None

WDA_EXCLUDEFROMCAPTURE = 0x11
user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
user32.GetForegroundWindow.restype = wintypes.HWND
user32.MonitorFromWindow.restype = wintypes.HANDLE
user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
user32.MonitorFromPoint.restype = wintypes.HANDLE
user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
user32.GetDC.restype = wintypes.HDC
user32.GetDC.argtypes = [wintypes.HWND]
user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateDIBSection.restype = wintypes.HBITMAP
gdi32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p),
                                   wintypes.HANDLE, wintypes.DWORD]
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
gdi32.SelectObject.restype = wintypes.HGDIOBJ
gdi32.BitBlt.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                         wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD]
gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
gdi32.DeleteDC.argtypes = [wintypes.HDC]

INK = np.array([21, 23, 26], np.float32)  # content colour on light glass
WHITE = np.array([255, 255, 255], np.float32)


def exclude_from_capture(hwnd):
    """True if Windows will leave this window out of captures (Windows 10 2004 and later)."""
    try:
        return bool(user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))
    except Exception:
        return False


class MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD)]


def _monitor_of(hwnd_skip=()):
    """The monitor you are working on: the one holding the foreground window, else the cursor."""
    fg = user32.GetForegroundWindow()
    if fg and fg not in hwnd_skip:
        return user32.MonitorFromWindow(fg, 2)  # MONITOR_DEFAULTTONEAREST
    pt = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return user32.MonitorFromPoint(pt, 2)


def active_monitor(hwnd_skip=()):
    """(work area as (left, top, right, bottom), scale) of the monitor in use, or None."""
    hmon = _monitor_of(hwnd_skip)
    if not hmon:
        return None
    mi = MONITORINFO()
    mi.cbSize = ctypes.sizeof(MONITORINFO)
    if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
        return None
    scale = 1.0
    if shcore is not None:
        dx, dy = ctypes.c_uint(96), ctypes.c_uint(96)
        try:
            if shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dx), ctypes.byref(dy)) == 0:
                scale = dx.value / 96.0
        except Exception:
            pass
    r = mi.rcWork
    return (r.left, r.top, r.right, r.bottom), scale


class Grabber:
    """Copies one screen rectangle into numpy. Keeps its DCs and bitmap between grabs."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.screen_dc = user32.GetDC(None)
        self.mem_dc = gdi32.CreateCompatibleDC(self.screen_dc)

        class BMIH(ctypes.Structure):
            _fields_ = [("biSize", wintypes.DWORD), ("biWidth", ctypes.c_long), ("biHeight", ctypes.c_long),
                        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD),
                        ("biCompression", wintypes.DWORD), ("rest", wintypes.DWORD * 5)]

        bmi = BMIH(ctypes.sizeof(BMIH), w, -h, 1, 32, 0)
        self.bits = ctypes.c_void_p()
        self.hbmp = gdi32.CreateDIBSection(self.mem_dc, ctypes.byref(bmi), 0, ctypes.byref(self.bits), None, 0)
        self.old = gdi32.SelectObject(self.mem_dc, self.hbmp)

    def grab(self, x, y):
        """RGB uint8 (h, w, 3) of the screen at (x, y); None if the copy failed."""
        if not gdi32.BitBlt(self.mem_dc, 0, 0, self.w, self.h, self.screen_dc, x, y, 0x00CC0000):
            return None
        buf = (ctypes.c_uint8 * (self.w * self.h * 4)).from_address(self.bits.value)
        a = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 4)
        return a[..., 2::-1].copy()  # BGRA -> RGB

    def close(self):
        gdi32.SelectObject(self.mem_dc, self.old)
        gdi32.DeleteObject(self.hbmp)
        gdi32.DeleteDC(self.mem_dc)
        user32.ReleaseDC(None, self.screen_dc)


def frost(rgb, scale, sigma=10.0, saturate=1.45):
    """The backdrop as glass sees it: blurred and a little more colourful (blur alone goes grey)."""
    # Blur at a quarter of the size and scale back up: the same look for a tenth of the time.
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), max(1.0, sigma * scale / 4))
    b = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    lum = b @ np.array([0.299, 0.587, 0.114], np.float32)
    return np.clip(lum[..., None] + (b - lum[..., None]) * saturate, 0, 255)


def luminance(frosted, mask):
    """Mean luminance 0..1 of the backdrop under the glass."""
    w = mask.sum()
    if w <= 0:
        return 0.5
    lum = frosted @ np.array([0.299, 0.587, 0.114], np.float32)
    return float((lum * mask).sum() / w / 255.0)


def rounded_field(shape, box, radius):
    """Signed distance inside a rounded rectangle (px, positive inside) and the unit vector
    pointing out through the nearest edge, for every pixel of a canvas of `shape`."""
    h, w = shape
    x0, y0, x1, y1 = box
    r = min(radius, (x1 - x0) / 2, (y1 - y0) / 2)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    xs += 0.5
    ys += 0.5
    # nearest point on the inner rectangle (the box shrunk by the radius)
    cx = np.clip(xs, x0 + r, x1 - r)
    cy = np.clip(ys, y0 + r, y1 - r)
    vx, vy = xs - cx, ys - cy
    dist = np.sqrt(vx * vx + vy * vy)
    inside_core = dist < 1e-3
    # In the flat middle the nearest edge is straight up/down or left/right.
    ex = np.minimum(xs - x0, x1 - xs)
    ey = np.minimum(ys - y0, y1 - ys)
    flat_d = np.minimum(ex, ey)
    fnx = np.where(ex < ey, np.where(xs - x0 < x1 - xs, -1.0, 1.0), 0.0).astype(np.float32)
    fny = np.where(ex < ey, 0.0, np.where(ys - y0 < y1 - ys, -1.0, 1.0)).astype(np.float32)
    safe = np.maximum(dist, 1e-3)
    d = np.where(inside_core, flat_d, r - dist).astype(np.float32)
    nx = np.where(inside_core, fnx, vx / safe).astype(np.float32)
    ny = np.where(inside_core, fny, vy / safe).astype(np.float32)
    return d, nx, ny


def _box_sdf(xs, ys, box, radius):
    """Signed distance to a rounded rectangle, negative inside (exact)."""
    x0, y0, x1, y1 = box
    hx, hy = (x1 - x0) / 2, (y1 - y0) / 2
    r = min(radius, hx, hy)
    qx = np.abs(xs - (x0 + x1) / 2) - (hx - r)
    qy = np.abs(ys - (y0 + y1) / 2) - (hy - r)
    return (np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2)
            + np.minimum(np.maximum(qx, qy), 0) - r)


def shape_field(shape, parts, k):
    """Like rounded_field, for several rounded boxes melted together: parts within about k px
    of each other join through a smooth neck (a polynomial smooth union), so a bubble pulled
    out of the capsule stretches a bridge of glass that thins and snaps.
    parts: [(box, radius)]. Returns (distance inside, normal x, normal y)."""
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    xs += 0.5
    ys += 0.5
    sdf = None
    for box, radius in parts:
        b = _box_sdf(xs, ys, box, radius)
        if sdf is None:
            sdf = b
        else:
            t = np.clip(0.5 + 0.5 * (b - sdf) / k, 0, 1)
            sdf = b * (1 - t) + sdf * t - k * t * (1 - t)
    gy, gx = np.gradient(sdf)
    n = np.maximum(np.sqrt(gx * gx + gy * gy), 1e-6)
    return (-sdf).astype(np.float32), (gx / n).astype(np.float32), (gy / n).astype(np.float32)


class Lens:
    """Per-geometry pieces of the glass, cached while the capsule keeps one size."""

    def __init__(self, shape, box, radius, scale, offset=(0, 0), field=None):
        """shape and box are in the region's own coordinates; offset is the region's top-left
        on the canvas, so the lens maps sample the canvas-sized backdrop. field: a ready
        (distance inside, nx, ny) from shape_field, in place of box and radius."""
        d, nx, ny = field if field is not None else rounded_field(shape, box, radius)
        S = scale
        self.d = d
        band = 9.0 * S  # how far in from the rim the lens bends the backdrop
        t = np.clip(1 - d / band, 0, 1) * (d > -1)
        bend = (t * t) * 7.0 * S
        h, w = shape
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        # Sample from just outside the rim: the edge of the glass gathers what is beyond it.
        self.map_x = xs + nx * bend + offset[0]
        self.map_y = ys + ny * bend + offset[1]
        self.rim = np.exp(-np.maximum(d, 0) / (1.6 * S)) * (d > -0.5)  # bright inner rim
        top = np.clip(-ny, 0, 1)  # 1 on the top edge, 0 on the bottom
        self.spec = self.rim * top ** 2  # specular light along the top edge
        self.shade = np.exp(-np.maximum(d, 0) / (5.0 * S)) * np.clip(ny, 0, 1) * (d > -0.5)  # under-lip


def compose(frosted, mask, lens, tone, alpha, strength=1.0, opaque=0.0, region=(slice(None), slice(None)),
            veil_k=1.0):
    """RGBA float32, straight alpha, of the glass body over `region` (a (rows, cols) slice of the
    canvas; mask must already be cut to it).
    frosted: blurred backdrop (canvas-sized) or None for the no-capture tint.
    tone: 0 dark glass .. 1 light glass. opaque: extra tint for overlays (0..1).
    veil_k: under 1 thins the tint so more of what is behind shows through."""
    h, w = mask.shape
    rim, spec, shade = lens.rim[region], lens.spec[region], lens.shade[region]
    if frosted is not None:
        bent = cv2.remap(frosted, lens.map_x[region], lens.map_y[region], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)
    else:
        bent = np.full((h, w, 3), 236.0 * tone + 30.0 * (1 - tone), np.float32)
    # Tint: a veil in the glass colour, stronger for overlays.
    light_veil, dark_veil = 0.62 + 0.30 * opaque, 0.72 + 0.22 * opaque  # solid enough to read on anything
    veil = (light_veil * tone + dark_veil * (1 - tone)) * min(1.0, max(0.0, veil_k))
    colour = np.array([250, 251, 253], np.float32) * tone + np.array([20, 21, 26], np.float32) * (1 - tone)
    body = bent * (1 - veil) + colour * veil
    # Light: inner rim and top specular; a faint shade along the bottom inside edge.
    rim_k = (0.55 * tone + 0.22 * (1 - tone)) * strength
    spec_k = (0.75 * tone + 0.40 * (1 - tone)) * strength
    body += (255 - body) * (rim[..., None] * rim_k + spec[..., None] * spec_k).clip(0, 1)
    body *= 1 - shade[..., None] * (0.06 * tone + 0.12 * (1 - tone)) * strength
    out = np.empty((h, w, 4), np.float32)
    out[..., :3] = np.clip(body, 0, 255)
    out[..., 3] = mask * 255 * alpha
    return out


def content_colour(tone):
    """Text, bars and icons: ink on light glass, white on dark."""
    return tuple(int(round(v)) for v in INK * tone + WHITE * (1 - tone))


def ease_tone(tone, target, dt, rate=6.0):
    return tone + (target - tone) * (1 - math.exp(-dt * rate))
