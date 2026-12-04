"""Put text where the cursor is: clipboard + Ctrl+V (fast, like Wispr Flow),
then put the old clipboard text back. Or type it key by key."""
import ctypes
import time
from ctypes import wintypes

from pynput import keyboard

user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32
CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002

user32.OpenClipboard.argtypes = [wintypes.HWND]
user32.GetClipboardData.restype = ctypes.c_void_p
user32.SetClipboardData.argtypes = [wintypes.UINT, ctypes.c_void_p]
user32.SetClipboardData.restype = ctypes.c_void_p
kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
kernel32.GlobalAlloc.restype = ctypes.c_void_p
kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
kernel32.GlobalLock.restype = ctypes.c_void_p
kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
user32.GetAsyncKeyState.restype = ctypes.c_short

_kbd = keyboard.Controller()


def _open():
    for _ in range(20):
        if user32.OpenClipboard(None):
            return True
        time.sleep(0.02)
    return False


def get_text():
    if not _open():
        return None
    try:
        h = user32.GetClipboardData(CF_UNICODETEXT)
        if not h:
            return None
        p = kernel32.GlobalLock(h)
        try:
            return ctypes.wstring_at(p) if p else None
        finally:
            kernel32.GlobalUnlock(h)
    finally:
        user32.CloseClipboard()


def set_text(text):
    data = (text + "\0").encode("utf-16-le")
    if not _open():
        return False
    try:
        user32.EmptyClipboard()
        h = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
        p = kernel32.GlobalLock(h)
        ctypes.memmove(p, data, len(data))
        kernel32.GlobalUnlock(h)
        return bool(user32.SetClipboardData(CF_UNICODETEXT, h))
    finally:
        user32.CloseClipboard()


def wait_modifiers_up(timeout=2.0):
    """Do not paste while Ctrl/Alt/Win/Shift are still down, or Ctrl+V becomes a shortcut."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if not any(user32.GetAsyncKeyState(vk) & 0x8000 for vk in (0x10, 0x11, 0x12, 0x5B, 0x5C)):
            return
        time.sleep(0.02)


def insert(text, mode="paste", restore=True):
    wait_modifiers_up()
    if mode == "type":
        _kbd.type(text)
        return
    old = get_text() if restore else None
    set_text(text)
    with _kbd.pressed(keyboard.Key.ctrl):
        _kbd.press("v")
        _kbd.release("v")
    if restore and old is not None:
        time.sleep(0.3)  # let the app read the clipboard first
        set_text(old)
