"""Which parts are running (dictation, recording, teaching), shared between the home window
and the programs it starts. Each program writes its PID to .run/<name>.pid; a stop request is
a .run/<name>.stop file the program notices and exits on."""
import atexit
import ctypes
import json
import os
from ctypes import wintypes

from .config import ROOT

RUN = os.path.join(ROOT, ".run")
k32 = ctypes.windll.kernel32
k32.OpenProcess.restype = wintypes.HANDLE
k32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                           ctypes.POINTER(wintypes.DWORD)]


def _path(name, ext):
    return os.path.join(RUN, f"{name}.{ext}")


def alive(pid):
    """True if `pid` is a running python process (guards against reused PIDs)."""
    h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    try:
        code = wintypes.DWORD()
        if not k32.GetExitCodeProcess(h, ctypes.byref(code)) or code.value != 259:
            return False
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(1024)
        if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return "python" in os.path.basename(buf.value).lower()
        return True
    finally:
        k32.CloseHandle(h)


def running(name):
    """PID of the running program, or None."""
    try:
        with open(_path(name, "pid"), encoding="utf-8") as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        return None
    return pid if alive(pid) else None


def claim(name):
    """Register this process as `name`. Returns False if another copy is already running."""
    os.makedirs(RUN, exist_ok=True)
    if running(name) not in (None, os.getpid()):
        return False
    with open(_path(name, "pid"), "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    try:
        os.remove(_path(name, "stop"))
    except OSError:
        pass
    atexit.register(release, name)
    return True


def release(name):
    try:
        with open(_path(name, "pid"), encoding="utf-8") as f:
            if int(f.read().strip()) != os.getpid():
                return
        os.remove(_path(name, "pid"))
    except (OSError, ValueError):
        pass


def request_stop(name):
    os.makedirs(RUN, exist_ok=True)
    open(_path(name, "stop"), "w").close()


def stop_requested(name):
    return os.path.exists(_path(name, "stop"))


def write_json(name, data):
    os.makedirs(RUN, exist_ok=True)
    tmp = _path(name, "json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, _path(name, "json"))


def read_json(name):
    try:
        with open(_path(name, "json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None
