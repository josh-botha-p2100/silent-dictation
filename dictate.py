"""Silent Dictation: mouth words, they get typed. Local only.

Hold Ctrl+Alt and mouth (no sound needed), let go: it reads your lips and pastes the text
where your cursor is. Tap Ctrl+Alt for hands-free, press again to finish. Esc cancels.
Ctrl+C in this window quits.
"""
import ctypes
import json
import os
import queue
import sys
import threading
import time
import traceback

import numpy as np
import warnings
from concurrent.futures import ThreadPoolExecutor

warnings.filterwarnings("ignore")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass

import tkinter as tk  # noqa: E402

from sd import paste, runstate  # noqa: E402
from sd.camera import Camera  # noqa: E402
from sd.cleanup import Cleaner  # noqa: E402
from sd.config import ROOT, load  # noqa: E402
from sd.engine import FaceFinder, LipReader  # noqa: E402
from sd.hotkey import ChordHotkey  # noqa: E402
from sd.pill import Pill  # noqa: E402
from sd.mic import Mic  # noqa: E402
from sd.voice import Whisper, analyse, lip_sync  # noqa: E402
from sd.preview import Preview  # noqa: E402
from sd.tracking import Mesh  # noqa: E402

HISTORY = os.path.join(ROOT, "history.jsonl")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class App:
    def __init__(self):
        self.cfg = load()
        log("Loading the lip-reading model (about 10 s)...")
        t0 = time.perf_counter()
        self.reader = LipReader(
            self.cfg["model_config"], beam_size=self.cfg["beam_size"],
            nbest=self.cfg["nbest"], threads=self.cfg["threads"],
            int8=self.cfg["int8"], use_lm=self.cfg["use_lm"],
        )
        self.finder = FaceFinder()
        self.cleaner = Cleaner(self.cfg)
        log(f"Model ready in {time.perf_counter() - t0:.1f} s. Clean-up: {self.cleaner.mode}.")
        if self.cleaner.mode in ("claude", "ollama"):
            t1 = time.perf_counter()
            self.cleaner.warm()  # get it ready now, not in the middle of the first dictation
            what = "Claude Haiku connected" if self.cleaner.mode == "claude" else "Local AI loaded (stays loaded)"
            log(f"{what} in {time.perf_counter() - t1:.1f} s.")
        # Voice: the mic records alongside the camera; Whisper turns speech into text.
        self.mic, self.whisper = None, None
        if self.cfg["use_mic"]:
            self.whisper = Whisper(threads=self.cfg["threads"])
            if self.whisper.available():
                t1 = time.perf_counter()
                self.whisper.load()
                self.mic = Mic()
                log(f"Voice ready (Whisper small.en) in {time.perf_counter() - t1:.1f} s.")
            else:
                log("Voice off: Whisper model not found in models/whisper-small.en.")
                self.whisper = None
        self.camera = Camera(
            self.finder, self.cfg["camera_index"], self.cfg["camera_width"], self.cfg["camera_height"],
            self.cfg["keep_camera_warm_s"], self.cfg["max_seconds"],
            mesh=Mesh(),  # lip tracking for the waveform and the live view
        )
        self.events = queue.Queue()
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.recording = False
        self.session = 0
        self.last_text = ""
        self.root = tk.Tk()
        self.root.withdraw()  # no main window: the capsule and live view are their own windows
        self.overlay = Pill(self.root, self.camera, self.root.winfo_fpixels("1i") / 96.0)
        # The waveform follows your voice when you speak and your lips when you only mouth.
        self.overlay.level_fn = lambda: max(self.camera.mouth or 0.0, self.mic.level if self.mic else 0.0)
        self.preview = (Preview(self.root, self.overlay, self.camera, self.cfg["turn_warn"])
                        if self.cfg["show_camera"] else None)
        self.watch_word = "Watching"
        self.hotkey = ChordHotkey(
            self.cfg["hotkey"],
            on_start=lambda: self.events.put(("start",)),
            on_lock=lambda: self.events.put(("lock",)),
            on_stop=lambda: self.events.put(("stop",)),
            on_cancel=lambda reason: self.events.put(("cancel", reason)),
            tap_ms=self.cfg["tap_ms"],
            double_ms=self.cfg["double_tap_ms"],
        )

    # ---- main thread ------------------------------------------------------------------
    def run(self):
        self.hotkey.start()
        keys = "+".join(k.capitalize() for k in self.cfg["hotkey"])
        log(f"Ready. Hold {keys} and speak or mouth, let go to paste. "
            f"Or double-tap {keys} to lock on, double-tap again to paste. Esc cancels.")
        runstate.write_json("dictate", {"pid": os.getpid(), "ready": time.time()})
        self.root.after(15, self.pump)
        self.root.after(200, self.tick)
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            pass
        self.cleaner.unload()  # give the LLM's 3 GB back

    def pump(self):
        try:
            while True:
                ev = self.events.get_nowait()
                getattr(self, "on_" + ev[0])(*ev[1:])
        except queue.Empty:
            pass
        self.root.after(15, self.pump)

    def tick(self):
        if runstate.stop_requested("dictate"):  # the home window asked us to turn off
            log("Turned off from the home window.")
            self.root.destroy()
            return
        # Live state while watching: "No face" if the camera cannot see you.
        if self.recording:
            seen = self.camera.face_seen_recently()
            if seen is None:
                pass
            elif not seen:
                self.overlay.show("noface", "No face")
            elif abs(self.camera.head_turn_recently()) > self.cfg["turn_warn"]:
                self.overlay.show("noface", "Face the camera")
            else:
                self.overlay.show("watching", self.watch_word)
            if self.camera.seconds_recorded() >= self.cfg["max_seconds"]:
                self.hotkey.reset()
                self.on_stop()
        self.root.after(200, self.tick)

    def on_start(self):
        self.session += 1
        self.recording = True
        self.watch_word = "Watching"
        self.overlay.show("starting", "Starting")
        self.camera.start()
        if self.mic:
            self.mic.start()
        if self.preview:
            self.preview.start()
        # Wake both models while you mouth, so they are in memory when you let go.
        self.worker.submit(self.wake)
        sid = self.session

        def wait_live():
            t0 = time.perf_counter()
            if self.camera.wait_first_frame(5):
                self.events.put(("live", sid, int((time.perf_counter() - t0) * 1000)))

        threading.Thread(target=wait_live, daemon=True).start()

    def on_live(self, sid, ms):
        if sid == self.session and self.recording:
            self.overlay.show("watching", self.watch_word)
            if ms > 150:
                log(f"camera live after {ms} ms (opened in {self.camera.open_ms} ms)")

    def on_lock(self):
        if self.recording:
            self.watch_word = "Locked on"
            self.overlay.show("watching", self.watch_word)

    def on_cancel(self, reason="esc"):
        if not self.recording:
            return
        self.recording = False
        self.camera.stop()
        if self.mic:
            self.mic.stop()
        if self.preview:
            self.preview.stop()
        if reason == "esc":
            self.overlay.show("quiet", "Cancelled", 900)
        else:
            self.overlay.hide()  # a stray tap or a shortcut: say nothing

    def on_stop(self):
        if not self.recording:
            return
        self.recording = False
        t_up = time.perf_counter()
        frames, kps, stamps = self.camera.stop()
        audio = self.mic.stop() if self.mic else None
        sound = (audio, self.mic.t0, getattr(self.camera, "last_mouth_track", [])) if self.mic else None
        if self.preview:
            self.preview.stop()
        secs = stamps[-1] - stamps[0] if len(stamps) > 1 else 0
        if audio is not None:
            secs = max(secs, audio.size / 16000)
        if secs < self.cfg["min_seconds"]:
            self.overlay.show("quiet", "Too short", 1200)
            return
        self.overlay.show("reading", "Reading")
        self.worker.submit(self.process, frames, kps, stamps, secs, t_up, sound)

    def on_done(self, text, info):
        if text:
            paste.insert(text, self.cfg["paste_mode"], self.cfg["restore_clipboard"])
            info["keyup_to_paste_ms"] = int((time.perf_counter() - info.pop("_t_up")) * 1000)
            self.overlay.show("pasted", "Pasted", 1200)
            self.last_text = (self.last_text + " " + text)[-400:]
        else:
            info.pop("_t_up", None)
            word = "No face" if info.get("error") == "no face" else "Nothing read"
            self.overlay.show("noface" if word == "No face" else "quiet", word, 1600)
        log(json.dumps({k: v for k, v in info.items() if k != "guesses"}))
        if info.get("guesses"):
            log("  model guesses: " + " | ".join(info["guesses"][:3]))
        if self.cfg["save_history"]:
            with open(HISTORY, "a", encoding="utf-8") as f:
                f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), **info}) + "\n")

    # ---- worker thread ----------------------------------------------------------------
    def wake(self):
        """Runs on the same worker as reading, so it never competes with a real read."""
        try:
            self.wake_stats = {}
            if self.whisper:
                t = time.perf_counter()
                self.whisper.transcribe(np.zeros(4800, np.float32))  # pull it back into memory
                self.wake_stats["voice_wake_ms"] = int((time.perf_counter() - t) * 1000)
            self.wake_stats["lip_wake_ms"] = self.reader.touch()
            ai = self.cleaner.prime()
            if ai:
                self.wake_stats["ai_wake_ms"] = ai.get("total_ms")
        except Exception as e:
            self.wake_stats = {"wake_error": str(e)}

    def route(self, sound, info):
        """Voice, voice + lips, or lips. Returns (mode, what the mic heard)."""
        if not sound:
            return "lips", ""
        audio, t_mic, track = sound
        if audio is None or audio.size == 0:
            return "lips", ""
        an = analyse(audio)
        sync = lip_sync(track, audio, t_mic)
        info["audio"], info["lip_sync"] = an, sync
        if an["peak"] < 0.012:
            return "lips", ""  # silent: you only mouthed
        heard, ws = self.whisper.transcribe(audio, self.cfg["words"])
        info.update(ws)
        info["heard"] = heard
        ns = ws["no_speech"] if ws["no_speech"] is not None else 1.0
        lp = ws["avg_logprob"] if ws["avg_logprob"] is not None else -9.0
        if not heard or ns >= 0.6:
            return "lips", ""
        if sync is not None and sync < 0.1:
            return "lips", ""  # the sound does not move with your lips: someone else talking
        clean = ns < 0.3 and lp > -0.45 and an["snr_db"] >= 12
        return ("voice" if clean else "voice+lips"), heard

    def process(self, frames, kps, stamps, secs, t_up, sound=None):
        info = {"seconds": round(secs, 2), "_t_up": t_up, **getattr(self, "wake_stats", {})}
        self.wake_stats = {}
        info["waited_for_wake_ms"] = int((time.perf_counter() - t_up) * 1000)
        try:
            mode, heard = self.route(sound, info)
            info["mode"] = mode
            t0 = time.perf_counter()
            if mode == "voice":
                text = self.cleaner.polish(heard)
            else:
                guesses, stats = self.reader.read(frames, kps, stamps)
                info.update(stats)
                info["guesses"] = [g for g, _ in guesses]
                t0 = time.perf_counter()
                if mode == "voice+lips":
                    text = self.cleaner.fuse(heard, info["guesses"], self.last_text)
                else:
                    text = self.cleaner(info["guesses"], self.last_text)
            info["cleanup"] = self.cleaner.mode
            info["cleanup_ms"] = int((time.perf_counter() - t0) * 1000)
            if self.cleaner.last_stats:
                info["ai"] = self.cleaner.last_stats
            info["text"] = text
        except Exception as e:
            traceback.print_exc()
            info["error"] = str(e)
            text = ""
        self.events.put(("done", text, info))


if __name__ == "__main__":
    os.chdir(ROOT)
    if not runstate.claim("dictate"):
        log("Silent Dictation is already running.")
        sys.exit(0)
    try:
        App().run()
    except KeyboardInterrupt:
        pass
    runstate.release("dictate")
    os._exit(0)
