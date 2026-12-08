"""Silent Dictation: speak or mouth words, then paste the supported transcript.

Hold Ctrl+Alt and mouth (no sound needed), let go: it reads your lips and pastes the text
where your cursor is. Double-tap Ctrl+Alt for hands-free, double-tap again to finish.
Esc also cancels a result while it is being decoded.
Ctrl+Alt+F fixes the last lip-read take: type what you said, and it is kept to teach the model.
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
from collections import deque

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
from sd.fixlast import FixBox, GlobalHotkey, count_fixes, save_fix  # noqa: E402
from sd.config import ROOT, load, save_key  # noqa: E402
from sd.engine import FaceFinder, LipReader  # noqa: E402
from sd.hotkey import ChordHotkey  # noqa: E402
from sd.pill import Pill  # noqa: E402
from sd.stream import Streamer  # noqa: E402
from sd.mic import Mic  # noqa: E402
from sd.voice import Whisper, analyse, boost, lip_sync  # noqa: E402
from sd.routing import choose_route  # noqa: E402
from sd.preview import Preview  # noqa: E402
from sd.tracking import Mesh  # noqa: E402

HISTORY = os.path.join(ROOT, "history.jsonl")
RECENT_N = 30  # dictations kept for the notepad's Recent list
# Takes with less of their time loud than this start lip reading beside Whisper. Spoken takes
# measured 0.42 to 0.46 on 7 Dec, mouthed or whispered ones 0.04 to 0.23.
EARLY_LIPS_BELOW = 0.35


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class App:
    def __init__(self):
        self.cfg = load()
        self.input_mode = self.cfg.get("input_mode", "auto")
        if self.input_mode not in ("auto", "voice", "silent"):
            raise ValueError("input_mode must be auto, voice, or silent")
        log("Loading lip reading, voice and clean-up together...")
        t0 = time.perf_counter()
        self.cleaner = Cleaner(self.cfg)
        # The clean-up connects in the background. On a cold start it was the slowest part
        # (59 s on 7 Dec, nearly all reading the anthropic library from disk) and nothing
        # needs it before the first paste, which waits for it if it is not done yet.
        threading.Thread(target=self.warm_cleanup, daemon=True, name="cleanup-warm").start()
        # Voice loads alongside the lip model: on a cold start both mostly wait on the disk.
        self.mic, self.whisper = None, None
        if self.cfg["use_mic"] and self.input_mode != "silent":
            self.whisper = Whisper(threads=self.cfg["threads"])
            if not self.whisper.available():
                log("Voice off: Whisper model not found in models/whisper-small.en.")
                self.whisper = None
        with ThreadPoolExecutor(max_workers=1) as loader:
            voice = loader.submit(self._load_voice) if self.whisper else None
            self._load_lips()
            log(f"Lip reading ready in {time.perf_counter() - t0:.1f} s.")
            if voice is not None:
                secs = voice.result()  # a load error is raised here
                self.mic = Mic(voice_rms=self.cfg["voice_rms"], confirm_s=self.cfg["voice_confirm_s"])
                log(f"Voice ready (Whisper small.en) in {secs:.1f} s.")
        self.camera = Camera(
            self.finder, self.cfg["camera_index"], self.cfg["camera_width"], self.cfg["camera_height"],
            self.cfg["keep_camera_warm_s"], self.cfg["max_seconds"],
            mesh=Mesh(),  # lip tracking for the waveform and the live view
        )
        self.events = queue.Queue()
        self.worker = ThreadPoolExecutor(max_workers=1)
        # Lip reading for a take that does not sound like talking starts beside Whisper
        # instead of after it (silent takes pasted in 5 to 8 s on 7 Dec, Whisper 2.5 to 5 s of it).
        self.side = ThreadPoolExecutor(max_workers=1)
        # Long talking takes: Whisper works through the pieces while you are still talking.
        self.stream_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stream")
        self.streamer = None
        self.take_source = None  # "voice" once the mic hears you talking, else None (camera watching)
        self.preview_on = False
        self.recording = False
        self.busy = False
        self.closing = False
        self.session = 0
        self.last_text = ""
        self.last_take = None  # the latest finished take, for "fix last"
        self.recent = deque(self.load_recent(RECENT_N), maxlen=RECENT_N)  # (text, unix time), newest first
        self.fixbox = None
        self.root = tk.Tk()
        self.root.withdraw()  # no main window: the capsule and live view are their own windows
        self.overlay = Pill(self.root, self.camera, self.root.winfo_fpixels("1i") / 96.0,
                            glass_on=self.cfg.get("pill_glass", True),
                            hint="Hold " + "+".join(k.capitalize() for k in self.cfg["hotkey"]) + " to talk",
                            size=self.cfg.get("pill_size", 0.88), opacity=self.cfg.get("pill_opacity", 0.78),
                            tone_mode=self.cfg.get("pill_tone", "system"), eyes=self.cfg.get("pill_eyes", True))
        self.overlay.set_show(self.cfg.get("show_pill", "always"))
        # Ask about your work: the box beside the capsule, and other apps through ask.py.
        self.asker = self.ask_server = None
        if self.cfg.get("ask_folders"):
            self.overlay.ask_fn = self.ask_question
            threading.Thread(target=self.start_asking, daemon=True, name="ask-warm").start()
        self.ask_keys = self.cfg.get("ask_hotkey") or []
        self.askkey = (GlobalHotkey(self.ask_keys, lambda: self.events.put(("ask_open",)))
                       if self.ask_keys and self.cfg.get("ask_folders") else None)
        self.config_seen = self.config_mtime()
        # Hover the capsule: record, cancel, stop, and the recent dictations to paste again.
        self.overlay.on_action = lambda name, data=None: self.events.put(("pill", name, data))
        self.overlay.recent_fn = lambda: list(self.recent)
        # The waveform follows your voice when you speak and your lips when you only mouth.
        self.overlay.level_fn = lambda: max(self.camera.mouth or 0.0, self.mic.level if self.mic else 0.0)
        self.overlay.source_fn = self.input_source  # camera icon while mouthing, mic when it hears you
        self.preview = (Preview(self.root, self.overlay, self.camera, self.cfg["turn_warn"],
                                offset=self.cfg.get("camera_view_offset", (0, 0)),
                                on_moved=self.save_view_offset)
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
        # Fix last: correct the last lip-read take and keep it as training data.
        self.fix_keys = self.cfg.get("fix_hotkey", ["ctrl", "alt", "f"])
        self.fixkey = GlobalHotkey(self.fix_keys, lambda: self.events.put(("fix",))) if self.fix_keys else None

    def _load_lips(self):
        self.reader = LipReader(
            self.cfg["model_config"], beam_size=self.cfg["beam_size"],
            nbest=self.cfg["nbest"], threads=self.cfg["threads"],
            int8=self.cfg["int8"], use_lm=self.cfg["use_lm"],
            fast_after_s=self.cfg.get("fast_decode_after_s", 4),
            length_bonus=self.cfg.get("length_bonus", 0.5),
        )
        self.finder = FaceFinder()

    def _load_voice(self):
        t = time.perf_counter()
        self.whisper.load()
        return time.perf_counter() - t

    def warm_cleanup(self):
        """Background: connect Claude (or load the local AI) so the first paste is not slow."""
        mode = self.cleaner.mode
        if mode not in ("claude", "ollama"):
            log(f"Clean-up: {mode}.")
            return
        t = time.perf_counter()
        self.cleaner.warm()
        secs = time.perf_counter() - t
        if mode == "claude":
            s = getattr(self.cleaner.claude, "connect_stats", None) or {}
            if "import_ms" not in s:  # warm() caught an error; the first paste tries again
                log("Claude Haiku not reachable yet. The first dictation will try again.")
                return
            log(f"Claude Haiku connected in {secs:.1f} s "
                f"(library {s['import_ms'] / 1000:.1f} s, network {s['net_ms'] / 1000:.1f} s).")
        else:
            log(f"Local AI loaded (stays loaded) in {secs:.1f} s.")

    def input_source(self):
        """What the capsule's icon shows: "voice" when the mic hears speech-level sound,
        else "lips". Only a display hint; routing still decides from the transcript."""
        if self.input_mode == "voice" or getattr(self, "take_source", None) == "voice":
            return "voice"
        if self.input_mode == "silent" or not self.mic:
            return "lips"
        return "voice" if self.mic.level >= 0.4 else "lips"

    # ---- main thread ------------------------------------------------------------------
    def run(self):
        self.hotkey.start()
        keys = "+".join(k.capitalize() for k in self.cfg["hotkey"])
        log(f"Ready. Hold {keys} and speak or mouth, let go to paste. "
            f"Or double-tap {keys} to lock on, double-tap again to paste. Esc cancels.")
        if getattr(self, "askkey", None):
            keys_ask = "+".join(k.capitalize() for k in self.ask_keys)
            log(f"{keys_ask} opens Ask." if self.askkey.start() else f"{keys_ask} is taken by another app.")
        if self.fixkey:
            fix = "+".join(k.capitalize() for k in self.fix_keys)
            if self.fixkey.start():
                log(f"{fix} fixes the last lip-read take and keeps it to teach from.")
            else:
                log(f"{fix} is taken by another app, so fixing the last take is off.")
        runstate.write_json("dictate", {"pid": os.getpid(), "ready": time.time()})
        self.root.after(15, self.pump)
        self.root.after(200, self.tick)
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def shutdown(self):
        self.closing = True
        self.session += 1  # invalidate every outstanding result before stopping inputs
        self.recording = False
        self.hotkey.stop()
        if getattr(self, "fixkey", None):
            self.fixkey.stop()
        if getattr(self, "askkey", None):
            self.askkey.stop()
        if getattr(self, "ask_server", None):
            self.ask_server.stop()
        self.camera.stop()
        if self.mic:
            self.mic.stop()
        self.worker.shutdown(wait=False, cancel_futures=True)
        self.side.shutdown(wait=False, cancel_futures=True)
        self.stream_exec.shutdown(wait=False, cancel_futures=True)
        self.cleaner.unload()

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
        if self.recording:
            self.follow_take()
        self.tick_n = getattr(self, "tick_n", 0) + 1
        if self.tick_n % 10 == 0:
            self.reload_live_settings()
        self.root.after(200, self.tick)

    @staticmethod
    def config_mtime():
        try:
            return os.path.getmtime(os.path.join(ROOT, "config.json"))
        except OSError:
            return None

    def start_asking(self):
        """Background: read the notes, open Claude, and answer other apps (ask.py) from here."""
        try:
            from sd.ask import Asker, AskServer

            asker = Asker(self.cfg)
            self.ask_server = AskServer(asker)
            self.ask_server.start()
            self.asker = asker
            t = time.perf_counter()
            asker.warm()
            log(f"Ask ready: {len(asker.index.notes)} notes in {time.perf_counter() - t:.1f} s.")
        except Exception as e:
            log(f"Ask unavailable: {type(e).__name__}: {e}")

    def ask_question(self, question, callback):
        """From the box's Ask tab (Tk thread): answer in the background, reply on the Tk thread."""
        def run():
            if self.asker is None:
                result = {"error": "Ask is still starting. Try again in a few seconds.", "answer": "", "sources": []}
            else:
                try:
                    result = self.asker.ask(question)
                except Exception as e:
                    result = {"error": f"Asking failed ({type(e).__name__}).", "answer": "", "sources": []}
            self.events.put(("asked", callback, result))

        threading.Thread(target=run, daemon=True, name="ask").start()

    def on_asked(self, callback, result):
        callback(result)

    def on_ask_open(self):
        if not self.recording:
            self.overlay.open_ask()

    def reload_live_settings(self):
        """Every 2 s: settings that apply without a restart (the home window's pill switch)."""
        seen = self.config_mtime()
        if seen == getattr(self, "config_seen", None):
            return
        self.config_seen = seen
        try:
            fresh = load()
        except Exception as e:
            log(f"Could not read config.json: {e}")
            return
        if fresh.get("show_pill") != self.cfg.get("show_pill"):
            self.cfg["show_pill"] = fresh.get("show_pill")
            self.overlay.set_show(self.cfg["show_pill"])
            log(f"Pill: {self.cfg['show_pill']}.")

    def follow_take(self):
        """Every 200 ms while recording: talking or mouthing, live hints, pieces, limits."""
        elapsed = time.perf_counter() - self.recorded_at
        source = getattr(self, "take_source", None)
        mic = getattr(self, "mic", None)
        if source is None and self.input_mode == "auto" and mic is not None and mic.heard_at is not None:
            self.go_voice()
            source = "voice"
        if source == "voice":
            streamer = getattr(self, "streamer", None)
            if streamer is not None and mic is not None:
                streamer.poll(mic)
            limit = self.cfg.get("max_voice_seconds", self.cfg["max_seconds"])
        else:
            # Nothing heard yet: the camera keeps watching. Show its view now, not at the press,
            # so it does not flash up and vanish every time you talk.
            preview = getattr(self, "preview", None)
            if (preview and not getattr(self, "preview_on", False)
                    and elapsed >= self.cfg.get("camera_view_after_s", 0.8)):
                preview.start()
                self.preview_on = True
                if self.watch_word == "Listening":
                    self.watch_word = "Watching"
            # Live state while watching: "No face" if the camera cannot see you.
            seen = self.camera.face_seen_recently() if self.input_mode != "voice" else True
            if seen is None:
                pass
            elif not seen:
                self.overlay.show("noface", "No face")
            elif abs(self.camera.head_turn_recently()) > self.cfg["turn_warn"]:
                self.overlay.show("noface", "Face the camera")
            else:
                self.overlay.show("watching", self.watch_word)
            limit = self.cfg["max_seconds"]
        if elapsed >= limit:
            self.hotkey.reset()
            self.on_stop()

    def go_voice(self):
        """The mic hears you talking: a voice take. Camera and its view off, no lip reading,
        and long takes start transcribing in pieces."""
        self.take_source = "voice"
        if self.input_mode != "voice":
            self.camera.stop()  # its frames are not needed
        if getattr(self, "preview", None) and getattr(self, "preview_on", False):
            self.preview.stop()
        self.preview_on = False
        if self.whisper is not None and getattr(self, "stream_exec", None) is not None:
            self.streamer = Streamer(self.whisper, self.cfg["words"], self.stream_exec,
                                     self.cfg.get("stream_min_s", 8), self.cfg.get("stream_max_s", 24))
        if self.watch_word != "Locked on":
            self.watch_word = "Listening"
        self.overlay.show("watching", self.watch_word)

    def on_start(self):
        if self.recording:  # a take started by click: the shortcut finishes it
            self.on_stop()
            return
        if self.busy:
            self.hotkey.reset()
            self.overlay.show("reading", "Finishing previous take")
            return
        self.session += 1
        self.recording = True
        self.overlay.locked = False
        self.recorded_at = time.perf_counter()
        self.take_source = None
        self.streamer = None
        self.preview_on = False
        self.watch_word = "Watching" if self.input_mode == "silent" else "Listening"
        self.overlay.show("starting", "Starting")
        if self.mic:
            self.mic.start()  # first: talking is the usual case and it is live at once
        if self.input_mode != "voice":
            # The camera opens straight away too, so a mouthed take keeps its first words.
            # If the mic hears you talking it closes again (go_voice).
            self.camera.start()
        if self.preview and self.input_mode == "silent":
            self.preview.start()
            self.preview_on = True
        if self.input_mode == "voice":
            self.go_voice()
        # Wake the models while you talk or mouth, so they are in memory when you let go.
        self.worker.submit(self.wake)
        sid = self.session

        def wait_live():
            t0 = time.perf_counter()
            if self.camera.wait_first_frame(5):
                self.events.put(("live", sid, int((time.perf_counter() - t0) * 1000)))

        if self.input_mode == "voice":
            self.on_live(sid, 0)
        else:
            threading.Thread(target=wait_live, daemon=True).start()

    def on_live(self, sid, ms):
        if sid == self.session and self.recording:
            self.overlay.show("watching", self.watch_word)
            if ms > 150:
                log(f"camera live after {ms} ms (opened in {self.camera.open_ms} ms)")

    def on_lock(self):
        if self.recording:
            self.overlay.locked = True  # hands-free: cancel and stop stay on the capsule
            self.watch_word = "Locked on"
            self.overlay.show("watching", self.watch_word)

    def on_pill(self, name, data=None):
        """A click on the capsule or its recent list."""
        if name == "start":
            if self.recording or self.busy:
                return
            self.hotkey.reset()
            self.on_start()
            if self.recording:
                self.on_lock()  # a clicked take runs hands-free until stop or cancel
        elif name == "stop":
            self.hotkey.reset()
            self.on_stop()
        elif name == "cancel":
            self.hotkey.reset()
            self.on_cancel("esc")
        elif name == "paste" and data:
            threading.Thread(target=paste.insert, args=(data, self.cfg["paste_mode"], self.cfg["restore_clipboard"]),
                             daemon=True).start()
            self.overlay.show("pasted", data, 1600)
        elif name == "copy" and data:
            paste.set_text(data)
            self.overlay.show("pasted", "Copied", 1200)

    def send_out(self, text):
        """Hand each pasted take to "send_command" (JSON on stdin), in the background, for a log
        or another app. Its one-line answer goes to dictate.log; a failure never touches the paste."""
        cmd = self.cfg.get("send_command") or []
        if not cmd:
            return
        payload = json.dumps({"text": text, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})

        def run():
            import subprocess
            try:
                out = subprocess.run(cmd, input=payload, capture_output=True, text=True, timeout=30, cwd=ROOT,
                                     creationflags=0x08000000, encoding="utf-8")
                line = (out.stdout or out.stderr or "").strip().splitlines()
                log(f"sent: {line[-1] if line else 'exit ' + str(out.returncode)}")
            except Exception as e:
                log(f"send failed: {type(e).__name__}: {e}")

        threading.Thread(target=run, daemon=True, name="send-out").start()

    def save_view_offset(self, offset):
        """The camera view was dragged: remember where, for next time and after a restart."""
        self.cfg["camera_view_offset"] = [int(offset[0]), int(offset[1])]
        try:
            save_key("camera_view_offset", self.cfg["camera_view_offset"])
        except Exception as e:
            log(f"Could not save the camera view position: {e}")

    @staticmethod
    def load_recent(n=12):
        """The last pasted texts from history.jsonl (reads only its end), newest first."""
        out = []
        try:
            with open(HISTORY, "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - 256 * 1024))
                lines = f.read().decode("utf-8", "ignore").splitlines()
        except OSError:
            return out
        for line in reversed(lines):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            text = (rec.get("said") if rec.get("fix") else rec.get("text")) or ""
            if not text or rec.get("fix"):
                continue
            try:
                ts = time.mktime(time.strptime(rec["at"], "%Y-%m-%d %H:%M:%S"))
            except (KeyError, ValueError):
                ts = time.time()
            out.append((text, ts))
            if len(out) >= n:
                break
        return out

    def on_cancel(self, reason="esc"):
        if self.busy and reason == "esc":
            self.session += 1
            self.overlay.show("quiet", "Cancelled", 900)
        if not self.recording:
            return
        self.recording = False
        self.overlay.locked = False
        self.camera.stop()
        if self.mic:
            self.mic.stop()
        if getattr(self, "streamer", None) is not None:
            self.streamer.discard()
            self.streamer = None
        if self.preview:
            self.preview.stop()
            self.preview_on = False
        if reason == "esc":
            self.overlay.show("quiet", "Cancelled", 900)
        else:
            self.overlay.hide()  # a stray tap or a shortcut: say nothing

    def on_stop(self):
        if not self.recording:
            return
        self.recording = False
        self.overlay.locked = False
        t_up = time.perf_counter()
        frames, kps, stamps = self.camera.stop()
        audio = self.mic.stop() if self.mic else None
        sound = (audio, self.mic.t0, getattr(self.camera, "last_mouth_track", [])) if self.mic else None
        streamer, self.streamer = getattr(self, "streamer", None), None
        if sound is not None and getattr(self, "take_source", None) == "voice":
            sound = sound + (streamer,)  # a voice take: the pieces already decoding, if any
        if self.preview:
            self.preview.stop()
            self.preview_on = False
        secs = stamps[-1] - stamps[0] if len(stamps) > 1 else 0
        if audio is not None:
            secs = max(secs, audio.size / 16000)
        if secs < self.cfg["min_seconds"]:
            self.overlay.show("quiet", "Too short", 1200)
            return
        self.overlay.show("reading", "Reading")
        self.busy = True
        self.worker.submit(self.process, frames, kps, stamps, secs, t_up, sound, self.session)

    def on_done(self, sid, text, info):
        self.busy = False
        crops = info.pop("_crops", None)
        if sid != self.session or self.closing:
            return  # cancelled/obsolete results must never be pasted
        # Remember it for Ctrl+Alt+F. A take that could not be read but has lip video can be
        # fixed too: those are the hardest cases, the most useful to teach from.
        self.last_take = {"text": text, "crops": crops, "guesses": info.get("guesses") or [],
                          "mode": info.get("mode"), "head_turn": info.get("head_turn"),
                          "face_ratio": info.get("face_ratio"), "seconds": info.get("seconds"),
                          "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if text:
            if self.overlay.notes_has_keyboard() is True:
                self.overlay.notes_insert(text)  # the open notepad: straight in, no clipboard
                info["into"] = "notepad"
            else:
                paste.insert(text, self.cfg["paste_mode"], self.cfg["restore_clipboard"])
            info["keyup_to_paste_ms"] = int((time.perf_counter() - info.pop("_t_up")) * 1000)
            # Show what was typed, long enough to read: 1.4 s plus 35 ms a character, at most 4 s.
            self.overlay.show("pasted", text, min(4000, 1400 + 35 * len(text)))
            self.last_text = (self.last_text + " " + text)[-400:]
            self.recent.appendleft((text, time.time()))
            self.overlay.notes_refresh()
            self.send_out(text)
        else:
            info.pop("_t_up", None)
            word = "No face" if info.get("error") == "no face" else "Could not read clearly"
            self.overlay.show("noface" if word == "No face" else "quiet", word, 1600)
        log(json.dumps({k: v for k, v in info.items() if k != "guesses"}))
        if info.get("guesses"):
            log("  model guesses: " + " | ".join(info["guesses"][:3]))
        if self.cfg["save_history"]:
            with open(HISTORY, "a", encoding="utf-8") as f:
                f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), **info}) + "\n")

    def on_fix(self):
        if self.recording:  # Ctrl+Alt started a take on the way to F: drop it quietly
            self.hotkey.reset()
            self.on_cancel("shortcut")
        if self.fixbox and self.fixbox.alive():
            self.fixbox.focus()
            return
        take = self.last_take
        if self.busy:
            self.overlay.show("quiet", "Wait for the paste", 1400)
        elif not take:
            self.overlay.show("quiet", "Nothing to fix yet", 1400)
        elif take.get("crops") is None:
            self.overlay.show("quiet", "No lip video in that take", 1600)
        elif take.get("saved"):
            self.overlay.show("quiet", "Already saved", 1400)
        else:
            self.fixbox = FixBox(self.root, take, self.on_fixed, self.overlay.S)

    def on_fixed(self, said):
        take = self.last_take
        if not take:
            return
        try:
            rec = save_fix(take, said)
        except Exception as e:
            log(f"Could not save the fix: {e}")
            self.overlay.show("quiet", "Could not save", 1600)
            return
        take["saved"] = rec["id"]
        old = take.get("text") or ""
        if self.recent and self.recent[0][0] == old:  # the recent list shows what you meant
            self.recent[0] = (rec["text"], self.recent[0][1])
        # The clean-up reads your recent text as context: give it what you really said.
        if old and self.last_text.endswith(old):
            self.last_text = (self.last_text[: len(self.last_text) - len(old)] + rec["text"])[-400:]
        n = count_fixes()
        self.overlay.show("pasted", f"Saved to teach from ({n} so far)", 2200)
        log(json.dumps({"fix": rec["id"], "pasted": rec["pasted"], "said": rec["text"], "fixes": n}))
        if self.cfg["save_history"]:
            with open(HISTORY, "a", encoding="utf-8") as f:
                f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "fix": rec["id"],
                                    "pasted": rec["pasted"], "said": rec["text"]}) + "\n")

    # ---- worker thread ----------------------------------------------------------------
    def wake(self):
        """Runs on the same worker as reading, so it never competes with a real read."""
        try:
            self.wake_stats = {}
            if self.whisper:
                t = time.perf_counter()
                self.whisper.transcribe(np.zeros(4800, np.float32))  # pull it back into memory
                self.wake_stats["voice_wake_ms"] = int((time.perf_counter() - t) * 1000)
            ai = self.cleaner.prime()
            if ai:
                self.wake_stats["ai_wake_ms"] = ai.get("total_ms")
            # The lip model only for a take that is not talking. It woke here for every take
            # before, and could hold a talking take up for seconds (10.2 s once on 8 Dec).
            # It runs on the lip-reading thread, so it never delays Whisper or the paste.
            if getattr(self, "take_source", None) != "voice" and getattr(self, "side", None) is not None:
                self.side.submit(self._wake_lips)
        except Exception as e:
            self.wake_stats = {"wake_error": str(e)}

    def _wake_lips(self):
        if getattr(self, "take_source", None) == "voice":
            return
        try:
            self.wake_stats["lip_wake_ms"] = self.reader.touch()
        except Exception as e:
            self.wake_stats["lip_wake_error"] = str(e)

    def read_lips(self, frames, kps, stamps):
        """Lip reading on its own thread (where the wake-up runs too), so two never overlap."""
        side = getattr(self, "side", None)
        if side is None:
            return self.reader.read(frames, kps, stamps)
        return side.submit(self.reader.read, frames, kps, stamps).result()

    def route(self, sound, info, early=None):
        """Voice, voice + lips, or lips. Returns (mode, what the mic heard).
        early(): called once the audio is measured and it does not sound like clear talking,
        so lip reading can start while Whisper runs."""
        if not sound or self.input_mode == "silent":
            mode = "none" if self.input_mode == "voice" else "lips"
            info["route_reason"] = "no microphone audio" if mode == "none" else "camera input"
            return mode, ""
        audio, t_mic, track = sound[:3]
        streamer = sound[3] if len(sound) > 3 else None
        talking = len(sound) > 3  # the mic heard you during the take: the camera was turned off
        if talking:
            info["source"] = "voice"
        if audio is None or audio.size == 0:
            info["route_reason"] = "no microphone audio"
            return ("none" if self.input_mode == "voice" or talking else "lips"), ""
        if streamer is not None and streamer.futures:
            # Pieces were decoded while you talked: only the rest is left.
            info["audio"] = analyse(audio[: 16000 * 60])  # loudness for the history; a minute is plenty
            try:
                heard, ws = streamer.finish(audio[streamer.cut:])
            except Exception as e:
                info["voice_error"] = f"{type(e).__name__}: {e}"
                info["route_reason"] = "speech recognition unavailable"
                return "none", ""
        else:
            audio, gain = boost(audio)  # quiet mics and whispers
            an = analyse(audio)
            info["audio"] = an
            if not talking:
                info["lip_sync"] = lip_sync(track, audio, t_mic)
            if early and not talking and self.input_mode != "voice" and an["speech"] < EARLY_LIPS_BELOW:
                early()
            if gain != 1.0:
                info["audio_gain"] = gain
            try:
                heard, ws = self.whisper.transcribe(audio, self.cfg["words"])
            except Exception as e:
                info["voice_error"] = f"{type(e).__name__}: {e}"
                info["route_reason"] = "speech recognition unavailable"
                return ("none" if self.input_mode == "voice" or talking else "lips"), ""
        info.update(ws)
        info["heard"] = heard
        # A talking take has no lip video to fall back on, so it is judged as voice input.
        mode, reason = choose_route(heard, ws, "voice" if talking else self.input_mode)
        info["route_reason"] = reason
        return mode, heard if mode in ("voice", "voice+lips") else ""

    def process(self, frames, kps, stamps, secs, t_up, sound=None, sid=None):
        sid = self.session if sid is None else sid
        info = {"seconds": round(secs, 2), "_t_up": t_up, **getattr(self, "wake_stats", {})}
        self.wake_stats = {}
        info["waited_for_wake_ms"] = int((time.perf_counter() - t_up) * 1000)
        try:
            ahead = []

            def early():
                if frames:
                    ahead.append(self.side.submit(self.reader.read, frames, kps, stamps))
                    info["lips_early"] = True

            mode, heard = self.route(sound, info, early)
            info["mode"] = mode
            t0 = time.perf_counter()
            if mode == "none":
                text = ""
            elif mode == "voice":
                text = self.cleaner.polish(heard)
            else:
                try:
                    guesses, stats = ahead[0].result() if ahead else self.read_lips(frames, kps, stamps)
                except Exception as e:
                    if not heard:
                        raise
                    guesses, stats = [], {"lip_error": f"{type(e).__name__}: {e}"}
                info.update(stats)
                info["guesses"] = [g for g, _ in guesses]
                crops = getattr(self.reader, "last_crops", None)
                if isinstance(crops, np.ndarray):
                    info["_crops"] = crops  # for Ctrl+Alt+F; never logged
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
        self.events.put(("done", sid, text, info))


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
