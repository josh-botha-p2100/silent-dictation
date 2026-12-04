"""Training session: record yourself mouthing sentences so the model can learn your lips,
including when your head is turned the way it is when you work.

    start-training.cmd     (or the "Record" button in the home window)

A sentence appears with where to look (at the camera, a little left, a little right, at your
main screen). Hold Space and mouth it silently. Let go and it is saved, then the next one
appears. R redoes the last one, S skips, Esc finishes. It remembers where you got to.

Rounds: 1 = training/prompts.txt looking at the camera; 2 = training/prompts2.txt (new
sentences) at mixed angles; 3 = prompts.txt again at angles.

The window shows what the camera sees with the tracking drawn on (green lines), the mouth
patch the model reads, and a head-angle meter.

Saved locally only: the 96x96 grey mouth crop of each take (no full face, no audio), its
sentence and where you looked, in training/clips and training/labels.jsonl (gitignored).
"""
import ctypes
import datetime as dt
import json
import os
import sys
import threading
import time
import tkinter as tk

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageTk  # noqa: E402

from sd import runstate, tracking  # noqa: E402
from sd.trainplan import ensure_prompts, plan  # noqa: E402
from sd.config import ROOT, load  # noqa: E402
from sd.engine import FaceFinder, head_turn, resample  # noqa: E402

sys.path.insert(0, ROOT)
from pipelines.detectors.mediapipe.video_process import VideoProcess  # noqa: E402

TRAIN = os.path.join(ROOT, "training")
CLIPS = os.path.join(TRAIN, "clips")
LABELS = os.path.join(TRAIN, "labels.jsonl")

BG, CARD, INK, MUTED, LINE, TRACK = "#f6f7f9", "#ffffff", "#15171a", "#6b7280", "#e3e6ea", "#eceef1"
OK, WARN, REC = "#1f9d55", "#b7791f", "#d93025"
FONT = "Segoe UI Variable Text"

LOOKS = {
    "camera": "Look straight at the camera",
    "left": "Turn your head a little to your left",
    "right": "Turn your head a little to your right",
    "screen": "Look at your main screen, the way you normally work",
}


class Recorder:
    """Camera on for the whole session: a live view always, takes on demand."""

    def __init__(self, finder, mesh, index, width, height):
        self.finder, self.mesh = finder, mesh
        self.cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.lock = threading.Lock()
        self.view = None
        self.recording = False
        self.frames, self.kps, self.stamps = [], [], []
        self.running = True
        self.n = 0
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            now = time.perf_counter()
            if not ok:
                time.sleep(0.01)
                continue
            self.n += 1
            with self.lock:
                rec = self.recording
            if not rec and self.n % 2:
                continue  # between takes, every other frame is enough for the view
            small = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2), interpolation=cv2.INTER_AREA)
            small_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            kp_small = self.finder.find(small_rgb)
            kp = None if kp_small is None else kp_small * 2.0
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if rec:
                with self.lock:
                    if self.recording:
                        self.frames.append(grey)
                        self.kps.append(kp)
                        self.stamps.append(now)
            if self.n % 2 == 0:
                self.view = {"rgb": small_rgb, "mesh": self.mesh.points(small_rgb), "kp": kp_small,
                             "grey": grey, "kp_full": kp}

    def start(self):
        with self.lock:
            self.frames, self.kps, self.stamps = [], [], []
            self.recording = True

    def stop(self):
        with self.lock:
            self.recording = False
            return self.frames, self.kps, self.stamps

    def close(self):
        self.running = False
        time.sleep(0.15)
        self.cap.release()


def load_records():
    out = []
    if os.path.isfile(LABELS):
        with open(LABELS, encoding="utf-8") as f:
            out = [json.loads(line) for line in f if line.strip()]
    return out


class Session:
    def __init__(self):
        self.cfg = cfg = load()
        os.makedirs(CLIPS, exist_ok=True)
        ensure_prompts()
        self.items = plan()
        self.records = load_records()
        self.i = self.next_todo(0)
        self.crop = VideoProcess(convert_gray=False)
        self.mesh = tracking.Mesh()
        self.rec = Recorder(FaceFinder(), self.mesh, cfg["camera_index"], cfg["camera_width"], cfg["camera_height"])
        self.holding = False
        self.t0 = 0.0

        self.root = tk.Tk()
        self.root.title("Silent Dictation: training session")
        self.root.configure(bg=BG)
        icon = os.path.join(ROOT, "assets", "icon.ico")
        if os.path.isfile(icon):
            self.root.iconbitmap(icon)
        s = self.s = self.root.winfo_fpixels("1i") / 96.0
        card = tk.Frame(self.root, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        card.pack(fill="both", expand=True, padx=int(20 * s), pady=int(20 * s))
        inner = tk.Frame(card, bg=CARD)
        inner.pack(padx=int(24 * s), pady=int(18 * s))

        self.count = tk.Label(inner, bg=CARD, fg=MUTED, font=(FONT, 10))
        self.count.pack()
        self.look = tk.Label(inner, bg=CARD, fg=INK, font=(FONT, 12, "bold"))
        self.look.pack(pady=(int(8 * s), 0))
        self.sentence = tk.Label(inner, bg=CARD, fg=INK, font=("Segoe UI Variable Display", 22, "bold"),
                                 wraplength=int(760 * s), justify="center")
        self.sentence.pack(pady=(int(6 * s), int(14 * s)))

        row = tk.Frame(inner, bg=CARD)
        row.pack()
        # Size the view to the screen (Tk label sizes are in characters until an image is set,
        # so both get a black placeholder image of the right pixel size first).
        self.vh = min(int(288 * s), int(self.root.winfo_screenheight() * 0.32))
        self.vw = self.vh * 16 // 9
        self.pw = min(int(150 * s), self.vh // 2)
        self._ph_view = ImageTk.PhotoImage(Image.new("RGB", (self.vw, self.vh), "black"))
        self._ph_patch = ImageTk.PhotoImage(Image.new("RGB", (self.pw, self.pw), "black"))
        self.view = tk.Label(row, image=self._ph_view, bg="#000000", bd=0)
        self.view.pack(side="left")
        side = tk.Frame(row, bg=CARD)
        side.pack(side="left", padx=(int(14 * s), 0), anchor="n")
        self.patch = tk.Label(side, image=self._ph_patch, bg="#000000", bd=0)
        self.patch.pack()
        tk.Label(side, text="What the model reads", bg=CARD, fg=MUTED, font=(FONT, 9)).pack(pady=(int(4 * s), 0))
        tk.Label(side, text="Head angle", bg=CARD, fg=MUTED, font=(FONT, 9)).pack(pady=(int(16 * s), int(4 * s)))
        self.mw, self.mh = self.pw, int(14 * s)
        self.meter = tk.Canvas(side, width=self.mw, height=self.mh, bg=CARD, highlightthickness=0)
        self.meter.pack()
        self.meter.create_rectangle(0, self.mh // 2 - 2, self.mw, self.mh // 2 + 2, fill=TRACK, outline="")
        warn_px = int(self.mw / 2 * self.cfg["turn_warn"] / 0.5)
        self.meter.create_rectangle(self.mw // 2 - warn_px, self.mh // 2 - 2, self.mw // 2 + warn_px,
                                    self.mh // 2 + 2, fill="#c6f0d6", outline="")
        self.meter.create_line(self.mw // 2, 0, self.mw // 2, self.mh, fill=MUTED)
        r = int(5 * s)
        self.dot = self.meter.create_oval(self.mw // 2 - r, self.mh // 2 - r, self.mw // 2 + r, self.mh // 2 + r,
                                          fill=INK, outline="")
        self.angle = tk.Label(side, bg=CARD, fg=MUTED, font=(FONT, 9), wraplength=self.pw, justify="center")
        self.angle.pack(pady=(int(4 * s), 0))

        self.status = tk.Label(inner, bg=CARD, fg=MUTED, font=(FONT, 12))
        self.status.pack(pady=(int(12 * s), 0))
        hint = "Hold Space and mouth it silently. Let go to save.    R redo last    S skip    Esc finish"
        tk.Label(inner, text=hint, bg=CARD, fg=MUTED, font=(FONT, 10)).pack(pady=(int(10 * s), 0))

        self.root.bind("<KeyPress-space>", self.down)
        self.root.bind("<KeyRelease-space>", self.up)
        self.root.bind("<KeyPress-r>", self.redo)
        self.root.bind("<KeyPress-s>", self.skip)
        self.root.bind("<Escape>", lambda e: self.quit())
        self.root.bind("<FocusOut>", self.lost_focus)
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.show()
        self.root.after(30, self.tick)

    # ---- progress ---------------------------------------------------------------------
    def done_pairs(self):
        return {(r["text"], r.get("look", "camera")) for r in self.records}

    def next_todo(self, start):
        done = self.done_pairs()
        k = start
        while k < len(self.items) and self.items[k] in done:
            k += 1
        return k

    def show(self, note=None, color=MUTED):
        total, done = len(self.items), len(self.records)
        if self.i >= total:
            self.count.config(text=f"All {total} done ({done} takes saved)")
            self.look.config(text="")
            self.sentence.config(text="That's the lot. Close this and press Start teaching.")
        else:
            text, look = self.items[self.i]
            self.count.config(text=f"Take {self.i + 1} of {total}   ({done} saved so far)")
            self.look.config(text=LOOKS[look], fg=INK if look == "camera" else BLUE)
            self.sentence.config(text=text)
        self.status.config(text=note or "Ready", fg=color)

    # ---- live view --------------------------------------------------------------------
    def tick(self):
        v = self.rec.view
        if v is not None:
            img = tracking.draw(v["rgb"], v["mesh"], v["kp"], self.mesh, (self.vw, self.vh))
            self._img = ImageTk.PhotoImage(img)
            self.view.config(image=self._img)
            if v["kp_full"] is not None:
                patch = tracking.mouth_patch(v["grey"], v["kp_full"])
                if patch is not None:
                    p = Image.fromarray(np.ascontiguousarray(patch)).resize((self.pw, self.pw), Image.BILINEAR)
                    self._patch = ImageTk.PhotoImage(p)
                    self.patch.config(image=self._patch)
            words, t = tracking.turn_words(v["kp"], self.cfg["turn_warn"])
            self.angle.config(text=words)
            if t is not None:
                x = self.mw / 2 + max(-1.0, min(1.0, -t / 0.5)) * (self.mw / 2 - 6)  # mirrored, like the view
                r = int(5 * self.s)
                self.meter.coords(self.dot, x - r, self.mh // 2 - r, x + r, self.mh // 2 + r)
        if self.holding:
            self.status.config(text=f"Recording  {time.perf_counter() - self.t0:.1f} s", fg=REC)
        self.root.after(40, self.tick)

    # ---- takes ------------------------------------------------------------------------
    def down(self, _):
        if self.holding or self.i >= len(self.items):
            return  # Windows repeats KeyPress while held
        self.holding = True
        self.t0 = time.perf_counter()
        self.rec.start()

    def up(self, _):
        if not self.holding:
            return
        self.holding = False
        frames, kps, stamps = self.rec.stop()
        secs = stamps[-1] - stamps[0] if len(stamps) > 1 else 0.0
        if secs < 0.6:
            return self.show("Too short. Hold Space for the whole sentence.", WARN)
        idx = resample(stamps, len(frames))
        frames = [frames[k] for k in idx]
        kps = [kps[k] for k in idx]
        ratio = sum(k is not None for k in kps) / len(kps)
        if ratio < 0.8:
            return self.show(f"Lost your face in {100 - int(ratio * 100)}% of it. Try that one again.", WARN)
        crops = self.crop(np.asarray(frames), [None if k is None else np.array(k) for k in kps])
        turns = [head_turn(k) for k in kps if k is not None]
        text, look = self.items[self.i]
        cid = dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        np.savez_compressed(os.path.join(CLIPS, cid + ".npz"), crops=crops.astype(np.uint8))
        rec = {"id": cid, "text": text, "look": look, "head_turn": round(float(np.median(turns)), 2),
               "seconds": round(secs, 2), "frames": len(frames), "face_ratio": round(ratio, 2),
               "width": int(frames[0].shape[1]), "at": dt.datetime.now().isoformat(timespec="seconds")}
        with open(LABELS, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        self.records.append(rec)
        self.i = self.next_todo(self.i + 1)
        self.show(f"Saved ({secs:.1f} s, head angle {rec['head_turn']:+.2f})", OK)

    def lost_focus(self, _):
        """Another window took focus mid-take, so the Space release never arrives here.
        Throw the take away rather than save a half-recorded one."""
        if self.holding:
            self.holding = False
            self.rec.stop()
            self.show("Window lost focus, that take was not saved. Go again.", WARN)

    def redo(self, _):
        if self.holding or not self.records:
            return
        last = self.records.pop()
        try:
            os.remove(os.path.join(CLIPS, last["id"] + ".npz"))
        except OSError:
            pass
        with open(LABELS, "w", encoding="utf-8") as f:
            for r in self.records:
                f.write(json.dumps(r) + "\n")
        pair = (last["text"], last.get("look", "camera"))
        if pair in self.items:
            self.i = self.items.index(pair)
        self.show("Removed the last take. Go again.", MUTED)

    def skip(self, _):
        if self.holding or self.i >= len(self.items):
            return
        self.i = self.next_todo(self.i + 1)
        self.show("Skipped", MUTED)

    def quit(self):
        self.rec.close()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


BLUE = "#2563eb"

if __name__ == "__main__":
    os.chdir(ROOT)
    if not runstate.claim("record"):
        sys.exit(0)
    Session().run()
    runstate.release("record")
    os._exit(0)
