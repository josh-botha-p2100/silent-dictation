"""Records a few seconds from the webcam into memory (nothing saved), then reports camera
open time, real frame rate, how often a face was found, and runs the full read path.

    .venv\\Scripts\\python.exe tools\\camcheck.py --seconds 3
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sd.camera import Camera  # noqa: E402
from sd.cleanup import basic  # noqa: E402
from sd.config import load  # noqa: E402
from sd.engine import FaceFinder, LipReader  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--no-model", action="store_true")
    a = ap.parse_args()
    cfg = load()
    finder = FaceFinder()
    cam = Camera(finder, cfg["camera_index"], cfg["camera_width"], cfg["camera_height"], keep_warm_s=1)
    t0 = time.perf_counter()
    cam.start()
    live = cam.wait_first_frame(8)
    first_ms = int((time.perf_counter() - t0) * 1000)
    time.sleep(a.seconds)
    frames, kps, stamps = cam.stop()
    cam.close()
    if not live or not frames:
        print("camera: no frames")
        return
    dur = stamps[-1] - stamps[0]
    h, w = frames[0].shape
    print(f"camera: open {cam.open_ms} ms, first frame {first_ms} ms, {w}x{h}, "
          f"{len(frames)} frames in {dur:.2f} s = {len(frames) / dur:.1f} fps, "
          f"face in {sum(k is not None for k in kps)}/{len(kps)} frames")
    if a.no_model:
        return
    reader = LipReader(cfg["model_config"], beam_size=cfg["beam_size"], nbest=cfg["nbest"], threads=cfg["threads"])
    guesses, stats = reader.read(frames, kps, stamps)
    print("read:", stats)
    print("guesses:", [g for g, _ in guesses])
    print("basic clean-up:", basic(guesses[0][0], cfg["words"]) if guesses else "(nothing)")


if __name__ == "__main__":
    main()
