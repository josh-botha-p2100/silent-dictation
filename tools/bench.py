"""Model load time and decode speed per beam size, on a synthetic clip (no camera).

    .venv\\Scripts\\python.exe tools\\bench.py --seconds 3 --beams 40 10 5
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from sd.config import load  # noqa: E402
from sd.engine import LipReader  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--beams", type=int, nargs="+", default=[40, 10, 5])
    ap.add_argument("--runs", type=int, default=2)
    a = ap.parse_args()
    cfg = load()

    t0 = time.perf_counter()
    reader = LipReader(cfg["model_config"], beam_size=a.beams[0], threads=cfg["threads"])
    print(f"model load: {time.perf_counter() - t0:.1f} s")

    # A smooth, mouth-like moving pattern rather than white noise, so the decoder runs a
    # realistic number of steps. The text it reads is meaningless; only timing matters.
    n = int(a.seconds * 25)
    yy, xx = np.mgrid[0:96, 0:96]
    crops = np.stack(
        [
            (128 + 60 * np.sin((xx / 9.0) + i / 3.0) * np.cos((yy / 7.0) - i / 5.0)).astype(np.uint8)
            for i in range(n)
        ]
    )
    x = reader.to_tensor(crops)

    for beam in a.beams:
        reader.model.beam_search.beam_size = beam
        reader.model.beam_search.pre_beam_size = int(1.5 * beam)
        times = []
        for _ in range(a.runs):
            t = time.perf_counter()
            out = reader.decode(x)
            times.append(time.perf_counter() - t)
        print(f"beam {beam:>2}: {min(times):.2f} s best of {a.runs} ({a.seconds:.0f} s clip), top guess: {out[0][0] if out else '(none)'!r}")


if __name__ == "__main__":
    main()
