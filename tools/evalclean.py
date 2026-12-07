"""Accuracy of what actually gets pasted: lip guesses -> clean-up, on your held-back sentences.

Same split as train_finetune.py (every take of every 6th sentence is never trained on).
Decodes each take once with up to 10 guesses, then measures words wrong for:
  - the model's first guess (no clean-up),
  - the clean-up given the first 5 guesses (what dictation sends today),
  - the clean-up given all 10,
  - the best of the guesses (the ceiling a perfect chooser could reach).
Uses your saved clean-up (Claude Haiku costs about US$0.0001 a call; about 80 calls a run).

    .venv\\Scripts\\python.exe tools\\evalclean.py [--quick] [--show]
"""
import argparse
import ctypes
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from sd.cleanup import Cleaner  # noqa: E402
from sd.config import load  # noqa: E402
from sd.engine import LipReader  # noqa: E402
from tools.evaldecode import held_out, joined  # noqa: E402
from train_finetune import normalise, to_input, wer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="16 takes only")
    ap.add_argument("--show", action="store_true", help="print every sentence")
    ap.add_argument("--json", help="also save every result here")
    a = ap.parse_args()
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
    cfg = load()
    reader = LipReader(cfg["model_config"], beam_size=cfg["beam_size"], nbest=10, threads=cfg["threads"],
                       use_lm=cfg["use_lm"], fast_after_s=cfg.get("fast_decode_after_s", 4),
                       length_bonus=cfg.get("length_bonus", 0.5))
    cleaner = Cleaner(cfg)
    cleaner.warm()
    print(f"model {cfg['model_config']}, clean-up {cleaner.mode}, words {cfg['words']}\n", flush=True)
    items = held_out()
    if a.quick:
        items = items[:16]
    groups = (("single takes", items), ("4 joined (about 10 s)", joined(items, 4)))
    rows = []
    for label, group in groups:
        tot = {"first": 0, "clean5": 0, "clean10": 0, "oracle": 0, "words": 0}
        ms = []
        for it in group:
            guesses = [g for g, _ in reader.decode(to_input(it["crops"], train=False))]
            ref = it["ref"]
            first = guesses[0] if guesses else ""
            t = time.perf_counter()
            c5 = cleaner(guesses[:5]) if guesses else ""
            ms.append((time.perf_counter() - t) * 1000)
            c10 = cleaner(guesses) if guesses else ""
            n = len(ref.split())
            e = {"first": wer(ref, normalise(first))[0], "clean5": wer(ref, normalise(c5))[0],
                 "clean10": wer(ref, normalise(c10))[0],
                 "oracle": min((wer(ref, normalise(g))[0] for g in guesses), default=n)}
            for k, v in e.items():
                tot[k] += v
            tot["words"] += n
            rows.append({"group": label, "ref": ref, "guesses": guesses, "clean5": c5, "clean10": c10,
                         "decoder": reader.last_decoder, **{f"err_{k}": v for k, v in e.items()}})
            if a.show:
                print(f"  REF  {ref}\n  1ST  {first}\n  C5   {c5}\n  C10  {c10}\n", flush=True)
        w = max(1, tot["words"])
        print(f"== {label}: {len(group)} clips, {tot['words']} words", flush=True)
        print(f"   first guess, no clean-up     {tot['first'] / w:6.1%} words wrong")
        print(f"   clean-up of 5 guesses (now)  {tot['clean5'] / w:6.1%}   ({sum(ms) / max(1, len(ms)):.0f} ms a call)")
        print(f"   clean-up of 10 guesses       {tot['clean10'] / w:6.1%}")
        print(f"   best guess (ceiling)         {tot['oracle'] / w:6.1%}\n", flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
