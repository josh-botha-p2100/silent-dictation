"""Speed and accuracy of the lip decoders on your held-back sentences.

Uses the same split as train_finetune.py (every take of every 6th sentence is never trained
on), at three lengths: single takes, two joined (about 5 s) and four joined (about 10 s).
Compares the original beam search, the beam search with the decoder memory cache, the fast
CTC + rescoring path, and what dictation now picks by length. Runs at below-normal priority.

    .venv\\Scripts\\python.exe tools\\evaldecode.py [--quick]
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

import numpy as np  # noqa: E402
import torch  # noqa: E402

from sd.config import load  # noqa: E402
from sd.engine import LipReader  # noqa: E402
from train_finetune import normalise, to_input, wer  # noqa: E402


def held_out():
    recs = [json.loads(line) for line in open("training/labels.jsonl", encoding="utf-8") if line.strip()]
    items = []
    for r in recs:
        path = f"training/clips/{r['id']}.npz"
        if os.path.isfile(path):
            items.append({"ref": normalise(r["text"]), "crops": np.load(path)["crops"]})
    texts = list(dict.fromkeys(it["ref"] for it in items))
    test = set(texts[::6])
    return [it for it in items if it["ref"] in test]


def joined(items, n):
    return [{"ref": " ".join(g["ref"] for g in items[i:i + n]),
             "crops": np.concatenate([g["crops"] for g in items[i:i + n]])}
            for i in range(0, len(items) - n + 1, n)]


def set_cache(reader, on):
    for attn in reader.memcache.layers:
        attn.forward_qkv = (attn.__dict__.get("_sd_cached_qkv") or attn.forward_qkv) if on else attn._sd_original_qkv


def run(reader, group, fast, cache=True):
    set_cache(reader, cache)
    errs = words = 0
    secs = 0.0
    for it in group:
        x = to_input(it["crops"], train=False)
        t = time.perf_counter()
        guesses = reader.decode(x, fast=fast)
        secs += time.perf_counter() - t
        e, n = wer(it["ref"], normalise(guesses[0][0]) if guesses else "")
        errs, words = errs + e, words + n
    set_cache(reader, True)
    return errs / max(1, words), secs / max(1, len(group))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer takes, skip the uncached beam search")
    a = ap.parse_args()
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
    cfg = load()
    reader = LipReader(cfg["model_config"], beam_size=cfg["beam_size"], nbest=cfg["nbest"],
                       threads=cfg["threads"], use_lm=cfg["use_lm"],
                       fast_after_s=cfg.get("fast_decode_after_s", 4))
    for attn in reader.memcache.layers:
        attn._sd_cached_qkv = attn.forward_qkv
    items = held_out()
    if a.quick:
        items = items[:16]
    print(f"model {cfg['model_config']}, {len(items)} held-back takes, fast path from "
          f"{cfg.get('fast_decode_after_s', 4)} s\n", flush=True)
    t = time.perf_counter()
    reader.touch()
    print(f"wake (touch) {time.perf_counter() - t:.2f} s\n", flush=True)
    for label, group in (("single takes", items), ("2 joined", joined(items, 2)), ("4 joined", joined(items, 4))):
        avg = sum(len(g["crops"]) for g in group) / 25 / len(group)
        print(f"== {label}: {len(group)} clips, average {avg:.1f} s", flush=True)
        rows = []
        if not a.quick:
            rows.append(("beam search, before today", run(reader, group, fast=False, cache=False)))
        rows.append(("beam search + memory cache", run(reader, group, fast=False)))
        rows.append(("CTC + rescoring", run(reader, group, fast=True)))
        rows.append(("chosen by length (now live)", run(reader, group, fast=None)))
        for name, (w, s) in rows:
            print(f"   {name:<28} {w:6.1%} words wrong   {s:5.2f} s per clip (encoder included)", flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()
