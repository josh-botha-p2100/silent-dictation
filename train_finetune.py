"""Fine-tune the lip-reading model on your own recordings (from train_record.py).

    start-finetune.cmd     (or .venv\\Scripts\\python.exe train_finetune.py)

What it does:
1. Holds back every 6th sentence as a test set the model never trains on. Your real
   dictations, fixed with Ctrl+Alt+F (training/fixes.jsonl), join in the same way and are
   also scored on their own, since real use is what the model has to get better at.
2. Measures the base model's word error rate (WER) on that test set.
3. Trains on the rest for a few rounds (epochs), testing after each.
4. Keeps the best round. If it beats the base model, and is not worse on your real
   dictations or with your head turned, it switches the app to your model
   (config.json "model_config": "configs/josh.ini"). Delete that line to go back.

Only the part that looks at lips (visual front end + encoder) learns; the part that knows
English (decoder) and the language model stay as they are, so it learns your mouth without
forgetting language. Runs on the CPU at below-normal priority so the PC stays usable.
"""
import argparse
import ctypes
import json
import os
import random
import re
import shutil
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from sd import runstate  # noqa: E402
from sd.config import ROOT, load  # noqa: E402
from sd.engine import LipReader  # noqa: E402

sys.path.insert(0, ROOT)
from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos  # noqa: E402
from espnet.nets.pytorch_backend.transformer.mask import target_mask  # noqa: E402

TRAIN = os.path.join(ROOT, "training")
CLIPS = os.path.join(TRAIN, "clips")
LABELS = os.path.join(TRAIN, "labels.jsonl")
FIXES = os.path.join(TRAIN, "fixes.jsonl")  # real dictations corrected with Ctrl+Alt+F
BASE_DIR = os.path.join(ROOT, "benchmarks", "LRS3", "models", "LRS3_V_WER19.1")
OUT_DIR = os.path.join(ROOT, "benchmarks", "LRS3", "models", "JOSH")
OUT_INI = os.path.join(ROOT, "configs", "josh.ini")
MEAN, STD = 0.421, 0.165


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def progress(**kw):
    """What the home window shows while teaching."""
    runstate.write_json("teach", {"at": time.time(), **kw})


def save_result(**kw):
    with open(os.path.join(TRAIN, "result.json"), "w", encoding="utf-8") as f:
        json.dump({"at": time.strftime("%Y-%m-%d %H:%M"), **kw}, f, indent=2)


def normalise(text):
    t = text.upper().replace("’", "'")
    t = re.sub(r"[^A-Z0-9' ]+", " ", t)
    return " ".join(t.split())


def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


class Tokens:
    def __init__(self):
        import sentencepiece as spm

        tok = os.path.join(ROOT, "pipelines", "tokens")
        self.sp = spm.SentencePieceProcessor(model_file=os.path.join(tok, "unigram5000.model"))
        with open(os.path.join(tok, "unigram5000_units.txt"), encoding="utf-8") as f:
            units = [u.split() for u in f.read().splitlines()]
        self.map = {u[0]: int(u[-1]) for u in units}

    def ids(self, text):
        return [self.map.get(p, self.map["<unk>"]) for p in self.sp.encode_as_pieces(text)]


def to_input(crops, train):
    """(T, 96, 96) uint8 -> (1, T, 88, 88) normalised. Training adds random crop, flip, time mask."""
    x = torch.from_numpy(crops).float() / 255.0
    t = x.shape[0]
    if train:
        top, left = random.randint(0, 8), random.randint(0, 8)
        x = x[:, top:top + 88, left:left + 88]
        if random.random() < 0.5:
            x = torch.flip(x, dims=[2])
        if t > 20 and random.random() < 0.5:
            w = random.randint(1, max(1, int(0.4 * 25)))
            s = random.randint(0, t - w)
            x[s:s + w] = x.mean()
    else:
        x = x[:, 4:92, 4:92]
    return ((x - MEAN) / STD).unsqueeze(0)


def loss_for(model, x, ids):
    enc, _ = model.encoder(x.unsqueeze(0), None)  # (1, T, D)
    ys = torch.tensor([ids], dtype=torch.long)
    hlens = torch.tensor([enc.size(1)])
    loss_ctc = model.ctc(enc, hlens, ys)
    ys_in, ys_out = add_sos_eos(ys, model.sos, model.eos, model.ignore_id)
    pred, _ = model.decoder(ys_in, target_mask(ys_in, model.ignore_id), enc, None)
    loss_att = model.criterion(pred, ys_out)
    a = model.mtlalpha
    return a * loss_ctc + (1 - a) * loss_att


def read_jsonl(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_items(labels=LABELS, fixes=FIXES, clips=CLIPS):
    """Scripted recordings first, then real dictations, so adding real takes never moves a
    scripted sentence between the training and test sets. Returns (items, skipped)."""
    items, skipped = [], 0
    for real, path in ((False, labels), (True, fixes)):
        for r in read_jsonl(path):
            ref = normalise(r.get("text", ""))
            clip = os.path.join(clips, r["id"] + ".npz")
            # Digits are not in the model's word pieces, and a missing clip has nothing to learn.
            if not ref or re.search(r"[0-9]", ref) or not os.path.isfile(clip):
                skipped += 1
                continue
            items.append({"ref": ref, "crops": np.load(clip)["crops"], "real": real,
                          "look": r.get("look", "camera"), "head_turn": r.get("head_turn")})
    return items, skipped


def split(items):
    """Every take of every 6th sentence is test only, so nothing a test sentence says is
    ever trained on."""
    texts = list(dict.fromkeys(it["ref"] for it in items))
    test_texts = set(texts[::6])
    return ([it for it in items if it["ref"] not in test_texts],
            [it for it in items if it["ref"] in test_texts])


def turned(it):
    return it.get("look", "camera") != "camera" or abs(it.get("head_turn") or 0) > 0.15


def evaluate(reader, items):
    """Word error rate overall, facing the camera, and with the head turned."""
    reader.model.model.eval()
    tally = {"all": [0, 0], "facing": [0, 0], "turned": [0, 0], "real": [0, 0]}
    examples = []
    for it in items:
        guesses = reader.decode(to_input(it["crops"], train=False))
        hyp = normalise(guesses[0][0]) if guesses else ""
        e, n = wer(it["ref"], hyp)
        for key in ("all", "turned" if turned(it) else "facing") + (("real",) if it.get("real") else ()):
            tally[key][0] += e
            tally[key][1] += n
        examples.append((it["ref"], hyp))
    rates = {k: (v[0] / v[1] if v[1] else None) for k, v in tally.items()}
    return rates["all"], examples, rates


def fmt(rates):
    parts = [f"{rates['all']:.1%} overall"]
    for k, name in (("facing", "facing"), ("turned", "turned"), ("real", "real dictation")):
        if rates.get(k) is not None:
            parts.append(f"{rates[k]:.1%} {name}")
    return ", ".join(parts)


def set_train_mode(model, train_decoder):
    model.train()
    for m in model.modules():  # keep BatchNorm statistics fixed (batches of one clip)
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
            m.eval()
    if not train_decoder:
        model.decoder.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5, help="learning rate for the encoder")
    ap.add_argument("--lr-front", type=float, default=2e-5, help="learning rate for the part that looks at lips")
    ap.add_argument("--min-gain", type=float, default=0.03, help="only switch if at least this much better")
    ap.add_argument("--accum", type=int, default=4, help="clips per update")
    ap.add_argument("--beam", type=int, default=5, help="beam size for the test passes")
    ap.add_argument("--train-decoder", action="store_true", help="also train the language side")
    ap.add_argument("--min-clips", type=int, default=30)
    ap.add_argument("--smoke", type=int, default=0, help="test run on N fake clips (saves nothing)")
    ap.add_argument("--no-switch", action="store_true", help="do not point the app at the new model")
    a = ap.parse_args()

    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
    cfg = load()
    random.seed(0)
    torch.manual_seed(0)
    tokens = Tokens()

    if a.smoke:
        yy, xx = np.mgrid[0:96, 0:96]
        items = []
        for k in range(a.smoke):
            crops = np.stack([(128 + 60 * np.sin(xx / 9.0 + (i + k) / 3.0) * np.cos(yy / 7.0 - i / 5.0))
                              .astype(np.uint8) for i in range(60)])
            items.append({"ref": normalise("Thanks, that works for me."), "crops": crops})
    else:
        items, skipped = load_items()
        n_real = sum(it["real"] for it in items)
        if n_real or skipped:
            log(f"{n_real} of {len(items)} clips are your real dictations"
                + (f"; skipped {skipped} (numbers as digits, or the clip is missing)" if skipped else "") + ".")
        if len(items) < a.min_clips:
            log(f"Only {len(items)} recordings. Record at least {a.min_clips} (100+ is better) first.")
            progress(stage="done", note=f"Record at least {a.min_clips} sentences first ({len(items)} so far).")
            return
    # Hold back whole sentences: every take of every 6th sentence, at every angle, is test
    # only. Last time the test shared sentences' style with training and looked better than
    # real use, so nothing a test sentence says is ever trained on.
    train, val = split(items)
    if a.smoke:
        val, train = items[:1], items[1:]
    for it in train + val:
        it["ids"] = tokens.ids(it["ref"])
    mins = sum(len(it["crops"]) for it in items) / 25 / 60
    log(f"{len(train)} clips to learn from, {len(val)} held back to test ({mins:.1f} min of video).")

    # Always start from the standard model, never from an earlier trained one.
    reader = LipReader("configs/LRS3_V_WER19.1.ini", beam_size=a.beam, nbest=1, threads=cfg["threads"])
    model = reader.model.model

    log("Testing the base model on your held-back clips...")
    progress(stage="testing", note="Testing the standard model on your recordings")
    t = time.perf_counter()
    base_wer, examples, base_rates = evaluate(reader, val)
    log(f"Base model: {fmt(base_rates)} of words wrong ({time.perf_counter() - t:.0f} s)")
    total_steps = len(train) * a.epochs
    progress(stage="training", base=base_wer, round=1, rounds=a.epochs, done=0, total=total_steps, eta_min=None)
    for ref, hyp in examples[:3]:
        log(f"   said: {ref}\n            read: {hyp}")

    named = [(n, p) for n, p in model.named_parameters() if a.train_decoder or not n.startswith("decoder.")]
    for n, p in model.named_parameters():
        p.requires_grad = a.train_decoder or not n.startswith("decoder.")
    params = [p for _, p in named]
    front = [p for n, p in named if n.startswith("encoder.frontend.")]
    rest = [p for n, p in named if not n.startswith("encoder.frontend.")]
    opt = torch.optim.AdamW([{"params": front, "lr": a.lr_front}, {"params": rest, "lr": a.lr}],
                            weight_decay=0.01)
    log(f"Training {sum(p.numel() for p in params) / 1e6:.0f}M of "
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M weights, {a.epochs} rounds.")

    best_wer, best_state, best_rates = base_wer, None, base_rates
    prev_wer = base_wer
    for ep in range(1, a.epochs + 1):
        set_train_mode(model, a.train_decoder)
        random.shuffle(train)
        t0, total = time.perf_counter(), 0.0
        opt.zero_grad()
        for k, it in enumerate(train, 1):
            loss = loss_for(model, to_input(it["crops"], train=True), it["ids"]) / a.accum
            loss.backward()
            total += loss.item() * a.accum
            if k % a.accum == 0 or k == len(train):
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                opt.zero_grad()
            if k % 10 == 0 or k == len(train):
                per = (time.perf_counter() - t0) / k
                left = per * (len(train) - k + (a.epochs - ep) * len(train))
                log(f"round {ep}/{a.epochs}  clip {k}/{len(train)}  loss {total / k:.2f}  "
                    f"{per:.1f} s per clip, about {left / 60:.0f} min to go")
                progress(stage="training", base=base_wer, best=best_wer, round=ep, rounds=a.epochs,
                         done=(ep - 1) * len(train) + k, total=total_steps, eta_min=round(left / 60))
        ep_wer, examples, rates = evaluate(reader, val)
        better = ep_wer < best_wer
        log(f"round {ep}: {fmt(rates)} of words wrong (base {fmt(base_rates)}){'  BEST so far' if better else ''}")
        for ref, hyp in examples[:2]:
            log(f"   said: {ref}\n            read: {hyp}")
        if better:
            best_wer, best_rates = ep_wer, rates
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep > 1 and ep_wer >= prev_wer:
            log("Worse than the round before; stopping here so it does not over-learn.")
            break
        prev_wer = ep_wer

    if a.smoke:
        log("Smoke test done (nothing saved).")
        return
    def worse(k):
        return best_rates.get(k) is not None and base_rates.get(k) is not None and best_rates[k] > base_rates[k]

    # Real dictation is the point: a model that only wins on scripted sentences is not used.
    # Below about 30 test words a single slip decides it, so the rule waits until then.
    real_words = sum(len(it["ref"].split()) for it in val if it.get("real"))
    real_worse = worse("real") and real_words >= 30
    if worse("real") and not real_worse:
        log(f"Worse on your real dictations, but only {real_words} test words, so not counted yet.")
    if best_state is not None and (base_wer - best_wer < a.min_gain or worse("turned") or real_worse):
        log(f"Best round {fmt(best_rates)} vs base {fmt(base_rates)}: not clearly better, so not switching.")
        best_state = None
    if best_state is None:
        log(f"No round clearly beat the base model ({base_wer:.1%}). Nothing changed. Record more and try again.")
        save_result(outcome="no gain", base_wer=base_wer, best_wer=best_wer, clips=len(items), switched=False)
        progress(stage="done", note="No improvement yet. Record more sentences and try again.")
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.save(best_state, os.path.join(OUT_DIR, "model.pth"))
    shutil.copy(os.path.join(BASE_DIR, "model.json"), os.path.join(OUT_DIR, "model.json"))
    with open(os.path.join(ROOT, "configs", "LRS3_V_WER19.1.ini"), encoding="utf-8") as f:
        ini = f.read().replace("models/LRS3_V_WER19.1/", "models/JOSH/")
    with open(OUT_INI, "w", encoding="utf-8") as f:
        f.write(ini)
    log(f"Saved your model: {best_wer:.1%} wrong vs {base_wer:.1%} for the base model.")
    if not a.no_switch:
        path = os.path.join(ROOT, "config.json")
        conf = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
        conf["model_config"] = "configs/josh.ini"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(conf, f, indent=2)
        log("The app now uses your model.")
    save_result(outcome="improved", base_wer=base_wer, best_wer=best_wer, clips=len(items), switched=not a.no_switch,
                base_rates=base_rates, best_rates=best_rates)
    progress(stage="done", note=f"Done: {best_wer:.0%} of words wrong, was {base_wer:.0%}.")


if __name__ == "__main__":
    os.chdir(ROOT)
    if not runstate.claim("teach"):
        log("Teaching is already running.")
        sys.exit(0)
    try:
        main()
    except Exception as e:
        progress(stage="done", note=f"Stopped with an error: {e}")
        raise
