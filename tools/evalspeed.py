"""Speed and accuracy of decoding options on your held-back training clips (every 6th).

    .venv\\Scripts\\python.exe tools\\evalspeed.py
"""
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

from sd.engine import LipReader  # noqa: E402
from pipelines.model import get_beam_search_decoder  # noqa: E402
from train_finetune import normalise, to_input, wer  # noqa: E402

LM = ("benchmarks/LRS3/language_models/lm_en_subword/model.pth",
      "benchmarks/LRS3/language_models/lm_en_subword/model.json")


def clips():
    recs = [json.loads(line) for line in open("training/labels.jsonl", encoding="utf-8") if line.strip()]
    out = []
    for r in recs[::6]:
        out.append({"ref": normalise(r["text"]), "crops": np.load(f"training/clips/{r['id']}.npz")["crops"]})
    return out


def build(reader, beam, lm, int8):
    model = reader.model.model
    if int8:
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    bs = get_beam_search_decoder(model, reader.model.token_list, LM[0] if lm else None, LM[1] if lm else None,
                                 0.0, 0.1, 0.3 if lm else 0.0, beam)
    if int8 and lm:
        q = torch.ao.quantization.quantize_dynamic(bs.full_scorers["lm"], {torch.nn.Linear, torch.nn.LSTM},
                                                   dtype=torch.qint8)
        bs.full_scorers["lm"] = bs.scorers["lm"] = q
        bs.nn_dict = torch.nn.ModuleDict({k: v for k, v in bs.scorers.items() if isinstance(v, torch.nn.Module)})
    bs.eval()
    return model, bs


def run(label, reader, items, beam, lm, int8):
    model, bs = build(reader, beam, lm, int8)
    errs = words = 0
    t_all = 0.0
    for it in items:
        x = to_input(it["crops"], train=False)
        t = time.perf_counter()
        with torch.inference_mode():
            hyps = bs(model.encode(x))
        t_all += time.perf_counter() - t
        ids = hyps[0].yseq.tolist()[1:]
        hyp = "".join(reader.model.token_list[i] for i in ids).replace("<eos>", "").replace("▁", " ")
        e, n = wer(it["ref"], normalise(hyp))
        errs, words = errs + e, words + n
    secs = sum(len(it["crops"]) for it in items) / 25
    print(f"{label:<34} {errs / words:6.1%} wrong   {t_all / len(items):5.2f} s per clip   "
          f"({t_all / secs:.2f} s per second of video)", flush=True)


def main():
    items = clips()
    print(f"{len(items)} clips, {sum(len(i['crops']) for i in items) / 25:.0f} s of video\n", flush=True)
    std = LipReader("configs/LRS3_V_WER19.1.ini", beam_size=10, threads=8)
    for label, beam, lm, int8 in [
        ("standard  beam 10  (today)", 10, True, False),
        ("standard  beam 5", 5, True, False),
        ("standard  beam 10  int8", 10, True, True),
        ("standard  beam 5   int8", 5, True, True),
        ("standard  beam 5   int8  no LM", 5, False, True),
    ]:
        run(label, std, items, beam, lm, int8)
    if os.path.isfile("configs/josh.ini"):
        mine = LipReader("configs/josh.ini", beam_size=10, threads=8)
        run("yours     beam 10  (speed only)", mine, items, 10, True, False)


if __name__ == "__main__":
    main()
