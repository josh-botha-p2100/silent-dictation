"""Compare speech-to-text models for voice mode: time per take and words wrong.

    python tools/evalvoice.py record            # read 10 sentences into benchmarks/voice/
    python tools/evalvoice.py run               # every model whose files are present
    python tools/evalvoice.py run --models whisper-small,parakeet-0.6b --repeat 5

Clips live in benchmarks/voice/ (gitignored): NN.wav (16 kHz mono) plus clips.jsonl with the
text that was read. Any other folder with the same layout works through --clips.

Latency is the median of --repeat runs per clip after one warm-up call, measured on audio
already in memory (the same point where dictate.py calls the recogniser). WER is word
errors / reference words after lower-casing and dropping punctuation, summed over clips.
"Names" counts the custom words (config "words") that came out spelled exactly right.
"WER fixed" scores the text after the clean-up's local, offline first step (sd/textclean:
clean_local + apply_words, which turns "core IQ" into "CoreIQ"); Claude runs after that.
"""
import argparse
import json
import os
import re
import statistics
import sys
import time
import wave

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

RATE = 16000
CLIPS = os.path.join(ROOT, "benchmarks", "voice")
MODELS = os.path.join(ROOT, "models")

# About 3 s and about 10 s each when read at a normal pace. Work messages in Josh's style,
# with a few of the custom words, because those are what the clean-up has to repair.
SENTENCES = [
    "Can you send me the updated report before lunch?",
    "Sam wants the Power BI changes done today.",
    "I'll call you back after the Teams meeting.",
    "Please check the totals in the Excel sheet.",
    "The CoreIQ demo went really well this morning.",
    "Hi Jonny, I've finished the dashboard changes we talked about yesterday, so could you have "
    "a look when you get a chance and let me know if anything needs fixing?",
    "The client asked whether we can move the forecast review to Thursday afternoon, because "
    "their finance team is still waiting on the final numbers from the auditors.",
    "Before we ship the new version, I want to run the full test suite again and make sure the "
    "sign in flow works on both the desktop app and the website.",
    "Thanks for the feedback on the board pack, I've tightened the commentary, fixed the chart "
    "colours, and added a short summary page at the front for the directors.",
    "Let's keep the meeting short tomorrow, just a quick update on the CoreIQ rollout, any "
    "blockers from the data team, and what we need from Sam before Friday.",
]


# ---------------------------------------------------------------- scoring

_NUMS = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
         "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten"}
_SPELL = {"colors": "colours", "color": "colour", "signin": "sign in", "sign-in": "sign in"}


def normalise(text):
    """Lower case, US/UK spelling folded, punctuation dropped, apostrophes kept inside words."""
    text = text.lower().replace("’", "'")
    text = re.sub(r"[-/]", " ", text)
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    words = []
    for w in text.split():
        w = w.strip("'")
        if not w:
            continue
        w = _SPELL.get(w, _NUMS.get(w, w))
        words.extend(w.split())
    return words


def edit_distance(ref, hyp):
    """Word-level Levenshtein distance (substitutions + insertions + deletions)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def names_found(ref_text, hyp_text, words):
    """(found, expected): custom words in the reference that appear exactly in the output."""
    expected = [w for w in words if w.lower() in ref_text.lower()]
    found = [w for w in expected if re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", hyp_text)]
    return len(found), len(expected)


# ---------------------------------------------------------------- models

class WhisperModel:
    """faster-whisper, exactly as sd/voice.py calls it (greedy, VAD on, words as prompt)."""

    def __init__(self, folder, threads):
        from sd.voice import Whisper

        self.inner = Whisper(model_dir=os.path.join(MODELS, folder), threads=threads)
        self.folder = folder

    def available(self):
        return self.inner.available()

    def load(self):
        self.inner.load()

    def transcribe(self, audio, words):
        return self.inner.transcribe(audio, words)[0]


class SherpaModel:
    """sherpa-onnx offline recogniser (Parakeet, Moonshine). No VAD: the clips are speech."""

    def __init__(self, folder, kind, threads):
        self.dir = os.path.join(MODELS, folder)
        self.kind = kind
        self.threads = threads
        self.rec = None

    def _find(self, *stems):
        """First file in the model folder starting with a stem, int8 copies preferred."""
        if not os.path.isdir(self.dir):
            return None
        names = sorted(os.listdir(self.dir), key=lambda n: ("int8" not in n, n))
        for stem in stems:
            for n in names:
                if n.startswith(stem) and n.endswith((".onnx", ".ort")):
                    return os.path.join(self.dir, n)
        return None

    def available(self):
        if not os.path.isfile(os.path.join(self.dir, "tokens.txt")):
            return False
        if self.kind == "transducer":
            return all(self._find(s) for s in ("encoder", "decoder", "joiner"))
        if self.kind == "moonshine":
            return bool(self._find("encoder"))
        return bool(self._find("model"))

    def load(self):
        import sherpa_onnx as so

        tokens = os.path.join(self.dir, "tokens.txt")
        common = dict(tokens=tokens, num_threads=self.threads, debug=False)
        if self.kind == "transducer":
            self.rec = so.OfflineRecognizer.from_transducer(
                encoder=self._find("encoder"), decoder=self._find("decoder"), joiner=self._find("joiner"),
                model_type="nemo_transducer", decoding_method="greedy_search", **common)
        elif self.kind == "ctc":
            self.rec = so.OfflineRecognizer.from_nemo_ctc(model=self._find("model"), **common)
        elif self.kind == "moonshine":
            pre = self._find("preprocess")
            if pre:  # Moonshine v1 export: four graphs
                self.rec = so.OfflineRecognizer.from_moonshine(
                    preprocessor=pre, encoder=self._find("encoder"),
                    uncached_decoder=self._find("uncached_decode", "uncached"),
                    cached_decoder=self._find("cached_decode", "cached"), **common)
            else:  # 2026 export: encoder + merged decoder
                self.rec = so.OfflineRecognizer.from_moonshine_v2(
                    encoder=self._find("encoder"), decoder=self._find("decoder"), **common)
        else:
            raise ValueError(self.kind)

    def transcribe(self, audio, words):
        stream = self.rec.create_stream()
        stream.accept_waveform(RATE, audio)
        self.rec.decode_stream(stream)
        return stream.result.text.strip()


def registry(threads):
    """Name -> model. A model whose files are missing is skipped, not an error."""
    return {
        "whisper-small": WhisperModel("whisper-small.en", threads),
        "whisper-base": WhisperModel("whisper-base.en", threads),
        "parakeet-0.6b": SherpaModel("parakeet-tdt-0.6b-v2", "transducer", threads),
        "parakeet-110m": SherpaModel("parakeet-tdt-110m", "transducer", threads),
        "moonshine-base": SherpaModel("moonshine-base-en", "moonshine", threads),
    }


# ---------------------------------------------------------------- clips

def read_wav(path):
    with wave.open(path) as w:
        if w.getframerate() != RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: need 16 kHz mono 16-bit")
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def write_wav(path, audio):
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def load_clips(folder):
    index = os.path.join(folder, "clips.jsonl")
    if not os.path.isfile(index):
        sys.exit(f"No clips in {folder}. Record some with: python tools/evalvoice.py record")
    clips = []
    with open(index, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                audio = read_wav(os.path.join(folder, row["file"]))
                clips.append({"file": row["file"], "text": row["text"], "audio": audio,
                              "seconds": audio.size / RATE})
    return clips


# ---------------------------------------------------------------- record

def record(folder, start_at=1):
    """Josh reads each sentence. Runs in his own terminal: nothing here moves window focus."""
    from sd.mic import Mic

    os.makedirs(folder, exist_ok=True)
    index = os.path.join(folder, "clips.jsonl")
    done = {}
    if os.path.isfile(index):
        with open(index, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    done[row["file"]] = row
    mic = Mic()
    print(f"Saving to {folder}\nEach sentence: Enter to start, read it, Enter to stop. "
          "Then Enter for the next one, r to redo, q to quit.\n")
    n = start_at
    while n <= len(SENTENCES):
        text = SENTENCES[n - 1]
        name = f"{n:02d}.wav"
        print(f"[{n}/{len(SENTENCES)}] {'short' if len(text) < 60 else 'long'}{'  (recorded before)' if name in done else ''}")
        print(f'    "{text}"')
        if input("    Enter to start (q quits) > ").strip().lower() == "q":
            break
        if not mic.start():
            sys.exit(f"Microphone error: {mic.error}")
        time.sleep(0.05)
        input("    Recording... Enter to stop > ")
        time.sleep(0.25)  # keep the tail of the last word
        audio = mic.stop()
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        print(f"    {audio.size / RATE:.1f} s, peak {peak:.2f}{'  (very quiet)' if peak < 0.05 else ''}")
        answer = input("    Enter = keep and next, r = redo > ").strip().lower()
        if answer == "r":
            continue
        write_wav(os.path.join(folder, name), audio)
        done[name] = {"file": name, "text": text}
        with open(index, "w", encoding="utf-8") as f:
            for key in sorted(done):
                f.write(json.dumps(done[key]) + "\n")
        n += 1
    print(f"\n{len(done)} clips saved in {folder}.")


# ---------------------------------------------------------------- run

def run(args):
    clips = load_clips(args.clips)
    from sd.config import load as load_config
    from sd.textclean import apply_words, clean_local

    words = load_config().get("words", []) if not args.no_words else []
    models = registry(args.threads)
    names = args.models.split(",") if args.models else list(models)
    print(f"{len(clips)} clips, {sum(c['seconds'] for c in clips):.0f} s of audio, "
          f"{args.repeat} timed runs each, {args.threads} threads\n")
    results = []
    for name in names:
        model = models.get(name)
        if model is None:
            print(f"{name}: unknown model")
            continue
        if not model.available():
            print(f"{name}: files not in models/, skipped")
            continue
        t = time.perf_counter()
        model.load()
        load_s = time.perf_counter() - t
        model.transcribe(clips[0]["audio"], words)  # warm-up: first call pays one-time costs
        errors = ref_words = found = expected = fixed_errors = fixed_found = 0
        rows = []
        for clip in clips:
            times, text = [], ""
            for _ in range(args.repeat):
                t = time.perf_counter()
                text = model.transcribe(clip["audio"], words)
                times.append((time.perf_counter() - t) * 1000)
            ref = normalise(clip["text"])
            e = edit_distance(ref, normalise(text))
            fixed = apply_words(clean_local(text), words)
            fe = edit_distance(ref, normalise(fixed))
            f_, x_ = names_found(clip["text"], text, words)
            ff, _ = names_found(clip["text"], fixed, words)
            errors, ref_words, found, expected = errors + e, ref_words + len(ref), found + f_, expected + x_
            fixed_errors, fixed_found = fixed_errors + fe, fixed_found + ff
            rows.append({"file": clip["file"], "seconds": round(clip["seconds"], 2),
                         "ms": round(statistics.median(times)), "errors": e, "fixed_errors": fe,
                         "words": len(ref), "text": text, "fixed": fixed})
            if args.verbose:
                print(f"  {clip['file']} {clip['seconds']:4.1f}s {statistics.median(times):6.0f} ms  "
                      f"{e} wrong ({fe} fixed)  {text}")
        short = [r["ms"] for r in rows if r["seconds"] < 6]
        long_ = [r["ms"] for r in rows if r["seconds"] >= 6]
        summary = {"model": name, "load_s": round(load_s, 1),
                   "short_ms": round(statistics.median(short)) if short else None,
                   "short_s": round(statistics.median([r["seconds"] for r in rows if r["seconds"] < 6]), 1) if short else None,
                   "long_ms": round(statistics.median(long_)) if long_ else None,
                   "long_s": round(statistics.median([r["seconds"] for r in rows if r["seconds"] >= 6]), 1) if long_ else None,
                   "wer": round(100 * errors / max(1, ref_words), 1), "errors": errors, "words": ref_words,
                   "wer_fixed": round(100 * fixed_errors / max(1, ref_words), 1),
                   "names": f"{found}/{expected}", "names_fixed": f"{fixed_found}/{expected}", "clips": rows}
        results.append(summary)
        print(f"{name:15s} load {load_s:4.1f} s | short {summary['short_ms']} ms | long {summary['long_ms']} ms | "
              f"WER {summary['wer']}% ({errors}/{ref_words}), fixed {summary['wer_fixed']}% | "
              f"names {found}/{expected}, fixed {fixed_found}/{expected}")
        del model
    if results:
        print("\n| Model | Load | Short take | Long take | WER | WER fixed | Names fixed |\n|---|---|---|---|---|---|---|")
        for r in results:
            short = f"{r['short_ms']} ms ({r['short_s']} s)" if r["short_ms"] is not None else "-"
            long_ = f"{r['long_ms']} ms ({r['long_s']} s)" if r["long_ms"] is not None else "-"
            print(f"| {r['model']} | {r['load_s']} s | {short} | {long_} | {r['wer']}% | {r['wer_fixed']}% | "
                  f"{r['names_fixed']} |")
        out = args.out or os.path.join(args.clips, f"results-{time.strftime('%Y%m%d-%H%M')}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"clips": args.clips, "repeat": args.repeat, "threads": args.threads,
                       "results": results}, f, indent=1)
        print(f"\nSaved {out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")
    r = sub.add_parser("record", help="read the test sentences into the clips folder")
    r.add_argument("--clips", default=CLIPS)
    r.add_argument("--from", dest="start_at", type=int, default=1, help="start at sentence N")
    e = sub.add_parser("run", help="time and score every model that is present")
    e.add_argument("--clips", default=CLIPS)
    e.add_argument("--models", default="", help="comma list; default all present")
    e.add_argument("--repeat", type=int, default=3)
    e.add_argument("--threads", type=int, default=8)
    e.add_argument("--no-words", action="store_true", help="give Whisper no word prompt")
    e.add_argument("--out", default="")
    e.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "record":
        record(args.clips, args.start_at)
    elif args.cmd == "run":
        run(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
