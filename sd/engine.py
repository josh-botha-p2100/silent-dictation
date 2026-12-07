"""Lip-reading engine: grey frames + face keypoints in, N-best text out.

Wraps the Auto-AVSR visual model that Chaplin ships (pipelines/, espnet/), with three changes:
- frames come from memory, never from a video file on disk;
- frames are resampled by timestamp to the 25 fps the model was trained on
  (Chaplin fed it 16 fps, so lips looked about 1.5x too fast);
- it returns the top N guesses, not only the best one, so the clean-up can choose.
"""
import os
import sys
import time
from configparser import ConfigParser

import numpy as np
import torch

from .config import ROOT
from .fastdecode import MemoryCache, ctc_rescore

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

MODEL_FPS = 25.0
MEAN, STD = 0.421, 0.165


def _path(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


class FaceFinder:
    """MediaPipe face detection: 4 keypoints (right eye, left eye, nose tip, mouth centre)."""

    def __init__(self):
        import mediapipe as mp

        fd = mp.solutions.face_detection
        self._short = fd.FaceDetection(min_detection_confidence=0.5, model_selection=0)
        self._full = fd.FaceDetection(min_detection_confidence=0.5, model_selection=1)

    def find(self, rgb):
        """Return a (4, 2) array of pixel keypoints for the largest face, or None."""
        for det in (self._short, self._full):
            res = det.process(rgb)
            if res.detections:
                break
        else:
            return None
        h, w = rgb.shape[:2]
        best, best_area = None, -1.0
        for d in res.detections:
            box = d.location_data.relative_bounding_box
            area = box.width * box.height
            if area > best_area:
                kp = d.location_data.relative_keypoints
                best = np.array([[kp[i].x * w, kp[i].y * h] for i in range(4)], dtype=np.float64)
                best_area = area
        return best


def head_turn(kp):
    """How far the head is turned left or right: the nose's sideways offset from between the
    eyes, as a share of the eye distance. 0 is facing the camera; about 0.3 is roughly 25 to
    30 degrees, which is typical with a laptop camera beside a main screen."""
    if kp is None:
        return 0.0
    right_eye, left_eye, nose = kp[0], kp[1], kp[2]
    dist = float(np.linalg.norm(left_eye - right_eye)) or 1.0
    return float((nose[0] - (right_eye[0] + left_eye[0]) / 2) / dist)


def resample(timestamps, n_frames, fps=MODEL_FPS):
    """Indices that turn frames captured at any rate into a steady `fps` sequence."""
    ts = np.asarray(timestamps, dtype=np.float64)
    if ts.ndim != 1 or len(ts) != n_frames:
        raise ValueError("Every captured frame needs one timestamp")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Frame rate must be positive")
    if n_frames == 0:
        return np.array([], dtype=np.int64)
    if not np.all(np.isfinite(ts)) or np.any(np.diff(ts) < 0):
        raise ValueError("Capture timestamps must be finite and ordered")
    duration = ts[-1] - ts[0]
    n_out = max(1, int(round(duration * fps)) + 1)
    targets = ts[0] + np.arange(n_out) / fps
    idx = np.searchsorted(ts, targets)
    idx = np.clip(idx, 1, len(ts) - 1) if len(ts) > 1 else np.zeros_like(idx)
    if len(ts) > 1:
        left_closer = (targets - ts[idx - 1]) <= (ts[idx] - targets)
        idx = np.where(left_closer, idx - 1, idx)
    return idx.astype(np.int64)


class LipReader:
    last_decoder = None  # "beam" or "ctc_rescore": which path decoded the last take
    last_crops = None  # the last take's 96x96 mouth crops, kept so "fix last" can save them

    def __init__(self, model_config, beam_size=10, nbest=5, threads=8, device="cpu", int8=False, use_lm=True,
                 fast_after_s=4.0, length_bonus=0.5):
        torch.set_num_threads(threads)
        from pipelines.model import AVSR, get_beam_search_decoder
        from pipelines.detectors.mediapipe.video_process import VideoProcess

        cfg = ConfigParser()
        cfg.read(_path(model_config))
        self.device = device
        self.nbest = nbest
        self.model = AVSR(
            "video",
            _path(cfg.get("model", "model_path")),
            _path(cfg.get("model", "model_conf")),
            _path(cfg.get("model", "rnnlm")),
            _path(cfg.get("model", "rnnlm_conf")),
            cfg.getfloat("decode", "penalty"),
            cfg.getfloat("decode", "ctc_weight"),
            cfg.getfloat("decode", "lm_weight"),
            beam_size,
            device,
        )
        if int8 or not use_lm:
            # Faster CPU decoding: 8-bit weights for the big matrix maths, and/or no separate
            # language model. tools/evalspeed.py measures what each costs in accuracy.
            model = self.model.model
            if int8:
                model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
            rnnlm = _path(cfg.get("model", "rnnlm")) if use_lm else None
            rnnlm_conf = _path(cfg.get("model", "rnnlm_conf")) if use_lm else None
            bs = get_beam_search_decoder(model, self.model.token_list, rnnlm, rnnlm_conf,
                                         cfg.getfloat("decode", "penalty"), cfg.getfloat("decode", "ctc_weight"),
                                         cfg.getfloat("decode", "lm_weight") if use_lm else 0.0, beam_size)
            if int8 and use_lm:
                q = torch.ao.quantization.quantize_dynamic(bs.full_scorers["lm"], {torch.nn.Linear, torch.nn.LSTM},
                                                           dtype=torch.qint8)
                bs.full_scorers["lm"] = bs.scorers["lm"] = q
                bs.nn_dict = torch.nn.ModuleDict(
                    {k: v for k, v in bs.scorers.items() if isinstance(v, torch.nn.Module)})
            self.model.model = model
            self.model.beam_search = bs.eval()
        # Speed (sd/fastdecode.py): project the encoder output once per take, not once per
        # beam per step; long takes use CTC candidates + one rescoring pass.
        self.memcache = MemoryCache(self.model.model.decoder)
        self.lm = self.model.beam_search.full_scorers.get("lm")
        self.lm_weight = cfg.getfloat("decode", "lm_weight") if use_lm else 0.0
        self.fast_after_frames = int(fast_after_s * MODEL_FPS) if fast_after_s and fast_after_s > 0 else None
        self.length_bonus = float(length_bonus or 0.0)
        # Frames are stored grey already, so the crop must not convert again.
        self.crop = VideoProcess(convert_gray=False)

    def mouth_crops(self, grey_frames, keypoints):
        """(T, 96, 96) uint8 mouth patches, or None when no face was found at all."""
        lms = [None if k is None else np.array(k, dtype=np.float64) for k in keypoints]
        return self.crop(np.asarray(grey_frames), lms)

    def to_tensor(self, crops):
        x = torch.from_numpy(np.ascontiguousarray(crops)).float() / 255.0  # T, 96, 96
        t, h, w = x.shape
        top, left = (h - 88) // 2, (w - 88) // 2
        x = x[:, top : top + 88, left : left + 88]
        x = (x - MEAN) / STD
        return x.unsqueeze(0)  # 1, T, 88, 88 (channel first, as Chaplin's transform)

    def _token_seqs(self, enc, fast):
        """[(token ids, score)] best first, from the beam search or the fast path."""
        self.memcache.reset()  # a take must never reuse the previous take's memory
        try:
            if fast:
                self.last_decoder = "ctc_rescore"
                ranked = ctc_rescore(self.model.model, self.lm, enc, self.model.model.odim - 1,
                                     lm_weight=self.lm_weight)
                return [(ids, score) for ids, score in ranked]
            self.last_decoder = "beam"
            eos = self.model.model.odim - 1
            seqs = []
            for h in self.model.beam_search(enc):
                ids = h.yseq.tolist()[1:]
                n = len(ids) - (1 if ids and ids[-1] == eos else 0)
                # The model favours guesses that drop the end of a sentence; a small bonus per
                # token re-ranks its top guesses (tools/evalclean.py, 4 Dec: 31.5% -> 29.0%).
                seqs.append((ids, float(h.score) + self.length_bonus * n))
            return sorted(seqs, key=lambda s: -s[1])
        finally:
            self.memcache.reset()

    def decode(self, x, fast=None):
        """Top-N guesses as [(text, score)], best first. fast=None picks by take length."""
        with torch.inference_mode():
            enc = self.model.model.encode(x.to(self.device))
            if fast is None:
                fast = self.fast_after_frames is not None and enc.size(0) >= self.fast_after_frames
            seqs = self._token_seqs(enc, fast)
        out, seen = [], set()
        for yseq, score in seqs:
            ids = [int(i) for i in yseq]
            toks = [self.model.token_list[i] for i in ids]
            text = "".join(toks).replace("<eos>", "").replace("▁", " ").strip()
            text = " ".join(text.split())
            if text and text not in seen:
                seen.add(text)
                out.append((text, float(score)))
            if len(out) >= self.nbest:
                break
        return out

    def touch(self):
        """Run a tiny clip through every part of the model. When the PC is short of memory,
        Windows moves idle model weights to disk; this pulls them back while you are still
        mouthing, so the real read does not wait for the disk. The fast path passes through
        the encoder, CTC, decoder and language model once, which touches every weight the
        beam search uses, without the step-by-step search."""
        t = time.perf_counter()
        crops = np.full((12, 96, 96), 128, dtype=np.uint8)
        self.decode(self.to_tensor(crops), fast=True)
        return int((time.perf_counter() - t) * 1000)

    def read(self, grey_frames, keypoints, timestamps):
        """Full path from a recording to guesses. Returns (guesses, stats)."""
        stats = {"captured": len(grey_frames)}
        self.last_crops = None
        t0 = time.perf_counter()
        if len(keypoints) != len(grey_frames):
            return [], {**stats, "error": "incomplete recording"}
        try:
            idx = resample(timestamps, len(grey_frames))
        except ValueError:
            return [], {**stats, "error": "invalid capture timing"}
        # A stalled camera must not turn half a second of missing movement into
        # repeated still frames. The model otherwise confidently fills in words.
        gaps = np.diff(timestamps)
        stats["capture_gap_ms"] = round(float(max(gaps, default=0)) * 1000)
        if stats["capture_gap_ms"] > 500:
            return [], {**stats, "error": "camera frames missing"}
        frames = [grey_frames[i] for i in idx]
        kps = []
        for i in idx:
            kp = keypoints[i]
            if kp is not None:
                kp = np.asarray(kp, dtype=np.float64)
                if kp.shape != (4, 2) or not np.isfinite(kp).all() or np.linalg.norm(kp[1] - kp[0]) < 1:
                    kp = None
            kps.append(kp)
        stats["frames_25fps"] = len(frames)
        stats["face_ratio"] = round(sum(k is not None for k in kps) / max(1, len(kps)), 2)
        turns = [head_turn(k) for k in kps if k is not None]
        stats["head_turn"] = round(float(np.median(turns)), 2) if turns else None
        if stats["face_ratio"] == 0:
            return [], {**stats, "error": "no face"}
        # The upstream cropper interpolates every missing landmark, even when a
        # face appears in just one frame. Only bridge brief detection dropouts.
        missing_run = longest_missing = 0
        for kp in kps:
            missing_run = missing_run + 1 if kp is None else 0
            longest_missing = max(longest_missing, missing_run)
        stats["face_gap_ms"] = round(longest_missing / MODEL_FPS * 1000)
        if stats["face_ratio"] < 0.6 or stats["face_gap_ms"] > 500:
            return [], {**stats, "error": "face tracking lost"}
        try:
            crops = self.mouth_crops(frames, kps)
        except Exception:
            return [], {**stats, "error": "mouth crop failed"}
        if crops is None or crops.shape != (len(frames), 96, 96):
            return [], {**stats, "error": "mouth crop failed"}
        self.last_crops = crops
        stats["crop_ms"] = int((time.perf_counter() - t0) * 1000)
        if len(crops) >= MODEL_FPS:
            changes = np.mean(np.abs(np.diff(crops.astype(np.float32), axis=0)), axis=(1, 2))
            stats["mouth_change"] = round(float(np.percentile(changes, 90)), 3)
            # This only rejects a near-frozen image, not quiet or subtle speech.
            # The 200 local training takes measured >=3.137 on this 0..255 scale.
            if stats["mouth_change"] < 0.15:
                return [], {**stats, "error": "no mouth movement"}
        t1 = time.perf_counter()
        guesses = self.decode(self.to_tensor(crops))
        stats["model_ms"] = int((time.perf_counter() - t1) * 1000)
        stats["decoder"] = self.last_decoder
        return guesses, stats
