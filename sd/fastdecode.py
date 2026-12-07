"""Faster lip decoding, measured on Josh's held-out takes (tools/evaldecode.py).

Two changes to how the Auto-AVSR model turns its encoder output into words:

1. MemoryCache: the decoder's cross-attention projects the whole encoder output into keys
   and values on every beam-search step, once per beam. The encoder output does not change
   during a take, so it is projected once (from one beam) and reused. The maths is the same,
   so the guesses are identical; 10 s takes decode about 2x faster.

2. ctc_rescore: for long takes, find 10 candidate sentences with a CTC prefix beam search
   (milliseconds), then score all of them in one pass of the attention decoder and the
   language model, instead of growing them token by token. On 10 s takes this matched the
   beam search (34.6% vs 34.2% words wrong) in 0.8 s instead of 14.8 s. On 2 to 3 s takes it
   was 6 points worse, so short takes keep the beam search.
"""
import math
import types
from collections import defaultdict

import numpy as np
import torch

from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask

NEG = -1e30


class MemoryCache:
    """Reuse the decoder's projection of the encoder output within one take.

    Only expanded memory (one encoder output shared by every beam, stride 0 on the batch
    axis) takes the cached path. Training and any batch of different takes use the original
    maths. Call reset() before every take so one take never reuses another's memory.
    """

    def __init__(self, decoder):
        self.layers = [layer.src_attn for layer in decoder.decoders]
        for attn in self.layers:
            attn._sd_cache = None
            attn._sd_original_qkv = attn.forward_qkv
            attn.forward_qkv = types.MethodType(_cached_qkv, attn)

    def reset(self):
        for attn in self.layers:
            attn._sd_cache = None


def _cached_qkv(self, query, key, value):
    shared = (key is value and key.dim() == 3 and key.size(0) >= 1 and key.stride(0) == 0)
    if not shared:
        return self._sd_original_qkv(query, key, value)
    n_batch = query.size(0)
    q = self.linear_q(query).view(n_batch, -1, self.h, self.d_k).transpose(1, 2)
    tag = (key.data_ptr(), tuple(key.shape[1:]))
    if self._sd_cache is None or self._sd_cache[0] != tag:
        k = self.linear_k(key[:1]).view(1, -1, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(value[:1]).view(1, -1, self.h, self.d_k).transpose(1, 2)
        self._sd_cache = (tag, k, v)
    _, k, v = self._sd_cache
    return q, k.expand(n_batch, -1, -1, -1), v.expand(n_batch, -1, -1, -1)


def _lse(a, b):
    if a < b:
        a, b = b, a
    return a if b <= NEG else a + math.log1p(math.exp(b - a))


def ctc_prefix_beam(logp, beam=10, topk=8, blank=0, skip=(), floor=-12.0):
    """CTC prefix beam search. logp: (T, V) numpy log-probs.
    Returns [(token id tuple, log prob)], best first."""
    beams = {(): (0.0, NEG)}  # prefix -> (ends in blank, ends in a token)
    if logp.shape[0] == 0:
        return [((), 0.0)]
    k = min(topk, logp.shape[1] - 1)
    top = np.argpartition(-logp, k, axis=1)[:, :k]
    for t in range(logp.shape[0]):
        row = logp[t]
        nxt = defaultdict(lambda: [NEG, NEG])
        cands = [int(c) for c in top[t] if row[c] > floor and int(c) not in skip]
        if blank not in cands:
            cands.append(blank)
        for prefix, (pb, pnb) in beams.items():
            total = _lse(pb, pnb)
            last = prefix[-1] if prefix else None
            for c in cands:
                p = float(row[c])
                if c == blank:
                    e = nxt[prefix]
                    e[0] = _lse(e[0], total + p)
                elif c == last:
                    e = nxt[prefix]  # the same token held: still the same prefix
                    e[1] = _lse(e[1], pnb + p)
                    e = nxt[prefix + (c,)]  # the token again after a blank: a new one
                    e[1] = _lse(e[1], pb + p)
                else:
                    e = nxt[prefix + (c,)]
                    e[1] = _lse(e[1], total + p)
        beams = dict(sorted(nxt.items(), key=lambda kv: -_lse(*kv[1]))[:beam])
    return [(k_, _lse(*v)) for k_, v in beams.items()]


def _pad(hyps, sos, pad):
    n, length = len(hyps), max(len(h) for h in hyps) + 1
    x = torch.full((n, length), pad, dtype=torch.long)
    x[:, 0] = sos
    for i, h in enumerate(hyps):
        if h:
            x[i, 1:len(h) + 1] = torch.tensor(h, dtype=torch.long)
    return x


def _sequence_logp(logits, hyps, eos):
    lp = torch.log_softmax(logits, -1)
    out = []
    for i, h in enumerate(hyps):
        tgt = torch.tensor(list(h) + [eos], dtype=torch.long)
        out.append(float(lp[i, torch.arange(len(tgt)), tgt].sum()))
    return out


def decoder_scores(model, enc, hyps, sos, eos):
    """Teacher-forced attention-decoder log-prob of each candidate (plus end), one pass."""
    ys = _pad(hyps, sos, eos)
    mask = subsequent_mask(ys.size(1), device=enc.device).unsqueeze(0)
    memory = enc.unsqueeze(0).expand(len(hyps), *enc.shape)
    logits, _ = model.decoder(ys.to(enc.device), mask, memory, None)
    return _sequence_logp(logits.cpu(), hyps, eos)


def lm_scores(lm, hyps, sos, eos):
    """Language-model log-prob of each candidate (plus end), one pass. Padding is id 0."""
    x = _pad(hyps, sos, 0)
    h, _ = lm.encoder(lm.embed(x), lm._target_mask(x))
    return _sequence_logp(lm.decoder(h), hyps, eos)


def ctc_rescore(model, lm, enc, eos, beam=10, ctc_weight=0.3, lm_weight=0.3):
    """Candidates from CTC, ranked by CTC + attention decoder (+ LM). Returns
    [(token id list, score)], best first."""
    logp = model.ctc.log_softmax(enc.unsqueeze(0))[0].float().cpu().numpy()
    found = ctc_prefix_beam(logp, beam=beam, skip=(eos,))
    hyps = [list(p) for p, _ in found]
    att = decoder_scores(model, enc, hyps, eos, eos)
    lms = lm_scores(lm, hyps, eos, eos) if (lm is not None and lm_weight) else [0.0] * len(hyps)
    scored = [(h, ctc_weight * c + (1 - ctc_weight) * a + lm_weight * l)
              for h, (_, c), a, l in zip(hyps, found, att, lms)]
    return sorted(scored, key=lambda s: -s[1])
