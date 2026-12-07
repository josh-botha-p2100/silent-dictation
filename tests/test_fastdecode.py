"""The faster lip decoding must give the same numbers as the original maths.

Uses tiny randomly initialised ESPnet modules, so it runs in a second without the real model.
"""
import argparse
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from espnet.nets.pytorch_backend.lm.transformer import TransformerLM
from espnet.nets.pytorch_backend.transformer.decoder import Decoder
from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
from sd.engine import LipReader
from sd.fastdecode import MemoryCache, ctc_prefix_beam, decoder_scores, lm_scores

V, D, T = 12, 16, 7
EOS = V - 1


def tiny_decoder():
    torch.manual_seed(0)
    return Decoder(odim=V, attention_dim=D, attention_heads=2, linear_units=32, num_blocks=2,
                   dropout_rate=0.0, positional_dropout_rate=0.0).eval()


def tiny_lm():
    torch.manual_seed(1)
    args = argparse.Namespace(layer=2, unit=32, att_unit=D, head=2, dropout_rate=0.0, embed_unit=8,
                              pos_enc="none")
    return TransformerLM(V, args).eval()


def beam_steps(decoder, memory, n_beams=3, steps=4):
    """Run the decoder the way BatchBeamSearch does: growing prefixes, cached states,
    one encoder output expanded over every beam. Returns the log-probs of each step."""
    torch.manual_seed(2)
    xs = memory.expand(n_beams, *memory.shape)
    ys = torch.full((n_beams, 1), EOS, dtype=torch.long)
    states, out = [None] * n_beams, []
    with torch.inference_mode():
        for _ in range(steps):
            logp, states = decoder.batch_score(ys, states, xs)
            out.append(logp.clone())
            nxt = torch.randint(1, V - 1, (n_beams, 1))
            ys = torch.cat([ys, nxt], dim=1)
    return out


class MemoryCacheTests(unittest.TestCase):
    def test_cached_beam_steps_match_the_original_maths(self):
        dec = tiny_decoder()
        memory = torch.randn(T, D)
        before = beam_steps(dec, memory)
        cache = MemoryCache(dec)
        cache.reset()
        after = beam_steps(dec, memory)
        for a, b in zip(before, after):
            self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_batch_of_different_takes_uses_the_original_path(self):
        dec = tiny_decoder()
        memory = torch.randn(3, T, D)  # three different encoder outputs, not one expanded
        ys = torch.full((3, 1), EOS, dtype=torch.long)
        with torch.inference_mode():
            before, _ = dec.batch_score(ys, [None] * 3, memory)
            MemoryCache(dec)
            after, _ = dec.batch_score(ys, [None] * 3, memory)
        self.assertTrue(torch.allclose(before, after, atol=1e-6))

    def test_reset_stops_one_take_reusing_another(self):
        dec = tiny_decoder()
        a, b = torch.randn(T, D), torch.randn(T, D)
        want_b = beam_steps(dec, b)
        cache = MemoryCache(dec)
        beam_steps(dec, a)
        cache.reset()
        got_b = beam_steps(dec, b)
        for x, y in zip(want_b, got_b):
            self.assertTrue(torch.allclose(x, y, atol=1e-5))

    def test_training_gradients_are_unchanged(self):
        dec = tiny_decoder().train()
        MemoryCache(dec)
        memory = torch.randn(2, T, D, requires_grad=True)
        ys = torch.randint(1, V - 1, (2, 4))
        out, _ = dec(ys, subsequent_mask(4).unsqueeze(0), memory, None)
        out.sum().backward()
        self.assertIsNotNone(memory.grad)
        self.assertTrue(torch.isfinite(memory.grad).all())


class RescoringTests(unittest.TestCase):
    hyps = [[3, 4, 5], [6], [], [2, 2, 9, 1]]

    def stepwise(self, step):
        """Sum of log p(token | prefix) + log p(eos | sentence), one token at a time."""
        totals = []
        for h in self.hyps:
            prefix, total = [EOS], 0.0
            for tok in h + [EOS]:
                total += float(step(torch.tensor(prefix))[tok])
                prefix.append(tok)
            totals.append(total)
        return totals

    def test_decoder_one_pass_equals_token_by_token(self):
        dec = tiny_decoder()
        enc = torch.randn(T, D)
        with torch.inference_mode():
            want = self.stepwise(lambda ys: dec.score(ys, None, enc)[0])
            got = decoder_scores(type("M", (), {"decoder": dec})(), enc, self.hyps, EOS, EOS)
        np.testing.assert_allclose(got, want, atol=1e-4)

    def test_language_model_one_pass_equals_token_by_token(self):
        lm = tiny_lm()
        with torch.inference_mode():
            want = self.stepwise(lambda ys: lm.score(ys, None, None)[0])
            got = lm_scores(lm, self.hyps, EOS, EOS)
        np.testing.assert_allclose(got, want, atol=1e-4)


def one_hot_logp(path, vocab=6, sure=0.9):
    p = np.full((len(path), vocab), (1 - sure) / (vocab - 1))
    p[np.arange(len(path)), path] = sure
    return np.log(p)


class CtcPrefixBeamTests(unittest.TestCase):
    def test_repeats_collapse_unless_split_by_a_blank(self):
        best = ctc_prefix_beam(one_hot_logp([1, 1, 0, 1, 2, 2]))[0][0]
        self.assertEqual(best, (1, 1, 2))

    def test_skipped_tokens_never_appear(self):
        found = ctc_prefix_beam(one_hot_logp([5, 3, 5, 0]), skip=(5,))
        self.assertTrue(all(5 not in prefix for prefix, _ in found))

    def test_empty_input(self):
        self.assertEqual(ctc_prefix_beam(np.zeros((0, 6))), [((), 0.0)])

    def test_best_first(self):
        scores = [s for _, s in ctc_prefix_beam(one_hot_logp([1, 0, 2, 3, 0, 4], sure=0.6))]
        self.assertEqual(scores, sorted(scores, reverse=True))


class PathChoiceTests(unittest.TestCase):
    def reader(self, fast_after_frames):
        r = LipReader.__new__(LipReader)
        r.device, r.nbest = "cpu", 5
        r.fast_after_frames = fast_after_frames
        r.model = Mock()
        r.model.token_list = ["<blank>", "▁HI", "▁THERE", "<eos>"]
        r._token_seqs = Mock(return_value=[([1, 2], -1.0), ([1], -2.0)])
        return r

    def path(self, r, frames):
        r.model.model.encode = Mock(return_value=torch.zeros(frames, 4))
        out = r.decode(torch.zeros(1, frames, 88, 88))
        return r._token_seqs.call_args[0][1], out

    def test_long_takes_use_the_fast_path(self):
        fast, out = self.path(self.reader(150), 150)
        self.assertTrue(fast)
        self.assertEqual(out[0][0], "HI THERE")

    def test_short_takes_keep_the_beam_search(self):
        self.assertFalse(self.path(self.reader(150), 149)[0])

    def test_zero_turns_the_fast_path_off(self):
        self.assertFalse(self.path(self.reader(None), 500)[0])


class LengthBonusTests(unittest.TestCase):
    def reader(self, bonus):
        r = LipReader.__new__(LipReader)
        r.length_bonus = bonus
        r.memcache = Mock()
        r.model = Mock()
        r.model.model.odim = 10
        hyp = lambda ids, score: Mock(yseq=torch.tensor([9] + ids + [9]), score=torch.tensor(score))  # noqa: E731
        # A short guess that drops the ending scores a little higher than the full sentence.
        r.model.beam_search = Mock(return_value=[hyp([1, 2], -5.0), hyp([1, 2, 3, 4], -5.6)])
        return r

    def test_no_bonus_keeps_the_model_order(self):
        seqs = self.reader(0.0)._token_seqs(torch.zeros(5, 4), fast=False)
        self.assertEqual(seqs[0][0][:2], [1, 2])
        self.assertEqual(len(seqs[0][0]), 3)  # [1, 2, eos]

    def test_bonus_prefers_the_complete_sentence(self):
        seqs = self.reader(0.5)._token_seqs(torch.zeros(5, 4), fast=False)
        self.assertEqual(seqs[0][0], [1, 2, 3, 4, 9])
        self.assertAlmostEqual(seqs[0][1], -5.6 + 0.5 * 4, places=5)


if __name__ == "__main__":
    unittest.main()
