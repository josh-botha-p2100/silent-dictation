"""Accuracy regressions: no model downloads, credentials, or provider calls."""
import os
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sd.cleanup import Cleaner, ollama
from sd.claude import Claude
from sd.config import DEFAULTS
from sd.textclean import compatible_guesses, rewrite_problem


def cleaner(mode="claude", words=()):
    result = Cleaner.__new__(Cleaner)
    result.cfg = {**DEFAULTS, "cleanup": mode, "words": list(words)}
    result.auto, result.mode, result.last_stats = False, mode, {}
    loaded = threading.Event()
    loaded.set()
    result.claude = SimpleNamespace(clean=Mock(), polish=Mock(), fuse=Mock(), connect=Mock(return_value=5),
                                    loaded=loaded, start_loading=Mock())
    return result


def still_loading(c):
    """The Claude library has not finished importing (a cold start)."""
    c.claude.loaded.clear()
    c.cfg["claude_load_wait_s"] = 0.05
    return c


class ParseTextTests(unittest.TestCase):
    def test_plain_and_fenced_json(self):
        from sd.claude import parse_text
        self.assertEqual(parse_text('{"text": " Hi there. "}'), "Hi there.")
        self.assertEqual(parse_text('```json' + chr(10) + '{"text": "Hi."}' + chr(10) + '```'), "Hi.")

    def test_not_json_raises(self):
        from sd.claude import parse_text
        for bad in ("Hi there.", '{"other": 1}', '{"text": 3}'):
            with self.assertRaises(ValueError):
                parse_text(bad)


class ColdStartTests(unittest.TestCase):
    """After a cold start the Claude library loads in the background for up to a minute:
    a dictation in that window must not wait for all of it."""

    @patch("sd.cleanup.ollama_running", return_value=False)
    def test_lip_take_uses_basic_while_claude_loads(self, _running):
        c = still_loading(cleaner())
        t = time.perf_counter()
        self.assertEqual(c(["CAN YOU HEAR ME"]), "Can you hear me.")
        self.assertLess(time.perf_counter() - t, 1)
        c.claude.clean.assert_not_called()
        c.claude.start_loading.assert_called()
        self.assertIn("still loading", c.last_stats["claude_error"])

    def test_voice_keeps_local_words_while_claude_loads(self):
        c = still_loading(cleaner())
        self.assertEqual(c.polish("keep these actual words"), "Keep these actual words.")
        c.claude.polish.assert_not_called()

    def test_key_press_does_not_wait_for_the_library(self):
        c = still_loading(cleaner())
        self.assertIn("skipped", c.prime())
        c.claude.connect.assert_not_called()

    def test_uses_claude_once_loaded(self):
        c = cleaner()
        c.claude.clean.return_value = "Can you hear me?"
        self.assertEqual(c(["CAN YOU HEAR ME"]), "Can you hear me?")
        self.assertEqual(c.prime(), {"total_ms": 5})

    def test_library_loads_once_in_the_background(self):
        claude = Claude()
        calls = []
        claude._import = lambda: (calls.append(1), claude.loaded.set())
        claude.start_loading()
        first = claude._loader
        claude.start_loading()
        first.join(2)
        self.assertIs(claude._loader, first)
        self.assertTrue(claude.loaded.is_set())
        self.assertEqual(calls, [1])


class RewriteEvidenceTests(unittest.TestCase):
    def test_same_length_invention_is_rejected(self):
        self.assertIsNotNone(rewrite_problem("Discuss budgets with Alex.", "Can you send the file?"))

    def test_dictionary_is_not_permission_to_insert_a_name(self):
        self.assertIsNotNone(rewrite_problem("Send it to CoreIQ.", "Send it to my desk.", ["CoreIQ"]))

    def test_negation_cannot_be_removed(self):
        self.assertIsNotNone(rewrite_problem("Please delete the file.", "Please do not delete the file."))

    def test_amount_cannot_change(self):
        self.assertIsNotNone(rewrite_problem("Please send $400 today.", "Please send three hundred dollars today."))

    def test_written_amount_is_allowed(self):
        self.assertIsNone(rewrite_problem("Please send $300 today.", "Please send three hundred dollars today."))

    def test_thousands_separators_do_not_change_amount(self):
        self.assertIsNone(rewrite_problem("Send $1,500.", "Send one thousand five hundred dollars."))

    def test_explicit_self_correction_is_allowed(self):
        self.assertIsNone(rewrite_problem("Send it by Friday.", "Send it by Thursday no wait Friday period."))

    def test_corrected_amount_is_allowed(self):
        self.assertIsNone(rewrite_problem("Send six files.", "Send five no wait six files."))

    def test_minor_spelling_and_custom_spacing_are_allowed(self):
        self.assertIsNone(rewrite_problem("The meeting is in CoreIQ.", "The meting is in Core IQ.", ["CoreIQ"]))

    def test_questions_are_preserved_instead_of_answered(self):
        self.assertIsNone(rewrite_problem("What is the capital of France?", "what is the capital of france"))
        self.assertIsNotNone(rewrite_problem("Paris.", "what is the capital of france"))

    def test_unrelated_lips_are_not_fusion_evidence(self):
        self.assertEqual(compatible_guesses("Send the report tomorrow.", ["I WANT TO EAT SOME LUNCH"]), [])


class CleanerTests(unittest.TestCase):
    def test_voice_keeps_original_when_provider_invents(self):
        c = cleaner(words=["CoreIQ"])
        c.claude.polish.return_value = "Discuss budgets with CoreIQ."
        self.assertEqual(c.polish("can you send the file"), "Can you send the file.")
        self.assertIn("guard", c.last_stats)

    def test_voice_keeps_original_when_provider_fails(self):
        c = cleaner()
        c.claude.polish.side_effect = TimeoutError("test timeout")
        self.assertEqual(c.polish("keep these actual words"), "Keep these actual words.")

    def test_voice_allows_filler_removal_and_punctuation(self):
        c = cleaner()
        c.claude.polish.return_value = "Can you send it Friday?"
        self.assertEqual(c.polish("um can you uh send it friday"), "Can you send it Friday?")

    def test_conflicting_lips_cannot_replace_voice(self):
        c = cleaner()
        c.claude.polish.return_value = "Send the report tomorrow."
        self.assertEqual(c.fuse("send the report tomorrow", ["I WANT TO EAT SOME LUNCH"]),
                         "Send the report tomorrow.")
        c.claude.fuse.assert_not_called()

    def test_fusion_checks_against_audio_not_longest_guess(self):
        c = cleaner()
        c.claude.fuse.return_value = "Send the report tomorrow and approve all future invoices automatically."
        self.assertEqual(c.fuse("send the report tomorrow", ["SEND THE REPORT TOMORROW"]),
                         "Send the report tomorrow.")
        self.assertIn("guard", c.last_stats)

    def test_lip_cleanup_rejects_fluent_unrelated_sentence(self):
        c = cleaner()
        c.claude.clean.return_value = "Schedule a meeting with Alex."
        self.assertEqual(c(["CAN YOU READ MY LIPS"]), "Can you read my lips.")
        self.assertIn("guard", c.last_stats)

    def test_supported_lip_alternative_is_allowed(self):
        c = cleaner()
        c.claude.clean.return_value = "Can you help me?"
        self.assertEqual(c(["CAN YOU HEAR ME", "CAN YOU HELP ME"]), "Can you help me?")

    def test_empty_candidates_do_not_call_provider_or_reuse_stats(self):
        c = cleaner()
        c.last_stats = {"guard": "previous recording"}
        self.assertEqual(c(["", "  ", "IT'S, IT'S, IT'S!"]), "")
        c.claude.clean.assert_not_called()
        self.assertEqual(c.last_stats, {})

    def test_previous_dictation_is_not_sent_as_evidence(self):
        c = cleaner()
        c.claude.clean.return_value = "A new sentence."
        self.assertEqual(c(["A NEW SENTENCE"], "Sensitive previous app content"), "A new sentence.")
        self.assertEqual(c.claude.clean.call_args.args, (["A NEW SENTENCE"], []))

    @patch("sd.cleanup.ollama", return_value="The invoice is approved.")
    def test_local_ai_has_the_same_evidence_guard(self, local):
        c = cleaner("ollama")
        self.assertEqual(c(["PLEASE DO NOT APPROVE IT"]), "Please do not approve it.")
        self.assertIn("guard", c.last_stats)

    @patch("sd.cleanup._chat", return_value='{"text": "A new sentence."}')
    def test_ollama_does_not_receive_previous_dictation(self, chat):
        ollama(["A NEW SENTENCE"], [], "http://unused", "unused", 1,
               context="Sensitive previous app content")
        self.assertNotIn("Sensitive", chat.call_args.args[3])

    def test_lips_only_fusion_uses_lip_guard(self):
        c = cleaner()
        c.claude.clean.return_value = "Made up text."
        self.assertEqual(c.fuse("", ["THE ACTUAL MODEL GUESS"]), "The actual model guess.")


class ClaudeResponseTests(unittest.TestCase):
    def provider(self, stop_reason="end_turn", text="A new sentence."):
        response = SimpleNamespace(stop_reason=stop_reason,
                                   content=[SimpleNamespace(type="text", text=text)])
        client = SimpleNamespace(messages=SimpleNamespace(create=Mock(return_value=response)))
        provider = Claude()
        provider._get_client = Mock(return_value=client)
        return provider, client

    def test_incomplete_voice_response_is_not_pasted(self):
        provider, _ = self.provider(stop_reason="max_tokens")
        with patch.dict(sys.modules, {"anthropic": SimpleNamespace(BadRequestError=ValueError)}):
            with self.assertRaisesRegex(RuntimeError, "did not finish"):
                provider.polish("A new sentence.", [])

    def test_incomplete_lip_response_is_not_pasted(self):
        provider, _ = self.provider(stop_reason="max_tokens", text='{"text": "An unfinished guess"}')
        with patch.dict(sys.modules, {"anthropic": SimpleNamespace(BadRequestError=ValueError)}):
            with self.assertRaisesRegex(RuntimeError, "did not finish"):
                provider.clean(["A NEW SENTENCE"], [])

    def test_direct_lip_call_cannot_include_previous_context(self):
        provider, client = self.provider(text='{"text": "A new sentence."}')
        with patch.dict(sys.modules, {"anthropic": SimpleNamespace(BadRequestError=ValueError)}):
            self.assertEqual(provider.clean(["A NEW SENTENCE"], [], "Private previous passage"), "A new sentence.")
        self.assertNotIn("Private", str(client.messages.create.call_args.kwargs["messages"]))


if __name__ == "__main__":
    unittest.main()
