"""Ask about your work (sd/ask.py): dates, sections, search, answers, the local server, the tab."""
import datetime as dt
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sd import ask
from sd.ask import Asker, AskServer, Index, ask_running_app, dates_in, parse_answer, sections

TODAY = dt.date(2026, 12, 8)  # a Tuesday


def notes_folder(files):
    root = tempfile.mkdtemp(prefix="ask-test-")
    for rel, text in files.items():
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    return root


class DateTests(unittest.TestCase):
    def test_spoken_dates_become_note_dates(self):
        self.assertEqual(dates_in("what did I do yesterday arvo?", TODAY), [dt.date(2026, 12, 7)])
        self.assertEqual(dates_in("anything today", TODAY), [TODAY])
        self.assertEqual(dates_in("the call on Friday", TODAY), [dt.date(2026, 12, 4)])
        self.assertEqual(dates_in("on Tuesday", TODAY), [dt.date(2026, 12, 1)])  # the last one before today
        self.assertEqual(dates_in("last week", TODAY)[0], dt.date(2026, 11, 30))  # Monday to Sunday
        self.assertEqual(len(dates_in("last week", TODAY)), 7)
        self.assertEqual(dates_in("this week", TODAY), [dt.date(2026, 12, 7), TODAY])
        self.assertEqual(dates_in("see 2026-11-30", TODAY), [dt.date(2026, 11, 30)])
        self.assertEqual(dates_in("what is Acme", TODAY), [])


class SectionTests(unittest.TestCase):
    def test_front_matter_keeps_only_its_description_and_headings_split(self):
        text = "---\nname: x\ndescription: \"Robin is blocked on credits\"\n---\n# One\n" + "a line\n" * 20 + "## Two\nmore\n"
        out = sections("n.md", text)
        self.assertIn("Robin is blocked on credits", out[0][1])
        self.assertNotIn("name: x", out[0][1])
        self.assertEqual([h for h, _ in out], ["One", "Two"])

    def test_long_notes_are_cut_into_pieces(self):
        text = "\n".join(f"- [Claude 1{i % 10}:00] did thing number {i} with a long enough description here" for i in range(80))
        out = sections("2026-12-07.md", text)
        self.assertGreater(len(out), 3)
        self.assertTrue(all(len(t) < ask.CHUNK * 2 for _, t in out))


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.root = notes_folder({
            "04 - Daily Notes/2026-12-07.md": "# 2026-12-07\n- [Claude 16:37] Robin: Voicebox workspace out of credits.\n",
            "04 - Daily Notes/2026-12-01.md": "# 2026-12-01\n- [Claude 10:00] Worked on the Acme site.\n",
            "01 - Projects/Robin voice agent.md": "# Robin\nThe Voicebox agent is blocked: out of credits. Upgrade planned.\n",
            "01 - Projects/Tray app.md": "# Tray\nThe tray app shows memory and handovers.\n",
            "_archive/old.md": "# Robin\nold copy about Robin and Voicebox credits\n",
        })
        self.addCleanup(shutil.rmtree, self.root, True)
        self.cache = os.path.join(self.root, "cache.pkl")

    def test_finds_by_words_and_skips_the_archive(self):
        ix = Index([self.root], cache=self.cache)
        ix.refresh()
        hits = ix.search("why is the Voicebox agent blocked", TODAY)
        self.assertEqual(hits[0]["title"], "Robin voice agent")
        self.assertFalse(any("_archive" in h["path"] for h in hits))
        self.assertEqual([h["n"] for h in hits], list(range(1, len(hits) + 1)))

    def test_the_day_asked_about_ranks_first(self):
        with open(os.path.join(self.root, "01 - Projects", "Plan (2026-12-07).md"), "w", encoding="utf-8") as f:
            f.write("# Plan, 7 Dec\nWhat I did on 7 Dec: planned the tray app with a lot of words about doing.\n")
        ix = Index([self.root], cache=self.cache)
        ix.refresh()
        self.assertEqual(ix.search("what did I do yesterday arvo", TODAY)[0]["title"], "2026-12-07")
        self.assertEqual(ix.search("yesterday", TODAY)[0]["title"], "2026-12-07")  # a date alone still finds it

    def test_the_whole_daily_note_comes_with_a_day(self):
        lines = "\n".join(f"- [Claude {9 + i // 4}:{(i % 4) * 15:02d}] entry {i} about a long piece of work done that day"
                          for i in range(60))
        with open(os.path.join(self.root, "04 - Daily Notes", "2026-12-07.md"), "w", encoding="utf-8") as f:
            f.write("# 2026-12-07\n" + lines + "\n")
        ix = Index([self.root], cache=self.cache)
        ix.refresh()
        hits = [h for h in ix.search("yesterday afternoon", TODAY) if h["title"] == "2026-12-07"]
        self.assertIn("entry 59", hits[-1]["text"])  # the last (afternoon) lines are there too

    def test_a_long_day_keeps_the_part_asked_about(self):
        # 400 lines, about 34 KB: more than one question's budget for a day
        lines = "\n".join(f"- [Claude {8 + i // 40}:{i % 60:02d}] entry {i} about a long piece of work that took most of the hour"
                          for i in range(400))
        with open(os.path.join(self.root, "04 - Daily Notes", "2026-12-07.md"), "w", encoding="utf-8") as f:
            f.write("# 2026-12-07\n" + lines + "\n")
        ix = Index([self.root], cache=self.cache)
        ix.refresh()

        def day(q):
            return "\n".join(h["text"] for h in ix.search(q, TODAY) if h.get("day"))

        late = day("what did I do yesterday after 4pm")
        self.assertIn("entry 399", late)
        self.assertNotIn("entry 0 ", late)
        self.assertLessEqual(len(late), ask.DAY_CONTEXT + 2 * ask.CHUNK)
        self.assertIn("entry 399", day("yesterday arvo"))
        early = day("yesterday morning")
        self.assertIn("entry 0 ", early)
        self.assertNotIn("entry 399", early)

    def test_sync_conflict_copies_are_not_searched(self):
        with open(os.path.join(self.root, "01 - Projects", "Robin voice agent (conflict 2026-12-07 1517).md"), "w",
                  encoding="utf-8") as f:
            f.write("# Robin\nAn older copy: the Voicebox agent is blocked, out of credits.\n")
        ix = Index([self.root], cache=self.cache)
        ix.refresh()
        self.assertFalse(any("conflict" in h["path"] for h in ix.search("Voicebox agent blocked", TODAY)))

    def test_changes_are_picked_up_and_the_cache_reused(self):
        ix = Index([self.root], cache=self.cache)
        self.assertEqual(ix.refresh(), 4)
        self.assertEqual(Index([self.root], cache=self.cache).refresh(), 0)  # all from the cache
        path = os.path.join(self.root, "01 - Projects", "Tray app.md")
        with open(path, "a", encoding="utf-8") as f:
            f.write("The tray has a Background picker: Orbit dawn.\n")
        os.utime(path, (time.time() + 5, time.time() + 5))
        self.assertEqual(ix.refresh(), 1)
        self.assertEqual(ix.search("background picker", TODAY)[0]["title"], "Tray app")
        os.remove(path)
        self.assertEqual(ix.refresh(), 1)
        self.assertFalse(any(h["title"] == "Tray app" for h in ix.search("tray", TODAY)))


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.root = notes_folder({"a.md": "# Robin\nVoicebox is out of credits.\n",
                                  "b.md": "# Tray\nTray shows memory.\n"})
        self.addCleanup(shutil.rmtree, self.root, True)
        ask.CACHE_BACKUP = ask.CACHE
        self.claude = Mock()
        self.claude.available.return_value = True
        self.asker = Asker({"ask_folders": [self.root], "ask_owner": "Josh"}, claude=self.claude)
        self.asker.index.cache = os.path.join(self.root, "c.pkl")

    def test_answer_names_the_notes_it_used_first(self):
        self.claude._text_call.return_value = '```json\n{"answer": "Out of credits ' + chr(0x2014) + ' upgrade planned.", "used": [1]}\n```'
        r = self.asker.ask("why is robin blocked", TODAY)
        self.assertEqual(r["answer"], "Out of credits, upgrade planned.")
        self.assertEqual(r["used"], [1])
        self.assertEqual(r["sources"][0]["title"], "a")
        system, user = self.claude._text_call.call_args.args[:2]
        self.assertIn("Josh", system)
        self.assertIn("Tuesday 8 December 2026", user)
        self.assertIn("Voicebox is out of credits", user)

    def test_a_whole_13kb_day_reaches_claude(self):
        os.makedirs(os.path.join(self.root, "04 - Daily Notes"))
        lines = "\n".join(f"- [Claude {9 + i // 20}:{(i * 3) % 60:02d}] entry {i} about Robin and a long piece of work"
                          for i in range(170))  # about 13.5 KB, the 7 Dec note's size
        with open(os.path.join(self.root, "04 - Daily Notes", "2026-12-07.md"), "w", encoding="utf-8") as f:
            f.write("# 2026-12-07\n" + lines + "\n")
        self.claude._text_call.return_value = '{"answer": "Lots.", "used": [1]}'
        self.asker.ask("what did I do yesterday about the Voicebox credits", TODAY)
        user = self.claude._text_call.call_args.args[1]
        self.assertIn("entry 0 ", user)
        self.assertIn("entry 169 ", user)  # cut at 12,000 characters before 8 Dec
        self.assertIn("Voicebox is out of credits", user)  # other notes still come along

    def test_no_claude_still_lists_the_closest_notes(self):
        self.claude.available.return_value = False
        r = self.asker.ask("robin credits", TODAY)
        self.assertIn("not connected", r["answer"])
        self.assertTrue(r["sources"])

    def test_bad_reply_and_empty_cases_are_plain_errors(self):
        self.claude._text_call.return_value = "I think it is credits."
        self.assertIn("could not answer", self.asker.ask("robin credits", TODAY)["error"])
        self.assertIn("Type a question", self.asker.ask("  ", TODAY)["error"])
        self.assertIn("Nothing in your notes", self.asker.ask("zebra quantum", TODAY)["error"])
        self.assertIn("No notes folder", Asker({}, claude=self.claude).ask("x")["error"])

    def test_parse_answer_rejects_non_json(self):
        with self.assertRaises(ValueError):
            parse_answer("no json here")
        self.assertEqual(parse_answer('{"answer": "Yes.", "used": [2, "3", "x"]}'), ("Yes.", [2, 3]))


class ServerTests(unittest.TestCase):
    def test_round_trip_needs_the_token(self):
        folder = tempfile.mkdtemp(prefix="ask-srv-")
        self.addCleanup(shutil.rmtree, folder, True)
        path = os.path.join(folder, "ask.json")
        asker = Mock()
        asker.ask.return_value = {"answer": "Yes.", "sources": [], "used": []}
        server = AskServer(asker, path=path)
        server.start()
        self.addCleanup(server.stop)
        self.assertEqual(ask_running_app("is it on?", 5, path=path)["answer"], "Yes.")
        asker.ask.assert_called_once_with("is it on?")
        with open(path, encoding="utf-8") as f:
            info = json.load(f)
        info["token"] = "wrong"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(info, f)
        self.assertIsNone(ask_running_app("again", 5, path=path))  # refused: falls back
        self.assertEqual(asker.ask.call_count, 1)

    def test_no_running_app_means_none(self):
        self.assertIsNone(ask_running_app("x", 1, path=os.path.join(tempfile.gettempdir(), "no-such-ask.json")))


class AskTabTests(unittest.TestCase):
    def setUp(self):
        import tkinter as tk
        try:
            self.root = tk.Tk()
        except tk.TclError:
            self.skipTest("no display")
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        from sd import notepad
        self.asked = []
        self.np = notepad.Notepad(self.root, 1.0, lambda: [], light=False,
                                  ask_fn=lambda q, cb: self.asked.append((q, cb)))
        self.np._save = lambda: None  # never touch the real notepad.txt

    def test_dictating_into_an_empty_question_asks_it(self):
        self.assertEqual(self.np.view, "ask")
        self.np.insert("What did I decide about the tray?")
        self.assertEqual(self.asked[0][0], "What did I decide about the tray?")
        self.asked[0][1]({"answer": "Orbit dawn is the default.", "used": [1],
                          "sources": [{"n": 1, "title": "Tray app", "heading": "", "path": "x.md", "snippet": "Orbit"}]})
        self.assertIn("Orbit dawn", self.np.a.get("1.0", "end"))
        self.assertEqual(len(self.np.srcs.winfo_children()), 1)

    def test_notepad_tab_still_takes_dictation(self):
        self.np.show_view("note")
        self.np.insert("A note.")
        self.assertIn("A note.", self.np.text.get("1.0", "end"))
        self.assertEqual(self.asked, [])

    def test_errors_show_plainly(self):
        self.np.q.delete(0, "end")
        self.np._q_focus()
        self.np.q.insert(0, "zebra")
        self.np.ask()
        self.asked[0][1]({"error": "Nothing in your notes matches that. Try other words.", "answer": "", "sources": []})
        self.assertIn("Nothing in your notes", self.np.a.get("1.0", "end"))


if __name__ == "__main__":
    unittest.main()
