import os
import tempfile
import unittest

from ada.event_log import FakeEventLog
from ada.knowledge_base import FakeEmbedder, KnowledgeBase, load_chunks
from ada.question_loop import QuestionLoop
from ada.rag_writer import FakeWriter, build_prompt, check
from ada.records import Box, Track
from ada.scene_memory import SceneMemory
from ada.web_view import FakeWebView


class TestChunks(unittest.TestCase):
    def test_notes_split_into_sections_with_sources(self):
        chunks = load_chunks()
        self.assertGreater(len(chunks), 20)
        c = next(c for c in chunks if c.source == "chip.md#555 timer")
        self.assertEqual(c.kind, "chip")
        self.assertIn("8 supply", c.text)
        self.assertTrue(any(c.kind == "board/module" for c in chunks))


class TestSearch(unittest.TestCase):
    def test_finds_the_right_note_and_caches(self):
        cache = os.path.join(tempfile.mkdtemp(), "kb.json")
        kb = KnowledgeBase(FakeEmbedder(), cache_path=cache)
        top = kb.search("which leg of the LED is the anode", k=3, kind="LED")
        self.assertEqual(top[0][1].source, "LED.md#Which leg is which")
        self.assertTrue(os.path.exists(cache))
        kb2 = KnowledgeBase(FakeEmbedder(), cache_path=cache)   # reads the cache
        self.assertEqual(len(kb2.vectors), len(kb.chunks))


class TestCheck(unittest.TestCase):
    P = ["The common NE555 runs from about 4.5 to 16 V."]

    def test_number_from_passage_ok(self):
        self.assertEqual(check("It runs from 4.5 to 16 V [1].", self.P), (True, "ok"))

    def test_made_up_number_refused(self):
        ok, why = check("It runs from 3 to 18 V [1].", self.P)
        self.assertFalse(ok)
        self.assertIn("3", why)

    def test_citation_required(self):
        self.assertFalse(check("It runs from 4.5 to 16 V.", self.P)[0])

    def test_thousands_separator_same_number(self):
        self.assertEqual(check("104 means 100,000 pF [1].", ["104 = 10 followed by 4 zeros pF = 100000 pF"]),
                         (True, "ok"))

    def test_unsure_help_is_checked_too(self):
        p = ["Small TO-92 packages, such as 2N2222, switch small loads."]
        q = "what is the maximum current of a 2N2222?"
        ok = "I'm not sure, that depends on the exact part and my notes don't give it. It switches small loads [1]."
        self.assertEqual(check(ok, p, q), (True, "unsure"))
        self.assertFalse(check("I'm not sure, but it is about 600 mA [1].", p, q)[0])

    def test_unsure_allowed(self):
        self.assertTrue(check("I'm not sure, my notes don't cover that.", self.P)[0])

    def test_prompt_numbers_passages(self):
        self.assertIn("[2] b", build_prompt("q", "x", ["a", "b"]))


class TestLoop(unittest.TestCase):
    def test_part_question_answered_from_notes_with_sources(self):
        m = SceneMemory()
        m.update([Track(tag="U1", kind="chip", cls="chip", box=Box(300, 160, 40, 30), conf=0.8,
                        first_seen=1.0, last_seen=1.0)], 1.0, (640, 360))
        view, log = FakeWebView(), FakeEventLog()
        kb = KnowledgeBase(FakeEmbedder())
        QuestionLoop(m, view, log, threaded=False, kb=kb, writer=FakeWriter()).ask("how is pin 1 of U1 numbered", 1.0)
        msg = view.messages[-1]
        self.assertTrue(msg["sources"])
        self.assertIn("U1 looks like a chip", msg["text"])
        rec = log.events[-1]["rag"]
        self.assertEqual(rec["kind"], "chip")
        self.assertIn("check", rec)

    def test_offline_kb_says_so(self):
        class Broken:
            def search(self, *a, **k):
                raise ConnectionError("no ollama")
        view, log = FakeWebView(), FakeEventLog()
        QuestionLoop(SceneMemory(), view, log, threaded=False, kb=Broken(), writer=FakeWriter()).ask(
            "what does a 555 timer do", 1.0)
        self.assertIn("offline", view.messages[-1]["text"])


class TestEval(unittest.TestCase):
    def test_questions_point_at_real_sections(self):
        import json
        from tools.eval_rag import QUESTIONS
        sources = {c.source for c in load_chunks()}
        for path in (QUESTIONS, QUESTIONS.replace(".json", "_hard.json")):
            for item in json.load(open(path, encoding="utf-8"))["questions"]:
                for s in (item["source"] or "").replace("&", "|").split("|"):
                    if s:
                        self.assertIn(s, sources, item["q"])

    def test_judge(self):
        from tools.eval_rag import judge
        p = ["The longer leg is the anode (+)."]
        item = {"q": "which leg is the anode", "source": "LED.md#x", "facts": ["longer"]}
        self.assertEqual(judge(item, "The longer leg [1].", p)[0], "right")
        self.assertEqual(judge(item, "The shorter leg [1].", p)[0], "wrong")
        self.assertEqual(judge(item, "The longer leg, 5 mm [1].", p)[0], "refused")
        uncovered = {"q": "x", "source": None, "facts": []}
        self.assertEqual(judge(uncovered, "I'm not sure, my notes don't cover that.", p)[0], "right")
        self.assertEqual(judge(uncovered, "It is 600 mA [1].", p)[0], "wrong")


if __name__ == "__main__":
    unittest.main()
