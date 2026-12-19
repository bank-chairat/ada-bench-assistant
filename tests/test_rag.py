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

    def test_worked_out_number_ok(self):
        p = ["Forward voltage: blue about 3 to 3.4 V.", "R = (supply voltage - LED forward voltage) / LED current, 20 mA."]
        q = "what resistor before a blue LED on 9 V?"
        self.assertEqual(check("R = (9 - 3) / 0.02 = 300 ohm [1][2].", p, q), (True, "ok"))
        self.assertFalse(check("R = (9 - 3) / 0.02 = 450 ohm [1][2].", p, q)[0])   # sum is wrong
        self.assertFalse(check("R = (9 - 7) / 0.02 = 100 ohm [1][2].", p, q)[0])   # 7 is not in the notes

    def test_unit_change_ok(self):
        self.assertEqual(check("103 is 10 nF, which is 10000 pF [1].", ["103 = 10 nF"]), (True, "ok"))

    def test_tidy_moves_unsure_first(self):
        from ada.rag_writer import tidy
        t = tidy("The notes give no size [1]. I'm not sure, my notes don't cover that. Check the datasheet.")
        self.assertTrue(t.startswith("I'm not sure, my notes don't cover that."))
        self.assertIn("The notes give no size [1].", t)
        self.assertEqual(tidy("Plain answer [1]."), "Plain answer [1].")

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


class TestStreaming(unittest.TestCase):
    def test_ollama_writer_streams_and_returns_whole_answer(self):
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from ada.rag_writer import OllamaWriter

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert body["stream"] is True and body["keep_alive"]
                self.send_response(200)
                self.end_headers()
                for piece in ["The longer ", "leg is the anode [1]."]:
                    self.wfile.write((json.dumps({"message": {"content": piece}, "done": False}) + "\n").encode())
                self.wfile.write((json.dumps({"message": {"content": ""}, "done": True}) + "\n").encode())

            def log_message(self, *a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        seen = []
        out = OllamaWriter(url=f"http://127.0.0.1:{srv.server_port}").write("q", on_text=seen.append)
        srv.shutdown()
        self.assertEqual(out, "The longer leg is the anode [1].")
        self.assertEqual(seen, ["The longer ", "The longer leg is the anode [1]."])


class TestRatings(unittest.TestCase):
    def test_question_id_on_answer_and_rating_read_back(self):
        from ada.event_log import EventLog
        from tools.ratings import collect
        path = os.path.join(tempfile.mkdtemp(), "run.jsonl")
        log, view = EventLog(path), FakeWebView()
        loop = QuestionLoop(SceneMemory(), view, log, threaded=False, kb=KnowledgeBase(FakeEmbedder()), writer=FakeWriter())
        loop.ask("what does a 555 timer do", 1.0)
        qid = view.messages[-1]["qid"]
        self.assertEqual(qid, 1)
        log.log("rating", qid=qid, value="up", note="")
        log.log("rating", qid=qid, value="down", note="too long")   # changed mind: last click wins
        log.close()
        rows = collect([path])
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["value"], rows[0]["note"]), ("down", "too long"))
        self.assertIn("555", rows[0]["question"])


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


class TestCitedSources(unittest.TestCase):
    def test_only_cited_passages_keep_their_numbers(self):
        from ada.rag_writer import cited_sources
        src = ["LED.md#What it does", "LED.md#Which leg is which", "resistor.md#What it does"]
        self.assertEqual(cited_sources("The long leg is the anode [2]. Use a resistor [3][2].", src),
                         [{"n": 2, "source": src[1]}, {"n": 3, "source": src[2]}])
        self.assertEqual(cited_sources("I'm not sure, my notes don't cover that.", src), [])
        self.assertEqual(cited_sources("See [7].", src), [])


class TestLatestConfidence(unittest.TestCase):
    def test_memory_keeps_latest_and_best(self):
        from ada.records import Box, Track
        from ada.scene_memory import SceneMemory
        m = SceneMemory()
        for t, c in ((1.0, 0.87), (2.0, 0.83)):
            m.update([Track(tag="A1", kind="board/module", cls="board/module", box=Box(0, 0, 10, 10), conf=c,
                            first_seen=1.0, last_seen=t)], t, (640, 360))
        p = m.snapshot()[0][0]
        self.assertEqual((p.best_conf, p.conf), (0.87, 0.83))


class TestColourCode(unittest.TestCase):
    def test_decodes_bands_exactly(self):
        from ada.colour_code import decode
        self.assertIn("= 220 ohm", decode("red red brown, what value is that?"))
        self.assertIn("= 1 kohm", decode("what does brown black red gold mean on a resistor?"))
        self.assertIn("Tolerance 5%", decode("brown black red gold"))
        self.assertIn("= 47 kohm", decode("yellow violet orange gold"))
        self.assertIn("= 10 kohm", decode("brown black black red brown"))     # five bands: three digits
        self.assertIn("= 3.3 ohm", decode("orange orange gold"))              # gold as a multiplier
        self.assertIn("[1]", decode("red red brown"))

    def test_not_a_colour_code(self):
        from ada.colour_code import decode
        self.assertIsNone(decode("the red LED and the green one"))
        self.assertIsNone(decode("red and green"))                 # two colours are not a resistor
        self.assertIsNone(decode("black brown red gold"))          # starts with black: read from the wrong end
        self.assertIsNone(decode("gold red red brown"))            # gold is never a digit

    def test_question_loop_uses_the_rule_not_the_model(self):
        class Boom:
            def write(self, prompt, on_text=None):
                raise AssertionError("the language model must not answer colour codes")
        view = FakeWebView()
        loop = QuestionLoop(SceneMemory(), view, FakeEventLog(), threaded=False, kb=KnowledgeBase(FakeEmbedder()), writer=Boom())
        loop._answer("red red brown, what value is that?", 1.0, [], (640, 360))
        msg = view.messages[-1]
        self.assertIn("220 ohm", msg["text"])
        self.assertEqual(msg["sources"], [{"n": 1, "source": "resistor.md#Colour code"}])


class TestUnitSlips(unittest.TestCase):
    NOTE = ("Example: brown black red gold = 10 x 100 = 1000 ohm (1 kohm), 5%. Standard values: 100, 220, 330, "
            "820 ohm, then 1 kohm, 1.2 kohm and so on.")

    def test_prefix_slip_is_caught(self):
        self.assertFalse(check("Red red brown is 10 kΩ [1].", [self.NOTE])[0])     # P-39: "10" is there, "10 k" is not

    def test_same_value_other_prefix_passes(self):
        self.assertTrue(check("It is 1 kohm [1].", [self.NOTE])[0])
        self.assertTrue(check("It is 1000 Ω [1].", [self.NOTE])[0])
        self.assertTrue(check("Use 330 ohm [1].", [self.NOTE])[0])                 # listed bare, unit at the end
        self.assertTrue(check("Use 1.2 kohm [1].", [self.NOTE])[0])
        self.assertTrue(check("Keep it under 20 mA [1].", ["An LED takes about 0.02 A."])[0])


class TestWiringQuestions(unittest.TestCase):
    def test_which_questions_count_as_wiring(self):
        from ada.rag_writer import is_wiring
        for q in ("how do I wire a 16x2 LCD?", "how do I connect a servo?", "how do I hook up a relay"):
            self.assertTrue(is_wiring(q), q)
        for q in ("which leg of the LED is the anode?", "how do I control a servo?", "what does R2 do?"):
            self.assertFalse(is_wiring(q), q)

    def test_loop_passes_wiring_to_the_writer(self):
        seen = []

        class Spy(FakeWriter):
            def write(self, prompt, on_text=None, wiring=False):
                seen.append(wiring)
                return super().write(prompt, on_text, wiring)
        loop = QuestionLoop(SceneMemory(), FakeWebView(), FakeEventLog(), threaded=False,
                            kb=KnowledgeBase(FakeEmbedder()), writer=Spy())
        loop.ask("how do I wire a relay module?", 1.0)
        loop.ask("what does a relay do?", 1.0)
        self.assertEqual(seen, [True, False])


if __name__ == "__main__":
    unittest.main()
