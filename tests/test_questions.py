import unittest

from ada.answer_writer import answer
from ada.event_log import FakeEventLog
from ada.part_resolver import resolve
from ada.question_loop import QuestionLoop
from ada.records import Box, Track
from ada.scene_memory import SceneMemory
from ada.web_view import FakeWebView


def tr(tag, kind, x, y, w=20, h=20, conf=0.8, t=0.0):
    return Track(tag=tag, kind=kind, cls=kind, box=Box(x, y, w, h), conf=conf, first_seen=t, last_seen=t)


def scene():
    m = SceneMemory()
    m.update([tr("A1", "board/module", 0, 0, 300, 200), tr("U5", "chip", 290, 170),
              tr("D1", "LED", 50, 50), tr("D2", "LED", 500, 300)], 10.0, (640, 360))
    return m


class TestMemory(unittest.TestCase):
    def test_keeps_parts_that_left(self):
        m = scene()
        m.update([tr("D1", "LED", 50, 50, conf=0.9)], 20.0)
        parts, _ = m.snapshot()
        d1 = next(p for p in parts if p.tag == "D1")
        self.assertEqual((d1.first_seen, d1.last_seen, d1.best_conf), (10.0, 20.0, 0.9))
        self.assertEqual(len(parts), 4)


class TestResolver(unittest.TestCase):
    def setUp(self):
        self.parts, self.size = scene().snapshot()

    def test_tag(self):
        self.assertEqual(resolve("what is u5?", self.parts, self.size, 10.0).tags, ["U5"])

    def test_this_is_nearest_centre_small_part(self):
        r = resolve("what is this", self.parts, self.size, 10.0)
        self.assertEqual((r.tags, r.reason), (["U5"], "nearest_centre"))

    def test_kind_word(self):
        self.assertEqual(resolve("how many LEDs", self.parts, self.size, 10.0).kind, "LED")


class TestAnswers(unittest.TestCase):
    def setUp(self):
        self.parts, self.size = scene().snapshot()

    def ask(self, q, now=10.0):
        return answer(q, resolve(q, self.parts, self.size, now), self.parts, self.size, now)

    def test_count_is_honest(self):
        a = self.ask("how many LEDs?")
        self.assertIn("I can see 2 LEDs", a["text"])
        self.assertIn("miss", a["text"])

    def test_what_do_you_see(self):
        self.assertIn("I can see 1 board, 2 LEDs, 1 chip", self.ask("what do you see?")["text"])

    def test_missing_kind_never_says_none_exists(self):
        self.assertIn("may be there", self.ask("where is the resistor?")["text"])

    def test_part_question_marked_for_rag(self):
        self.assertEqual(self.ask("what does U5 do?")["kind"], "part")

    def test_gone_part_says_when_seen(self):
        self.assertIn("last seen at 10 s", self.ask("what is D1?", now=30.0)["text"])


class TestLoop(unittest.TestCase):
    def test_answer_sent_and_logged(self):
        view, log = FakeWebView(), FakeEventLog()
        QuestionLoop(scene(), view, log, threaded=False).ask("how many LEDs", 10.0)
        self.assertEqual(view.messages[-1]["type"], "answer")
        self.assertEqual(log.events[-1]["event"], "question")


class TestFlush(unittest.TestCase):
    def test_flush_drops_old_answers_and_memory_clears(self):
        view, log = FakeWebView(), FakeEventLog()
        m = scene()
        loop = QuestionLoop(m, view, log, threaded=False)
        item = ("how many LEDs", 10.0, *m.snapshot(), 0)
        loop.flush()
        loop._answer(*item)            # asked before Play again: thrown away
        self.assertEqual(view.messages, [])
        m.clear()
        self.assertEqual(m.snapshot()[0], [])


if __name__ == "__main__":
    unittest.main()
