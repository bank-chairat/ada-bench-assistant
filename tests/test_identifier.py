import unittest

import numpy as np

from ada.event_log import FakeEventLog
from ada.identifier import FakeVision, Identifier, crop_jpeg, parse
from ada.knowledge_base import FakeEmbedder, KnowledgeBase
from ada.question_loop import QuestionLoop
from ada.rag_writer import FakeWriter
from ada.records import Box, Track
from ada.scene_memory import SceneMemory
from ada.web_view import FakeWebView


def bench(tag="A1", kind="board/module"):
    m = SceneMemory()
    image = np.full((360, 640, 3), 90, np.uint8)
    m.update([Track(tag=tag, kind=kind, cls=kind, box=Box(100, 150, 300, 180), conf=0.88,
                    first_seen=1.0, last_seen=1.0)], 1.0, (640, 360), image=image)
    return m


class TestParse(unittest.TestCase):
    def test_only_names_on_the_list(self):
        self.assertEqual(parse("Arduino Uno", "board/module"), "Arduino Uno")
        self.assertEqual(parse("- Arduino Uno.", "board/module"), "Arduino Uno")
        self.assertIsNone(parse("can't tell", "board/module"))
        self.assertIsNone(parse("sensor, display or driver module", "board/module"))   # means no exact name
        self.assertIsNone(parse("another Arduino board", "board/module"))     # a look-alike, not an Uno (P-43)
        self.assertIsNone(parse("Raspberry Pi", "board/module"))     # on the list, but not a name Ada says (P-43)
        self.assertIsNone(parse("Arduino Nano", "board/module"))     # right 1 time in 8 in P-43
        self.assertIsNone(parse("ESP32 board", "board/module"))
        self.assertIsNone(parse("Arduino Leonardo", "board/module"))           # not on the list
        self.assertIsNone(parse("555 timer", "board/module"))                  # on another kind's list
        self.assertIsNone(parse("555 timer", "chip"))                # wrong 2 times in 2 in P-43
        self.assertEqual(parse("ATmega328P", "chip"), "ATmega328P")


class TestCrop(unittest.TestCase):
    def test_crop_is_a_small_jpeg_and_tiny_boxes_are_skipped(self):
        img = np.zeros((1080, 1920, 3), np.uint8)
        jpeg = crop_jpeg(img, Box(100, 100, 1200, 800))
        self.assertTrue(jpeg.startswith(b"\xff\xd8"))
        self.assertIsNone(crop_jpeg(img, Box(5, 5, 8, 8)))
        self.assertIsNone(crop_jpeg(None, Box(5, 5, 80, 80)))


class TestIdentifier(unittest.TestCase):
    def test_asks_once_per_tag(self):
        v = FakeVision("Arduino Uno")
        ident = Identifier(v)
        img = np.zeros((360, 640, 3), np.uint8)
        self.assertEqual(ident.name("A1", "board/module", img, Box(10, 10, 200, 100))[0], "Arduino Uno")
        self.assertEqual(ident.name("A1", "board/module", img, Box(10, 10, 200, 100))[1], "cached")
        self.assertEqual(v.calls, 1)
        ident.clear()
        ident.name("A1", "board/module", img, Box(10, 10, 200, 100))
        self.assertEqual(v.calls, 2)

    def test_kinds_without_a_list_are_not_looked_at(self):
        v = FakeVision("Arduino Uno")
        self.assertEqual(Identifier(v).name("R1", "resistor", None, Box(0, 0, 50, 20)), (None, "kind has no list"))
        self.assertEqual(v.calls, 0)


class TestLoopLooks(unittest.TestCase):
    def ask(self, reply):
        view, log = FakeWebView(), FakeEventLog()
        loop = QuestionLoop(bench(), view, log, threaded=False, kb=KnowledgeBase(FakeEmbedder()), writer=FakeWriter(),
                            identifier=Identifier(FakeVision(reply)))
        loop.ask("what does A1 do?", 1.0)
        return view.messages[-1], log.events[-1]["rag"]

    def test_a_name_goes_into_the_answer_and_the_search(self):
        msg, rec = self.ask("Arduino Uno")
        self.assertTrue(msg["text"].startswith("A1 looks like an Arduino Uno, at the "))
        self.assertNotIn("%", msg["text"])
        self.assertIn("Arduino Uno", rec["query"])
        self.assertEqual(rec["look"]["name"], "Arduino Uno")

    def test_cant_tell_stays_generic(self):
        msg, rec = self.ask("can't tell")
        self.assertTrue(msg["text"].startswith("A1 looks like a board, at the "))
        self.assertIn("board/module", rec["query"])
        self.assertIsNone(rec["look"]["name"])

    def test_vision_offline_still_answers(self):
        class Down:
            def ask(self, prompt, jpeg):
                raise OSError("connection refused")
        view, log = FakeWebView(), FakeEventLog()
        QuestionLoop(bench(), view, log, threaded=False, kb=KnowledgeBase(FakeEmbedder()), writer=FakeWriter(),
                     identifier=Identifier(Down())).ask("what does A1 do?", 1.0)
        self.assertTrue(view.messages[-1]["text"])
        self.assertTrue(log.events[-1]["rag"]["look"]["how"].startswith("error"))


class TestBackgroundLook(unittest.TestCase):
    def slow(self, reply="Arduino Uno"):
        import threading

        class Slow:
            def __init__(self):
                self.go, self.calls = threading.Event(), 0

            def ask(self, prompt, jpeg):
                self.calls += 1
                self.go.wait(5)
                return reply
        return Slow()

    def test_question_waits_for_the_running_look_instead_of_asking_again(self):
        import threading
        v = self.slow()
        ident = Identifier(v)
        img = np.zeros((360, 640, 3), np.uint8)
        self.assertTrue(ident.prelook("A1", "board/module", img, Box(10, 10, 200, 100)))
        self.assertFalse(ident.wants("A1", "board/module"))           # already being looked at
        out = {}
        t = threading.Thread(target=lambda: out.update(r=ident.name("A1", "board/module", img, Box(10, 10, 200, 100))))
        t.start()
        v.go.set()
        t.join(5)
        self.assertEqual(out["r"], ("Arduino Uno", "waited"))
        self.assertEqual(v.calls, 1)
        self.assertEqual(ident.name("A1", "board/module", img, Box(10, 10, 200, 100)), ("Arduino Uno", "cached"))

    def test_restart_drops_a_look_that_started_before_it(self):
        import time
        v = self.slow()
        ident = Identifier(v)
        img = np.zeros((360, 640, 3), np.uint8)
        ident.prelook("A1", "board/module", img, Box(10, 10, 200, 100))
        time.sleep(0.05)
        ident.clear()                         # Play again: A1 may be a different part now
        v.go.set()
        time.sleep(0.2)
        self.assertTrue(ident.wants("A1", "board/module"))           # nothing stored from the old run

    def test_loop_starts_looks_for_new_boards_only(self):
        v = FakeVision("Arduino Uno")
        ident = Identifier(v, background=False)
        started = []
        ident.prelook = lambda tag, kind, image, box: started.append(tag) or True
        loop = QuestionLoop(SceneMemory(), FakeWebView(), FakeEventLog(), threaded=False, identifier=ident)
        img = np.zeros((360, 640, 3), np.uint8)
        tracks = [Track(tag="A1", kind="board/module", cls="b", box=Box(10, 10, 200, 100), conf=0.9, first_seen=0, last_seen=0),
                  Track(tag="R1", kind="resistor", cls="r", box=Box(300, 10, 40, 10), conf=0.9, first_seen=0, last_seen=0),
                  Track(tag="U2", kind="chip", cls="c", box=Box(300, 100, 60, 40), conf=0.3, first_seen=0, last_seen=0)]
        loop.prelook(tracks, img, 1.0)
        self.assertEqual(started, [])         # nothing has stayed 3 s yet (K-39)
        loop.prelook(tracks, img, 3.5)
        self.assertEqual(started, ["A1"])     # resistors have no list; U2 is too unsure to look at


class TestIntro(unittest.TestCase):
    def test_plain_words_no_percent(self):
        from ada.answer_writer import intro
        from ada.scene_memory import Memory
        sure = Memory("D1", "LED", 0.0, 5.0, 0.9, Box(0, 0, 20, 20), 0.82)
        guess = Memory("R3", "resistor", 0.0, 5.0, 0.45, Box(600, 300, 20, 8), 0.41)
        self.assertEqual(intro(sure, (640, 360), False), "D1 looks like an LED, at the top left.")
        self.assertEqual(intro(guess, (640, 360), False), "R3 might be a resistor, at the bottom right.")
        self.assertEqual(intro(guess, (640, 360), True), "R3 might be a resistor, last seen at 5 s.")
        self.assertEqual(intro(guess, (640, 360), False, "Arduino Uno"), "R3 looks like an Arduino Uno, at the bottom right.")


if __name__ == "__main__":
    unittest.main()
