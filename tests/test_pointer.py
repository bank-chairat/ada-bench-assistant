import unittest

import numpy as np

from ada.pointer import NAMES, PROMPT, Pointer, combine, cut, kind_of, outlined
from tools import name_test_run
from tools.make_name_test import crop


class FakeNamer:
    def name(self, img, box):
        self.box = box
        return {"resistor": 0.5, "chip": 0.3, "potentiometer": 0.2}


class Vision:
    def __init__(self, reply):
        self.reply = reply

    def ask(self, prompt, jpeg):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


class TestPointer(unittest.TestCase):
    img = np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8)

    def run_one(self, vision, share=(0.6, 0.5, 0.1, 0.1)):
        out, namer = [], FakeNamer()
        Pointer(namer, vision, background=False).look(self.img, share, 7, out.append)
        return out, namer

    def test_quick_answer_first_then_with_qwen(self):
        out, namer = self.run_one(Vision("chip"))
        self.assertEqual([(m["name"], m["final"]) for m in out], [("resistor", False), ("chip", True)])
        self.assertEqual([round(v) for v in namer.box], [40, 30, 240, 150])

    def test_qwen_saying_potentiometer_adds_nothing(self):
        self.assertEqual(combine({"resistor": 0.5, "potentiometer": 0.3}, "potentiometer")[0], "resistor")

    def test_no_ollama_keeps_our_own_answer(self):
        self.assertEqual(self.run_one(Vision(OSError("refused")))[0][-1]["name"], "resistor")

    def test_sure_answers_at_once_and_does_not_ask_qwen(self):
        class Sure(FakeNamer):
            def name(self, img, box):
                return {"resistor": 0.71, "chip": 0.29, "potentiometer": 0.0}
        out = []
        Pointer(Sure(), Vision(AssertionError("qwen was asked")), background=False).look(self.img, (0.1, 0.1, 0.6, 0.5), 1, out.append)
        self.assertEqual([(m["name"], m["sure"], m["final"]) for m in out], [("resistor", True, True)])
        self.assertGreaterEqual(out[0]["ms"], 0)
        self.assertEqual(combine(Sure().name(None, None), "chip")[0], "resistor")      # qwen could not have changed it
        self.assertEqual([m["sure"] for m in self.run_one(Vision("resistor"))[0]], [False, False])

    def test_quick_look_sends_the_same_words_as_the_test_on_the_mac(self):
        from ada.pointer import QUICK_LIST, QUICK_PROMPT
        seen = []

        class Quick:
            def ask(self, *words):
                seen.append(words)
                return "chip"
        out = []
        Pointer(FakeNamer(), Quick(), background=False, quick=True).look(self.img, (0.1, 0.1, 0.6, 0.5), 1, out.append)
        self.assertEqual((seen[0][0], seen[0][2], out[-1]["name"]), (QUICK_PROMPT, QUICK_LIST, "chip"))

    def test_warm_up_asks_once_and_survives_no_ollama(self):
        import contextlib
        import io
        for vision, word in ((Vision("chip"), "ready"), (Vision(OSError("refused")), "did not answer")):
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                Pointer(FakeNamer(), vision, background=False).warm()
            self.assertIn(word, said.getvalue())

    def test_too_small_box(self):
        self.assertIn("error", self.run_one(None, (0.5, 0.5, 0.501, 0.501))[0][0])

    def test_same_picture_and_question_as_in_the_test_on_the_mac(self):
        box = [50, 60, 120, 100]
        self.assertEqual(outlined(self.img, box), crop(self.img, box, "context"))
        self.assertEqual(NAMES, name_test_run.NAMES)
        self.assertIn(name_test_run.START["context"], PROMPT)
        self.assertTrue(all(kind_of(n) == k for k, n in NAMES.items()))

    def test_cut_is_square_even_at_the_edge(self):
        self.assertEqual(cut(self.img, [380, 280, 400, 300]).shape, (224, 224, 3))


if __name__ == "__main__":
    unittest.main()
