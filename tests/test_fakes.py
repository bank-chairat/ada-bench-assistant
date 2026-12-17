"""Tests for FakeDetector and FakeTracker. Run from the repo root:  python -m unittest -v"""
import time
import unittest

import numpy as np

from ada.detector import Detector, FakeDetector
from ada.records import Box, Detection, Frame
from ada.tracker import FakeTracker, Tracker, tag_letter


def blank_frame(t=0.0):
    return Frame(t=t, index=0, image=np.zeros((360, 640, 3), np.uint8))


class TestFakeDetector(unittest.TestCase):
    def test_is_a_detector_and_returns_defaults(self):
        d = FakeDetector()
        self.assertIsInstance(d, Detector)
        kinds = [x.kind for x in d.detect(blank_frame())]
        self.assertEqual(kinds, ["resistor", "chip", "LED"])

    def test_delay(self):
        d = FakeDetector(delay_ms=50)
        start = time.perf_counter()
        d.detect(blank_frame())
        self.assertGreaterEqual(time.perf_counter() - start, 0.045)


class TestFakeTracker(unittest.TestCase):
    def test_tag_letters(self):
        self.assertEqual(tag_letter("chip"), "U")
        self.assertEqual(tag_letter("LED"), "D")
        self.assertEqual(tag_letter("spaceship"), "X")

    def test_numbers_per_letter_and_keeps_first_seen(self):
        tr = FakeTracker()
        self.assertIsInstance(tr, Tracker)
        dets = [
            Detection("Resistor", "resistor", Box(0, 0, 10, 4), 0.9),
            Detection("Resistor", "resistor", Box(50, 0, 10, 4), 0.9),
            Detection("LED-Light", "LED", Box(90, 0, 5, 8), 0.8),
        ]
        first = tr.update(dets, t=1.0)
        self.assertEqual([x.label for x in first], ["R1 · resistor", "R2 · resistor", "D1 · LED"])
        later = tr.update(dets, t=3.0)
        self.assertEqual(later[0].first_seen, 1.0)
        self.assertEqual(later[0].last_seen, 3.0)


if __name__ == "__main__":
    unittest.main()
