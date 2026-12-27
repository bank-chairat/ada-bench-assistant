import unittest

import numpy as np

from ada.overlay import Overlay
from ada.part_numbers import PartNumbers
from ada.records import Box, Track


class TestPartNumbers(unittest.TestCase):
    def test_numbers_stay_and_free_up(self):
        p = PartNumbers()
        self.assertEqual(p.update(["X1", "A1", "D1"]), {"X1": 1, "A1": 2, "D1": 3})
        self.assertEqual(p.update(["X1", "D1"]), {"X1": 1, "D1": 3})          # A1 left: 2 is free, the rest stay
        self.assertEqual(p.update(["X1", "D1", "D2"]), {"X1": 1, "D1": 3, "D2": 2})   # smallest free number
        p.clear()
        self.assertEqual(p.update(["D2"]), {"D2": 1})


class TestBadges(unittest.TestCase):
    def test_badge_drawn_only_when_numbers_given(self):
        img = np.zeros((360, 640, 3), np.uint8)
        tr = Track(tag="D1", kind="LED", cls="LED", box=Box(100, 100, 120, 80), conf=0.9, first_seen=0, last_seen=0)
        plain = Overlay().draw(img, [tr])
        badged = Overlay().draw(img, [tr], numbers={"D1": 7})
        corner = (slice(102, 118), slice(190, 218))            # inside the box, top right
        self.assertEqual(int(plain[corner].max()), 0)
        self.assertEqual(int(badged[corner].max()), 255)       # white badge


if __name__ == "__main__":
    unittest.main()
