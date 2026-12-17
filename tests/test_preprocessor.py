"""Tests for ada/preprocessor.py. Run from the repo root:  python -m unittest -v"""
import unittest

import cv2
import numpy as np

from ada.preprocessor import Preprocessor
from ada.records import Frame


def checkerboard(h=480, w=640, square=20):
    ys, xs = np.mgrid[0:h, 0:w]
    board = (((ys // square) + (xs // square)) % 2 * 255).astype(np.uint8)
    return cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)


def frame(image, i=0, frozen=False):
    return Frame(t=i / 30, index=i, image=image, frozen=frozen)


class TestPreprocessor(unittest.TestCase):
    def test_resize_keeps_aspect_and_never_upscales(self):
        p = Preprocessor(max_width=640)
        big = p.process(frame(np.zeros((1080, 1920, 3), np.uint8)))
        self.assertEqual((big.width, big.height), (640, 360))
        small = p.process(frame(np.zeros((240, 320, 3), np.uint8), 1))
        self.assertEqual((small.width, small.height), (320, 240))

    def test_first_frame_has_no_steadiness_yet(self):
        p = Preprocessor()
        self.assertIsNone(p.process(frame(checkerboard())).steadiness)

    def test_still_vs_moving(self):
        p = Preprocessor()
        img = checkerboard()
        p.process(frame(img, 0))
        still = p.process(frame(img, 1)).steadiness
        moved = p.process(frame(np.roll(img, 10, axis=1), 2)).steadiness
        self.assertAlmostEqual(still, 1.0)
        self.assertLess(moved, still - 0.1)

    def test_blur_lowers_quality(self):
        p = Preprocessor()
        sharp = p.process(frame(checkerboard(), 0)).quality
        blurred = p.process(frame(cv2.GaussianBlur(checkerboard(), (21, 21), 8), 1)).quality
        self.assertLess(blurred, sharp / 10)

    def test_frozen_frame_is_perfectly_steady_and_keeps_quality(self):
        p = Preprocessor()
        first = p.process(frame(checkerboard(), 0))
        paused = p.process(frame(checkerboard(), 0, frozen=True))
        self.assertTrue(paused.frozen)
        self.assertEqual(paused.steadiness, 1.0)
        self.assertEqual(paused.quality, first.quality)


if __name__ == "__main__":
    unittest.main()
