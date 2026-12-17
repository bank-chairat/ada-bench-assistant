"""Tests for ada/records.py. Run from the repo root:  python -m unittest -v"""
import dataclasses
import unittest

import numpy as np

from ada.records import Box, Detection, Frame, Scene, Track


def blank_image(h=480, w=640):
    return np.zeros((h, w, 3), dtype=np.uint8)


class TestBox(unittest.TestCase):
    def test_area_and_center(self):
        b = Box(10, 20, 30, 40)
        self.assertEqual(b.area, 1200)
        self.assertEqual(b.center, (25, 40))

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            Box(0, 0, -1, 5)


class TestFrame(unittest.TestCase):
    def test_size_from_image(self):
        f = Frame(t=1.5, index=45, image=blank_image(480, 640))
        self.assertEqual((f.height, f.width), (480, 640))
        self.assertFalse(f.frozen)
        self.assertIsNone(f.steadiness)

    def test_bad_image_shape_rejected(self):
        with self.assertRaises(ValueError):
            Frame(t=0, index=0, image=np.zeros((480, 640), dtype=np.uint8))

    def test_negative_time_rejected(self):
        with self.assertRaises(ValueError):
            Frame(t=-0.1, index=0, image=blank_image())


class TestDetectionAndTrack(unittest.TestCase):
    def test_confidence_range(self):
        with self.assertRaises(ValueError):
            Detection("Resistor", "resistor", Box(0, 0, 10, 10), conf=1.2)

    def test_label_with_and_without_value(self):
        tr = Track("R1", "resistor", "Resistor", Box(0, 0, 10, 4), 0.9, 1.0, 2.0)
        self.assertEqual(tr.label, "R1 · resistor")
        tr10k = dataclasses.replace(tr, value="10k")
        self.assertEqual(tr10k.label, "R1 · resistor 10k")

    def test_seen_times_in_order(self):
        with self.assertRaises(ValueError):
            Track("U1", "chip", "IC-Chip", Box(0, 0, 10, 10), 0.8, first_seen=5.0, last_seen=4.0)

    def test_records_cannot_be_changed(self):
        d = Detection("Resistor", "resistor", Box(0, 0, 10, 10), 0.5)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            d.conf = 0.9


class TestScene(unittest.TestCase):
    def test_find_by_tag(self):
        r1 = Track("R1", "resistor", "Resistor", Box(0, 0, 10, 4), 0.9, 0.0, 1.0)
        u1 = Track("U1", "chip", "IC-Chip", Box(50, 50, 30, 20), 0.8, 0.0, 1.0)
        scene = Scene(t=1.0, tracks=(r1, u1))
        self.assertIs(scene.find("U1"), u1)
        self.assertIsNone(scene.find("D1"))


if __name__ == "__main__":
    unittest.main()
