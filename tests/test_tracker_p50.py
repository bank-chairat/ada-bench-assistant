"""Tests for the P-50 tracker options. Run:  python -m unittest -v"""
import unittest

from ada.records import Box, Detection
from ada.tracker import IouTracker

B = Box(100, 100, 50, 20)


def d(conf, box=B, kind="resistor"):
    return Detection(kind, kind, box, conf)


def run(tracker, confs, dt=0.1):
    """One part at one place; None = the detector misses it. Returns the shown tags per frame."""
    return [[p.tag for p in tracker.update([] if c is None else [d(c)], i * dt)] for i, c in enumerate(confs)]


class TestP50(unittest.TestCase):
    def test_weak_boxes_never_start_a_part(self):
        self.assertEqual(run(IouTracker(start_conf=0.4), [0.2] * 10)[-1], [])

    def test_weak_boxes_keep_a_part_alive(self):
        tags = run(IouTracker(start_conf=0.4), [0.8] * 5 + [0.2] * 30)
        self.assertEqual(tags[-1], ["R1"])
        self.assertEqual(run(IouTracker(), [0.8] * 5 + [None] * 30)[-1], [])

    def test_returning_part_gets_its_old_tag(self):
        confs = [0.8] * 5 + [None] * 30 + [0.8] * 5
        self.assertEqual(run(IouTracker(remember_s=10), confs)[-1], ["R1"])
        self.assertEqual(run(IouTracker(), confs)[-1], ["R2"])

    def test_part_elsewhere_gets_a_new_tag(self):
        tr = IouTracker(remember_s=10)
        run(tr, [0.8] * 5 + [None] * 30)
        for i in range(5):
            out = tr.update([d(0.8, Box(400, 300, 50, 20))], 4 + i * 0.1)
        self.assertEqual([p.tag for p in out], ["R2"])


if __name__ == "__main__":
    unittest.main()
