"""Tests for tools/scorer.py and tools/make_clip30.py. Run from the repo root:  python -m unittest -v"""
import os
import tempfile
import unittest

import cv2
import numpy as np

from tools.make_clip30 import halve_fps
from tools.scorer import format_report, speed_report


def fake_log(pause=False):
    """10 frames at 0.1 s spacing from a 10 fps video, 5 more dropped."""
    ev = [{"event": "run_start", "wall": 0.0, "fps": 10.0},
          {"event": "video_start", "wall": 1.0, "fps": 10.0}]
    wall = 1.0
    for i in range(10):
        wall += 0.1
        if pause and i == 5:
            ev.append({"event": "command", "wall": wall, "cmd": {"cmd": "pause"}})
            wall += 2.0
            ev.append({"event": "command", "wall": wall, "cmd": {"cmd": "play"}})
        ev.append({"event": "frame", "wall": round(wall, 3), "t": i * 0.1, "clock_t": i * 0.1 + 0.03,
                   "ms": {"read": 1.0, "pre": 4.0, "detect": 2.0},
                   "pre_ms": {"resize": 2.0, "steady": 1.0, "sharp": 1.0}, "total_ms": 7.0})
    ev.append({"event": "run_end", "wall": wall, "processed": 10, "delivered": 10, "dropped": 5})
    return ev


class TestSpeedReport(unittest.TestCase):
    def test_counts_medians_and_lag(self):
        r = speed_report(fake_log())
        self.assertEqual(r.processed, 10)
        self.assertAlmostEqual(r.dropped_share, 5 / 15)
        self.assertEqual(r.stage_median_ms["pre"], 4.0)
        self.assertEqual(r.pre_median_ms["resize"], 2.0)
        self.assertAlmostEqual(r.late_ms_max, 30.0, places=6)
        self.assertAlmostEqual(r.playing_s, 1.0, places=6)
        self.assertAlmostEqual(r.processed_fps, 10.0, places=6)

    def test_pause_time_is_left_out(self):
        r = speed_report(fake_log(pause=True))
        self.assertAlmostEqual(r.playing_s, 1.0, places=6)

    def test_format_mentions_key_numbers(self):
        text = format_report(speed_report(fake_log()))
        self.assertIn("Dropped          5 (33.3%)", text)
        self.assertIn("resize", text)

    def test_empty_log_rejected(self):
        with self.assertRaises(ValueError):
            speed_report([{"event": "run_start", "wall": 0.0}])


class TestMakeClip30(unittest.TestCase):
    def test_keeps_every_second_frame_at_half_fps(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, "in.avi"), os.path.join(d, "out.avi")
            w = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"MJPG"), 20, (32, 24))
            for i in range(10):
                w.write(np.full((24, 32, 3), 20 * i, np.uint8))
            w.release()
            fps, n = halve_fps(src, dst)
            self.assertEqual((fps, n), (10, 5))
            cap = cv2.VideoCapture(dst)
            values = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                values.append(round(float(f.mean()) / 20))
            self.assertEqual(values, [0, 2, 4, 6, 8])


if __name__ == "__main__":
    unittest.main()
