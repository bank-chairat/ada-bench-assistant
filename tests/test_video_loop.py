import os
import tempfile
import unittest

import cv2
import numpy as np

from ada.clock import FakeClock
from ada.video_source import VideoFile


class TestLoop(unittest.TestCase):
    def test_loop_restarts_and_time_keeps_counting(self):
        path = os.path.join(tempfile.mkdtemp(), "v.avi")
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
        for k in range(10):
            w.write(np.full((48, 64, 3), k * 20, np.uint8))
        w.release()
        clock = FakeClock()
        v = VideoFile(path, clock, loop=True)
        v.start()
        ts = []
        for _ in range(25):
            f = v.newest()
            if f:
                ts.append(f.t)
            clock.advance(0.1)
        self.assertFalse(v.ended)
        self.assertEqual(ts, sorted(ts))
        self.assertGreater(ts[-1], 2.0)

    def test_restart_plays_from_the_start(self):
        path = os.path.join(tempfile.mkdtemp(), "v.avi")
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
        for k in range(5):
            w.write(np.full((48, 64, 3), k * 40, np.uint8))
        w.release()
        clock = FakeClock()
        v = VideoFile(path, clock)
        v.start()
        for _ in range(8):
            v.newest()
            clock.advance(0.1)
        self.assertTrue(v.ended)
        v.restart()
        f = v.newest()
        self.assertFalse(v.ended)
        self.assertEqual(f.index, 0)


if __name__ == "__main__":
    unittest.main()
