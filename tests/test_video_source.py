"""Tests for ada/video_source.py. Run from the repo root:  python -m unittest -v

Each test makes a tiny video where frame i is filled with brightness 10 * i,
so we can tell which frame came back.
"""
import os
import tempfile
import unittest

import cv2
import numpy as np

from ada.clock import FakeClock
from ada.video_source import VideoFile, VideoSource

FPS = 10
N_FRAMES = 20


def make_video(path, fps=FPS, n=N_FRAMES, size=(64, 48)):
    w, h = size
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for i in range(n):
        writer.write(np.full((h, w, 3), 10 * i, dtype=np.uint8))
    writer.release()


def brightness_index(frame):
    return int(round(float(frame.image.mean()) / 10))


class TestVideoFile(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "clip.avi")
        make_video(self.path)
        self.clock = FakeClock()
        self.video = VideoFile(self.path, self.clock, edited_segments=[(1.0, 1.5)])
        self.video.start()

    def tearDown(self):
        self.video.close()
        self.dir.cleanup()

    def test_is_a_video_source(self):
        self.assertIsInstance(self.video, VideoSource)
        self.assertAlmostEqual(self.video.fps, FPS)

    def test_first_frame_at_time_zero(self):
        f = self.video.newest()
        self.assertEqual(f.index, 0)
        self.assertEqual(brightness_index(f), 0)

    def test_no_new_frame_before_its_time(self):
        self.video.newest()
        self.clock.advance(0.05)
        self.assertIsNone(self.video.newest())

    def test_returns_frame_for_current_time_and_counts_drops(self):
        self.video.newest()
        self.clock.advance(0.55)
        f = self.video.newest()
        self.assertEqual(f.index, 5)
        self.assertEqual(brightness_index(f), 5)
        self.assertAlmostEqual(f.t, 0.5)
        self.assertEqual(self.video.dropped, 4)
        self.assertEqual(self.video.delivered, 2)

    def test_never_reads_ahead_of_the_clock(self):
        for _ in range(8):
            f = self.video.newest()
            if f is not None:
                self.assertLessEqual(f.t, self.clock.now() + 1e-9)
            self.clock.advance(0.1)

    def test_pause_repeats_frame_as_frozen(self):
        self.clock.advance(0.3)
        f = self.video.newest()
        self.clock.pause()
        self.clock.advance(1.0)
        g = self.video.newest()
        self.assertTrue(g.frozen)
        self.assertEqual(g.index, f.index)
        self.assertEqual(self.video.delivered, 1)

    def test_edited_segment_marked(self):
        self.clock.advance(1.2)
        self.assertTrue(self.video.newest().edited)
        self.clock.advance(0.5)
        self.assertFalse(self.video.newest().edited)

    def test_ends_after_last_frame(self):
        self.clock.advance(N_FRAMES / FPS + 0.5)
        self.assertIsNone(self.video.newest())
        self.assertTrue(self.video.ended)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            VideoFile(os.path.join(self.dir.name, "nope.mp4"), FakeClock())


if __name__ == "__main__":
    unittest.main()
