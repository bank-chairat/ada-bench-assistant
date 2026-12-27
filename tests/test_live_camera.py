import threading
import time
import unittest

import numpy as np

from ada.clock import FakeClock
from ada.video_source import LiveCamera


class FakeCapture:
    """Hands out numbered pictures (pixel value = picture number); can be told to fail."""

    def __init__(self, fail=False):
        self.n, self.fail, self.released = 0, fail, False
        self.lock = threading.Lock()

    def isOpened(self):
        return True

    def get(self, prop):
        return 30.0

    def read(self):
        time.sleep(0.002)
        if self.fail:
            return False, None
        with self.lock:
            self.n += 1
            return True, np.full((48, 64, 3), self.n % 256, np.uint8)

    def release(self):
        self.released = True


def wait_for(cam, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        f = cam.newest()
        if f is not None:
            return f
        time.sleep(0.005)
    return None


class TestLiveCamera(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.cap = FakeCapture()
        self.cam = LiveCamera(0, self.clock, capture=self.cap)
        self.cam.start()

    def tearDown(self):
        self.cam.close()

    def test_gives_the_newest_picture_and_counts_the_rest_as_dropped(self):
        time.sleep(0.1)                                     # the camera delivers many pictures meanwhile
        f = wait_for(self.cam)
        self.assertIsNotNone(f)
        self.assertGreater(int(f.image[0, 0, 0]), 1)        # not the first picture: the newest one
        self.assertGreater(self.cam.dropped, 0)
        self.assertIsNone(self.cam.newest())                # nothing new until the camera delivers again
        self.assertEqual(self.cam.frame_count, 0)
        self.assertFalse(self.cam.ended)

    def test_pause_freezes_the_last_picture(self):
        f = wait_for(self.cam)
        self.clock.pause()
        g = self.cam.newest()
        self.assertTrue(g.frozen)
        self.assertEqual(int(g.image[0, 0, 0]), int(f.image[0, 0, 0]))
        self.clock.resume()
        self.assertFalse(wait_for(self.cam).frozen)

    def test_close_releases_the_camera(self):
        self.cam.close()
        self.assertTrue(self.cap.released)


class TestLostCamera(unittest.TestCase):
    def test_a_camera_that_stops_giving_pictures_ends(self):
        cam = LiveCamera(0, FakeClock(), capture=FakeCapture(fail=True))
        cam.start()
        end = time.monotonic() + 2
        while not cam.ended and time.monotonic() < end:
            time.sleep(0.01)
        self.assertTrue(cam.ended)
        cam.close()


if __name__ == "__main__":
    unittest.main()
