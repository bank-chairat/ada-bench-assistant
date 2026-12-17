"""Tests for ada/clock.py. Run from the repo root:  python -m unittest -v"""
import time
import unittest

from ada.clock import Clock, FakeClock, RealClock


class TestFakeClock(unittest.TestCase):
    def test_zero_before_start(self):
        c = FakeClock()
        c.advance(5)
        self.assertEqual(c.now(), 0.0)

    def test_advance(self):
        c = FakeClock()
        c.start()
        c.advance(0.5)
        c.advance(0.25)
        self.assertAlmostEqual(c.now(), 0.75)

    def test_pause_stops_time(self):
        c = FakeClock()
        c.start()
        c.advance(1.0)
        c.pause()
        c.advance(10.0)
        self.assertTrue(c.paused)
        self.assertAlmostEqual(c.now(), 1.0)
        c.resume()
        c.advance(0.5)
        self.assertAlmostEqual(c.now(), 1.5)

    def test_cannot_go_backwards(self):
        c = FakeClock()
        c.start()
        with self.assertRaises(ValueError):
            c.advance(-1)

    def test_is_a_clock(self):
        self.assertIsInstance(FakeClock(), Clock)


class TestRealClock(unittest.TestCase):
    def test_runs_forward(self):
        c = RealClock()
        c.start()
        time.sleep(0.05)
        self.assertGreaterEqual(c.now(), 0.04)

    def test_pause_freezes_and_resume_continues(self):
        c = RealClock()
        c.start()
        time.sleep(0.05)
        c.pause()
        frozen = c.now()
        time.sleep(0.1)
        self.assertAlmostEqual(c.now(), frozen, places=6)
        c.resume()
        time.sleep(0.05)
        self.assertGreaterEqual(c.now(), frozen + 0.04)
        self.assertLess(c.now(), frozen + 0.09)


if __name__ == "__main__":
    unittest.main()
