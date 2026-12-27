"""Tests for tools/track_stats.py. Run:  python -m unittest -v"""
import unittest

from tools.track_stats import stats


def E(t, *parts):
    return {"t": t, "parts": [{"tag": tag, "box": box} for tag, box in parts]}


class TestTrackStats(unittest.TestCase):
    def test_jump_blink_and_rates(self):
        ev = [E(0.0, ("R1", [0, 0, 10, 10])),
              E(0.5, ("R1", [1, 0, 10, 10])),      # small move: no jump
              E(1.0, ("R1", [100, 100, 10, 10])),  # moved to another part: jump
              E(1.5),                               # R1 gone
              E(2.0, ("R1", [100, 100, 10, 10])),  # back within 1 s: blink
              E(4.0),
              E(6.0, ("R1", [100, 100, 10, 10]), ("C1", [50, 50, 5, 5]))]  # back after 4 s: not a blink
        s = stats(ev)
        self.assertEqual((s["jumps"], s["blinks"], s["new_tags"]), (1, 1, 2))
        self.assertAlmostEqual(s["minutes"], 0.1)
        self.assertAlmostEqual(s["jumps_per_min"], 10.0)


if __name__ == "__main__":
    unittest.main()
