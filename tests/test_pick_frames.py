"""Tests for tools/pick_frames.py. Run from the repo root:  python -m unittest -v"""
import random
import unittest

from tools.pick_frames import parse_ranges, parse_times, pick_times, plan, subtract

ROW = {"duration_s": "213.2", "bench_start": "62", "bench_end": "135", "skip": "0-16", "held_times": ""}


class TestPickFrames(unittest.TestCase):
    def test_parsing(self):
        self.assertEqual(parse_ranges("0-16; 200-213"), [(0.0, 16.0), (200.0, 213.0)])
        self.assertEqual(parse_times("45; 78.5"), [45.0, 78.5])
        self.assertEqual(parse_ranges(""), [])

    def test_subtract(self):
        self.assertEqual(subtract([(0, 100)], [(10, 20)]), [(0, 10), (20, 100)])
        self.assertEqual(subtract([(0, 10)], [(0, 16)]), [])

    def test_counts_and_places(self):
        frames = plan(ROW, seed=1)
        inside = [f["t"] for f in frames if f["pick"] == "random_in"]
        outside = [f["t"] for f in frames if f["pick"] == "random_out"]
        self.assertEqual((len(inside), len(outside)), (15, 3))
        self.assertTrue(all(62 <= t <= 135 for t in inside))
        self.assertTrue(all((16 <= t < 62) or (135 < t <= 213.2) for t in outside))

    def test_gap_between_frames(self):
        times = sorted(f["t"] for f in plan(ROW, seed=2))
        self.assertTrue(all(b - a >= 2.0 for a, b in zip(times, times[1:])))

    def test_same_seed_same_frames(self):
        self.assertEqual(plan(ROW, seed=7), plan(ROW, seed=7))
        self.assertNotEqual(plan(ROW, seed=7), plan(ROW, seed=8))

    def test_held_times_kept_and_avoided(self):
        row = dict(ROW, held_times="70; 100")
        frames = plan(row, seed=3)
        held = [f["t"] for f in frames if f["pick"] == "held"]
        self.assertEqual(held, [70.0, 100.0])
        others = [f["t"] for f in frames if f["pick"] != "held"]
        self.assertTrue(all(abs(t - h) >= 2.0 for t in others for h in held))

    def test_several_bench_stretches(self):
        row = dict(ROW, bench="20-60;65-120")
        frames = plan(row, seed=4)
        inside = [f["t"] for f in frames if f["pick"] == "random_in"]
        outside = [f["t"] for f in frames if f["pick"] == "random_out"]
        self.assertTrue(all(20 <= t <= 60 or 65 <= t <= 120 for t in inside))
        self.assertTrue(all(not (20 <= t <= 60 or 65 <= t <= 120) and t >= 16 for t in outside))

    def test_short_stretch_gives_fewer_frames_not_a_crash(self):
        got = pick_times(random.Random(0), 15, [(0.0, 5.0)], taken=[])
        self.assertLessEqual(len(got), 3)


if __name__ == "__main__":
    unittest.main()
