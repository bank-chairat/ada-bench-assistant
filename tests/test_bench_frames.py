import unittest

from tools.bench_frames import pick_times


class TestPickTimes(unittest.TestCase):
    def test_short_clip_keeps_whole_grid(self):
        self.assertEqual(pick_times(6.4), [0.0, 2.0, 4.0, 6.0])

    def test_exact_end_not_included(self):
        self.assertEqual(pick_times(4.0), [0.0, 2.0])

    def test_long_clip_capped_and_spread(self):
        times = pick_times(60.4)
        self.assertEqual(len(times), 10)
        self.assertEqual(times[0], 0.0)
        self.assertEqual(times[-1], 60.0)
        self.assertEqual(times, sorted(set(times)))

    def test_empty(self):
        self.assertEqual(pick_times(0), [])


if __name__ == "__main__":
    unittest.main()
