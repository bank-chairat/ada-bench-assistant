import unittest

from ada.zoom import fuse


class Fuse(unittest.TestCase):
    def test_agreement_beats_a_single_vote(self):
        a = [(0.6, 1, (0, 0, 10, 10)), (0.6, 2, (50, 50, 60, 60))]
        b = [(0.4, 1, (1, 0, 11, 10))]
        out = fuse(a, b)
        self.assertEqual([(round(d[0], 2), d[1]) for d in out], [(0.5, 1), (0.3, 2)])

    def test_other_kind_is_not_agreement(self):
        out = fuse([(0.8, 1, (0, 0, 10, 10))], [(0.6, 2, (0, 0, 10, 10))])
        self.assertEqual([(d[0], d[1]) for d in out], [(0.4, 1)])
