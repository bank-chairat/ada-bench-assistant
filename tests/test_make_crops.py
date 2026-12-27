import unittest

from tools.make_crops import crop_labels, has_small


class Crops(unittest.TestCase):
    def test_box_moves_into_the_crop(self):
        r = crop_labels([(3, 0.3, 0.3, 0.06, 0.06)], (0, 0, 600, 300), 1000, 500)
        self.assertEqual(r[0][0], 3)
        for got, want in zip(r[0][1:], (0.5, 0.5, 0.1, 0.1)):
            self.assertAlmostEqual(got, want)

    def test_mostly_hidden_parts_go(self):
        self.assertEqual(crop_labels([(0, 0.62, 0.3, 0.1, 0.1)], (0, 0, 600, 300), 1000, 500), [])

    def test_small_is_judged_at_model_size(self):
        self.assertTrue(has_small([(0, .5, .5, .04, .04)], 2000, 2000))
        self.assertFalse(has_small([(0, .5, .5, .4, .4)], 2000, 2000))
