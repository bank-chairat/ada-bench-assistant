import unittest

from ada.zoom import keep_from_crop, merge, quarters


class Zoom(unittest.TestCase):
    def test_quarters_cover_the_frame(self):
        q = quarters(1000, 500)
        self.assertEqual(q[0], (0, 0, 600, 300))
        self.assertEqual(q[3], (400, 200, 1000, 500))

    def test_cut_or_large_boxes_are_dropped(self):
        crop = (0, 0, 600, 300)
        self.assertTrue(keep_from_crop((0, 0, 50, 50), crop, 1000, 500))      # at the outer edge of the frame
        self.assertFalse(keep_from_crop((560, 10, 600, 50), crop, 1000, 500))  # cut by an inner edge
        self.assertFalse(keep_from_crop((10, 10, 300, 100), crop, 1000, 500))  # too large for a crop

    def test_surer_box_stays(self):
        out = merge([(0.4, 1, (0, 0, 10, 10)), (0.9, 2, (1, 0, 11, 10)), (0.5, 1, (50, 50, 60, 60))])
        self.assertEqual([d[0] for d in out], [0.9, 0.5])


if __name__ == "__main__":
    unittest.main()
