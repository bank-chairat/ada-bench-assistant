import unittest

import numpy as np

from ada.bars import content_box


class TestContentBox(unittest.TestCase):
    def test_side_bars_found(self):
        im = np.zeros((720, 1280, 3), np.uint8)
        im[:, 160:1120] = 90
        self.assertEqual(content_box(im), (160, 0, 1120, 720))

    def test_no_bars_whole_image(self):
        im = np.full((360, 640, 3), 120, np.uint8)
        self.assertEqual(content_box(im), (0, 0, 640, 360))

    def test_dark_picture_with_a_few_bright_pixels_is_not_cropped_to_them(self):
        im = np.full((360, 640, 3), 40, np.uint8)  # dim but not black
        im[0, 0] = 255
        self.assertEqual(content_box(im), (0, 0, 640, 360))

    def test_all_black_kept_whole(self):
        self.assertEqual(content_box(np.zeros((100, 200, 3), np.uint8)), (0, 0, 200, 100))

    def test_thin_edge_ignored(self):
        im = np.full((360, 640, 3), 90, np.uint8)
        im[:, :5] = 0
        self.assertEqual(content_box(im), (0, 0, 640, 360))


if __name__ == "__main__":
    unittest.main()
