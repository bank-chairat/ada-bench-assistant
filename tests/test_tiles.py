import unittest

from ada.tiles import merge, tile_grid, touches_inner_edge


class TestTiles(unittest.TestCase):
    def test_one_tile_is_whole_frame(self):
        self.assertEqual(tile_grid(1280, 720, 1), [(0, 0, 1280, 720)])

    def test_grid_covers_frame_with_overlap(self):
        t = tile_grid(1280, 720, 3, overlap=0.2)
        self.assertEqual(len(t), 9)
        self.assertEqual(t[0][:2], (0, 0))
        self.assertEqual(t[-1][2:], (1280, 720))
        self.assertLess(t[1][0], t[0][2])  # neighbours overlap

    def test_inner_edge(self):
        tile = (400, 0, 900, 400)
        self.assertTrue(touches_inner_edge((401, 50, 450, 90), tile, 1280, 720))
        self.assertFalse(touches_inner_edge((500, 0, 550, 40), tile, 1280, 720))  # top is the frame edge

    def test_merge_keeps_best_same_kind_only(self):
        d = [("resistor", (0, 0, 10, 10), 0.5), ("resistor", (1, 1, 11, 11), 0.9), ("LED", (0, 0, 10, 10), 0.4)]
        out = merge(d)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0][2], 0.9)


if __name__ == "__main__":
    unittest.main()
