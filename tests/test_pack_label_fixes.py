import unittest

from tools.pack_label_fixes import corners, diff, pack, unpack


class PackLabelFixes(unittest.TestCase):
    def test_round_trip_and_damage(self):
        old = [[2, .5, .5, .1, .1], [5, .2, .2, .1, .1]]
        new = [[2, .5, .5, .1, .1], [0, .3, .3, .05, .02]]
        drop, add = diff(old, new)
        self.assertEqual((drop, add), ([1], [corners(new[1])]))
        text = pack([("commons/c1", 2, drop, add)])
        self.assertEqual(unpack(text), [("commons/c1", 2, drop, add)])
        bad = ("A" if text[5] != "A" else "B").join([text[:5], text[6:]])
        with self.assertRaises(SystemExit):
            unpack(bad)


if __name__ == "__main__":
    unittest.main()
