"""Tests for tools/tag_births.py. Run:  python -m unittest -v"""
import unittest

from tools.tag_births import births


class TestBirths(unittest.TestCase):
    def test_births_skip_first_frame_and_filter_kinds(self):
        tr = [{"t": 0.0, "parts": [{"tag": "X1", "kind": "breadboard"}]},
              {"t": 0.1, "parts": [{"tag": "X1", "kind": "breadboard"}, {"tag": "R1", "kind": "resistor"}]},
              {"t": 0.2, "parts": [{"tag": "X2", "kind": "breadboard"}]}]
        self.assertEqual(births(tr), [(1, "R1", "resistor"), (2, "X2", "breadboard")])
        self.assertEqual(births(tr, {"breadboard"}), [(2, "X2", "breadboard")])


if __name__ == "__main__":
    unittest.main()
