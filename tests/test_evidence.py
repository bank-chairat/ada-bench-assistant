import unittest

from ada.records import Box, Detection
from ada.tracker import EvidenceTracker


def det(conf, x=0):
    return Detection("resistor", "resistor", Box(x, 0, 50, 20), conf)


class Evidence(unittest.TestCase):
    def run_it(self, confs):
        tr = EvidenceTracker(cut=0.45)
        return [tr.update([det(c)] if c else [], i / 10) for i, c in enumerate(confs)]

    def test_steady_medium_confidence_is_shown(self):
        self.assertEqual([p.tag for p in self.run_it([0.5] * 20)[-1]], ["R1"])

    def test_steady_low_confidence_is_not(self):
        self.assertEqual(self.run_it([0.3] * 20)[-1], ())

    def test_part_fades_when_missed(self):
        self.assertEqual(self.run_it([0.5] * 20 + [0] * 5)[-1], ())

    def test_hidden_parts_use_no_tag_number(self):
        tr = EvidenceTracker(cut=0.45)
        for i in range(20):
            out = tr.update([det(0.3), det(0.8, 200)], i / 10)
        self.assertEqual([p.tag for p in out], ["R1"])
