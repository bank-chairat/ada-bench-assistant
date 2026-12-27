"""Tests for ada/label_mapper.py. Run from the repo root:  python -m unittest -v"""
import json
import os
import unittest

from ada.label_mapper import CATALOG, LabelMapper, kind_for_model_class


class TestLabelMapper(unittest.TestCase):
    def setUp(self):
        self.m = LabelMapper()

    def test_all_61_classes_mapped_to_known_kinds(self):
        with open(os.path.join(CATALOG, "kinds.json"), encoding="utf-8") as fh:
            kinds = set(json.load(fh)["kinds"])
        self.assertEqual(len(self.m.classes), 61)
        for c in self.m.classes:
            k = self.m.kind(c)
            self.assertTrue(k is None or (k in kinds and k != "ignore" and not k.startswith("tool:")), c)

    def test_examples(self):
        self.assertEqual(self.m.kind("Film-Capacitor"), "capacitor")
        self.assertEqual(self.m.kind("Bridge-Rectifier"), "diode")
        self.assertIsNone(self.m.kind("Pin-Header"))
        self.assertEqual(self.m.kind_of_index(50), "resistor")


class TestModelClasses(unittest.TestCase):
    def test_both_model_kinds(self):
        self.assertEqual(kind_for_model_class("Film-Capacitor"), "capacitor")   # ElectroCom61 model
        self.assertEqual(kind_for_model_class("capacitor"), "capacitor")        # kinds model (D44)
        self.assertIsNone(kind_for_model_class("hidden"))
        self.assertIsNone(kind_for_model_class("Pin-Header"))
        with self.assertRaises(KeyError):
            kind_for_model_class("banana")


if __name__ == "__main__":
    unittest.main()
