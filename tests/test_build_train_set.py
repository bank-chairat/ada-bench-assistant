"""Tests for tools/build_train_set.py and the D44 mappings. Run:  python -m unittest -v"""
import json
import os
import tempfile
import unittest

from ada.label_mapper import CATALOG
from tools.build_train_set import convert, yaml_names

with open(os.path.join(CATALOG, "kinds_model.json"), encoding="utf-8") as _fh:
    KINDS = json.load(_fh)["classes"]


class TestBuildTrainSet(unittest.TestCase):
    def test_mappings_use_known_kinds(self):
        with open(os.path.join(CATALOG, "source_to_kind.json"), encoding="utf-8") as fh:
            src = json.load(fh)
        for name, table in src.items():
            if name == "about":
                continue
            for c, k in table.items():
                self.assertTrue(k is None or k in KINDS, f"{name}: {c} -> {k}")
        self.assertEqual(KINDS[-1], "hidden")

    def test_convert_boxes_polygons_and_null(self):
        lines = ["0 0.5 0.5 0.1 0.1",                 # box
                 "1 0.2 0.2 0.1 0.1",                 # class mapped to null
                 "0 0.1 0.1 0.3 0.1 0.3 0.4 0.1 0.4", # polygon -> box x 0.1..0.3, y 0.1..0.4
                 "0 0.1 0.2 0.3"]                     # odd count: unreadable
        out, dropped, bad = convert(lines, {0: 6, 1: None})
        self.assertEqual(out, ["6 0.500000 0.500000 0.100000 0.100000", "6 0.200000 0.250000 0.200000 0.300000"])
        self.assertEqual((dropped, bad), (1, 1))

    def test_yaml_names(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "data.yaml")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write("nc: 3\nnames: ['breadboard', 'resistor', 'wire']\n\nroboflow:\n  version: 1\n")
            self.assertEqual(yaml_names(p), ["breadboard", "resistor", "wire"])


class TestReadySources(unittest.TestCase):
    def test_ready_folder_goes_to_train_with_empty_labels_kept(self):
        import subprocess, sys
        with tempfile.TemporaryDirectory() as d:
            for sub in ("images", "labels"):
                os.makedirs(os.path.join(d, "scr", sub))
            open(os.path.join(d, "scr", "images", "s0.png"), "w").close()
            open(os.path.join(d, "scr", "labels", "s0.txt"), "w").close()
            os.makedirs(os.path.join(d, "split"))
            for f in ("train.txt", "valid.txt", "test.txt"):
                open(os.path.join(d, "split", f), "w").close()
            out = os.path.join(d, "out")
            subprocess.run([sys.executable, "-m", "tools.build_train_set", out, "--electrocom61",
                            os.path.join(d, "split"), "--ready", "screens=" + os.path.join(d, "scr")],
                           check=True, capture_output=True)
            self.assertTrue(os.path.islink(os.path.join(out, "train", "images", "screens__s0.png")))
            with open(os.path.join(out, "train", "labels", "screens__s0.txt")) as fh:
                self.assertEqual(fh.read(), "")


if __name__ == "__main__":
    unittest.main()


class TestBaseAndChecked(unittest.TestCase):
    def test_base_copied_and_only_checked_ready_pictures_added(self):
        import subprocess, sys
        with tempfile.TemporaryDirectory() as d:
            for split in ("train", "valid"):
                for sub in ("images", "labels"):
                    os.makedirs(os.path.join(d, "base", split, sub))
                open(os.path.join(d, "base", split, "images", f"ec61__{split}.jpg"), "w").close()
                with open(os.path.join(d, "base", split, "labels", f"ec61__{split}.txt"), "w") as fh:
                    fh.write("3 0.5 0.5 0.1 0.1\n")
            for sub in ("images", "labels"):
                os.makedirs(os.path.join(d, "com", sub))
            for n in ("c0001", "c0002"):
                open(os.path.join(d, "com", "images", n + ".jpg"), "w").close()
                with open(os.path.join(d, "com", "labels", n + ".txt"), "w") as fh:
                    fh.write("1 0.5 0.5 0.2 0.2\n")
            with open(os.path.join(d, "com", "checked.txt"), "w") as fh:
                fh.write("c0001.jpg\n")
            out = os.path.join(d, "out")
            subprocess.run([sys.executable, "-m", "tools.build_train_set", out, "--base", os.path.join(d, "base"),
                            "--ready", "commons=" + os.path.join(d, "com"), "--repeat", "commons=2"],
                           check=True, capture_output=True)
            train = sorted(os.listdir(os.path.join(out, "train", "images")))
            self.assertEqual(train, ["commons__c0001.jpg", "commons_r1__c0001.jpg", "ec61__train.jpg"])
            self.assertEqual(os.listdir(os.path.join(out, "valid", "images")), ["ec61__valid.jpg"])
            with open(os.path.join(out, "valid", "labels", "ec61__valid.txt")) as fh:
                self.assertEqual(fh.read(), "3 0.5 0.5 0.1 0.1\n")
            self.assertTrue(os.path.isfile(os.path.join(out, "data.yaml")))
