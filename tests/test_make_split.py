"""Tests for experiments/part3_detector/make_split.py. Run from the repo root:  python -m unittest -v"""
import csv
import os
import tempfile
import unittest

from experiments.part3_detector.make_split import list_images, read_csv, split


def _make(root, rows):
    with open(os.path.join(root, "data.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["IMAGE_NAME", "TYPE_OF_OBJECTS", "OBJECT_NAME", "BACKGROUND", "DEVICE_NAME", "DATA_TYPE"])
        for name, folder, objs, bg in rows:
            w.writerow([name, "x", objs, bg, "REDMI", folder])
            d = os.path.join(root, folder, "images")
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, name.replace(".jpg", "_jpg.rf.abc.jpg")), "w").close()


class TestMakeSplit(unittest.TestCase):
    def test_twins_stay_together_and_no_leak(self):
        with tempfile.TemporaryDirectory() as root:
            rows = []
            for g in range(30):
                for k in range(3):
                    rows.append((f"IMG_202402{10 + g % 18:02d}_1{g % 10}00{k}0.jpg", ["train", "test"][k % 2],
                                 f"Resistor_1 Part{g}_1", "Wooden"))
            _make(root, rows)
            split_of, rep = split(list_images(root), read_csv(os.path.join(root, "data.csv")), seed=1)
            self.assertEqual((rep["groups"], rep["largest_group"]), (30, 3))
            self.assertEqual(rep["valid_or_test_with_twin_in_train"], {"valid": 0, "test": 0})
            by_group = {}
            for p, s in split_of.items():
                name = os.path.basename(p)
                by_group.setdefault(name[:15], set()).add(s)
            self.assertTrue(all(len(v) == 1 for v in by_group.values()))
            self.assertEqual(set(split_of.values()), {"train", "valid", "test"})

    def test_unplaceable_go_to_train(self):
        with tempfile.TemporaryDirectory() as root:
            _make(root, [("IMG_20240210_100000.jpg", "test", "A_1", "Wooden")])
            d = os.path.join(root, "test", "images")
            open(os.path.join(d, "no_stamp_photo.jpg"), "w").close()
            split_of, rep = split(list_images(root), read_csv(os.path.join(root, "data.csv")), seed=1)
            self.assertEqual(split_of[os.path.join(d, "no_stamp_photo.jpg")], "train")
            self.assertEqual(rep["no_timestamp_to_train"], 1)


if __name__ == "__main__":
    unittest.main()
