"""Tests for tools/safe_weights.py (step 1 only, no torch needed). Run:  python -m unittest -v"""
import os
import tempfile
import unittest
import zipfile

from tools.safe_weights import check, pickle_imports


def _fake_pt(path, pickle_bytes):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("m/data.pkl", pickle_bytes)


class TestSafeWeights(unittest.TestCase):
    def test_refuses_os_system(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "bad.pt")
            _fake_pt(p, b"\x80\x02cos\nsystem\nX\x02\x00\x00\x00ls\x85R.")  # would run "ls" if unpickled
            self.assertEqual(check(p), ["os.system"])

    def test_accepts_allowed(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "ok.pt")
            _fake_pt(p, b"\x80\x02ccollections\nOrderedDict\n)R.")
            self.assertEqual(pickle_imports(p), {"collections.OrderedDict"})
            self.assertEqual(check(p), [])

    def test_accepts_yoloe_model_class(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "yoloe.pt")
            _fake_pt(p, b"\x80\x02cultralytics.nn.tasks\nYOLOESegModel\n)R.")
            self.assertEqual(check(p), [])


if __name__ == "__main__":
    unittest.main()
