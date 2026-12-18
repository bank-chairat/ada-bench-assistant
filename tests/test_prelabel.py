"""Tests for tools/prelabel.py fix. Run:  python -m unittest -v"""
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np


class TestPrelabelFix(unittest.TestCase):
    def test_addf_ok_drop_and_checked(self):
        with tempfile.TemporaryDirectory() as d:
            for sub in ("images", "labels", "review"):
                os.makedirs(os.path.join(d, sub))
            for n in ("c0001", "c0002"):
                cv2.imwrite(os.path.join(d, "images", n + ".jpg"), np.zeros((200, 400, 3), np.uint8))
            with open(os.path.join(d, "labels", "c0001.txt"), "w") as fh:
                fh.write("0 0.5 0.5 0.1 0.1\n")
            fixes = os.path.join(d, "fixes.txt")
            with open(fixes, "w") as fh:
                fh.write("c0001.jpg clear\nc0001.jpg addf board/module 0.25 0.5 0.75 1.0\nc0002.jpg drop  # dense\n")
            subprocess.run([sys.executable, "-I", "tools/prelabel.py", "fix", d, fixes], check=True, capture_output=True)
            with open(os.path.join(d, "labels", "c0001.txt")) as fh:
                self.assertEqual(fh.read(), "13 0.500000 0.750000 0.500000 0.500000\n")
            with open(os.path.join(d, "checked.txt")) as fh:
                self.assertEqual(fh.read().split(), ["c0001.jpg"])
