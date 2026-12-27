import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np


class TestMakePaste(unittest.TestCase):
    def test_pastes_keep_bg_boxes_and_never_cover_them(self):
        with tempfile.TemporaryDirectory() as d:
            for sub in ("parts/images", "parts/labels", "bg/images", "bg/labels"):
                os.makedirs(os.path.join(d, sub))
            im = np.full((480, 640, 3), 230, np.uint8)
            cv2.imwrite(os.path.join(d, "parts/images/ec61__a.jpg"), im)
            with open(os.path.join(d, "parts/labels/ec61__a.txt"), "w") as fh:
                fh.write("0 0.5 0.5 0.3 0.3\n")
            cv2.imwrite(os.path.join(d, "parts/images/other__b.jpg"), im)  # wrong prefix: never used
            with open(os.path.join(d, "parts/labels/other__b.txt"), "w") as fh:
                fh.write("4 0.5 0.5 0.3 0.3\n")
            cv2.imwrite(os.path.join(d, "bg/images/b.jpg"), np.zeros((720, 1280, 3), np.uint8))
            with open(os.path.join(d, "bg/labels/b.txt"), "w") as fh:
                fh.write("14 0.5 0.5 0.2 0.2\n")
            cv2.imwrite(os.path.join(d, "bg/images/empty.jpg"), np.zeros((720, 1280, 3), np.uint8))
            open(os.path.join(d, "bg/labels/empty.txt"), "w").close()  # no boxes: must never be a background
            subprocess.run([sys.executable, "-I", "tools/make_paste.py", os.path.join(d, "out"), "--parts",
                            os.path.join(d, "parts"), "--bg", os.path.join(d, "bg"), "--n", "3"], check=True,
                           capture_output=True)
            for i in range(3):
                with open(os.path.join(d, "out/labels", f"paste_{i:05d}.txt")) as fh:
                    lines = fh.read().split("\n")
                self.assertEqual(lines[0], "14 0.500000 0.500000 0.200000 0.200000")
                for l in filter(None, lines[1:]):
                    c, cx, cy, w, h = l.split()
                    self.assertEqual(c, "0")
                    cx, cy, w, h = map(float, (cx, cy, w, h))
                    self.assertTrue(cx + w / 2 <= 0.4 or cx - w / 2 >= 0.6 or cy + h / 2 <= 0.4 or cy - h / 2 >= 0.6)


if __name__ == "__main__":
    unittest.main()
