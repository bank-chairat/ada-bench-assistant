import hashlib
import io
import json
import os
import tempfile
import unittest
import zipfile
from unittest import mock

import cv2
import numpy as np

from tools import fetch_items as f


class Fetch(unittest.TestCase):
    def test_longest_original_video(self):
        rows = [{"name": "a.mp4", "source": "original", "length": "9", "size": "5"},
                {"name": "b.MOV", "source": "original", "length": "20.5", "size": "3"},
                {"name": "b.ogv", "source": "derivative", "length": "20.6", "size": "1"}]
        self.assertEqual(f.longest_video(rows)["name"], "b.MOV")
        self.assertIsNone(f.longest_video(rows[2:]))

    def test_whole_run_without_the_network(self):
        with tempfile.TemporaryDirectory() as d:
            v = os.path.join(d, "src.avi")
            w = cv2.VideoWriter(v, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
            for i in range(50):
                w.write(np.full((48, 64, 3), i * 5, np.uint8))
            w.release()
            video = open(v, "rb").read()
            photo = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))[1].tobytes()

            def web(url):
                if "/metadata/" in url:
                    row = {"name": "1/p q.jpg", "data": photo} if "arduino_uno" in url else {"name": "my clip.avi", "data": video}
                    if "RobotCoffeeMaker" in url:
                        return io.BytesIO(json.dumps({"result": []}).encode())
                    return io.BytesIO(json.dumps({"result": [{"name": row["name"], "source": "original", "size": "1",
                                                              "sha1": hashlib.sha1(row["data"]).hexdigest()}]}).encode())
                self.assertNotIn(" ", url)
                return io.BytesIO(photo if "arduino_uno" in url else video)
            os.makedirs(os.path.join(d, "Downloads"))
            with mock.patch.object(f, "get", web), mock.patch.dict(os.environ, {"HOME": d}), mock.patch("builtins.print"):
                f.main("bench_v2", os.path.join(d, "out"))
            names = zipfile.ZipFile(os.path.join(d, "Downloads", "bench_v2_pictures.zip")).namelist()
            self.assertEqual(sum(n.startswith("test/") for n in names), 9 * 20)
            self.assertEqual(sum(n.startswith("train/") for n in names), 1)

    def test_test_videos_are_never_in_a_training_list(self):
        test = {i for _, i in f.LISTS["bench_v2"]["test"]}
        self.assertFalse(test & {i for v in f.LISTS.values() for _, i in v.get("train", [])})
