"""Tests for tools/label_tool.py. Run from the repo root:  python -m unittest -v"""
import asyncio
import json
import os
import tempfile
import unittest

import cv2
import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from tools.label_tool import clean_parts, load_kinds, make_app, progress, save_key

KINDS = load_kinds()


class TestCleanParts(unittest.TestCase):
    def test_kinds_file(self):
        self.assertIn("LED", KINDS)
        self.assertIn("other", KINDS)

    def test_valid_and_clipped(self):
        out = clean_parts([{"kind": "LED", "box": [-5, 10, 30, 20], "value": " ", "note": ""}],
                          KINDS, 640, 360)
        self.assertEqual(out, [{"kind": "LED", "box": [0.0, 10.0, 30.0, 20.0], "value": None, "note": ""}])

    def test_box_clipped_to_frame(self):
        out = clean_parts([{"kind": "chip", "box": [620, 350, 50, 50]}], KINDS, 640, 360)
        self.assertEqual(out[0]["box"], [620.0, 350.0, 20.0, 10.0])

    def test_none_and_empty(self):
        self.assertIsNone(clean_parts(None, KINDS, 640, 360))
        self.assertEqual(clean_parts([], KINDS, 640, 360), [])

    def test_rejects_unknown_kind_and_tiny_box(self):
        with self.assertRaises(ValueError):
            clean_parts([{"kind": "wire", "box": [0, 0, 10, 10]}], KINDS, 640, 360)
        with self.assertRaises(ValueError):
            clean_parts([{"kind": "LED", "box": [0, 0, 1, 1]}], KINDS, 640, 360)


class TestDrafts(unittest.TestCase):
    def test_merge_marks_drafts_and_keeps_your_labels(self):
        from tools.merge_draft import merge
        key = {"frames": [{"t": 16.22, "parts": None}, {"t": 33.31, "parts": [{"kind": "LED"}]},
                          {"t": 69.29, "parts": None}]}
        draft = {"frames": {"16.22": [], "33.31": [{"kind": "chip"}], "69.3": [{"kind": "switch"}],
                            "99.0": []}}
        merged, kept, unmatched = merge(key, draft)
        self.assertEqual((merged, kept, unmatched), (2, 1, 1))
        self.assertTrue(key["frames"][0]["draft"])
        self.assertEqual(key["frames"][1]["parts"], [{"kind": "LED"}])
        self.assertIn("study B", key["labels_note"])
        self.assertEqual(progress(key)["drafts"], 2)
        self.assertEqual(progress(key)["done"], 1)


class TestServer_(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        img = os.path.join(self.dir.name, "f0.png")
        cv2.imwrite(img, np.zeros((360, 640, 3), np.uint8))
        self.key_path = os.path.join(self.dir.name, "k.json")
        save_key(self.key_path, {"video": "v", "frames": [
            {"t": 1.0, "pick": "random_in", "image": img, "width": 640, "height": 360, "parts": None},
            {"t": 3.0, "pick": "random_out", "image": img, "width": 640, "height": 360, "parts": None}]})

    def tearDown(self):
        self.dir.cleanup()

    def test_label_save_and_progress(self):
        async def run():
            async with TestClient(TestServer(make_app(self.key_path, KINDS))) as c:
                r = await c.get("/api/key")
                self.assertEqual((await r.json())["progress"], {"done": 0, "total": 2, "drafts": 0})
                r = await c.get("/frame/0")
                self.assertEqual(r.status, 200)
                r = await c.put("/api/frame/0", json={"parts": [{"kind": "LED", "box": [1, 2, 30, 40]}]})
                self.assertEqual((await r.json())["progress"], {"done": 1, "total": 2, "drafts": 0})
                r = await c.put("/api/frame/1", json={"parts": [{"kind": "wire", "box": [1, 2, 30, 40]}]})
                self.assertEqual(r.status, 400)
                r = await c.put("/api/frame/1", json={"parts": []})
                self.assertEqual(r.status, 200)
                r = await c.get("/")
                self.assertIn("Ada labeling", await r.text())
        asyncio.run(run())
        with open(self.key_path) as fh:
            key = json.load(fh)
        self.assertEqual(key["frames"][0]["parts"][0]["kind"], "LED")
        self.assertEqual(key["frames"][1]["parts"], [])
        self.assertEqual(progress(key), {"done": 2, "total": 2, "drafts": 0})
        self.assertEqual(key["frames"][0]["label_source"], "bank")


if __name__ == "__main__":
    unittest.main()
