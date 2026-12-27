"""Tests for Overlay and WebView. Run from the repo root:  python -m unittest -v"""
import asyncio
import json
import time
import unittest

import aiohttp
import numpy as np

from ada.overlay import Overlay, ascii_label
from ada.records import Box, Track
from ada.web_view import FakeWebView, WebView


def track(tag="R1", kind="resistor", box=Box(100, 100, 60, 20)):
    return Track(tag, kind, "Resistor", box, 0.9, 0.0, 1.0)


class TestOverlay(unittest.TestCase):
    def test_draws_inside_box_and_leaves_input_unchanged(self):
        img = np.zeros((360, 640, 3), np.uint8)
        out = Overlay().draw(img, [track()])
        self.assertEqual(img.sum(), 0)
        self.assertGreater(out[100:121, 100:161].sum(), 0)
        self.assertEqual(out[300:, 400:].sum(), 0)

    def test_label_near_top_edge_goes_below_box(self):
        img = np.zeros((360, 640, 3), np.uint8)
        out = Overlay().draw(img, [track(box=Box(50, 0, 60, 20))])
        self.assertGreater(out[22:40, 50:120].sum(), 0)

    def test_grouped_labels(self):
        from ada.overlay import groups_of
        img = np.zeros((480, 640, 3), np.uint8)
        leds = [track(tag=f"D{i}", kind="LED", box=Box(100 + 15 * i, 100, 10, 10)) for i in range(1, 5)]
        center = track(tag="R1", kind="resistor", box=Box(310, 230, 20, 20))
        far = track(tag="R2", kind="resistor", box=Box(600, 450, 20, 20))
        self.assertEqual(sorted(len(g) for g in groups_of(leds + [center, far])), [1, 1, 4])
        ov = Overlay()
        labels = sorted(t for t, _, _ in ov._labels(leds + [center, far], 640, 480))
        self.assertEqual(labels, sorted(["D x4", ascii_label(center), "R2"]))
        ov.draw(img, leds + [center, far])
        self.assertEqual(ov.last_stats["labels"], 3)
        full = Overlay(mode="full")
        full.draw(img, leds + [center, far])
        self.assertEqual(full.last_stats["labels"], 6)
        self.assertGreater(full.last_stats["label_overlaps"], ov.last_stats["label_overlaps"])
        self.assertGreater(full.last_stats["label_share"], ov.last_stats["label_share"])

    def test_focus_prefers_a_part_over_a_board(self):
        board = track(tag="A1", kind="board/module", box=Box(0, 0, 640, 480))
        part = track(tag="R1", kind="resistor", box=Box(500, 400, 20, 10))
        labels = sorted(t for t, _, _ in Overlay()._labels([board, part], 640, 480))
        self.assertEqual(labels, sorted(["A1", ascii_label(part)]))

    def test_ascii_label(self):
        self.assertEqual(ascii_label(track()), "R1   resistor")


class TestWebView(unittest.TestCase):
    def setUp(self):
        self.view = WebView(port=8799)
        self.view.start()

    def tearDown(self):
        self.view.stop()

    def test_page_frames_json_and_commands(self):
        async def client():
            async with aiohttp.ClientSession() as s:
                async with s.get(self.view.url) as r:
                    page = await r.text()
                async with s.ws_connect(self.view.url + "ws") as ws:
                    await asyncio.sleep(0.1)
                    self.view.publish_frame(b"old")
                    self.view.publish_frame(b"jpeg-bytes")
                    self.view.publish_json({"type": "status", "t": 1.0})
                    got_bytes, got_json = [], []
                    for _ in range(3):
                        try:
                            msg = await asyncio.wait_for(ws.receive(), timeout=1.0)
                        except asyncio.TimeoutError:
                            break
                        if msg.type == aiohttp.WSMsgType.BINARY:
                            got_bytes.append(msg.data)
                        elif msg.type == aiohttp.WSMsgType.TEXT:
                            got_json.append(json.loads(msg.data))
                    await ws.send_str(json.dumps({"cmd": "pause"}))
                    await asyncio.sleep(0.2)
                    return page, got_bytes, got_json

        page, got_bytes, got_json = asyncio.run(client())
        self.assertIn("<title>Ada</title>", page)
        self.assertEqual(got_bytes[-1], b"jpeg-bytes")
        self.assertIn({"type": "status", "t": 1.0}, got_json)
        self.assertEqual(self.view.commands(), [{"cmd": "pause"}])
        self.assertEqual(self.view.commands(), [])


class TestLateClient(unittest.TestCase):
    def test_page_that_connects_late_still_gets_the_current_frame(self):
        view = WebView(port=8798)
        view.start()
        try:
            view.publish_frame(b"last-frame")
            self.assertEqual(view.client_count, 0)

            async def client():
                async with aiohttp.ClientSession() as s:
                    async with s.ws_connect(view.url + "ws") as ws:
                        msg = await asyncio.wait_for(ws.receive(), timeout=1.0)
                        return msg.data

            self.assertEqual(asyncio.run(client()), b"last-frame")
        finally:
            view.stop()


class TestFakeWebView(unittest.TestCase):
    def test_keeps_frames_and_returns_preset_commands_once(self):
        v = FakeWebView(commands=[{"cmd": "pause"}])
        v.publish_frame(b"x")
        self.assertEqual(v.frames, [b"x"])
        self.assertEqual(v.commands(), [{"cmd": "pause"}])
        self.assertEqual(v.commands(), [])


if __name__ == "__main__":
    unittest.main()
