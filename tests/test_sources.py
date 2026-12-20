"""K-40: picking a test video or a page camera from the page."""
import os
import tempfile
import unittest

import cv2
import numpy as np

from ada.assistant import Assistant
from ada.clock import FakeClock
from ada.detector import FakeDetector
from ada.event_log import FakeEventLog
from ada.overlay import Overlay
from ada.preprocessor import Preprocessor
from ada.sources import SourceMaker, list_videos
from ada.tracker import FakeTracker
from ada.video_source import BrowserCamera, NoSource, VideoFile
from ada.web_view import FakeWebView


def make_video(path, fps=10, n=20):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    for i in range(n):
        w.write(np.full((48, 64, 3), 10 * i, dtype=np.uint8))
    w.release()


def jpeg(value):
    ok, buf = cv2.imencode(".jpg", np.full((48, 64, 3), value, np.uint8))
    return buf.tobytes()


class TestListVideos(unittest.TestCase):
    def test_only_videos_in_the_folder(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("b.MOV", "a.mp4", "notes.txt", ".hidden.mov"):
                open(os.path.join(d, name), "w").close()
            os.mkdir(os.path.join(d, "sub.mov"))
            self.assertEqual([v["name"] for v in list_videos([d, os.path.join(d, "missing")])], ["a.mp4", "b.MOV"])


class TestBrowserCamera(unittest.TestCase):
    def test_newest_only_and_dropped(self):
        clock = FakeClock(); cam = BrowserCamera(clock); cam.start()
        self.assertIsNone(cam.newest())
        cam.push(jpeg(10)); cam.push(jpeg(200))
        f = cam.newest()
        self.assertGreater(f.image.mean(), 150)          # the newer picture, not the first
        self.assertIsNone(cam.newest())                 # nothing new since
        self.assertEqual((cam.delivered, cam.dropped), (1, 1))

    def test_pause_freezes_and_bad_pictures_are_skipped(self):
        clock = FakeClock(); cam = BrowserCamera(clock); cam.start()
        cam.push(jpeg(100)); first = cam.newest()
        clock.pause(); cam.push(jpeg(5))
        frozen = cam.newest()
        self.assertTrue(frozen.frozen); self.assertEqual(frozen.index, first.index)
        clock.resume(); cam.push(b"not a jpeg")
        self.assertIsNone(cam.newest())
        self.assertFalse(cam.ended)

    def test_closed_camera_ignores_pictures(self):
        cam = BrowserCamera(FakeClock()); cam.start(); cam.close()
        cam.push(jpeg(1))
        self.assertIsNone(cam.newest())


class TestSwitching(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "clip.avi")
        make_video(self.path)
        self.clock = FakeClock()
        self.view = FakeWebView()
        self.log = FakeEventLog()
        self.maker = SourceMaker(self.clock, [self.dir.name], attach=self.view.attach_camera)
        self.ada = Assistant(self.clock, NoSource(), Preprocessor(), FakeDetector(), FakeTracker(), Overlay(),
                             self.view, self.log, threaded_questions=False, sources=self.maker)
        self.ada.start()

    def tearDown(self):
        self.ada.source.close()
        self.dir.cleanup()

    def send(self, cmd):
        self.view._pending.append(cmd)
        return self.ada.step()

    def msgs(self, kind):
        return [m for m in self.view.messages if m.get("type") == kind]

    def test_lists_videos_and_waits_with_no_source(self):
        self.assertFalse(self.send({"cmd": "sources"}))
        m = self.msgs("sources")[-1]
        self.assertEqual([v["name"] for v in m["videos"]], ["clip.avi"])
        self.assertEqual(m["kind"], "none")

    def test_switch_to_a_listed_video(self):
        self.send({"cmd": "source", "kind": "video", "path": self.path})
        self.assertIsInstance(self.ada.source, VideoFile)
        self.assertEqual(self.msgs("sources")[-1]["current"], "clip.avi")
        self.clock.advance(0.15)
        self.assertTrue(self.ada.step())

    def test_refuses_a_file_that_is_not_listed(self):
        other = tempfile.NamedTemporaryFile(suffix=".avi", delete=False); other.close()
        try:
            self.send({"cmd": "source", "kind": "video", "path": other.name})
        finally:
            os.unlink(other.name)
        self.assertIsInstance(self.ada.source, NoSource)
        self.assertTrue(self.msgs("source_error"))

    def test_page_camera_gets_the_pictures_and_switching_away_detaches_it(self):
        self.send({"cmd": "source", "kind": "browser", "label": "iPhone Camera"})
        cam = self.ada.source
        self.assertIsInstance(cam, BrowserCamera)
        self.assertIs(self.view.camera, cam)
        self.view.camera.push(jpeg(120))
        self.assertTrue(self.ada.step())
        self.assertEqual(self.msgs("status")[-1]["source"], "iPhone Camera")
        self.send({"cmd": "source", "kind": "video", "path": self.path})
        self.assertIsNone(self.view.camera)
        cam.push(jpeg(1))                 # a late picture from the page goes nowhere
        self.assertIsNone(cam.newest())

    def test_switching_forgets_the_old_scene(self):
        self.send({"cmd": "source", "kind": "browser", "label": "Cam"})
        self.ada.source.push(jpeg(120)); self.ada.step()
        self.ada.numbers.update(["X9"])
        self.assertTrue(self.ada.switch_source({"kind": "video", "path": self.path}))
        self.assertEqual(self.ada.numbers.get(), {})
        self.assertEqual(self.ada._last_tracks, ())
        self.assertTrue(self.msgs("reset"))

    def test_fixed_source_ignores_switching(self):
        ada = Assistant(self.clock, NoSource(), Preprocessor(), FakeDetector(), FakeTracker(), Overlay(),
                        self.view, self.log, threaded_questions=False)
        self.view._pending.append({"cmd": "source", "kind": "browser"})
        ada.step()
        self.assertIsInstance(ada.source, NoSource)


if __name__ == "__main__":
    unittest.main()
