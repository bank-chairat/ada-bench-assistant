"""Tests for ada/assistant.py and ada/scene_state.py, using only fakes.

Run from the repo root:  python -m unittest -v
"""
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
from ada.records import Scene
from ada.scene_state import SceneState
from ada.tracker import FakeTracker
from ada.video_source import VideoFile
from ada.web_view import FakeWebView


def make_video(path, fps=10, n=20):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    for i in range(n):
        w.write(np.full((48, 64, 3), 10 * i, dtype=np.uint8))
    w.release()


class TestAssistant(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        path = os.path.join(self.dir.name, "clip.avi")
        make_video(path)
        self.clock = FakeClock()
        self.view = FakeWebView()
        self.log = FakeEventLog()
        self.source = VideoFile(path, self.clock)
        self.ada = Assistant(self.clock, self.source, Preprocessor(), FakeDetector(), FakeTracker(),
                             Overlay(), self.view, self.log)
        self.ada.start()

    def tearDown(self):
        self.source.close()
        self.dir.cleanup()

    def frames_logged(self):
        return [e for e in self.log.events if e["event"] == "frame"]

    def test_one_step_processes_one_frame_and_logs_it(self):
        self.assertTrue(self.ada.step())
        self.assertEqual(len(self.view.frames), 1)
        f = self.frames_logged()[0]
        self.assertEqual(f["index"], 0)
        for stage in ("read", "pre", "detect", "track", "draw", "encode", "send"):
            self.assertIn(stage, f["ms"])
        self.assertEqual(set(f["pre_ms"]), {"resize", "steady", "sharp"})
        tracks = [e for e in self.log.events if e["event"] == "tracks"][0]
        self.assertEqual([p["tag"] for p in tracks["parts"]], ["R1", "U1", "D1"])

    def test_nothing_new_before_next_frame_time(self):
        self.ada.step()
        self.assertFalse(self.ada.step())
        self.assertEqual(len(self.frames_logged()), 1)

    def test_drops_are_logged_when_slow(self):
        self.ada.step()
        self.clock.advance(0.5)
        self.ada.step()
        self.assertEqual(self.frames_logged()[-1]["dropped_total"], 4)

    def test_scene_message_carries_part_numbers(self):
        self.clock.advance(0.1)
        self.ada.step()
        self.ada._maybe_status(force=True)
        scene = [m for m in self.view.messages if m.get("type") == "scene"][-1]
        self.assertEqual(sorted(t["n"] for t in scene["tracks"]), list(range(1, len(scene["tracks"]) + 1)))

    def test_question_after_the_video_ends_sees_the_last_frame(self):
        # Bank, 2026-12-19: after "Ended" every part was "last seen at 20 s", because questions got the clock time
        ada = Assistant(self.clock, self.source, Preprocessor(), FakeDetector(), FakeTracker(), Overlay(), self.view,
                        self.log, threaded_questions=False)
        ada.start()
        while not self.source.ended:
            self.clock.advance(0.1)
            ada.step()
        self.clock.advance(30.0)                       # time passes after the end
        part = ada.memory.snapshot()[0][0]
        self.view._pending = [{"cmd": "ask", "text": f"what is {part.tag}?"}]
        ada.handle_commands()
        answer = [m for m in self.view.messages if m.get("type") == "answer"][-1]["text"]
        self.assertNotIn("last seen", answer)

    def test_clear_empties_chat_but_keeps_video_and_parts(self):
        self.ada.step()
        parts_before = self.ada.memory.snapshot()[0]
        self.view._pending = [{"cmd": "clear"}]
        self.ada.handle_commands()
        self.assertEqual(self.view.messages[-1], {"type": "clear"})
        self.assertNotIn({"type": "reset"}, self.view.messages)
        self.assertEqual(self.ada.memory.snapshot()[0], parts_before)
        self.assertTrue(any(e["event"] == "clear_chat" for e in self.log.events))

    def test_scene_state_updated(self):
        self.ada.step()
        snap = self.ada.scene.snapshot()
        self.assertEqual(snap.find("U1").kind, "chip")

    def test_pause_command_freezes_time_and_play_resumes(self):
        self.ada.step()
        self.view._pending = [{"cmd": "pause"}]
        self.ada.step()
        self.assertTrue(self.clock.paused)
        self.clock.advance(1.0)
        self.assertFalse(self.ada.step())
        self.assertEqual(len(self.frames_logged()), 1)
        self.assertGreater(len(self.view.frames), 1)
        self.view._pending = [{"cmd": "play"}]
        self.ada.step()
        self.assertFalse(self.clock.paused)
        self.clock.advance(0.1)
        self.assertTrue(self.ada.step())
        commands = [e["cmd"]["cmd"] for e in self.log.events if e["event"] == "command"]
        self.assertEqual(commands, ["pause", "play"])

    def test_rate_command_logs_a_rating(self):
        self.view._pending = [{"cmd": "rate", "qid": 3, "value": "down", "note": "wrong pin"},
                              {"cmd": "rate", "qid": "x", "value": "up"}]          # bad qid ignored
        self.ada.step()
        ratings = [e for e in self.log.events if e["event"] == "rating"]
        self.assertEqual(ratings, [{"event": "rating", "qid": 3, "value": "down", "note": "wrong pin"}])

    def test_mode_command(self):
        self.view._pending = [{"cmd": "mode", "value": "scripted"}, {"cmd": "mode", "value": "bad"}]
        self.ada.step()
        self.assertEqual(self.ada.mode, "scripted")

    def test_status_reports_end(self):
        self.clock.advance(5.0)
        self.ada.step()
        self.assertTrue(self.source.ended)
        statuses = [m for m in self.view.messages if m["type"] == "status"]
        self.assertTrue(statuses[-1]["ended"])


class TestSceneState(unittest.TestCase):
    def test_empty_then_latest(self):
        s = SceneState()
        self.assertIsNone(s.snapshot())
        s.set(Scene(t=1.0))
        s.set(Scene(t=2.0))
        self.assertEqual(s.snapshot().t, 2.0)


if __name__ == "__main__":
    unittest.main()
