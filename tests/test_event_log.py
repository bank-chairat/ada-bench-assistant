"""Tests for ada/event_log.py. Run from the repo root:  python -m unittest -v"""
import os
import tempfile
import threading
import time
import unittest

from ada.event_log import EventLog, FakeEventLog, StageTimer, read_log


class TestStageTimer(unittest.TestCase):
    def test_measures_each_stage(self):
        timer = StageTimer()
        with timer.stage("slow"):
            time.sleep(0.03)
        with timer.stage("fast"):
            pass
        self.assertGreaterEqual(timer.ms["slow"], 25)
        self.assertLess(timer.ms["fast"], 5)
        self.assertAlmostEqual(timer.total, timer.ms["slow"] + timer.ms["fast"], places=2)

    def test_time_recorded_even_if_stage_fails(self):
        timer = StageTimer()
        with self.assertRaises(RuntimeError):
            with timer.stage("broken"):
                raise RuntimeError("boom")
        self.assertIn("broken", timer.ms)


class TestEventLog(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "logs", "run.jsonl")

    def tearDown(self):
        self.dir.cleanup()

    def test_writes_json_lines_and_reads_back(self):
        with EventLog(self.path) as log:
            log.log("run_start", video="clip.mov", fps=30.0)
            log.log("frame", t=0.0, index=0, ms={"detect": 1.5})
            log.log("frame", t=0.033, index=1, ms={"detect": 1.4})
        events = read_log(self.path)
        self.assertEqual([e["event"] for e in events], ["run_start", "frame", "frame"])
        self.assertIn("wall", events[0])
        frames = read_log(self.path, event="frame")
        self.assertEqual([f["index"] for f in frames], [0, 1])
        self.assertEqual(frames[1]["ms"]["detect"], 1.4)

    def test_safe_from_several_threads(self):
        log = EventLog(self.path)

        def writer(n):
            for i in range(200):
                log.log("tick", thread=n, i=i)

        threads = [threading.Thread(target=writer, args=(n,)) for n in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        log.close()
        self.assertEqual(len(read_log(self.path, "tick")), 800)


class TestFakeEventLog(unittest.TestCase):
    def test_keeps_events(self):
        log = FakeEventLog()
        log.log("frame", t=1.0)
        self.assertEqual(log.events, [{"event": "frame", "t": 1.0}])


if __name__ == "__main__":
    unittest.main()
