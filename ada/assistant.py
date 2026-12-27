"""Assistant: owns all of Ada's parts and runs the fast loop (DESIGN.md, Classes; D5, D9).

Composition: the Assistant HAS a source, preprocessor, detector, tracker, overlay, view and log.
Each part can be the real one or a fake, so the Assistant can be tested without a browser,
a camera or a model.

step() handles at most one frame and is what the tests drive. run() repeats step() under
real time until the video ends.
"""
from __future__ import annotations

import os
import time
from collections import deque
from typing import Optional

import cv2

from ada.part_numbers import PartNumbers
from ada.clock import Clock
from ada.detector import Detector
from ada.event_log import EventLog, FakeEventLog, StageTimer
from ada.overlay import Overlay
from ada.preprocessor import Preprocessor
from ada.records import Scene
from ada.question_loop import QuestionLoop
from ada.scene_memory import SceneMemory
from ada.scene_state import SceneState
from ada.tracker import Tracker
from ada.video_source import VideoSource

STATUS_EVERY_S = 0.5
FPS_WINDOW = 30  # frames used for the fps shown on the page


class Assistant:
    def __init__(self, clock: Clock, source: VideoSource, preprocessor: Preprocessor,
                 detector: Detector, tracker: Tracker, overlay: Overlay, view,
                 log: EventLog | FakeEventLog, jpeg_quality: int = 80, threaded_questions: bool = True,
                 kb=None, writer=None, identifier=None, sources=None, source_name: str = "",
                 pointer=None) -> None:
        self.clock = clock
        self.source = source
        self.pre = preprocessor
        self.detector = detector
        self.tracker = tracker
        self.overlay = overlay
        self.view = view
        self.log = log
        self.scene = SceneState()
        self.memory = SceneMemory()
        self.questions = QuestionLoop(self.memory, view, log, threaded=threaded_questions, kb=kb, writer=writer,
                                      identifier=identifier)
        self.jpeg_quality = jpeg_quality
        self.mode = "manual"
        self.processed = 0
        self._recent: deque[float] = deque(maxlen=FPS_WINDOW)
        self._last_status = -1e9
        self._last_tracks: tuple = ()
        self._end_reported = False
        self._shown_t: float | None = None    # video time of the newest frame on screen
        self.numbers = PartNumbers()           # the number keys' numbers, drawn on the video too (K-37)
        self.sources = sources                 # SourceMaker: what the page can switch to (K-40); None = fixed source
        self.source_name = source_name or getattr(source, "label", "")
        self.pointer = pointer                 # names what the user marks on the video (P-68); None = off
        self._full = None                      # newest picture at full size, before it is shrunk
        self._held = None                      # the picture that was on screen when the user began to mark

    # ---- control -------------------------------------------------------------------------

    def start(self) -> None:
        self.source.start()
        self.log.log("video_start", fps=getattr(self.source, "fps", None))

    def handle_commands(self) -> None:
        for cmd in self.view.commands():
            name = cmd.get("cmd")
            if name == "pause":
                self.clock.pause()
            elif name == "play":
                self.clock.resume()
            elif name == "mode" and cmd.get("value") in ("manual", "scripted"):
                self.mode = cmd["value"]
            elif name == "restart":
                self.restart()
            elif name == "clear":
                self.clear_chat()
            elif name == "sources":
                self.send_sources()
                continue
            elif name == "remove_video":
                self.remove_video(cmd)
                continue
            elif name in ("rename_video", "reveal_video", "video_info"):
                self.video_action(name, cmd)
                continue
            elif name == "source":
                if not self.switch_source(cmd):
                    continue
            elif name == "ask" and str(cmd.get("text", "")).strip():
                # the time of the frame on screen, not the clock: after the video ends (or while paused) the clock
                # runs on, and parts in the last frame would look "gone" (Bank, 2026-12-19: "last seen at 20 s")
                t_ask = self._shown_t if self._shown_t is not None else self.clock.now()
                self.questions.ask(str(cmd["text"]), t_ask)
            elif name == "point_start":
                self._held = self._full        # the video may play on while the user drags
                continue
            elif name == "point":
                if not self.point(cmd):
                    continue
            elif name == "rate" and cmd.get("value") in ("up", "down") and isinstance(cmd.get("qid"), int):
                # Thumbs up/down on an answer (D58): matched to the question by qid; read with tools/ratings.py
                self.log.log("rating", qid=cmd["qid"], value=cmd["value"], note=str(cmd.get("note") or "")[:500])
                getattr(self.log, "flush", lambda: None)()
                continue
            else:
                continue
            self.log.log("command", t=round(self.clock.now(), 4), cmd=cmd)

    def point(self, cmd: dict) -> bool:
        """The user marked a part with a box: name it in the background (P-68)."""
        box, img = cmd.get("box"), self._held if self._held is not None else self._full
        ok = isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) and v == v for v in box)
        if self.pointer is None or img is None or not ok:
            return False

        def publish(message: dict) -> None:
            self.log.log("pointed", **{k: v for k, v in message.items() if k != "type"})
            self.view.publish_json(message)

        self.pointer.look(img, box, cmd.get("id"), publish)
        return True

    def restart(self) -> None:
        """Play again: video from the start, and Ada forgets everything (parts, tags, questions, chat)."""
        self.questions.flush()
        self.questions.forget_names()
        self.source.restart()
        self._forget_scene()
        self.log.log("restart", t=0.0)
        self.view.publish_json({"type": "reset"})
        self._maybe_status(force=True)

    def _forget_scene(self) -> None:
        if hasattr(self.tracker, "reset"):
            self.tracker.reset()
        self.memory.clear()
        self.scene = SceneState()
        self._shown_t = None
        self._full = self._held = None
        self.numbers.clear()
        self._last_tracks = ()
        self._recent.clear()
        self._end_reported = False

    def send_sources(self) -> None:
        """Tell the page what it can switch to, and what is on now."""
        videos = self.sources.videos() if self.sources is not None else []
        self.view.publish_json({"type": "sources", "videos": videos, "switchable": self.sources is not None,
                                "current": self.source_name, "kind": self.source_kind})

    def switch_source(self, cmd: dict) -> bool:
        """Change to the video or camera the page picked (K-40). Like Play again, Ada forgets the old scene: parts,
        tags, numbers, questions and chat belong to what was on screen before."""
        if self.sources is None:
            return False
        try:
            new, name = self.sources.make(cmd)
        except (ValueError, IOError) as e:
            self.log.log("source_refused", cmd=cmd, why=str(e))
            self.view.publish_json({"type": "source_error", "text": str(e)})
            return False
        old = self.source
        self.questions.flush()
        self.questions.forget_names()
        self.source, self.source_name = new, name
        old.close()
        self._forget_scene()
        self.source.start()
        self.log.log("source", kind=cmd.get("kind"), name=name, fps=getattr(new, "fps", None))
        self.view.publish_json({"type": "reset"})
        self.send_sources()
        self._maybe_status(force=True)
        return True

    def remove_video(self, cmd: dict) -> None:
        """Remove a test video from the list (K-41): moved to removed/ in its folder, not deleted."""
        if self.sources is None:
            return
        playing = getattr(self.source, "path", None)
        try:
            name = self.sources.remove(str(cmd.get("path", "")), playing=playing)
        except (ValueError, OSError) as e:
            self.view.publish_json({"type": "source_error", "text": str(e)})
            return
        self.log.log("video_removed", name=name)
        self.send_sources()

    def video_action(self, name: str, cmd: dict) -> None:
        """Rename, Show in Finder, Details from a video's menu on the page (K-41)."""
        if self.sources is None:
            return
        path = str(cmd.get("path", ""))
        try:
            if name == "rename_video":
                new = self.sources.rename(path, str(cmd.get("name", "")))
                if getattr(self.source, "path", None) == path:   # the playing video keeps playing under its new name
                    self.source.path, self.source_name = new, os.path.basename(new)
                self.log.log("video_renamed", old=os.path.basename(path), new=os.path.basename(new))
                self.send_sources()
            elif name == "reveal_video":
                self.sources.reveal(path)
            else:
                self.view.publish_json({"type": "video_info", **self.sources.info(path)})
        except (ValueError, OSError) as e:
            self.view.publish_json({"type": "source_error", "text": str(e)})

    def clear_chat(self) -> None:
        """/clear: empty the chat and drop questions still waiting; the video, parts and tags carry on."""
        self.questions.flush()
        self.log.log("clear_chat", t=round(self.clock.now(), 4))
        self.view.publish_json({"type": "clear"})

    @property
    def source_kind(self) -> str:
        """browser (the page sends pictures), camera, video, or none."""
        return {"BrowserCamera": "browser", "LiveCamera": "camera", "VideoFile": "video"}.get(
            type(self.source).__name__, "none")

    @property
    def fps(self) -> float:
        """Frames per second over the last FPS_WINDOW processed frames (doesn't sink during pause)."""
        if len(self._recent) < 2:
            return 0.0
        span = self._recent[-1] - self._recent[0]
        return (len(self._recent) - 1) / span if span > 0 else 0.0

    # ---- one frame -------------------------------------------------------------------------

    def step(self) -> bool:
        """Handle commands, then at most one frame. True if a new (not frozen) frame was processed."""
        self.handle_commands()
        timer = StageTimer()
        clock_t = self.clock.now()  # the time at which Ada asks for the newest frame
        with timer.stage("read"):
            frame = self.source.newest()
        if frame is None:
            ended_now = self.source.ended and not self._end_reported
            self._end_reported = self._end_reported or self.source.ended
            self._maybe_status(force=ended_now)
            return False

        self._full = frame.image
        with timer.stage("pre"):
            frame = self.pre.process(frame)
        self._shown_t = frame.t
        if frame.frozen:
            tracks = self._last_tracks
        else:
            with timer.stage("detect"):
                detections = self.detector.detect(frame)
            with timer.stage("track"):
                tracks = self.tracker.update(detections, frame.t)
            self._last_tracks = tracks
            self.numbers.update(tr.tag for tr in tracks)
            self.scene.set(Scene(t=frame.t, tracks=tracks))
            self.memory.update(tracks, frame.t, (frame.image.shape[1], frame.image.shape[0]), image=frame.image)
            self.questions.prelook(tracks, frame.image, frame.t)
        with timer.stage("draw"):
            image = self.overlay.draw(frame.image, tracks, numbers=self.numbers.get())
        with timer.stage("encode"):
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        with timer.stage("send"):
            if ok:
                self.view.publish_frame(jpeg.tobytes())

        if frame.frozen:
            self._maybe_status()
            return False

        self.processed += 1
        self._recent.append(time.monotonic())
        self.log.log("frame", t=round(frame.t, 4), clock_t=round(clock_t, 4), index=frame.index, ms=timer.ms,
                     pre_ms=self.pre.last_ms, total_ms=timer.total,
                     dropped_total=self.source.dropped, steadiness=frame.steadiness,
                     quality=frame.quality, edited=frame.edited, overlay=self.overlay.last_stats)
        self.log.log("tracks", t=round(frame.t, 4), parts=[
            {"tag": tr.tag, "kind": tr.kind, "cls": tr.cls, "conf": tr.conf,
             "box": [tr.box.x, tr.box.y, tr.box.w, tr.box.h], "held": tr.held} for tr in tracks])
        self._maybe_status()
        return True

    def _maybe_status(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_status < STATUS_EVERY_S:
            return
        self._last_status = now
        self.view.publish_json({"type": "status", "t": round(self.clock.now(), 3),
                                "paused": self.clock.paused, "fps": round(self.fps, 1),
                                "dropped": self.source.dropped, "ended": self.source.ended,
                                "mode": self.mode, "point": self.pointer is not None, "source": self.source_name, "kind": self.source_kind})
        self.view.publish_json({"type": "scene", "tracks": [
            {"tag": tr.tag, "label": tr.label, "conf": tr.conf, "n": self.numbers.get().get(tr.tag)}
            for tr in self._last_tracks]})

    # ---- whole run ----------------------------------------------------------------------------

    def run(self, idle_sleep_s: float = 0.002, paused_sleep_s: float = 0.03, keep_alive: bool = False) -> None:
        """Process frames until the source ends. keep_alive: stay up after the end, so "Play again" still works
        (stopped with Ctrl+C)."""
        self.start()
        while keep_alive or not self.source.ended:
            got_new = self.step()
            if not got_new:
                time.sleep(paused_sleep_s if self.clock.paused else idle_sleep_s)
        self._maybe_status(force=True)
        self.log.log("run_end", processed=self.processed, delivered=self.source.delivered,
                     dropped=self.source.dropped)
