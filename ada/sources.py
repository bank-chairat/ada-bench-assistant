"""What the page can switch to (K-40): test videos from the video folders, or a camera the page captures.

The page asks with {"cmd": "sources"} and gets {"type": "sources", "videos": [...], "current": ...}. It switches with
{"cmd": "source", "kind": "video", "path": ...} or {"cmd": "source", "kind": "browser", "label": ...}.
A video path is accepted only if it is one of the listed files, so the page cannot open anything else on the Mac.
"""
from __future__ import annotations

import os
from typing import Callable, Optional, Sequence

from ada.clock import Clock
from ada.video_source import BrowserCamera, VideoFile, VideoSource

VIDEO_EXT = (".mov", ".mp4", ".m4v", ".avi", ".mkv")


def list_videos(folders: Sequence[str]) -> list[dict]:
    """Video files directly inside each folder (not below), sorted by name: [{"name", "path"}]."""
    out, seen = [], set()
    for folder in folders:
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder), key=str.lower):
            path = os.path.join(folder, name)
            if name.startswith(".") or not name.lower().endswith(VIDEO_EXT) or not os.path.isfile(path):
                continue
            real = os.path.realpath(path)
            if real in seen:
                continue
            seen.add(real)
            out.append({"name": name, "path": path})
    return out


class SourceMaker:
    """Builds the source the page picked. attach(camera) connects a BrowserCamera to the page connection."""

    def __init__(self, clock: Clock, video_folders: Sequence[str],
                 attach: Optional[Callable[[Optional[BrowserCamera]], None]] = None,
                 open_video: Callable[[str, Clock], VideoSource] = VideoFile) -> None:
        self.clock = clock
        self.video_folders = list(video_folders)
        self.attach = attach or (lambda cam: None)
        self.open_video = open_video

    def videos(self) -> list[dict]:
        return list_videos(self.video_folders)

    def make(self, cmd: dict) -> tuple[VideoSource, str]:
        """(source, name shown on the page). Raises ValueError for anything not offered."""
        kind = cmd.get("kind")
        if kind == "video":
            path = str(cmd.get("path", ""))
            allowed = {v["path"]: v["name"] for v in self.videos()}
            if path not in allowed:
                raise ValueError("not one of the listed videos")
            self.attach(None)
            return self.open_video(path, self.clock), allowed[path]
        if kind == "browser":
            label = str(cmd.get("label") or "Camera")[:80]
            cam = BrowserCamera(self.clock, label=label)
            self.attach(cam)
            return cam, label
        raise ValueError(f"unknown source kind {kind!r}")
