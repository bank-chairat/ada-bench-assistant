"""What the page can switch to (K-40): test videos from the video folders, or a camera the page captures.

The page asks with {"cmd": "sources"} and gets {"type": "sources", "videos": [...], "current": ...}. It switches with
{"cmd": "source", "kind": "video", "path": ...} or {"cmd": "source", "kind": "browser", "label": ...}.
A video path is accepted only if it is one of the listed files, so the page cannot open anything else on the Mac.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from typing import Callable, Optional, Sequence

from ada.clock import Clock
from ada.video_source import BrowserCamera, VideoFile, VideoSource

VIDEO_EXT = (".mov", ".mp4", ".m4v", ".avi", ".mkv")
UPLOAD_MAX_BYTES = 4 * 1024 ** 3     # 4 GB: a long phone video, not a whole drive
REMOVED_DIR = "removed"              # Remove moves a video here (inside its folder); delete it by hand to free space


def safe_name(name: str) -> str:
    """The file name only, letters, digits, spaces and . _ - kept; raises ValueError if it is not a video."""
    base = os.path.basename(str(name).replace("\\", "/"))
    stem, ext = os.path.splitext(base)
    stem = re.sub(r"[^\w .-]", "", stem, flags=re.UNICODE).strip(" .")[:100]
    if ext.lower() not in VIDEO_EXT:
        raise ValueError(f"not a video file ({', '.join(VIDEO_EXT)})")
    if not stem:
        raise ValueError("the file needs a name")
    return stem + ext


def free_path(folder: str, name: str) -> str:
    """folder/name, or folder/name 2, name 3 ... if that is taken (an upload never replaces a file)."""
    stem, ext = os.path.splitext(name)
    path, n = os.path.join(folder, name), 2
    while os.path.exists(path):
        path, n = os.path.join(folder, f"{stem} {n}{ext}"), n + 1
    return path


def remove_video(path: str) -> str:
    """Move a video into the removed folder next to it (not deleted, so a mistake can be undone). Returns the new path."""
    folder = os.path.dirname(path)
    target_dir = os.path.join(folder, REMOVED_DIR)
    os.makedirs(target_dir, exist_ok=True)
    target = free_path(target_dir, os.path.basename(path))
    shutil.move(path, target)
    return target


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

    @property
    def upload_folder(self) -> str:
        """Uploads go to the first video folder."""
        return self.video_folders[0]

    def _listed(self, path: str) -> str:
        allowed = {v["path"]: v["name"] for v in self.videos()}
        if path not in allowed:
            raise ValueError("not one of the listed videos")
        return allowed[path]

    def rename(self, path: str, new_name: str) -> str:
        """Rename a listed video in its folder. The extension stays; an existing file is never replaced. Returns the
        new path."""
        self._listed(path)
        ext = os.path.splitext(path)[1]
        stem = os.path.splitext(str(new_name).strip())[0] if str(new_name).strip().lower().endswith(VIDEO_EXT) \
            else str(new_name).strip()
        name = safe_name(stem + ext)
        target = os.path.join(os.path.dirname(path), name)
        if os.path.realpath(target) == os.path.realpath(path):
            return path
        if os.path.exists(target):
            raise ValueError(f"{name} already exists")
        os.rename(path, target)
        return target

    def info(self, path: str) -> dict:
        """Length, size and picture size of a listed video, read from the file."""
        import cv2
        self._listed(path)
        cap = cv2.VideoCapture(path)
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()
        return {"path": path, "seconds": round(frames / fps, 1) if fps > 0 else None,
                "bytes": os.path.getsize(path), "width": w, "height": h}

    def reveal(self, path: str, run=subprocess.Popen) -> None:
        """Show a listed video in Finder (macOS) or open its folder (elsewhere)."""
        self._listed(path)
        if sys.platform == "darwin":
            run(["open", "-R", os.path.abspath(path)])
        else:
            run(["xdg-open", os.path.abspath(os.path.dirname(path))])

    def remove(self, path: str, playing: Optional[str] = None) -> str:
        """Remove a listed video (moved to removed/). Not the one playing now. Returns its name."""
        allowed = {v["path"]: v["name"] for v in self.videos()}
        if path not in allowed:
            raise ValueError("not one of the listed videos")
        if playing is not None and os.path.realpath(path) == os.path.realpath(playing):
            raise ValueError("that video is playing; pick another source first")
        remove_video(path)
        return allowed[path]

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
