"""SceneState: the latest scene, shared between the fast loop and (later) the slow loop (D5).

The fast loop calls set() every frame; the slow loop calls snapshot() when a question comes in.
A lock makes sure snapshot() never sees half of an update. Scenes are frozen records, so the
snapshot can't change afterwards either.
"""
from __future__ import annotations

import threading
from typing import Optional

from ada.records import Scene


class SceneState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._scene: Optional[Scene] = None

    def set(self, scene: Scene) -> None:
        with self._lock:
            self._scene = scene

    def snapshot(self) -> Optional[Scene]:
        with self._lock:
            return self._scene
