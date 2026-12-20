"""WebView: serves Ada's page and talks to it over one WebSocket (D24).

Python -> page:  JPEG frames (binary messages) and JSON messages (status, scene log).
Page -> Python:  JSON commands, e.g. {"cmd": "pause"}.

The server runs in its own thread with its own asyncio event loop, so Ada's fast loop
never waits for the network. It listens on 127.0.0.1 only (this Mac, not the Wi-Fi).
Only the newest frame is sent: if the browser is slow, older frames are skipped, never queued.
"""
from __future__ import annotations

import asyncio
import json
import os
import queue
import threading
import time
from typing import Optional

from aiohttp import WSMsgType, web

WEB_DIR = os.path.join(os.path.dirname(__file__), "web")


class WebView:
    def __init__(self, host: str = "127.0.0.1", port: int = 8765, web_dir: str = WEB_DIR) -> None:
        self.host = host
        self.port = port
        self.web_dir = web_dir
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._stop: Optional[asyncio.Event] = None
        self._clients: dict[web.WebSocketResponse, asyncio.Event] = {}
        self._frame: Optional[bytes] = None
        self._frame_version = 0
        self._lock = threading.Lock()
        self._commands: "queue.Queue[dict]" = queue.Queue()
        self._camera = None   # a BrowserCamera while the page sends camera pictures (K-40)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="WebView", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=5):
            raise RuntimeError("WebView did not start within 5 s")

    def stop(self) -> None:
        if self._loop and self._stop:
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread:
            self._thread.join(timeout=5)

    def publish_frame(self, jpeg: bytes) -> None:
        """Called by the fast loop: replace the newest frame and wake every client."""
        with self._lock:
            self._frame = jpeg
            self._frame_version += 1
        if self._loop:
            self._loop.call_soon_threadsafe(self._wake_all)

    def publish_json(self, message: dict) -> None:
        """Send a small JSON message (status, scene log) to every open page."""
        if self._loop:
            text = json.dumps(message)
            self._loop.call_soon_threadsafe(self._send_text_all, text)

    @property
    def client_count(self) -> int:
        """How many pages are connected right now."""
        return len(self._clients)

    def wait_for_client(self, timeout: float | None = None) -> bool:
        """Block until at least one page is connected. True if one connected in time."""
        start = time.monotonic()
        while self.client_count == 0:
            if timeout is not None and time.monotonic() - start > timeout:
                return False
            time.sleep(0.05)
        return True

    def attach_camera(self, camera) -> None:
        """Pictures the page sends (binary messages) go to this camera; None ignores them."""
        self._camera = camera

    def commands(self) -> list[dict]:
        """All commands received from the page since the last call."""
        out = []
        while True:
            try:
                out.append(self._commands.get_nowait())
            except queue.Empty:
                return out

    def _run(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._serve())
        self._loop.close()

    async def _serve(self) -> None:
        self._stop = asyncio.Event()
        app = web.Application()
        app.router.add_get("/", self._index)
        app.router.add_get("/ws", self._websocket)
        app.router.add_static("/static/", self.web_dir)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, self.host, self.port)
        await site.start()
        self._ready.set()
        await self._stop.wait()
        for ws in list(self._clients):
            await ws.close()
        await runner.cleanup()

    async def _index(self, request: web.Request) -> web.FileResponse:
        resp = web.FileResponse(os.path.join(self.web_dir, "index.html"))
        resp.headers["Cache-Control"] = "no-store"   # always load the newest page after an update
        return resp

    async def _websocket(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        wake = asyncio.Event()
        wake.set()  # send the current frame right away, even if the video is paused or ended
        self._clients[ws] = wake
        sender = asyncio.ensure_future(self._send_frames(ws, wake))
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        cmd = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(cmd, dict):
                        self._commands.put(cmd)
                elif msg.type == WSMsgType.BINARY:
                    camera = self._camera   # a camera picture from the page (K-40); kept in memory only
                    if camera is not None:
                        camera.push(msg.data)
        finally:
            sender.cancel()
            self._clients.pop(ws, None)
        return ws

    async def _send_frames(self, ws: web.WebSocketResponse, wake: asyncio.Event) -> None:
        sent_version = 0
        while not ws.closed:
            await wake.wait()
            wake.clear()
            with self._lock:
                frame, version = self._frame, self._frame_version
            if frame is not None and version != sent_version:
                await ws.send_bytes(frame)
                sent_version = version

    def _wake_all(self) -> None:
        for wake in self._clients.values():
            wake.set()

    def _send_text_all(self, text: str) -> None:
        for ws in list(self._clients):
            if not ws.closed:
                asyncio.ensure_future(ws.send_str(text))


class FakeWebView:
    """Stand-in for tests: keeps frames and messages in lists; commands are preset."""

    def __init__(self, commands: Optional[list[dict]] = None) -> None:
        self.frames: list[bytes] = []
        self.messages: list[dict] = []
        self._pending = list(commands or [])
        self.url = "fake://"

    def start(self) -> None: ...

    def stop(self) -> None: ...

    client_count = 1

    def wait_for_client(self, timeout: float | None = None) -> bool:
        return True

    def publish_frame(self, jpeg: bytes) -> None:
        self.frames.append(jpeg)

    def publish_json(self, message: dict) -> None:
        self.messages.append(message)

    @property
    def client_count(self) -> int:
        """How many pages are connected right now."""
        return len(self._clients)

    def wait_for_client(self, timeout: float | None = None) -> bool:
        """Block until at least one page is connected. True if one connected in time."""
        start = time.monotonic()
        while self.client_count == 0:
            if timeout is not None and time.monotonic() - start > timeout:
                return False
            time.sleep(0.05)
        return True

    def attach_camera(self, camera) -> None:
        self.camera = camera

    def commands(self) -> list[dict]:
        out, self._pending = self._pending, []
        return out


class NullView:
    """No page at all: frames and messages are thrown away (for headless runs such as P-03)."""

    url = "none"
    client_count = 1

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def wait_for_client(self, timeout: float | None = None) -> bool:
        return True

    def publish_frame(self, jpeg: bytes) -> None: ...

    def publish_json(self, message: dict) -> None: ...

    def attach_camera(self, camera) -> None: ...

    def commands(self) -> list[dict]:
        return []
