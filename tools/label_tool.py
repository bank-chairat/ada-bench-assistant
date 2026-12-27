"""Labeling tool: draw the answer key for one test video in the browser (M2 task 4; D16, D33).

    python -m tools.label_tool data/answer_keys/mit_sp3.json
    then open http://127.0.0.1:8766/

On the page: drag on the picture to draw a box, pick its kind, type a value only if you can read
it on screen (e.g. "10k", "Arduino Mega"), otherwise leave it empty. "No parts" marks a frame
as labeled with nothing in it. Every change is saved to the JSON file straight away.

Answer key format (one file per video):
  frames[i]["parts"] = None  -> not labeled yet
  frames[i]["parts"] = []    -> labeled, no parts visible
  frames[i]["parts"] = [{"kind": "LED", "box": [x, y, w, h], "value": None, "note": ""}, ...]
Boxes are in the frame's own pixels.

Lives in tools/, outside Ada: Ada never opens answer keys (D10).
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile

from aiohttp import web

KINDS_FILE = os.path.join(os.path.dirname(__file__), "..", "catalog", "kinds.json")
PAGE = os.path.join(os.path.dirname(__file__), "label_tool.html")


def load_kinds(path: str = KINDS_FILE) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["kinds"]


def load_key(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save_key(path: str, key: dict) -> None:
    """Write to a temporary file first, then swap it in, so a crash can't leave half a file."""
    folder = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(key, fh, indent=1)
    os.replace(tmp, path)


def clean_parts(parts, kinds: list[str], width: int, height: int) -> list[dict] | None:
    """Check labels sent by the page. Raises ValueError on anything malformed."""
    if parts is None:
        return None
    if not isinstance(parts, list):
        raise ValueError("parts must be a list or null")
    out = []
    for p in parts:
        kind = p.get("kind")
        if kind not in kinds:
            raise ValueError(f"unknown kind: {kind!r}")
        x, y, w, h = (float(v) for v in p["box"])
        x, y = max(0.0, x), max(0.0, y)
        w, h = min(w, width - x), min(h, height - y)
        if w < 2 or h < 2:
            raise ValueError("box too small")
        value = (p.get("value") or "").strip() or None
        note = (p.get("note") or "").strip()
        out.append({"kind": kind, "box": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)],
                    "value": value, "note": note})
    return out


def progress(key: dict) -> dict:
    """A frame counts as labeled once it has parts and is not an unchecked draft (D35)."""
    frames = key["frames"]
    done = sum(f.get("parts") is not None and not f.get("draft") for f in frames)
    drafts = sum(bool(f.get("draft")) for f in frames)
    return {"done": done, "total": len(frames), "drafts": drafts}


def make_app(key_path: str, kinds: list[str]) -> web.Application:
    app = web.Application()

    async def page(request):
        return web.FileResponse(PAGE)

    async def get_key(request):
        key = load_key(key_path)
        return web.json_response({"key": key, "kinds": kinds, "progress": progress(key)})

    async def get_frame(request):
        i = int(request.match_info["i"])
        key = load_key(key_path)
        if not 0 <= i < len(key["frames"]):
            raise web.HTTPNotFound()
        return web.FileResponse(key["frames"][i]["image"])

    async def put_frame(request):
        i = int(request.match_info["i"])
        key = load_key(key_path)
        if not 0 <= i < len(key["frames"]):
            raise web.HTTPNotFound()
        body = await request.json()
        f = key["frames"][i]
        try:
            f["parts"] = clean_parts(body.get("parts"), kinds, f.get("width", 10**6), f.get("height", 10**6))
        except (ValueError, KeyError, TypeError) as e:
            return web.json_response({"error": str(e)}, status=400)
        if f.pop("draft", False):
            f["label_source"] = "claude_draft_checked_by_bank"
        elif f.get("label_source") != "claude_draft_checked_by_bank":
            f["label_source"] = "bank"
        save_key(key_path, key)
        return web.json_response({"ok": True, "progress": progress(key)})

    app.router.add_get("/", page)
    app.router.add_get("/api/key", get_key)
    app.router.add_get("/frame/{i}", get_frame)
    app.router.add_put("/api/frame/{i}", put_frame)
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("answer_key")
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args()
    app = make_app(args.answer_key, load_kinds())
    print(f"Labeling {args.answer_key}: open http://127.0.0.1:{args.port}/  (Ctrl+C to stop)")
    web.run_app(app, host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":
    main()
