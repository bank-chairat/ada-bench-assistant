"""Run Ada on a video file or a camera (replaces the temporary try_page).

From the repo root:
    python -m ada.run --weights W --rag                     pick a test video or a camera on the page (K-40)
    python -m ada.run data/videos/IMG_0338.MOV              with the browser page
    python -m ada.run data/videos/clip30.mov --headless     no page (for timing checks, P-03)
    python -m ada.run data/videos/clip30.mov --headless --delay-ms 50

The page is at http://127.0.0.1:8765/ (use Chrome: it lists the iPhone through Continuity Camera).
Every run writes a log to data/logs/run_<date>_<time>.jsonl; tools/scorer.py reports on it.
"""
from __future__ import annotations

import argparse
import os
import time
from datetime import datetime

from ada.assistant import Assistant
from ada.clock import RealClock
from ada.detector import FakeDetector, YoloDetector
from ada.event_log import EventLog
from ada.overlay import Overlay
from ada.preprocessor import Preprocessor
from ada.tracker import FakeTracker, IouTracker
from ada.sources import SourceMaker
from ada.video_source import LiveCamera, NoSource, VideoFile, list_cameras
from ada.web_view import NullView, WebView


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Ada on a video file under live rules.")
    p.add_argument("video", nargs="?", help="path to the video file to start with; leave out to pick a video or a "
                                           "camera on the page (K-40)")
    p.add_argument("--videos", action="append", default=None, metavar="FOLDER",
                   help="folder whose videos the page offers (repeat for more); default data/videos. "
                        "Uploads from the page go to the first one")
    p.add_argument("--camera", type=int, default=None, help="use live camera number N instead of a file (K-38); "
                   "nothing is saved")
    p.add_argument("--list-cameras", action="store_true", help="show the camera numbers that work, then quit")
    p.add_argument("--headless", action="store_true", help="no browser page")
    p.add_argument("--delay-ms", type=float, default=0.0, help="make the fake detector this slow")
    p.add_argument("--weights", default=None, help="our trained YOLO weights under runs/ (default: fake detector)")
    p.add_argument("--conf", type=float, default=0.4, help="confidence cut-off for showing parts (D49)")
    p.add_argument("--device", default=None, help="mps or cpu (default: mps if available)")
    p.add_argument("--no-crop-bars", action="store_true", help="also detect on black side bars (P-25 turned cropping on)")
    p.add_argument("--overlay", choices=("grouped", "full"), default="grouped", help="grouped = D46; full = every label")
    p.add_argument("--tracker", choices=("iou", "fake"), default="iou", help="iou = D45 tracker; fake = M1 stand-in")
    p.add_argument("--smooth", type=float, default=0.4, help="box smoothing: 1.0 = raw boxes, lower = calmer (K-31)")
    p.add_argument("--rag", action="store_true", help="answer part questions from notes with a local model (D58, D59)")
    p.add_argument("--llm", default="qwen3.5:4b", help="Ollama model that writes answers (D59)")
    p.add_argument("--embed", default="nomic-embed-text", help="Ollama embedding model (D59)")
    p.add_argument("--no-look", action="store_true", help="with --rag: don't look at a board or chip to name it before "
                   "searching (P-43: on by default; it only ever says Arduino Uno or ATmega328P)")
    p.add_argument("--no-prelook", action="store_true", help="with --rag: look at a board or chip only when asked, not "
                   "in the background (K-39)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--log", default=None, help="log file (default: data/logs/run_<time>.jsonl)")
    p.add_argument("--exit-at-end", action="store_true", help="quit when the video ends")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.list_cameras:
        cams = list_cameras()
        for i, w, h in cams:
            print(f"camera {i}: {w}x{h}")
        if not cams:
            print("No camera gave a picture. On a Mac: System Settings > Privacy & Security > Camera, allow Terminal.")
        return
    if args.video is not None and args.camera is not None:
        raise SystemExit("give a video file or --camera N, not both")
    log_path = args.log or f"data/logs/run_{datetime.now():%Y%m%d_%H%M%S}.jsonl"

    clock = RealClock()
    if args.camera is not None:
        source, source_name = LiveCamera(args.camera, clock), f"Camera {args.camera}"
    elif args.video is not None:
        source, source_name = VideoFile(args.video, clock), os.path.basename(args.video)
    elif args.headless:
        raise SystemExit("headless runs need a video file or --camera N")
    else:
        source, source_name = NoSource(), ""
    video_folders = args.videos or ["data/videos"]
    view = NullView() if args.headless else WebView(port=args.port, upload_dir=video_folders[0])
    sources = None if args.headless else SourceMaker(clock, video_folders, attach=view.attach_camera)
    log = EventLog(log_path)
    detector = (YoloDetector(args.weights, conf=args.conf, device=args.device, crop_bars=not args.no_crop_bars) if args.weights
                else FakeDetector(delay_ms=args.delay_ms))
    log.log("run_start", video=source_name or "none", fps=source.fps, frame_count=source.frame_count,
            detector=args.weights or "fake", conf=args.conf, crop_bars=not args.no_crop_bars,
            device=(detector.device if args.weights else None), delay_ms=args.delay_ms, tracker=args.tracker, overlay=args.overlay, headless=args.headless)

    kb = writer = identifier = None
    if args.rag:
        from ada.knowledge_base import KnowledgeBase, OllamaEmbedder
        from ada.rag_writer import OllamaWriter
        print("Loading the knowledge base (first run embeds the notes; needs Ollama running)...")
        kb = KnowledgeBase(OllamaEmbedder(args.embed), cache_path="data/kb_cache.json")
        writer = OllamaWriter(args.llm)
        if not args.no_look:
            from ada.identifier import Identifier, OllamaVision
            identifier = Identifier(OllamaVision(args.llm), background=not args.no_prelook)
        print(f"Knowledge base: {len(kb.chunks)} chunks; answers by {args.llm}")
    ada = Assistant(clock=clock, source=source, preprocessor=Preprocessor(),
                    detector=detector, tracker=IouTracker(alpha=args.smooth) if args.tracker == "iou" else FakeTracker(),
                    overlay=Overlay(mode=args.overlay), view=view, log=log,
                    kb=kb, writer=writer, identifier=identifier, sources=sources, source_name=source_name)
    view.start()
    try:
        if not args.headless:
            print(f"Open {view.url} in Chrome. Pick a video or a camera with the source button, bottom right.")
            view.wait_for_client()
            print("Page connected, starting video.")
        keep = not args.headless and not args.exit_at_end
        if keep:
            print("At the end the page keeps the last frame; press 'Play again' to restart. Ctrl+C to quit.")
        ada.run(keep_alive=keep)
        log.close()
        print(f"\nLog: {log_path}")
        print(f"Speed report:  python -m tools.scorer {log_path}")
    except KeyboardInterrupt:
        pass
    finally:
        log.close()
        ada.source.close()
        view.stop()


if __name__ == "__main__":
    main()
