"""Run Ada on a video file (replaces the temporary try_page).

From the repo root:
    python -m ada.run data/videos/IMG_0338.MOV              with the browser page
    python -m ada.run data/videos/clip30.mov --headless     no page (for timing checks, P-03)
    python -m ada.run data/videos/clip30.mov --headless --delay-ms 50

The page is at http://127.0.0.1:8765/ ; the video starts when the page connects.
Every run writes a log to data/logs/run_<date>_<time>.jsonl; tools/scorer.py reports on it.
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime

from ada.assistant import Assistant
from ada.clock import RealClock
from ada.detector import FakeDetector, YoloDetector
from ada.event_log import EventLog
from ada.overlay import Overlay
from ada.preprocessor import Preprocessor
from ada.tracker import FakeTracker, IouTracker
from ada.video_source import VideoFile
from ada.web_view import NullView, WebView


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Ada on a video file under live rules.")
    p.add_argument("video", help="path to the video file")
    p.add_argument("--headless", action="store_true", help="no browser page")
    p.add_argument("--delay-ms", type=float, default=0.0, help="make the fake detector this slow")
    p.add_argument("--weights", default=None, help="our trained YOLO weights under runs/ (default: fake detector)")
    p.add_argument("--conf", type=float, default=0.4, help="confidence cut-off for showing parts (D49)")
    p.add_argument("--device", default=None, help="mps or cpu (default: mps if available)")
    p.add_argument("--no-crop-bars", action="store_true", help="also detect on black side bars (P-25 turned cropping on)")
    p.add_argument("--overlay", choices=("grouped", "full"), default="grouped", help="grouped = D46; full = every label")
    p.add_argument("--tracker", choices=("iou", "fake"), default="iou", help="iou = D45 tracker; fake = M1 stand-in")
    p.add_argument("--smooth", type=float, default=0.4, help="box smoothing: 1.0 = raw boxes, lower = calmer (K-31)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--log", default=None, help="log file (default: data/logs/run_<time>.jsonl)")
    p.add_argument("--loop", action="store_true", help="play the video again and again (for trying questions)")
    p.add_argument("--exit-at-end", action="store_true", help="quit when the video ends")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    log_path = args.log or f"data/logs/run_{datetime.now():%Y%m%d_%H%M%S}.jsonl"

    clock = RealClock()
    source = VideoFile(args.video, clock, loop=args.loop)
    view = NullView() if args.headless else WebView(port=args.port)
    log = EventLog(log_path)
    detector = (YoloDetector(args.weights, conf=args.conf, device=args.device, crop_bars=not args.no_crop_bars) if args.weights
                else FakeDetector(delay_ms=args.delay_ms))
    log.log("run_start", video=args.video, fps=source.fps, frame_count=source.frame_count,
            detector=args.weights or "fake", conf=args.conf, crop_bars=not args.no_crop_bars,
            device=(detector.device if args.weights else None), delay_ms=args.delay_ms, tracker=args.tracker, overlay=args.overlay, headless=args.headless)

    ada = Assistant(clock=clock, source=source, preprocessor=Preprocessor(),
                    detector=detector, tracker=IouTracker(alpha=args.smooth) if args.tracker == "iou" else FakeTracker(),
                    overlay=Overlay(mode=args.overlay), view=view, log=log)
    view.start()
    try:
        if not args.headless:
            print(f"Open {view.url} in your browser. The video starts when the page connects.")
            view.wait_for_client()
            print("Page connected, starting video.")
        ada.run()
        log.close()
        print(f"\nLog: {log_path}")
        print(f"Speed report:  python -m tools.scorer {log_path}")
        if not args.headless and not args.exit_at_end:
            print("\nVideo ended. The page keeps the last frame. Ctrl+C to quit.")
            while True:
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        log.close()
        source.close()
        view.stop()


if __name__ == "__main__":
    main()
