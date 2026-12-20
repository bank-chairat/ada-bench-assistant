"""Scorer: reads Ada's logs and reports how she did (D10). Lives outside Ada on purpose.

M1 part: the speed report. Later parts add seeing scores against answer keys (D15).

    python -m tools.scorer data/logs/run_20261125_102632.jsonl

Numbers reported
  processed_fps   frames Ada handled per second of PLAYING time (pauses left out)
  dropped_share   dropped / (handed to Ada + dropped)
  late_ms_max     largest gap between the clock time when Ada asked for a frame and that
                  frame's own time; must stay under one frame (1000 / fps ms), or the
                  source handed out an old frame
  stage medians   median ms per stage, with preprocessing split into its parts
"""
from __future__ import annotations

import statistics
import sys
from dataclasses import dataclass, field

from ada.event_log import read_log


@dataclass
class SpeedReport:
    video_fps: float
    processed: int
    dropped: int
    dropped_share: float
    playing_s: float
    processed_fps: float
    late_ms_max: float
    stage_median_ms: dict[str, float] = field(default_factory=dict)
    pre_median_ms: dict[str, float] = field(default_factory=dict)
    total_median_ms: float = 0.0
    total_p95_ms: float | None = None
    total_max_ms: float | None = None
    stutters: int = 0


def _paused_seconds(events: list[dict], start_wall: float, end_wall: float) -> float:
    """Wall-clock seconds spent paused, from pause/play command events."""
    paused, since = 0.0, None
    for e in events:
        if e["event"] != "command":
            continue
        name = e["cmd"].get("cmd")
        if name == "pause" and since is None:
            since = e["wall"]
        elif name == "play" and since is not None:
            paused += e["wall"] - since
            since = None
    if since is not None:
        paused += end_wall - since
    return paused


def speed_report(events: list[dict]) -> SpeedReport:
    frames = [e for e in events if e["event"] == "frame"]
    if not frames:
        raise ValueError("No frame events in this log")
    start = next((e for e in events if e["event"] == "video_start"), None)
    end = next((e for e in reversed(events) if e["event"] == "run_end"), None)
    video_fps = (start or {}).get("fps") or next(
        (e["fps"] for e in events if e["event"] == "run_start"), 0.0)

    start_wall = start["wall"] if start else frames[0]["wall"]
    end_wall = frames[-1]["wall"]
    playing = max(end_wall - start_wall - _paused_seconds(events, start_wall, end_wall), 1e-9)

    dropped = end["dropped"] if end else frames[-1].get("dropped_total", 0)
    processed = len(frames)
    handed = end["delivered"] if end else processed
    total = handed + dropped

    late = [(f["clock_t"] - f["t"]) * 1000 for f in frames if "clock_t" in f]

    stages = list(frames[0]["ms"])
    stage_med = {s: round(statistics.median(f["ms"].get(s, 0.0) for f in frames), 3) for s in stages}
    parts = list(frames[0].get("pre_ms", {}))
    pre_med = {p: round(statistics.median(f["pre_ms"].get(p, 0.0) for f in frames), 3) for p in parts}

    med_total = statistics.median(f["total_ms"] for f in frames)
    return SpeedReport(
        video_fps=video_fps, processed=processed, dropped=dropped,
        dropped_share=dropped / total if total else 0.0, playing_s=playing,
        processed_fps=processed / playing, late_ms_max=max(late) if late else float("nan"),
        stage_median_ms=stage_med, pre_median_ms=pre_med,
        total_median_ms=round(statistics.median(f["total_ms"] for f in frames), 3),
        total_p95_ms=round(sorted(f["total_ms"] for f in frames)[int(0.95 * (len(frames) - 1))], 1),
        total_max_ms=round(max(f["total_ms"] for f in frames), 1),
        stutters=sum(1 for f in frames if f["total_ms"] > 2 * med_total))


def format_report(r: SpeedReport) -> str:
    one_frame = 1000 / r.video_fps if r.video_fps else float("nan")
    lines = [
        f"Video fps        {r.video_fps:.2f}  (one frame = {one_frame:.1f} ms)",
        f"Processed        {r.processed} frames in {r.playing_s:.2f} s of playing time"
        f" = {r.processed_fps:.1f} fps",
        f"Dropped          {r.dropped} ({r.dropped_share:.1%})",
        f"Latest frame lag {r.late_ms_max:.1f} ms max (must stay under {one_frame:.1f})",
        "Median ms per stage:",
    ]
    for stage, ms in r.stage_median_ms.items():
        lines.append(f"  {stage:8s} {ms:7.2f}")
        if stage == "pre":
            for part, pms in r.pre_median_ms.items():
                lines.append(f"    {part:8s} {pms:5.2f}")
    lines.append(f"  {'total':8s} {r.total_median_ms:7.2f}")
    if r.total_p95_ms is not None:
        lines.append(f"Slowest frames   p95 {r.total_p95_ms:.1f} ms, max {r.total_max_ms:.1f} ms; "
                     f"stutters (over 2x the median) {r.stutters}")
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        sys.exit("Usage: python -m tools.scorer data/logs/<run>.jsonl")
    print(format_report(speed_report(read_log(argv[1]))))


if __name__ == "__main__":
    main(sys.argv)
