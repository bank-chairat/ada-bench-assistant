"""Part 1 summary: rebuilds README Tables 1 and 2 from Ada's run logs.

    python -m experiments.part1_skeleton.summarize \
        --normal data/logs/run_20261125_102632.jsonl \
        --slow   data/logs/run_20261125_103309.jsonl

--normal  run on IMG_0338.MOV (60 fps) with the page and the fake detector at 0 ms (P-05, P-06)
--slow    headless run on clip30.avi (30 fps) with --delay-ms 50 (P-03, P-07)

Writes experiments/part1_skeleton/results.json (small, kept in git; the logs are not)
and prints both tables as Markdown.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os

from ada.event_log import read_log
from tools.scorer import speed_report

HERE = os.path.dirname(__file__)


def table1(normal, slow) -> str:
    stages = list(normal.stage_median_ms)
    rows = ["| Stage | 60 fps clip, 0 ms detector | 30 fps clip, 50 ms detector |", "|---|---|---|"]
    for s in stages:
        rows.append(f"| {s} | {normal.stage_median_ms[s]:.2f} | {slow.stage_median_ms.get(s, 0):.2f} |")
        if s == "pre":
            for p in normal.pre_median_ms:
                rows.append(f"| &nbsp;&nbsp;{p} | {normal.pre_median_ms[p]:.2f} |"
                            f" {slow.pre_median_ms.get(p, 0):.2f} |")
    rows.append(f"| **total** | **{normal.total_median_ms:.2f}** | **{slow.total_median_ms:.2f}** |")
    return "\n".join(rows)


def table2(normal, slow) -> str:
    rows = ["| Run | Video fps | Processed fps | Dropped | Latest frame lag (max) | One frame |",
            "|---|---|---|---|---|---|"]
    for name, r in (("60 fps clip, 0 ms detector", normal), ("30 fps clip, 50 ms detector", slow)):
        rows.append(f"| {name} | {r.video_fps:.2f} | {r.processed_fps:.1f} |"
                    f" {r.dropped} ({r.dropped_share:.1%}) | {_lag(r.late_ms_max)} |"
                    f" {1000 / r.video_fps:.1f} ms |")
    return "\n".join(rows)


def _lag(ms: float) -> str:
    return "not logged" if ms != ms else f"{ms:.1f} ms"  # NaN for logs made before task 10


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal", required=True)
    ap.add_argument("--slow", required=True)
    args = ap.parse_args()
    normal = speed_report(read_log(args.normal))
    slow = speed_report(read_log(args.slow))
    out = {"normal": {"log": os.path.basename(args.normal), **dataclasses.asdict(normal)},
           "slow": {"log": os.path.basename(args.slow), **dataclasses.asdict(slow)}}
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("*Table 1. Median milliseconds per stage (fake detector).*\n")
    print(table1(normal, slow))
    print("\n*Table 2. Live-rule check.*\n")
    print(table2(normal, slow))


if __name__ == "__main__":
    main()
