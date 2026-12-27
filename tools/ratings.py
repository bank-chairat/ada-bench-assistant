"""List the thumbs up/down given to Ada's answers in the app (D58), from the run logs.

    python -m tools.ratings                      # every log in data/logs
    python -m tools.ratings data/logs/run_20261219_131500.jsonl

Prints each rated question with its answer, the passages it used and the checker verdict, bad ones first, then
a count. Rating the same answer again keeps the last click.
"""
from __future__ import annotations

import glob
import sys

from ada.event_log import read_log


def collect(paths):
    rows = []
    for path in paths:
        questions, ratings = {}, {}
        for rec in read_log(path):
            if rec.get("event") == "question" and rec.get("qid"):
                questions[rec["qid"]] = rec
            elif rec.get("event") == "rating":
                ratings[rec["qid"]] = rec        # last click wins
        for qid, r in ratings.items():
            q = questions.get(qid, {})
            rag = q.get("rag") or {}
            rows.append({"log": path, "qid": qid, "value": r["value"], "note": r.get("note", ""),
                         "question": q.get("text", "?"), "answer": (q.get("answer") or {}).get("text", "?"),
                         "sources": [x["source"] for x in rag.get("retrieved", [])], "check": rag.get("check")})
    return rows


def main(argv=None):
    args = (argv if argv is not None else sys.argv[1:]) or sorted(glob.glob("data/logs/*.jsonl"))
    rows = sorted(collect(args), key=lambda r: (r["value"] != "down", r["log"], r["qid"]))
    for r in rows:
        print(f"{'BAD ' if r['value'] == 'down' else 'good'}  {r['question']}")
        print(f"      answer: {r['answer'][:300]}")
        if r["sources"]:
            print(f"      sources: {', '.join(r['sources'])}; checker: {r['check']}")
        if r["note"]:
            print(f"      your note: {r['note']}")
    up = sum(r["value"] == "up" for r in rows)
    print(f"\n{up} good, {len(rows) - up} bad, from {len(args)} log(s)")


if __name__ == "__main__":
    main()
