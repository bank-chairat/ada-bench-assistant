"""Put draft labels into an answer key, marked as drafts that still need checking (D35).

    python -m tools.merge_draft data/answer_keys/mit_sp3.json experiments/part2_test_set/mit_sp3_draft.json

- Frames are matched by time (within 0.05 s).
- Every merged frame gets "draft": true and "label_source": "claude_draft". The labeling tool
  shows these as DRAFT and they only count as labeled once you press Confirm (or edit them).
- Frames you already labeled yourself are kept unless you add --overwrite.
- A backup of the answer key is written first (<key>.bak.json).
"""
from __future__ import annotations

import argparse
import json
import shutil

from tools.label_tool import save_key


def merge(key: dict, draft: dict, overwrite: bool = False) -> tuple[int, int, int]:
    """Returns (merged, kept_yours, unmatched)."""
    merged = kept = 0
    used = set()
    for f in key["frames"]:
        match = next((t for t in draft["frames"] if abs(float(t) - f["t"]) < 0.05), None)
        if match is None:
            continue
        used.add(match)
        if f.get("parts") is not None and not f.get("draft") and not overwrite:
            kept += 1
            continue
        f["parts"] = draft["frames"][match]
        f["draft"] = True
        f["label_source"] = "claude_draft"
        merged += 1
    key["labels_note"] = ("Some frames were drafted by Claude (a general AI) and then checked by Bank; "
                          "see label_source per frame. Do not use these frames for the Ada vs general AI "
                          "comparison (study B).")
    return merged, kept, len(draft["frames"]) - len(used)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("answer_key")
    ap.add_argument("draft")
    ap.add_argument("--overwrite", action="store_true", help="replace frames you already labeled")
    args = ap.parse_args()
    with open(args.answer_key, encoding="utf-8") as fh:
        key = json.load(fh)
    with open(args.draft, encoding="utf-8") as fh:
        draft = json.load(fh)
    backup = args.answer_key.replace(".json", ".bak.json")
    shutil.copyfile(args.answer_key, backup)
    merged, kept, unmatched = merge(key, draft, args.overwrite)
    save_key(args.answer_key, key)
    print(f"Merged {merged} draft frames; kept {kept} you labeled yourself; {unmatched} draft frames"
          f" had no matching time. Backup: {backup}")


if __name__ == "__main__":
    main()
