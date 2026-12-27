"""Seeing scores: run a trained detector on answer-key frames and score it (M3 task 5, D15).

Lives outside Ada on purpose (D10): only this script opens answer keys.

    python -m tools.score_detections runs/scratch_n/weights/best.pt

Inputs
  data/answer_keys/*.json            our 9 videos (frames with "parts"; unchecked drafts and *.bak.json skipped)
  data/split/test.txt                our group-split ElectroCom61 test photos (YOLO label files)
  experiments/part2_test_set/videos.csv   video type (tutorial / repair / kit)
  --commons-test data/commons/test   optional: the locked Commons test split (D55). Only pictures listed in its
                                     checked.txt count; labels are in our kind numbers (catalog/kinds_model.json).
                                     Score it only at milestones.
  --bench-test data/bench_v1         optional: the locked bench test (D57, K-30), same folder layout; prints a
                                     line per clip too. Score it only at milestones.
Outputs
  experiments/part3_detector/scores_<run>.json   all counts
  data/score_vis/<source>/<time>.jpg            a few frames with boxes drawn

Rules (fixed before scoring)
  - Ada's classes become our kinds with LabelMapper; hidden classes are dropped.
  - Only boxes with confidence >= --conf count (default 0.25, Ultralytics' default).
  - Component kinds only: tools are scored nowhere yet (Ada has no tool classes, D38).
  - Match: Ada box and key box with IoU >= 0.5, greedily from the highest IoU, one to one.
      found       key part matched by any Ada box
      named right key part matched by an Ada box of the same kind
      missed      key part not matched
      invented    Ada box not matched and not mostly (>= 50% of its area) inside an
                  `ignore` box or a tool box (D34)
  - ElectroCom61 labels: hidden classes become `ignore` boxes.
  - Headline number: named right / key parts, per source, per video type and per kind.
  - Size (P-12): each key part's box area as a share of the picture; buckets
      tiny < 0.1 %, small 0.1-1 %, medium 1-10 %, large >= 10 %.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

IOU_MIN = 0.5
INSIDE_MIN = 0.5
SIZE_BUCKETS = ((0.001, "tiny"), (0.01, "small"), (0.10, "medium"), (float("inf"), "large"))


def size_bucket(share):
    return next(name for limit, name in SIZE_BUCKETS if share < limit)


def key_files(folder):
    """Answer keys in folder, without merge_draft's backups (*.bak.json)."""
    return [p for p in sorted(glob.glob(os.path.join(folder, "*.json"))) if not p.endswith(".bak.json")]


def iou(a, b):
    """Boxes as [x, y, w, h]."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def share_inside(a, b):
    """Share of box a's area that lies inside box b."""
    iw = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    area = a[2] * a[3]
    return iw * ih / area if area > 0 else 0.0


def score_frame(key_parts, preds, img_area=None):
    """key_parts: [{"kind", "box"}]; preds: [{"kind", "box"}] (already mapped, hidden dropped).
    Returns counts plus per-kind (and, with img_area, per-size) counts."""
    excuse = [p["box"] for p in key_parts if p["kind"] == "ignore" or p["kind"].startswith("tool:")]
    gt = [p for p in key_parts if p["kind"] != "ignore" and not p["kind"].startswith("tool:")]
    pairs = sorted(((iou(g["box"], d["box"]), gi, di) for gi, g in enumerate(gt) for di, d in enumerate(preds)),
                   reverse=True)
    g_used, d_used, match = set(), set(), {}
    for v, gi, di in pairs:
        if v < IOU_MIN:
            break
        if gi in g_used or di in d_used:
            continue
        g_used.add(gi)
        d_used.add(di)
        match[gi] = di
    out = {"parts": len(gt), "found": 0, "named_right": 0, "missed": 0, "invented": 0, "ada_boxes": 0,
           "per_kind": {}, "confusions": {}, "per_size": {}, "sizes": []}
    for gi, g in enumerate(gt):
        k = out["per_kind"].setdefault(g["kind"], {"parts": 0, "found": 0, "named_right": 0})
        k["parts"] += 1
        sz = None
        if img_area:
            share = g["box"][2] * g["box"][3] / img_area
            out["sizes"].append(share)
            sz = out["per_size"].setdefault(size_bucket(share), {"parts": 0, "found": 0, "named_right": 0})
            sz["parts"] += 1
        if gi in match:
            out["found"] += 1
            k["found"] += 1
            if sz is not None:
                sz["found"] += 1
            said = preds[match[gi]]["kind"]
            if said == g["kind"]:
                out["named_right"] += 1
                k["named_right"] += 1
                if sz is not None:
                    sz["named_right"] += 1
            else:
                key = f"{g['kind']} -> {said}"
                out["confusions"][key] = out["confusions"].get(key, 0) + 1
        else:
            out["missed"] += 1
    for di, d in enumerate(preds):
        if di in d_used:
            out["ada_boxes"] += 1
            continue
        if any(share_inside(d["box"], e) >= INSIDE_MIN for e in excuse):
            continue
        out["ada_boxes"] += 1
        out["invented"] += 1
        k = out["per_kind"].setdefault(d["kind"], {"parts": 0, "found": 0, "named_right": 0})
        k["invented"] = k.get("invented", 0) + 1
    return out


def merge(total, part, frames=None):
    """Add one frame's counts (frames=1) or another total (frames taken from it) into total."""
    for f in ("parts", "found", "named_right", "missed", "invented", "ada_boxes"):
        total[f] = total.get(f, 0) + part.get(f, 0)
    total["frames"] = total.get("frames", 0) + (frames if frames is not None else part.get("frames", 0))
    for group in ("per_kind", "per_size"):
        for name, c in part.get(group, {}).items():
            t = total.setdefault(group, {}).setdefault(name, {})
            for f, v in c.items():
                t[f] = t.get(f, 0) + v
    for k, v in part.get("confusions", {}).items():
        total.setdefault("confusions", {})[k] = total.get("confusions", {}).get(k, 0) + v
    total.setdefault("sizes", []).extend(part.get("sizes", []))
    return total


def add(total, part):
    return merge(total, part, frames=1)


def median(xs):
    xs = sorted(xs)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


def envelope(key_parts, preds, min_px=0, kinds=None):
    """P-30: score only inside Ada's stated operating envelope. Key parts smaller than min_px on their short side,
    or of a kind outside `kinds`, become 'ignore' (a box there is neither a hit nor invented); predictions of
    kinds outside `kinds` are dropped."""
    if not min_px and not kinds:
        return key_parts, preds
    out = []
    for p in key_parts:
        k = p["kind"]
        if k != "ignore" and not k.startswith("tool:") and (min(p["box"][2], p["box"][3]) < min_px or (kinds and k not in kinds)):
            p = dict(p, kind="ignore")
        out.append(p)
    return out, [d for d in preds if not kinds or d["kind"] in kinds]


def rates(t):
    p = t.get("parts", 0)
    b = t.get("ada_boxes", 0)
    return {"precision": t.get("named_right", 0) / b if b else None,"named_right": t.get("named_right", 0) / p if p else None,
            "found": t.get("found", 0) / p if p else None,
            "invented_per_frame": t.get("invented", 0) / t["frames"] if t.get("frames") else None}


def yolo_labels(image_path, mapper, w, h):
    lab = os.path.splitext(image_path.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep))[0] + ".txt"
    parts = []
    if not os.path.exists(lab):
        return parts
    with open(lab, encoding="utf-8") as fh:
        for line in fh:
            f = line.split()
            if len(f) < 5:
                continue
            c, cx, cy, bw, bh = int(f[0]), *map(float, f[1:5])
            kind = mapper.kind_of_index(c) or "ignore"
            parts.append({"kind": kind, "box": [(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h]})
    return parts


def is_bench_frame(parts):
    """D57 interim rule: a frame shows bench work if its answer key has a breadboard in it."""
    return any(p.get("kind") == "breadboard" for p in parts)


def kinds_labels(image_path, kinds, w, h):
    """YOLO label file in our kind numbers -> key parts; `hidden` becomes an `ignore` box."""
    lab = os.path.splitext(image_path.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep))[0] + ".txt"
    parts = []
    if os.path.exists(lab):
        with open(lab, encoding="utf-8") as fh:
            for line in fh:
                f = line.split()
                if len(f) < 5:
                    continue
                c, cx, cy, bw, bh = int(f[0]), *map(float, f[1:5])
                kind = kinds[c] if kinds[c] != "hidden" else "ignore"
                parts.append({"kind": kind, "box": [(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h]})
    return parts


def clip_of(path):
    """Bench test frame name -> clip: b02_hastings_irbeam_014.00.jpg -> b02_hastings_irbeam."""
    return os.path.basename(path).rsplit("_", 1)[0]


def checked_images(folder):
    """Pictures of a Commons split that passed review (checked.txt), as image paths."""
    with open(os.path.join(folder, "checked.txt"), encoding="utf-8") as fh:
        names = fh.read().split()
    return [os.path.join(folder, "images", n) for n in sorted(names)]


def draw(image_path, key_parts, preds, out_path):
    import cv2
    img = cv2.imread(image_path)
    if img is None:
        return
    for p in key_parts:
        x, y, w, h = map(int, p["box"])
        col = (0, 0, 255) if p["kind"] == "ignore" else (0, 200, 0)
        cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
    for d in preds:
        x, y, w, h = map(int, d["box"])
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 120, 0), 2)
        cv2.putText(img, f"{d['kind']} {d['conf']:.2f}", (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 120, 0), 1)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", help="our own trained weights under runs/ (D21)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tag", default="", help="added to the output name, e.g. conf005")
    ap.add_argument("--keys", default="data/answer_keys")
    ap.add_argument("--split_test", default="data/split/test.txt")
    ap.add_argument("--videos", default="experiments/part2_test_set/videos.csv")
    ap.add_argument("--draw", type=int, default=4, help="frames drawn per source")
    ap.add_argument("--min-px", type=int, default=0, help="P-30 envelope: ignore key parts smaller than this (short side, px)")
    ap.add_argument("--kinds", default="", help="P-30 envelope: comma list of kinds to score; others ignored")
    ap.add_argument("--tiles", type=int, default=1, help="n x n overlapping tiles plus the whole frame (P-27)")
    ap.add_argument("--crop-bars", action="store_true", help="detect only inside black bars (P-25, ada/bars.py)")
    ap.add_argument("--bench-frames", action="store_true",
                    help="D57 interim: score only key frames that contain a breadboard (bench work)")
    ap.add_argument("--commons-test", default="", help="locked Commons test folder (D55); milestones only")
    ap.add_argument("--bench-test", default="", help="locked bench test folder (D57, K-30); milestones only")
    args = ap.parse_args()
    if not os.path.abspath(args.weights).startswith(os.path.abspath("runs") + os.sep):
        raise SystemExit("D21: only our own weights from runs/ are loaded.")

    import cv2
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # never pip-install on its own (D21)
    from ultralytics import YOLO
    from ada.label_mapper import CATALOG, LabelMapper

    model, mapper = YOLO(args.weights), LabelMapper()
    kinds_mapper = LabelMapper(os.path.join(CATALOG, "kinds_model.json"))
    names = getattr(model, "names", None) or {i: n for i, n in enumerate(mapper.classes)}

    def pred_kind(c):
        """Model class -> our kind, whether the model was trained on ElectroCom61 classes or on kinds (D44)."""
        name = names[int(c)]
        if name in mapper._to_kind:
            return mapper.kind(name)
        if name in kinds_mapper._to_kind:
            return kinds_mapper.kind(name)
        raise SystemExit(f"model class {name!r} is in neither mapping")

    from ada.bars import content_box

    from ada.tiles import merge as merge_dets, tile_grid, touches_inner_edge

    def predict(path):
        im = cv2.imread(path)
        ox, oy = 0, 0
        if args.crop_bars:
            x0, y0, x1, y1 = content_box(im)
            im, ox, oy = im[y0:y1, x0:x1], x0, y0
        h, w = im.shape[:2]
        tiles = tile_grid(w, h, args.tiles)
        if args.tiles > 1:
            tiles = [(0, 0, w, h)] + tiles
        results = model.predict([im[t[1]:t[3], t[0]:t[2]] for t in tiles], conf=args.conf, imgsz=args.imgsz, verbose=False)
        dets = []
        for i, (t, r) in enumerate(zip(tiles, results)):
            for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                kind = pred_kind(c)
                box = (x1 + t[0], y1 + t[1], x2 + t[0], y2 + t[1])
                if kind is None or (i > 0 and touches_inner_edge(box, t, w, h)):
                    continue
                dets.append((kind, box, s))
        if args.tiles > 1:
            dets = merge_dets(dets)
        return [{"kind": k, "box": [b[0] + ox, b[1] + oy, b[2] - b[0], b[3] - b[1]], "conf": s} for k, b, s in dets]

    kinds = set(k.strip() for k in args.kinds.split(",") if k.strip()) or None
    types = {r["id"]: r["type"] for r in csv.DictReader(open(args.videos, encoding="utf-8"))}
    results = {"weights": args.weights, "conf": args.conf, "imgsz": args.imgsz, "crop_bars": args.crop_bars, "tiles": args.tiles, "min_px": args.min_px, "kinds": sorted(kinds) if kinds else None, "sources": {}, "by_type": {}, "videos_all": {}}

    for key_path in key_files(args.keys):
        key = json.load(open(key_path, encoding="utf-8"))
        vid = key["video"]
        total, drawn = {}, 0
        for f in key["frames"]:
            if f.get("parts") is None or f.get("draft") or not f.get("image"):
                continue
            if args.bench_frames and not is_bench_frame(f["parts"]):
                continue
            parts_e, preds = envelope(f["parts"], predict(f["image"]), args.min_px, kinds)
            im = cv2.imread(f["image"])
            area = im.shape[0] * im.shape[1] if im is not None else None
            add(total, score_frame(parts_e, preds, area))
            if drawn < args.draw and f["parts"]:
                draw(f["image"], parts_e, preds, os.path.join("data/score_vis" + (f"_{args.tag}" if args.tag else ""), vid, f"{f['t']:08.2f}.jpg"))
                drawn += 1
        results["sources"][vid] = total
        add_into = results["by_type"].setdefault(types.get(vid, "?"), {})
        for t in (add_into, results["videos_all"]):
            merge(t, total)

    ec, drawn = {}, 0
    for path in [l.strip() for l in open(args.split_test, encoding="utf-8") if l.strip()]:
        img = cv2.imread(path)
        if img is None:
            continue
        h, w = img.shape[:2]
        parts = yolo_labels(path, mapper, w, h)
        parts, preds = envelope(parts, predict(path), args.min_px, kinds)
        add(ec, score_frame(parts, preds, h * w))
        if drawn < args.draw:
            draw(path, parts, preds, os.path.join("data/score_vis" + (f"_{args.tag}" if args.tag else ""), "electrocom61_test", os.path.basename(path)))
            drawn += 1
    results["electrocom61_test"] = ec

    kind_names = json.load(open(os.path.join(CATALOG, "kinds_model.json"), encoding="utf-8"))["classes"]

    def score_folder(folder, vis_name, per_clip=None, per_frame=None):
        """A checked folder (images/, labels/ in our kind numbers, checked.txt): Commons test or bench test."""
        total, drawn = {}, 0
        for path in checked_images(folder):
            img = cv2.imread(path)
            if img is None:
                continue
            h, w = img.shape[:2]
            parts, preds = envelope(kinds_labels(path, kind_names, w, h), predict(path), args.min_px, kinds)
            fr = score_frame(parts, preds, h * w)
            add(total, fr)
            if per_frame is not None:
                per_frame[os.path.basename(path)] = {k: fr[k] for k in ("parts", "found", "named_right", "invented", "ada_boxes")}
            if per_clip is not None:
                add(per_clip.setdefault(clip_of(path), {}), fr)
            if drawn < args.draw:
                draw(path, parts, preds, os.path.join("data/score_vis" + (f"_{args.tag}" if args.tag else ""), vis_name, os.path.basename(path)))
                drawn += 1
        return total

    cm = {}
    if args.commons_test:
        cm = score_folder(args.commons_test, "commons_test")
        results["commons_test"] = cm
    bt, bt_clips, bt_frames = {}, {}, {}
    if args.bench_test:
        bt = score_folder(args.bench_test, "bench_test", bt_clips, bt_frames)
        results["bench_test"] = bt
        results["bench_test_clips"] = bt_clips
        results["bench_test_frames"] = bt_frames   # counts per frame, so two models can be compared frame by frame

    run = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(args.weights))))
    tag = f"_{args.tag}" if args.tag else ""
    out = os.path.join("experiments/part3_detector", f"scores_{run}{tag}.json")
    vis = os.path.join("data/score_vis" + tag)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)

    def line(name, t):
        r = rates(t)
        inv = "n/a" if r["invented_per_frame"] is None else f"{r['invented_per_frame']:.2f}"
        if r["named_right"] is None:
            return f"{name:24} {t.get('frames', 0):>4} frames   no key parts   invented/frame {inv}"
        prec = "n/a" if r["precision"] is None else f"{r['precision']:6.1%}"
        return (f"{name:24} {t.get('frames', 0):>4} frames {t['parts']:>5} parts   named right {r['named_right']:6.1%}"
                f"   found {r['found']:6.1%}   invented/frame {inv}   precision {prec}")

    print(line("ElectroCom61 test (ours)", ec))
    print(line("All 9 videos" + (" (bench frames only, D57)" if args.bench_frames else ""), results["videos_all"]))
    if args.commons_test:
        print(line("Commons test (locked)", cm))
    if args.bench_test:
        print(line("Bench test v1 (locked, D57)", bt))
        for clip, t in sorted(bt_clips.items()):
            print(line(f"  {clip}", t))
    for tname, t in sorted(results["by_type"].items()):
        print(line(f"  type: {tname}", t))
    for vid, t in sorted(results["sources"].items()):
        print(line(f"  {vid}", t))
    print("\nPer kind, all videos (parts, named right):")
    for kind, c in sorted(results["videos_all"].get("per_kind", {}).items(), key=lambda kv: -kv[1].get("parts", 0)):
        if c.get("parts"):
            print(f"  {kind:14} {c['parts']:>4}   {c['named_right'] / c['parts']:6.1%}   invented {c.get('invented', 0)}")
    print("\nMost common wrong names, all videos:")
    for k, v in sorted(results["videos_all"].get("confusions", {}).items(), key=lambda kv: -kv[1])[:8]:
        print(f"  {k:30} {v}")
    va = results["videos_all"]
    mv, me = median(va.get("sizes", [])), median(ec.get("sizes", []))
    print("\nP-12, part size (box area as share of the picture):")
    print(f"  median: ElectroCom61 {me:.3%}, videos {mv:.3%}" + (f"  -> ElectroCom61 parts {me / mv:.1f}x larger" if mv else ""))
    print(f"  {'size':8} {'ElectroCom61 parts':>20} {'named right':>12} {'video parts':>12} {'named right':>12}")
    for _, name in SIZE_BUCKETS:
        e, v = ec.get("per_size", {}).get(name, {}), va.get("per_size", {}).get(name, {})
        er = f"{e['named_right'] / e['parts']:.1%}" if e.get("parts") else "-"
        vr = f"{v['named_right'] / v['parts']:.1%}" if v.get("parts") else "-"
        print(f"  {name:8} {e.get('parts', 0):>20} {er:>12} {v.get('parts', 0):>12} {vr:>12}")
    a, b = rates(ec)["named_right"], rates(results["videos_all"])["named_right"]
    if a is not None and b is not None:
        gap = (a - b) * 100
        print(f"\nP-01: ElectroCom61 {a:.1%} vs videos {b:.1%}: gap {gap:.1f} points "
              f"-> {'HELD' if gap >= 15 else 'MISSED'} (pass rule: >= 15)")
    print(f"Saved {out}; drawn frames in {vis}/")


if __name__ == "__main__":
    main()
