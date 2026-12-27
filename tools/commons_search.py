"""Find freely licensed photos and videos of real electronics on Wikimedia Commons, via its public API (B, K-26).

Uses only the Python standard library. Polite: one request at a time, a pause between requests, and a
User-Agent naming the project, as the Wikimedia API rules ask. Commons only hosts free licenses (no NC, no ND),
and each file's license and author are recorded next to it.

1) Search, and save small thumbnails plus numbered contact sheets for picking:
    python -I tools/commons_search.py search data/commons --query "breadboard" --query "arduino breadboard" \
        --category "Breadboards" --category "Arduino (hardware)" --max 300
   Writes data/commons/candidates.csv, data/commons/thumbs/NNNN.jpg, data/commons/sheets/sheet_XX.jpg

   For a second round use a NEW folder (numbers restart at 0) and skip what earlier rounds and the tests hold:
    python -I tools/commons_search.py search data/commons2 --skip data/commons/candidates.csv --query "breadboard circuit"
   Titles in every --skip CSV are left out. Creators of the locked bench test (experiments/bench_test_v1/sources.csv)
   are always left out, so the bench test stays free of training creators (K-30).

2) Download full files for the numbers you picked:
    python -I tools/commons_search.py fetch data/commons --pick 3,7,12-20
   Writes data/commons/files/NNNN.<ext> and NNNN.json (title, license, author, page link).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://commons.wikimedia.org/w/api.php"
UA = "AdaBenchBot/0.2 (student research project; https://github.com/bank-chairat/ada-bench-assistant) Python-urllib/3"
KEEP_MIME = ("image/jpeg", "image/png", "video/webm", "video/ogg")
BENCH_SOURCES = "experiments/bench_test_v1/sources.csv"
FIELDS = ["n", "title", "mime", "width", "height", "size", "license", "artist", "page", "url", "thumb"]


def read(url, timeout=60, tries=6):
    """Open a page; when the site says "too many requests" (429) or is busy (503), wait as long as it asks and longer."""
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"}), timeout=timeout) as r:
                data = r.read()
                return gzip.decompress(data) if r.headers.get("Content-Encoding") == "gzip" else data
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or i == tries - 1:
                raise
            asked = e.headers.get("Retry-After", "")
            time.sleep(max(10 * (i + 1), int(asked) + 2 if asked.isdigit() else 0))


def get(params, pause=1.0):
    q = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
    for i in range(8):
        data = json.loads(read(f"{API}?{q}"))
        if "error" not in data:
            break
        if "busy" not in data["error"].get("code", "") and "limit" not in data["error"].get("code", ""):
            raise RuntimeError(f"Commons says: {data['error'].get('info')}")
        time.sleep(15 * (i + 1))    # "search is too busy" comes as a normal answer; it is not "no results"
    else:
        raise RuntimeError("Commons search stayed too busy")
    time.sleep(pause)
    return data


def clean(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html or "")).strip()


def pages(gen_params, limit):
    params = {"action": "query", "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata",
              "iiurlwidth": "400", **gen_params}
    got = 0
    while got < limit:
        data = get(params)
        for p in data.get("query", {}).get("pages", []):
            ii = (p.get("imageinfo") or [{}])[0]
            if ii:
                got += 1
                yield p["title"], ii
        if "continue" not in data:
            break
        params.update(data["continue"])


def skip_lists(skip_files, bench=BENCH_SOURCES):
    """Titles from earlier rounds' candidates.csv files, and lower-case creator names of the bench test."""
    titles, creators = set(), set()
    for path in skip_files:
        with open(path, encoding="utf-8") as fh:
            titles |= {r["title"] for r in csv.DictReader(fh) if r.get("title")}
    if os.path.exists(bench):
        with open(bench, encoding="utf-8") as fh:
            creators = {r["creator"].strip().lower() for r in csv.DictReader(fh) if r.get("creator")}
    return titles, creators


def blocked(artist, creators):
    a = artist.lower()
    return any(c and c in a for c in creators)


def search(args):
    seen, rows = set(), []
    skip_titles, creators = skip_lists(args.skip)
    if os.path.exists(os.path.join(args.out, "candidates.csv")):
        raise SystemExit(f"{args.out}/candidates.csv exists; use a new folder for a new round (numbers restart at 0).")
    gens = [{"generator": "search", "gsrsearch": q, "gsrnamespace": "6", "gsrlimit": "50"} for q in args.query]
    gens += [{"generator": "categorymembers", "gcmtitle": "Category:" + c, "gcmtype": "file", "gcmlimit": "50"}
             for c in args.category]
    for g in gens:
        for title, ii in pages(g, args.max):
            md = ii.get("extmetadata", {})
            lic = clean(md.get("LicenseShortName", {}).get("value", ""))
            if title in skip_titles or blocked(clean(md.get("Artist", {}).get("value", "")), creators):
                continue
            if title in seen or ii.get("mime") not in KEEP_MIME or ii.get("width", 0) < args.min_width:
                continue
            if "nd" in lic.lower().replace("-", " ").split() or not lic:
                continue
            seen.add(title)
            rows.append({"n": len(rows), "title": title, "mime": ii["mime"], "width": ii.get("width"),
                         "height": ii.get("height"), "size": ii.get("size"), "license": lic,
                         "artist": clean(md.get("Artist", {}).get("value", ""))[:120],
                         "page": ii.get("descriptionurl", ""), "url": ii.get("url", ""), "thumb": ii.get("thumburl", "")})
            if len(rows) >= args.max:
                break
        if len(rows) >= args.max:
            break
    os.makedirs(os.path.join(args.out, "thumbs"), exist_ok=True)
    with open(os.path.join(args.out, "candidates.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} candidates; fetching thumbnails")
    for r in rows:
        dst = os.path.join(args.out, "thumbs", f"{r['n']:04d}.jpg")
        if r["thumb"] and not os.path.exists(dst):
            try:
                data = read(r["thumb"])
                with open(dst, "wb") as fh:
                    fh.write(data)
            except Exception as e:  # keep going; the sheet shows a gap
                print(f"  thumb {r['n']}: {e}")
            time.sleep(0.5)
    make_sheets(args.out, rows)


def make_sheets(out, rows, per=24):
    import cv2
    import numpy as np
    os.makedirs(os.path.join(out, "sheets"), exist_ok=True)
    for s in range(0, len(rows), per):
        tiles = []
        for r in rows[s:s + per]:
            im = cv2.imread(os.path.join(out, "thumbs", f"{r['n']:04d}.jpg"))
            tile = np.full((300, 400, 3), 255, np.uint8)
            if im is not None:
                h, w = im.shape[:2]
                f = min(400 / w, 270 / h)
                im = cv2.resize(im, (int(w * f), int(h * f)))
                tile[:im.shape[0], :im.shape[1]] = im
            kind = "VIDEO" if r["mime"].startswith("video") else ""
            cv2.putText(tile, f"#{r['n']} {kind} {r['license'][:18]}", (4, 292), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
            tiles.append(tile)
        while len(tiles) % 6:
            tiles.append(np.full((300, 400, 3), 255, np.uint8))
        sheet = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
        cv2.imwrite(os.path.join(out, "sheets", f"sheet_{s // per:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f"sheets in {os.path.join(out, 'sheets')}")


def parse_pick(text):
    out = set()
    for part in text.split(","):
        a, _, b = part.strip().partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def fetch(args):
    with open(os.path.join(args.out, "candidates.csv"), encoding="utf-8") as fh:
        rows = {int(r["n"]): r for r in csv.DictReader(fh)}
    os.makedirs(os.path.join(args.out, "files"), exist_ok=True)
    for n in sorted(parse_pick(args.pick)):
        r = rows[n]
        ext = os.path.splitext(urllib.parse.urlparse(r["url"]).path)[1].lower()
        dst = os.path.join(args.out, "files", f"{n:04d}{ext}")
        if not os.path.exists(dst):
            data = read(r["url"], timeout=300)
            with open(dst, "wb") as fh:
                fh.write(data)
            time.sleep(1.0)
        with open(os.path.join(args.out, "files", f"{n:04d}.json"), "w", encoding="utf-8") as fh:
            json.dump({k: r[k] for k in ("title", "license", "artist", "page", "url")}, fh, indent=1)
        print(f"#{n} {r['title'][:60]}  {r['license']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["search", "fetch"])
    ap.add_argument("out")
    ap.add_argument("--query", action="append", default=[])
    ap.add_argument("--category", action="append", default=[])
    ap.add_argument("--max", type=int, default=300)
    ap.add_argument("--min-width", type=int, default=640)
    ap.add_argument("--pick", default="")
    ap.add_argument("--skip", action="append", default=[], help="candidates.csv of an earlier round (titles to skip)")
    args = ap.parse_args()
    search(args) if args.cmd == "search" else fetch(args)


if __name__ == "__main__":
    main()
