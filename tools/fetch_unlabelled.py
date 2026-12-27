"""Fetch the pictures of earlier rounds that were never labelled, at a standard thumbnail size, slowly (K-46).

    python -m tools.fetch_unlabelled RECORDS LABELLED OUT

RECORDS/<round>/{split,candidates}.csv, LABELLED/<round>/data/<round>/train/checked.txt. Only the train split, no video
frames, no author of the Commons test split or of the bench test. One picture at a time, 1280 px wide at most, a pause
between pictures, and it waits as long as the site asks. Stops after three failures in a row instead of pressing on.
"""
import csv
import json
import os
import sys
import time
import urllib.error

from tools.commons_search import blocked, get, read, skip_lists

ROUNDS = ("commons", "commons2", "commons3")


def wanted(records, labelled):
    test = {r["author"] for c in ROUNDS for r in csv.DictReader(open(f"{records}/{c}/split.csv", encoding="utf-8")) if r["split"] == "test"}
    out, seen = [], set()
    for c in ROUNDS:
        done = set(open(f"{labelled}/{c}/data/{c}/train/checked.txt", encoding="utf-8").read().split())
        cand = {r["page"]: r for r in csv.DictReader(open(f"{records}/{c}/candidates.csv", encoding="utf-8"))}
        for r in csv.DictReader(open(f"{records}/{c}/split.csv", encoding="utf-8")):
            k = cand.get(r["source"])
            if r["split"] != "train" or r["picture"] in done or r["author"] in test or not k or not k["mime"].startswith("image/"):
                continue
            if k["title"] not in seen:
                seen.add(k["title"])
                out.append({"id": f"{c}_{r['picture'][:-4]}", "title": k["title"], "author": r["author"], "license": r["license"], "source": r["source"]})
    return out


def main():
    records, labelled, dst = sys.argv[1:4]
    os.makedirs(dst, exist_ok=True)
    creators = skip_lists([])[1]
    rows = [r for r in wanted(records, labelled) if not blocked(r["author"], creators)]
    print(len(rows), "pictures wanted", flush=True)
    urls = {}
    for i in range(0, len(rows), 50):
        d = get({"action": "query", "prop": "imageinfo", "iiprop": "url|size", "iiurlwidth": "1280", "titles": "|".join(r["title"] for r in rows[i:i + 50])}, pause=5)
        for p in d["query"]["pages"]:
            if p.get("imageinfo"):
                ii = p["imageinfo"][0]
                urls[p["title"]] = ii["thumburl"].split("?")[0].replace("thumb.wikimedia.org/", "upload.wikimedia.org/", 1) if ii["width"] > 1280 else ii["url"]
    json.dump(rows, open(f"{dst}/sources.json", "w", encoding="utf-8"), indent=1)
    bad = 0
    for r in rows:
        u, f = urls.get(r["title"]), f"{dst}/{r['id']}.jpg"
        if not u or os.path.exists(f):
            continue
        try:
            data = read(u, tries=3)
            bad = 0
            open(f, "wb").write(data)
            print(r["id"], len(data), flush=True)
        except urllib.error.HTTPError as e:
            bad += 1
            print("ERR", r["id"], e.code, e.headers.get("Retry-After"), str(e.reason)[:80], flush=True)
            if bad == 3:
                print("three failures in a row, stopping", flush=True)
                return
        time.sleep(30)
    print("done", flush=True)


if __name__ == "__main__":
    main()
