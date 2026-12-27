"""Download openly licensed items from archive.org and make one small zip of pictures (K-49, K-51).

    python -I tools/fetch_items.py train_3 data/train_3_download          (or: bench_v2 data/bench_v2_download)

The lists are below. Every download is checked against the site's own SHA-1. Nothing from a download is ever run. From a video: evenly spaced
frames, no choice by hand. From a photo item: at most PHOTOS pictures, evenly spaced. Starting it again goes on where it stopped.
"""
from __future__ import annotations

import hashlib
import json
import os
import ssl
import sys
import urllib.parse
import urllib.request
import zipfile

LISTS = {
    # the locked test; never train on these. "train/" holds the lesson photos of P-64
    "bench_v2": {"test": [("v01", "VID20171111210024"), ("v02", "JoyeuxArduinersaire"),
                          ("v03", "Sofianaudry-ArduinoAudioRecorderMachineEnregistrerArduino645"), ("v04", "serial-buttons-test"),
                          ("v05", "youtube-eQiinJtQ9jk"),
                          ("v06", "how-to-apply-ohms-law-to-series-and-parallel-circuits-another-teaching-moment-digi-key-electronics"),
                          ("v07", "The_Ben_Heck_Show_61"), ("v08", "mlt-5020"), ("v09", "RobotCoffeeMaker"), ("v10", "AssemblyLinesPodcast12")],
                 "train": [("arduino_uno", "arduino_uno")]},
    # training only: soldered boards, resistors, transistors, switches (K-51)
    "train_3": {"train": [("lippens1", "proto-3-pwm-12-10solar-1"), ("lippens2", "photo-20612"),
                          ("maliet1", "tektronix-oscilloscope-7854-a-25-card-digitizer-components-side"),
                          ("maliet2", "tektronix-oscilloscope-model-454-vertical-preamplifier"),
                          ("maliet3", "hp-3330-b-automatic-synthetiser-0-13-mhz-gold-plated-board-component-side-mixer-"),
                          ("maliet4", "tektronix-oscilloscope-2230-top-view"), ("hp", "background_20140511"),
                          ("emf1", "emfcamp_photo_7830537878"), ("ryo", "raspipipico"), ("lambert", "DiySquareWaveOscillatorAndLowPassFilter"),
                          ("systm81", "Systm_81"), ("ose", "CebPressControllerBox-LedSoldering"), ("raspython", "Raspython"),
                          ("wendy", "UvLedAsASensorHookedUpToAMultimeter"), ("hsgr", "Hackerspace.gr-Sigrok-Victor70cMultimeter"),
                          ("donut", "GameboyColorTeardownTechTeardown"), ("sica", "robotconarduinocomefareunbracciorobotico"),
                          ("diy18", "DIY_Tryin_18"), ("heck119", "The_Ben_Heck_Show_119"), ("heck93", "The_Ben_Heck_Show_93")]},
}
ALL_PHOTOS = {"arduino_uno"}                # a photo item although it also holds videos
VIDEO = (".mp4", ".m4v", ".mov", ".avi", ".webm", ".ogv", ".mpg", ".mpeg", ".wmv", ".flv", ".mkv", ".3gp")
HEAD = {"User-Agent": "ada-bench-assistant (student project; github.com/bank-chairat/ada-bench-assistant)"}
FRAMES, SIDE, PHOTOS = 20, 1920, 60


def certificates():
    """Python on a Mac often has no certificate list of its own; certifi comes with our installed packages."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HEAD), timeout=60, context=certificates())


def files(item):
    with get(f"https://archive.org/metadata/{item}/files") as r:
        return json.load(r)["result"]


def longest_video(rows):
    """The longest original video of an item (the largest file if no length is given)."""
    v = [r for r in rows if r.get("source") == "original" and r["name"].lower().endswith(VIDEO)]
    return max(v, key=lambda r: (float(r["length"]) if r.get("length", "").replace(".", "", 1).isdigit() else 0.0,
                                 int(r.get("size", 0))), default=None)


def photos(rows):
    return [r for r in rows if r.get("source") == "original" and r["name"].lower().endswith((".jpg", ".jpeg", ".png"))
            and not r["name"].startswith("__")]


def sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def download(item, row, path):
    if os.path.exists(path) and sha1(path) == row["sha1"]:
        return
    part = path + ".part"
    with get(f"https://archive.org/download/{item}/{urllib.parse.quote(row['name'])}") as r, open(part, "wb") as f:
        while b := r.read(1 << 20):
            f.write(b)
    if sha1(part) != row["sha1"]:
        raise OSError("the file does not match the site's checksum")
    os.replace(part, path)


def shrink(img):
    import cv2
    f = SIDE / max(img.shape[:2])
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else img


def save(img, path):
    import cv2
    cv2.imwrite(path, shrink(img), [cv2.IMWRITE_JPEG_QUALITY, 92])


def frames(video, out, name):
    """FRAMES pictures at the middle of FRAMES equal parts of the video. Reads straight through: seeking failed on b05 (K-30)."""
    import cv2
    cap, n = cv2.VideoCapture(video), 0
    while cap.grab():
        n += 1
    cap.release()
    want = sorted({int((i + 0.5) * n / FRAMES) for i in range(FRAMES)}) if n else []
    cap, i, saved = cv2.VideoCapture(video), 0, 0
    while want and cap.grab():
        if i == want[0]:
            ok, img = cap.retrieve()
            if ok:
                save(img, os.path.join(out, f"{name}_{i:06d}.jpg"))
                saved += 1
            want.pop(0)
        i += 1
    cap.release()
    return saved


def one_item(name, item, folder, out):
    """Pictures of one item into `out`. Returns a line for the log."""
    import cv2
    rows, down = files(item), os.path.join(folder, "downloads")
    row = None if item in ALL_PHOTOS else longest_video(rows)
    if row is not None:
        print(f"{name}: video, {int(row.get('size', 0)) / 1e6:.0f} MB ...", flush=True)
        path = os.path.join(down, name + os.path.splitext(row["name"])[1].lower())
        download(item, row, path)
        return {"file": row["name"], "sha1": row["sha1"], "pictures": frames(path, out, name)}
    pics = photos(rows)
    if len(pics) > PHOTOS:
        pics = [pics[round(i * (len(pics) - 1) / (PHOTOS - 1))] for i in range(PHOTOS)]
    if not pics:
        raise OSError("no original video or photo in this item")
    print(f"{name}: {len(pics)} photos ...", flush=True)
    n = 0
    for i, row in enumerate(pics):
        path = os.path.join(down, f"{name}_{i:03d}{os.path.splitext(row['name'])[1].lower()}")
        download(item, row, path)
        img = cv2.imread(path)
        if img is not None:
            save(img, os.path.join(out, f"{name}__{i:03d}.jpg"))
            n += 1
    return {"files": [r["name"] for r in pics], "pictures": n}


def main(which, folder):
    dirs = {k: os.path.join(folder, "pictures", k) for k in LISTS[which]}
    for d in (os.path.join(folder, "downloads"), *dirs.values()):
        os.makedirs(d, exist_ok=True)
    log = []
    for kind, items in LISTS[which].items():
        for name, item in items:
            try:
                log.append({"name": name, "item": item, **one_item(name, item, folder, dirs[kind])})
                print(f"    {log[-1]['pictures']} pictures", flush=True)
            except Exception as e:
                log.append({"name": name, "item": item, "error": str(e)})
                print(f"    {name} skipped: {e}", flush=True)
    with open(os.path.join(folder, "log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1)
    out = os.path.join(os.path.expanduser("~/Downloads"), f"{which}_pictures.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        z.write(os.path.join(folder, "log.json"), "log.json")
        for k, d in dirs.items():
            for f in sorted(os.listdir(d)):
                z.write(os.path.join(d, f), f"{k}/{f}")
    print(f"\nDone. Attach this file in the chat: {out} ({os.path.getsize(out) / 1e6:.0f} MB)")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in LISTS:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
