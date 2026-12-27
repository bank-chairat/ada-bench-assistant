"""Pack the corrected Commons labels (K-45) as a small text that fits in a notebook cell.

    python -m tools.pack_label_fixes OLD_ROOT experiments/label_fixes_2026-12-24/labels.json OUT.txt

OLD_ROOT holds commons/, commons2/, commons3/, each with data/<round>/train/labels as trained so far. Per changed
picture: round and name, number of old lines (checked before anything is written), old lines to drop, boxes to add.
Coordinates are rounded to 1/2047 of the picture. Every line of the text carries its own checksum.
"""
import base64
import json
import os
import sys
import zlib

N = 2047


def corners(b):
    c, x, y, w, h = b
    return (int(c), *(min(N, max(0, round(v * N))) for v in (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))


def diff(old, new):
    o, n = [corners(b) for b in old], [corners(b) for b in new]
    drop = [i for i, b in enumerate(o) if b not in n]
    return drop, [b for b in n if b not in o]


def pack(items):
    bits = ""
    names = []
    for key, count, drop, add in items:
        names.append(key)
        bits += f"{count:08b}{len(drop):08b}{len(add):08b}" + "".join(f"{i:08b}" for i in drop)
        bits += "".join(f"{b[0]:05b}" + "".join(f"{v:011b}" for v in b[1:]) for b in add)
    bits += "0" * (-len(bits) % 8)
    body = int(bits, 2).to_bytes(len(bits) // 8, "big")
    head = " ".join(names).encode()
    text = base64.b64encode(zlib.compress(len(head).to_bytes(2, "big") + head + body, 9)).decode()
    rows = [text[i:i + 72] for i in range(0, len(text), 72)]
    return "\n".join(f"{r} {zlib.crc32(r.encode()) & 0xffff:04x}" for r in rows) + "\n"


def unpack(text):
    rows = [ln.split() for ln in text.split("\n") if ln.strip()]
    bad = [i + 1 for i, (r, c) in enumerate(rows) if f"{zlib.crc32(r.encode()) & 0xffff:04x}" != c]
    if bad:
        raise SystemExit(f"damaged lines: {bad}")
    raw = zlib.decompress(base64.b64decode("".join(r for r, _ in rows)))
    k = int.from_bytes(raw[:2], "big")
    bits, p, out = "".join(f"{b:08b}" for b in raw[2 + k:]), 0, []

    def take(n):
        nonlocal p
        p += n
        return int(bits[p - n:p], 2)
    for key in raw[2:2 + k].decode().split():
        count, nd, na = take(8), take(8), take(8)
        drop = [take(8) for _ in range(nd)]
        out.append((key, count, drop, [(take(5), take(11), take(11), take(11), take(11)) for _ in range(na)]))
    return out


def read(path):
    return [[int(f[0]), *map(float, f[1:5])] for f in (ln.split() for ln in open(path, encoding="utf-8")) if f]


def main():
    root, src, dst = sys.argv[1:4]
    items = []
    for key, new in json.load(open(src, encoding="utf-8")).items():
        rnd, pic = key.split("/")
        old = read(f"{root}/{rnd}/data/{rnd}/train/labels/{os.path.splitext(pic)[0]}.txt")
        drop, add = diff(old, new)
        if drop or add:
            items.append((key.replace(".jpg", ""), len(old), drop, add))
    text = pack(items)
    assert unpack(text) == items
    open(dst, "w", encoding="utf-8").write(text)
    print(len(items), "pictures,", sum(len(i[2]) for i in items), "dropped,", sum(len(i[3]) for i in items), "added,", len(text), "characters")


if __name__ == "__main__":
    main()
