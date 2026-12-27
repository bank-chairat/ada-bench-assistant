"""Pack unchecked review pictures into 3x3 sheets to save credits. Each tile keeps its grid labels in the
picture's OWN pixels, so fixes are written in original coordinates and applied with prelabel.py fix as usual.

    python -I tools/review_sheets.py data/commons/train data/commons/sheets_review
"""
import glob, os, sys
import cv2, numpy as np

def main():
    s, out = sys.argv[1], sys.argv[2]
    done = set(open(os.path.join(s, "checked.txt")).read().split()) if os.path.exists(os.path.join(s, "checked.txt")) else set()
    pics = [p for p in sorted(glob.glob(os.path.join(s, "review", "*.jpg"))) if os.path.basename(p) not in done]
    os.makedirs(out, exist_ok=True)
    T = 520
    for k in range(0, len(pics), 9):
        tiles = []
        for p in pics[k:k + 9]:
            im = cv2.imread(p); h, w = im.shape[:2]; f = T / max(h, w)
            im = cv2.resize(im, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
            t = np.full((T, T, 3), 255, np.uint8); t[:im.shape[0], :im.shape[1]] = im
            tiles.append(t)
        while len(tiles) % 3: tiles.append(np.full((T, T, 3), 255, np.uint8))
        sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
        cv2.imwrite(os.path.join(out, f"rs_{k // 9:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(pics)} unchecked pictures -> {(len(pics) + 8) // 9} sheets in {out}")

main()
