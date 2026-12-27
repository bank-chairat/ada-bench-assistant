"""Make "nothing here" training pictures: screens full of text, with no parts (K-21, P-24).

Ada sees resistors in highlighted code and breadboards in web pages. These pictures (code editors, web pages,
datasheet pages) go into training with EMPTY label files, which teaches the detector "this is not a part".
All text is generated here, so there is no licence question.

    python -m tools.make_screens data/screens --n 300 --seed 0

Writes <out>/images/screen_XXXX.png and <out>/labels/screen_XXXX.txt (empty). Fonts: any TrueType fonts found
in the usual places on macOS or Linux; the list used is printed.
"""
from __future__ import annotations

import argparse
import glob
import os
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

SIZES = [(640, 360), (854, 480), (1024, 768), (1280, 720)]
FONT_GLOBS = ["/System/Library/Fonts/*.ttc", "/System/Library/Fonts/*.ttf", "/Library/Fonts/*.ttf",
              "/usr/share/fonts/truetype/*/*.ttf"]
CODE = """const int buttonPin = 2;     // the number of the pushbutton pin
const int ledPin =  13;      // the number of the LED pin
int buttonState = 0;         // variable for reading the pushbutton status
void setup() {
  // initialize the LED pin as an output:
  pinMode(ledPin, OUTPUT);
  pinMode(buttonPin, INPUT);
  Serial.begin(9600);
}
void loop() {
  buttonState = digitalRead(buttonPin);
  // check if the pushbutton is pressed. If it is, the buttonState is HIGH:
  if (buttonState == HIGH) {
    digitalWrite(ledPin, HIGH);
  } else {
    digitalWrite(ledPin, LOW);
  }
  int sensorValue = analogRead(A0);
  float voltage = sensorValue * (5.0 / 1023.0);
  Serial.println(voltage);
  delay(100);        // delay in between reads for stability
}
for (int i = 0; i < 8; i++) { shiftOut(dataPin, clockPin, MSBFIRST, leds[i]); }
#include <Wire.h>
#define LED_COUNT 60
analogWrite(ledPin, brightness);
brightness = brightness + fadeAmount;
if (brightness <= 0 || brightness >= 255) { fadeAmount = -fadeAmount; }""".splitlines()
KEYWORDS = ["const", "int", "void", "if", "else", "for", "float", "#include", "#define", "HIGH", "LOW",
            "OUTPUT", "INPUT", "pinMode", "digitalWrite", "digitalRead", "analogRead", "analogWrite", "delay"]
WORDS = ("the of and to in a is that for it as with was on be by this are from or at an which have resistor "
         "voltage current circuit breadboard pin output input ground supply value datasheet typical maximum "
         "minimum package temperature range series parallel capacitor diode transistor amplifier frequency "
         "connected rows holes strip metal center divider components wires jumper connect").split()


LATIN = ("helvetica", "arial", "times", "georgia", "verdana", "tahoma", "trebuchet", "courier", "menlo", "monaco",
         "sfns", "sfmono", "avenir", "futura", "gill", "palatino", "baskerville", "optima", "dejavu", "liberation",
         "lmmono", "lmroman", "lmsans")
NOT_LATIN = ("georgian", "hebrew", "arialhb", "emoji", "symbol", "braille", "lastresort")  # other alphabets draw boxes
MONO = ("mono", "menlo", "courier", "monaco")


def usable(path):
    """Fonts that load at any size. Bitmap fonts (e.g. Apple Color Emoji) only allow some sizes: 'invalid pixel size'."""
    try:
        for size in (11, 23, 37):
            ImageFont.truetype(path, size)
        return True
    except OSError:
        return False


def fonts():
    found = sorted({p for g in FONT_GLOBS for p in glob.glob(g)})
    name = lambda p: os.path.basename(p).lower().replace(" ", "")
    latin = [p for p in found if any(k in name(p) for k in LATIN) and not any(k in name(p) for k in NOT_LATIN)]
    pool = [p for p in (latin or found) if usable(p)]
    mono = [p for p in pool if any(k in os.path.basename(p).lower() for k in MONO)]
    return mono or pool, pool


def sentence(rng, n):
    return " ".join(rng.choice(WORDS) for _ in range(n)).capitalize() + "."


def code_screen(rng, size, mono):
    w, h = size
    dark = rng.random() < 0.5
    bg = (30, 30, 34) if dark else (250, 250, 250)
    img = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(img)
    fs = rng.randint(max(10, h // 45), max(12, h // 22))
    font = ImageFont.truetype(rng.choice(mono), fs)
    side = rng.randint(0, w // 5)
    if side:
        d.rectangle([0, 0, side, h], fill=(rng.randint(80, 180), 20, 20) if rng.random() < 0.3 else
                    ((45, 45, 50) if dark else (230, 230, 235)))
    d.rectangle([0, 0, w, fs + 8], fill=(60, 60, 66) if dark else (210, 210, 215))
    y, i = fs + 14, rng.randrange(len(CODE))
    kw = (86, 156, 214) if dark else (0, 92, 197)
    fn = (220, 170, 90) if dark else (200, 110, 0)
    txt = (212, 212, 212) if dark else (30, 30, 30)
    com = (106, 153, 85) if dark else (110, 110, 110)
    hl = rng.random() < 0.6
    while y < h - fs:
        line = CODE[i % len(CODE)]
        x = side + 10 + (fs // 2 if rng.random() < 0.1 else 0)
        if hl and rng.random() < 0.08:
            d.rectangle([side, y - 2, w, y + fs + 2], fill=(255, 200, 0) if rng.random() < 0.5 else (60, 90, 140))
        for tok in line.replace("(", " ( ").replace(")", " ) ").split(" "):
            color = com if line.strip().startswith("//") else kw if tok in KEYWORDS else fn if tok.endswith("Pin") else txt
            if tok and rng.random() < 0.05:  # coloured box behind a word, like a highlighted identifier
                tw = d.textlength(tok, font=font)
                d.rectangle([x - 1, y, x + tw + 1, y + fs], fill=(rng.randint(0, 255), rng.randint(80, 255), 220))
            d.text((x, y), tok, fill=color, font=font)
            x += d.textlength(tok + " ", font=font)
        y += int(fs * 1.35)
        i += 1
    if rng.random() < 0.4:
        d.rectangle([side, h - 3 * fs, w, h], fill=(0, 100, 120))
        d.text((side + 10, h - 2.4 * fs), "Auto Format finished.", fill=(255, 255, 255), font=font)
    return img


def text_page(rng, size, allf, datasheet):
    w, h = size
    img = Image.new("RGB", size, (255, 255, 255) if rng.random() < 0.8 else (245, 240, 230))
    d = ImageDraw.Draw(img)
    fs = rng.randint(max(9, h // 60), max(11, h // 30))
    font = ImageFont.truetype(rng.choice(allf), fs)
    big = ImageFont.truetype(rng.choice(allf), fs * 2)
    d.rectangle([0, 0, w, fs * 3], fill=(220, 220, 225))
    d.text((fs, fs // 2), "http://www." + rng.choice(WORDS) + ".net/" + rng.choice(WORDS), fill=(40, 40, 40), font=font)
    left = rng.randint(0, w // 4)
    y = fs * 4
    for _ in range(rng.randint(5, 25)):
        if left:
            d.text((fs, y), rng.choice(WORDS).capitalize(), fill=(60, 90, 180), font=font)
        y += int(fs * 1.4)
    x0, y = left + fs, fs * 4
    d.text((x0, y), sentence(rng, 4)[:-1], fill=(20, 20, 20), font=big)
    y += fs * 3
    while y < h - fs:
        r = rng.random()
        if datasheet and r < 0.15:  # a table
            cols, rows = rng.randint(3, 6), rng.randint(3, 8)
            cw = (w - x0 - fs) // cols
            for ri in range(rows):
                for ci in range(cols):
                    bx, by = x0 + ci * cw, y + ri * int(fs * 1.6)
                    d.rectangle([bx, by, bx + cw, by + int(fs * 1.6)], outline=(120, 120, 120))
                    d.text((bx + 3, by + 2), rng.choice(WORDS) if ci == 0 else f"{rng.uniform(0, 99):.1f}",
                           fill=(20, 20, 20), font=font)
            y += rows * int(fs * 1.6) + fs
        elif datasheet and r < 0.25:  # a line drawing (schematic-like), still not a part
            for _ in range(rng.randint(5, 20)):
                ax, ay = rng.randint(x0, w - fs), rng.randint(y, min(h - 1, y + 8 * fs))
                d.line([ax, ay, ax + rng.randint(-6, 6) * fs, ay], fill=(0, 0, 0), width=1)
                d.line([ax, ay, ax, ay + rng.randint(-3, 3) * fs], fill=(0, 0, 0), width=1)
            y += 9 * fs
        else:
            line = sentence(rng, rng.randint(6, 18))
            while line and y < h - fs:
                cut = len(line)
                while d.textlength(line[:cut], font=font) > w - x0 - fs:
                    cut -= 1
                d.text((x0, y), line[:cut], fill=(25, 25, 25), font=font)
                line, y = line[cut:].lstrip(), y + int(fs * 1.35)
            y += fs // 2
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    mono, allf = fonts()
    if not allf:
        raise SystemExit("no TrueType fonts found")
    print(f"fonts: {len(mono)} monospace, {len(allf)} in all:", ", ".join(sorted(os.path.basename(p) for p in allf)))
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    for i in range(args.n):
        size = rng.choice(SIZES)
        r = rng.random()
        img = code_screen(rng, size, mono) if r < 0.5 else text_page(rng, size, allf, datasheet=r > 0.8)
        if rng.random() < 0.5:  # filmed or compressed screens look a little soft
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
        name = f"screen_{i:04d}"
        img.save(os.path.join(args.out, "images", name + ".png"))
        open(os.path.join(args.out, "labels", name + ".txt"), "w").close()
    print(f"wrote {args.n} pictures with empty labels to {args.out}")


if __name__ == "__main__":
    main()
