"""Runs on the Mac (P-67): asks qwen3.5:4b, through Ollama on this computer, what each part picture shows. Nothing leaves the Mac.
Stops early if it does badly on the practice pictures. Safe to stop with Control C and start again: it goes on where it was."""
import base64
import csv
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
URL = os.environ.get("ADA_OLLAMA", "http://127.0.0.1:11434")
NAMES = {"resistor": "resistor", "potentiometer": "potentiometer or trimmer", "capacitor": "capacitor", "diode": "diode", "LED": "LED",
         "transistor": "transistor or voltage regulator", "chip": "chip", "inductor": "inductor or coil", "fuse": "fuse",
         "switch": "push button or switch", "battery": "battery", "buzzer": "buzzer", "motor": "motor or servo",
         "board/module": "circuit board or module", "breadboard": "breadboard", "other": "another electronic part", "none": "not a part"}
# words looked for in the answer, first match wins
WORDS = [("none", "not a part"), ("breadboard", "breadboard"), ("board/module", "circuit board"), ("board/module", "module"),
         ("potentiometer", "potentiometer"), ("potentiometer", "trimmer"), ("transistor", "transistor"), ("transistor", "regulator"),
         ("switch", "button"), ("switch", "switch"), ("resistor", "resistor"), ("capacitor", "capacitor"), ("diode", "diode"),
         ("inductor", "inductor"), ("inductor", "coil"), ("battery", "battery"), ("buzzer", "buzzer"), ("motor", "motor"), ("motor", "servo"),
         ("fuse", "fuse"), ("other", "another"), ("LED", "led"), ("chip", "chip")]
START = {"tight": "This photo shows one thing from an electronics workbench.",
         "context": "This photo is from an electronics workbench. Look only at the thing inside the red box."}
STOP_BELOW = 50.0


def kind_of(answer):
    t = answer.lower()
    return next((k for k, w in WORDS if w in t), "none")


def post(path, body, wait=180):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=wait) as r:
        return json.load(r)


def ask(num, style):
    with open(os.path.join(HERE, style, num + ".jpg"), "rb") as fh:
        img = base64.b64encode(fh.read()).decode()
    text = START[style] + " What is it? Choose one:\n" + "\n".join("- " + n for n in NAMES.values()) + \
        "\nAnswer with exactly one line from the list and nothing else."
    r = post("/api/chat", {"model": "qwen3.5:4b", "stream": False, "think": False, "keep_alive": "30m",
                           "options": {"temperature": 0, "num_predict": 12, "num_ctx": 2048},
                           "messages": [{"role": "user", "content": text, "images": [img]}]})
    return r["message"]["content"].strip().replace("\n", " ")


def main():
    try:
        with urllib.request.urlopen(URL + "/api/tags", timeout=5) as r:
            have = [m["name"] for m in json.load(r)["models"]]
    except OSError:
        sys.exit("Ollama is not running. Open the Ollama app, then paste the same command again.")
    if "qwen3.5:4b" not in have:
        sys.exit("qwen3.5:4b was not found in Ollama. It has: " + ", ".join(have))
    rows = list(csv.DictReader(open(os.path.join(HERE, "list.csv"), encoding="utf-8")))
    path, done = os.path.join(HERE, "answers.csv"), {}
    if os.path.exists(path):
        done = {(r[0], r[1]): r[2] for r in csv.reader(open(path, encoding="utf-8")) if len(r) == 3}
    out = open(path, "a", newline="", encoding="utf-8")

    def run(part, style):
        todo, right, t0, new = [r for r in rows if r["part"] == part], 0, time.time(), 0
        for i, r in enumerate(todo, 1):
            key = (r["id"], style)
            if key not in done:
                done[key] = ask(*key)
                csv.writer(out).writerow([*key, done[key]])
                out.flush()
                new += 1
            right += kind_of(done[key]) == r["kind"]
            left = (time.time() - t0) / new * (len(todo) - i) / 60 if new else 0
            print(f"\r{part} ({style}): {i} of {len(todo)}, about {left:.0f} min left   ", end="", flush=True)
        print(f"\n   same name as the {'detector' if part == 'live' else 'answer key'}: {right} of {len(todo)} = {100 * right / len(todo):.1f}%")
        return 100 * right / len(todo)

    score = {s: run("practice", s) for s in START}
    best = max(score, key=score.get)
    if score[best] < STOP_BELOW:
        print(f"Under {STOP_BELOW:.0f}% on practice, so the idea does not work. Stopped early to save time.")
        return
    run("point", best)
    run("live", best)
    print("Done. Results are in:", path)


if __name__ == "__main__":
    main()
