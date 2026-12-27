"""Runs on the Mac (P-72): asks qwen3.5:4b, on this computer, about the parts our naming model is unsure of. Nothing leaves the Mac.
Safe to stop with Control C and start again: it goes on where it was."""
import base64
import csv
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
URL = os.environ.get("ADA_OLLAMA", "http://127.0.0.1:11434")
MODEL = "qwen3.5:4b"


def post(body):
    req = urllib.request.Request(URL + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)["message"]["content"].strip().replace("\n", " ")


def main():
    try:
        with urllib.request.urlopen(URL + "/api/tags", timeout=5) as r:
            have = [m["name"] for m in json.load(r)["models"]]
    except OSError:
        sys.exit("Ollama is not running. Open the Ollama app, then paste the same command again.")
    if MODEL not in have:
        sys.exit(MODEL + " was not found in Ollama. It has: " + ", ".join(have))
    jobs = json.load(open(os.path.join(HERE, "jobs.json"), encoding="utf-8"))
    path, done = os.path.join(HERE, "picks.csv"), {}
    if os.path.exists(path):
        done = {(r[0], r[1]): r[2] for r in csv.reader(open(path, encoding="utf-8")) if len(r) == 3}
    out = open(path, "a", newline="", encoding="utf-8")

    def run(part, way):
        todo, right, t0, new = [j for j in jobs if j["part"] == part], 0, time.time(), 0
        for i, j in enumerate(todo, 1):
            key = (j["id"], way)
            if key not in done:
                with open(os.path.join(HERE, "pics", j["id"] + ".jpg"), "rb") as fh:
                    img = base64.b64encode(fh.read()).decode()
                done[key] = post({"model": MODEL, "stream": False, "think": False, "keep_alive": "30m",
                                  "options": {"temperature": 0, "num_predict": 12, "num_ctx": 4096},
                                  "messages": [{"role": "user", "content": j[way], "images": [img]}]})
                csv.writer(out).writerow([*key, done[key]])
                out.flush()
                new += 1
            right += done[key].lower().startswith(j["answer"].lower())
            left = (time.time() - t0) / new * (len(todo) - i) / 60 if new else 0
            print(f"\r{part} ({way}): {i} of {len(todo)}, about {left:.0f} min left   ", end="", flush=True)
        print()
        return right / max(1, len(todo))

    score = {w: run("practice", w) for w in ("pick", "open")}
    for w, s in score.items():
        print(f"   practice, {w}: {100 * s:.1f}% right")
    run("test", max(score, key=score.get))
    print("Done. Results are in:", path)


if __name__ == "__main__":
    main()
