"""Runs on the Mac (P-77): which way of asking qwen is fastest without naming fewer parts right? Nothing leaves the Mac.
Safe to stop with Control C and start again: it goes on where it was."""
import base64
import csv
import json
import os
import statistics
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
URL = os.environ.get("ADA_OLLAMA", "http://127.0.0.1:11434")
MODEL, WEIGHT = "qwen3.5:4b", 0.4
WAYS = {"now": "as today", "list_first": "same question, list sent before the picture", "small": "list first, smaller picture",
        "four": "smaller picture, only our best four names"}


def post(cfg, job, way):
    size = "448" if way in ("now", "list_first") else "280"
    with open(os.path.join(HERE, size, job["id"] + ".jpg"), "rb") as fh:
        img = base64.b64encode(fh.read()).decode()
    if way == "now":
        msgs = [{"role": "user", "content": cfg["prompt"], "images": [img]}]
    elif way == "four":
        msgs = [{"role": "user", "content": job["four"], "images": [img]}]
    else:
        msgs = [{"role": "system", "content": cfg["system"]}, {"role": "user", "content": cfg["short"], "images": [img]}]
    body = {"model": MODEL, "stream": False, "think": False, "keep_alive": "30m", "messages": msgs,
            "options": {"temperature": 0.0, "num_predict": 12, "num_ctx": cfg["num_ctx"]}}
    req = urllib.request.Request(URL + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        text = json.load(r)["message"]["content"].strip().replace("\n", " ")
    return text, time.perf_counter() - t


def main():
    cfg = json.load(open(os.path.join(HERE, "jobs.json"), encoding="utf-8"))
    words = cfg["words"]

    def kind_of(answer):
        t = answer.lower()
        return next((k for k, w in words if w in t), "none")

    def best(own, answer):
        s, k = dict(own), kind_of(answer)
        if k in s and k != "potentiometer":
            s[k] += WEIGHT
        return max(s, key=s.get)

    try:
        with urllib.request.urlopen(URL + "/api/tags", timeout=5) as r:
            have = [m["name"] for m in json.load(r)["models"]]
    except OSError:
        sys.exit("Ollama is not running. Open the Ollama app, then paste the same command again.")
    if MODEL not in have:
        sys.exit(MODEL + " was not found in Ollama. It has: " + ", ".join(have))
    path, done = os.path.join(HERE, "answers.csv"), {}
    if os.path.exists(path):
        done = {(r[0], r[1]): (r[2], float(r[3])) for r in csv.reader(open(path, encoding="utf-8")) if len(r) == 4}
    out = open(path, "a", newline="", encoding="utf-8")

    def run(part, way):
        todo, t0, new = [j for j in cfg["jobs"] if j["part"] == part], time.time(), 0
        if any((j["id"], way) not in done for j in todo):
            post(cfg, todo[0], way)                     # one look that does not count, so loading is not timed
        for i, j in enumerate(todo, 1):
            key = (j["id"], way)
            if key not in done:
                done[key] = post(cfg, j, way)
                csv.writer(out).writerow([*key, done[key][0], f"{done[key][1]:.3f}"])
                out.flush()
                new += 1
            left = (time.time() - t0) / new * (len(todo) - i) / 60 if new else 0
            print(f"\r{part} ({way}): {i} of {len(todo)}, about {left:.0f} min left   ", end="", flush=True)
        print()
        return todo

    score = {}
    for way in WAYS:
        todo = run("practice", way)
        right = sum(best(j["own"], done[j["id"], way][0]) == j["truth"] for j in todo)
        score[way] = (100 * right / len(todo), statistics.median(done[j["id"], way][1] for j in todo))
        print(f"   {WAYS[way]}: {score[way][0]:.1f}% right with our model, {score[way][1]:.2f} s")
    good = [w for w in WAYS if score[w][0] >= score["now"][0] - 1.0]
    pick = min(good, key=lambda w: score[w][1])
    print(f"Chosen: {WAYS[pick]}. Now the test parts, this way only.")
    run("test", pick)
    print("Done. Results are in:", path)


if __name__ == "__main__":
    main()
