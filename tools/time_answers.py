"""How long does an answer take, and where does the time go? (P-51; needs Ollama running, changes nothing)

    python -m tools.time_answers

Part 1, waits: 8 questions from the locked fresh set through the app's own search and prompt. For each: search time,
        time to the first word, whole time. The first question is also timed with the model not loaded.
Part 2, reloads: answer, look at a picture, answer, with the look's old setting (no context size) and with the new one.
        "load" is Ollama's own load_duration: near 0 means the model was already in memory.
Prints the power source, because a Mac on battery may run slower. Results go to data/rag_eval/time_answers.json.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request

from ada.identifier import OllamaVision
from ada.knowledge_base import KnowledgeBase, OllamaEmbedder
from ada.rag_writer import KEEP_ALIVE, MAX_TOKENS, NUM_CTX, SYSTEM
from tools.eval_rag import prompt_for, query_for

MODEL, URL = "qwen3.5:4b", "http://127.0.0.1:11434"
QUESTIONS = "catalog/rag_questions_fresh.json"


def post(path, body):
    return urllib.request.urlopen(urllib.request.Request(
        URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=300)


def write(prompt):
    """The writer's own request, with timings. Seconds: first word, whole answer, load, reading, writing."""
    body = {"model": MODEL, "stream": True, "think": False, "keep_alive": KEEP_ALIVE,
            "options": {"temperature": 0.1, "num_ctx": NUM_CTX, "num_predict": MAX_TOKENS},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
    t, first, last = time.monotonic(), None, {}
    with post("/api/chat", body) as r:
        for line in r:
            last = json.loads(line)
            if first is None and last.get("message", {}).get("content"):
                first = time.monotonic() - t
    ns = lambda k: round(last.get(k, 0) / 1e9, 2)
    return {"first_word": round(first or 0, 2), "total": round(time.monotonic() - t, 2), "load": ns("load_duration"),
            "read": ns("prompt_eval_duration"), "read_tokens": last.get("prompt_eval_count"),
            "write": ns("eval_duration"), "write_tokens": last.get("eval_count")}


def median(v):
    v = sorted(v)
    return (v[len(v) // 2] + v[(len(v) - 1) // 2]) / 2


def picture():
    import cv2
    import numpy as np
    img = np.full((384, 384, 3), 200, np.uint8)
    cv2.rectangle(img, (90, 140), (300, 250), (30, 30, 30), -1)
    return cv2.imencode(".jpg", img)[1].tobytes()


def main():
    try:
        power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()[0]
    except (OSError, IndexError):
        power = "unknown"
    print("Power:", power)
    items = [q for q in json.load(open(QUESTIONS, encoding="utf-8"))["questions"] if q["source"]][:8]
    kb = KnowledgeBase(OllamaEmbedder(), cache_path="data/kb_cache.json")
    post("/api/generate", {"model": MODEL, "keep_alive": 0}).read()     # unload, for one cold start
    time.sleep(3)
    rows = []
    print(f"{'':6s} {'search':>7s} {'first word':>10s} {'whole':>6s} {'load':>6s} {'read':>6s} {'write':>6s} {'words*':>6s}")
    for i, item in enumerate(items[:1] + items):
        t = time.monotonic()
        hits = kb.search(query_for(item), k=3, kind=item.get("kind"))
        search = round(time.monotonic() - t, 2)
        r = dict(write(prompt_for(item, [c.text for _, c in hits])), search=search, cold=i == 0, q=item["q"])
        rows.append(r)
        print(f"{'cold' if i == 0 else 'warm':6s} {search:7.2f} {r['first_word']:10.2f} {r['total']:6.2f} {r['load']:6.2f} "
              f"{r['read']:6.2f} {r['write']:6.2f} {r['write_tokens']:6d}  {item['q'][:50]}", flush=True)
    warm = rows[1:]
    print(f"warm median: first word {median([r['search'] + r['first_word'] for r in warm]):.2f} s after the question, "
          f"whole answer {median([r['search'] + r['total'] for r in warm]):.2f} s   (*word pieces)")
    prompt = prompt_for(items[1], ["A resistor limits current."])
    jpeg, looks = picture(), {}
    for name, ctx in (("old look", None), ("new look", NUM_CTX)):
        write(prompt)
        loads, waits = [], []
        for _ in range(3):
            t = time.monotonic()
            OllamaVision(MODEL, URL, num_ctx=ctx).ask("Is this a chip? Answer yes or no.", jpeg)
            a = write(prompt)
            waits.append(time.monotonic() - t)
            loads.append(a["load"])
        looks[name] = {"answer_load": loads, "look_plus_answer": [round(w, 2) for w in waits]}
        print(f"{name}: look + answer {median(waits):.1f} s, of which the answer waited {median(loads):.1f} s for loading")
    os.makedirs("data/rag_eval", exist_ok=True)
    json.dump({"power": power, "rows": rows, "looks": looks}, open("data/rag_eval/time_answers.json", "w"), indent=1)


if __name__ == "__main__":
    main()
