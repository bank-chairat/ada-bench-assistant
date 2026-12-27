"""P-77: python -m tools.score_fast        scores the unsure bench parts with the qwen answers of the chosen way, weight 0.4"""
import collections
import csv
import json
import statistics

from ada.pointer import SURE, combine, kind_of

D = "experiments/p77_fast/"


def main():
    rows = [r for r in csv.reader(open(D + "answers.csv", encoding="utf-8")) if len(r) == 4]
    said, data = {(r[0], r[1]): kind_of(r[2]) for r in rows}, json.load(open(D + "parts.json"))
    for way in dict.fromkeys(r[1] for r in rows):
        t = [float(r[3]) for r in rows if r[1] == way]
        print(way, "seconds, median of each 50 looks in order:", [round(statistics.median(t[i:i + 50]), 1) for i in range(0, len(t), 50)])
    q = {tuple(j["ref"]): said[j["id"], "list_first"] for j in data["jobs"] if j["part"] == "test"}
    out = {}
    for t, parts in data["tests"].items():
        c, k = collections.Counter(), collections.defaultdict(lambda: [0, 0, 0])
        for i, p in enumerate(parts):
            sure = max(p["own"].values()) >= SURE
            alone, best = combine(p["own"], None), combine(p["own"], None if sure else q[t, i])
            c["own"] += alone[0] == p["kind"]
            c["right"] += best[0] == p["kind"]
            c["two"] += p["kind"] in best[:2]
            c["unsure"] += not sure
            c["unsure own"] += not sure and alone[0] == p["kind"]
            c["unsure right"] += not sure and best[0] == p["kind"]
            for n, v in enumerate((alone[0] == p["kind"], best[0] == p["kind"], 1)):
                k[p["kind"]][n] += v
        n = len(parts)
        print(t, f"alone {c['own']}, with qwen {c['right']} of {n} = {100 * c['right'] / n:.1f}%, best two {100 * c['two'] / n:.1f}%, unsure {c['unsure own']} -> {c['unsure right']} of {c['unsure']}")
        print("   alone, with qwen, parts:", {a: tuple(b) for a, b in k.items()})
        out[t] = dict(c, parts=n)
    json.dump(out, open(D + "scores.json", "w"), indent=1)


if __name__ == "__main__":
    main()
