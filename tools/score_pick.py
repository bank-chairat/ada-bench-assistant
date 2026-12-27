"""P-72: python -m tools.score_pick practice          python -m tools.score_pick test WEIGHT"""
import collections
import csv
import json
import sys

D = "experiments/p72_pick/"
WORD = {"circuit board": "board/module", "something else": "other", "connector": "other"}
KINDS = ["resistor", "potentiometer", "capacitor", "diode", "LED", "transistor", "chip", "inductor", "fuse", "switch", "battery", "buzzer",
         "motor", "board/module", "breadboard", "other"]


def kind(answer):
    a = answer.split(":")[0].strip()
    return WORD.get(a, a) if WORD.get(a, a) in KINDS else None


def order(own, said, weight):
    s = dict(own)
    if said in s:
        s[said] += weight
    return sorted(s, key=s.get, reverse=True)


def main():
    jobs = json.load(open(D + "jobs.json"))
    said = {(r[0], r[1]): kind(r[2]) for r in csv.reader(open(D + "picks.csv", encoding="utf-8")) if len(r) == 3}
    if sys.argv[1] == "practice":
        rows = [j for j in jobs if j["part"] == "practice"]
        print("unsure parts", len(rows), "unread answers", sum(v is None for v in said.values()))
        for way in ("pick", "open"):
            for w in (0, .1, .15, .2, .25, .3, .35, .4, .5, .7, 1.5):
                o = [order(j["own"], said[j["id"], way], w) for j in rows]
                a, b = sum(x[0] == j["truth"] for x, j in zip(o, rows)), sum(j["truth"] in x[:2] for x, j in zip(o, rows))
                print(way, w, "right", a, f"{100 * a / len(rows):.1f}%", "best two", f"{100 * b / len(rows):.1f}%")
        return
    w, tests, out = float(sys.argv[2]), json.load(open(D + "tests.json")), {}
    ref = {tuple(j["ref"]): said[j["id"], "pick"] for j in jobs if j["part"] == "test"}
    for t, parts in tests.items():
        c, n = collections.Counter(), len(parts)
        kinds, before = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(int)
        for i, p in enumerate(parts):
            old, new = order(p["own"], None, 0), order(p["own"], ref.get((t, i)), w)
            sure = "sure" if (t, i) not in ref else "unsure"
            c[sure] += 1
            c[sure, "old"] += old[0] == p["kind"]
            c[sure, "new"] += new[0] == p["kind"]
            c["two"] += p["kind"] in new[:2]
            c[sure, "agree"] += sure == "unsure" and ref[t, i] == old[0]
            c[sure, "agree right"] += sure == "unsure" and ref[t, i] == old[0] == p["kind"]
            before[p["kind"]] += old[0] == p["kind"]
            kinds[p["kind"]][0] += new[0] == p["kind"]
            kinds[p["kind"]][1] += 1
        right = c["sure", "new"] + c["unsure", "new"]
        print(t, f"right {right} of {n} = {100 * right / n:.1f}%, best two {c['two']} = {100 * c['two'] / n:.1f}%")
        print("   our model alone", c["sure", "old"] + c["unsure", "old"])
        print(f"   sure: {c['sure', 'new']} of {c['sure']}; unsure: {c['unsure', 'old']} -> {c['unsure', 'new']} of {c['unsure']}")
        print(f"   unsure but both agree: {c['unsure', 'agree right']} of {c['unsure', 'agree']}")
        print("  ", {k: f"{before[k]}->{v[0]}/{v[1]}" for k, v in kinds.items()})
        out[t] = {"right": right, "parts": n, "best_two": c["two"], "sure": [c["sure", "new"], c["sure"]], "unsure": [c["unsure", "new"], c["unsure"]]}
    json.dump({"weight": w, **out}, open(D + "scores.json", "w"), indent=1)


if __name__ == "__main__":
    main()
