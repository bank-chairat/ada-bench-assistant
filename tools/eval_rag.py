"""Score Ada's RAG on the scripted questions in catalog/rag_questions.json (D58 step 6).

    python -m tools.eval_rag --no-llm            # retrieval only, a few seconds
    python -m tools.eval_rag                     # retrieval + answers with qwen3.5:4b
    python -m tools.eval_rag --llm qwen3.5:2b --tag q2b
    python -m tools.eval_rag --questions catalog/rag_questions_hard.json --tag hard

Retrieval and answers are scored separately, so a wrong answer can be traced to its cause:
  retrieval  hit@1 / hit@3: the expected note section is the first / among the top 3 passages
             (for a question that needs two notes, "a&b", hit@3 means both are in the top 3)
  answer     right: checker passed, cites, and every expected fact appears (or says "not sure" when the notes
             do not cover it); refused: the checker turned it into "not sure"; wrong: anything else
Writes every question's passages, raw answer and verdict to data/rag_eval/<tag>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time

from ada import colour_code
from ada.knowledge_base import KnowledgeBase, OllamaEmbedder
from ada.rag_writer import OllamaWriter, build_prompt, check, is_wiring

QUESTIONS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "catalog", "rag_questions.json")
UNSURE = "I'm not sure"


def prompt_for(item, passages):
    """The same part line and tag rewrite the app uses (question_loop._rag)."""
    q, kind, tag = item["q"], item.get("kind"), item.get("tag")
    if tag:
        return build_prompt(q.replace(tag, f"{tag} (the {kind})", 1), f"{tag}, detected as a {kind}", passages)
    return build_prompt(q, f"a {kind} (from the question)" if kind else "not identified", passages)


def query_for(item):
    q, tag = item["q"], item.get("tag")
    return q.replace(tag, item["kind"]) if tag else q


def facts_ok(answer, facts):
    a = answer.lower()
    return all(any(alt.strip().lower() in a for alt in f.split("|")) for f in facts)


def judge(item, raw, passages):
    ok, why = check(raw, passages, item["q"])
    if item["source"] is None:
        return ("right" if raw.startswith(UNSURE) else "wrong"), why
    if not ok:
        return "refused", why
    if raw.startswith(UNSURE):
        return "unsure", why
    return ("right" if facts_ok(raw, item["facts"]) else "wrong"), why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="qwen3.5:4b")
    ap.add_argument("--embed", default="nomic-embed-text")
    ap.add_argument("--no-llm", action="store_true", help="score retrieval only")
    ap.add_argument("--tag", default="", help="name for the results file (default: the model name)")
    ap.add_argument("--questions", default=QUESTIONS)
    a = ap.parse_args()
    items = json.load(open(a.questions, encoding="utf-8"))["questions"]
    kb = KnowledgeBase(OllamaEmbedder(a.embed), cache_path="data/kb_cache.json")
    writer = None if a.no_llm else OllamaWriter(a.llm)
    rows, counts = [], {"right": 0, "wrong": 0, "refused": 0, "unsure": 0}
    hit1 = hit3 = scored = 0
    write_s = []
    for n, item in enumerate(items, 1):
        hits = kb.search(query_for(item), k=3, kind=item.get("kind"))
        got = [c.source for _, c in hits]
        src = item["source"] or ""
        need_all = "&" in src           # "a&b": the answer needs both notes, so both must be in the top 3
        want = [s for s in src.replace("&", "|").split("|") if s]
        r1 = r3 = None
        if want:
            scored += 1
            r1 = got[0] in want
            r3 = all(w in got for w in want) if need_all else any(g in want for g in got)
            hit1 += r1
            hit3 += r3
        row = {"q": item["q"], "want": want, "got": got, "scores": [round(s, 3) for s, _ in hits], "hit1": r1, "hit3": r3}
        mark = "-" if not want else ("1" if r1 else ("3" if r3 else "x"))
        line = f"{n:2d} ret {mark}"
        decoded = colour_code.decode(item["q"])
        if writer and decoded:               # the app answers colour bands by rule (P-40); score that answer
            raw, why = decoded, "rule"
            write_s.append(0.0)
            verdict = "right" if facts_ok(raw, item["facts"]) else "wrong"
            counts[verdict] += 1
            row.update(raw=raw, verdict=verdict, check=why, write_s=0.0)
            line += f"  {verdict:7s}  rule  "
        elif writer:
            passages = [c.text for _, c in hits]
            t = time.monotonic()
            raw = writer.write(prompt_for(item, passages), wiring=is_wiring(item["q"]))   # as the app does (P-45)
            write_s.append(time.monotonic() - t)
            verdict, why = judge(item, raw, passages)
            counts[verdict] += 1
            row.update(raw=raw, verdict=verdict, check=why, write_s=round(write_s[-1], 1))
            line += f"  {verdict:7s} {write_s[-1]:5.1f} s"
        print(f"{line}  {item['q']}")
        if writer and row["verdict"] != "right":
            print(f"          got {got[0]}; answer: {row['raw'][:200]}")
        elif not writer and want and not r3:
            print(f"          wanted {want[0]}, got {', '.join(got)}")
        rows.append(row)
    print(f"\nRetrieval on {scored} answerable questions: hit@1 {hit1}/{scored}, hit@3 {hit3}/{scored}")
    if writer:
        total = len(items)
        print(f"Answers by {a.llm}: right {counts['right']}/{total}, wrong {counts['wrong']}, "
              f"refused by checker {counts['refused']}, said not sure {counts['unsure']}; "
              f"mean {sum(write_s) / len(write_s):.1f} s, max {max(write_s):.1f} s")
    os.makedirs("data/rag_eval", exist_ok=True)
    out = os.path.join("data/rag_eval", f"{a.tag or ('retrieval' if a.no_llm else a.llm.replace(':', '_'))}.json")
    json.dump({"llm": None if a.no_llm else a.llm, "rows": rows, "counts": counts,
               "hit1": hit1, "hit3": hit3, "scored": scored}, open(out, "w", encoding="utf-8"), indent=1)
    print(f"Details: {out}")


if __name__ == "__main__":
    main()
