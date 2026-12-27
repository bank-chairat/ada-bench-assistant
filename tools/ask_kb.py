"""Ask Ada's knowledge base from the terminal, without video, and see every RAG stage (D58 step 2, L-42 to L-45).

    python -m tools.ask_kb "which leg of the LED is the anode?"
    python -m tools.ask_kb "what does a 555 timer do?" --llm qwen3.5:2b --kind chip

Prints: the passages found (with scores), the prompt length, the model's raw answer, the checker's verdict, timings.
Needs the Ollama app running with nomic-embed-text and the answer model pulled (D59).
"""
from __future__ import annotations

import argparse
import time

from ada.knowledge_base import KnowledgeBase, OllamaEmbedder
from ada.rag_writer import OllamaWriter, build_prompt, check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--llm", default="qwen3.5:4b")
    ap.add_argument("--embed", default="nomic-embed-text")
    ap.add_argument("--kind", default=None, help="part kind the question is about (gives its notes a small bonus)")
    ap.add_argument("-k", type=int, default=3)
    a = ap.parse_args()
    t0 = time.monotonic()
    kb = KnowledgeBase(OllamaEmbedder(a.embed), cache_path="data/kb_cache.json")
    t1 = time.monotonic()
    hits = kb.search(a.question, k=a.k, kind=a.kind)
    t2 = time.monotonic()
    print(f"\nKnowledge base: {len(kb.chunks)} chunks (load {t1 - t0:.1f} s, search {t2 - t1:.2f} s)\n")
    for i, (s, c) in enumerate(hits, 1):
        print(f"[{i}] {s:.3f}  {c.source}\n     {c.text[:160]}{'...' if len(c.text) > 160 else ''}")
    passages = [c.text for _, c in hits]
    prompt = build_prompt(a.question, f"a {a.kind}" if a.kind else "not identified", passages)
    raw = OllamaWriter(a.llm).write(prompt)
    t3 = time.monotonic()
    ok, why = check(raw, passages, a.question)
    print(f"\nModel ({a.llm}, {t3 - t2:.1f} s, prompt {len(prompt)} characters):\n{raw}\n")
    print(f"Checker: {'PASS' if ok else 'REFUSED'} ({why})")


if __name__ == "__main__":
    main()
