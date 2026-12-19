"""KnowledgeBase: the "R" in RAG (D58 step 2, slow loop step 3).

1. Chunking: every "## " section of catalog/notes/<kind>.md is one chunk; it keeps its source ("chip.md#555 timer").
2. Embedding: each chunk becomes a vector (OllamaEmbedder with nomic-embed-text, or FakeEmbedder in tests).
   Vectors are cached on disk, keyed by a hash of the text, so restarting Ada does not re-embed everything.
3. Search: the question is embedded the same way; chunks are ranked by cosine similarity. Chunks of the part kind
   the question is about get a small bonus, so "what does U5 do" (a chip) prefers chip notes.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re
import urllib.request
from dataclasses import dataclass

NOTES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "catalog", "notes")
KIND_BONUS = 0.05


@dataclass(frozen=True)
class Chunk:
    source: str      # e.g. "chip.md#555 timer"
    kind: str        # the part kind the file is about, e.g. "chip"
    title: str
    text: str


def load_chunks(notes_dir: str = NOTES_DIR) -> list[Chunk]:
    chunks = []
    for path in sorted(glob.glob(os.path.join(notes_dir, "*.md"))):
        name = os.path.basename(path)
        if name.lower() == "readme.md":
            continue
        kind = os.path.splitext(name)[0]
        kind = "board/module" if kind == "board" else kind
        text = open(path, encoding="utf-8").read()
        doc_title = (re.search(r"^# (.+)$", text, re.M) or [None, kind])[1].strip()
        for part in re.split(r"^## ", text, flags=re.M)[1:]:
            title, _, body = part.partition("\n")
            body = " ".join(body.split())
            if body:
                chunks.append(Chunk(f"{name}#{title.strip()}", kind, f"{doc_title}: {title.strip()}", body))
    return chunks


class OllamaEmbedder:
    """Embeddings from a local Ollama server (D59). Batch of texts in, one vector per text out."""

    def __init__(self, model: str = "nomic-embed-text", url: str = "http://127.0.0.1:11434", timeout: float = 120):
        self.model, self.url, self.timeout = model, url, timeout

    def embed(self, texts: list[str]) -> list[list[float]]:
        req = urllib.request.Request(f"{self.url}/api/embed", data=json.dumps({"model": self.model, "input": texts, "keep_alive": "30m"}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r)["embeddings"]


class FakeEmbedder:
    """Bag of hashed words: good enough to test the plumbing without a model."""
    dims = 256

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dims
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dims] += 1.0
            out.append(v)
        return out


def cosine(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


class KnowledgeBase:
    def __init__(self, embedder, chunks: list[Chunk] | None = None, cache_path: str | None = None):
        self.embedder = embedder
        self.chunks = chunks if chunks is not None else load_chunks()
        self.cache_path = cache_path
        self.vectors = self._vectors()

    def _vectors(self) -> list[list[float]]:
        cache = {}
        if self.cache_path and os.path.exists(self.cache_path):
            with open(self.cache_path, encoding="utf-8") as fh:
                cache = json.load(fh)
        keys = [hashlib.sha1((c.title + "\n" + c.text).encode()).hexdigest() for c in self.chunks]
        missing = [i for i, k in enumerate(keys) if k not in cache]
        if missing:
            # nomic-embed-text expects a task prefix: "search_document:" for passages, "search_query:" for questions
            vecs = self.embedder.embed([f"search_document: {self.chunks[i].title}. {self.chunks[i].text}" for i in missing])
            for i, v in zip(missing, vecs):
                cache[keys[i]] = v
            if self.cache_path:
                os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
                with open(self.cache_path, "w", encoding="utf-8") as fh:
                    json.dump(cache, fh)
        return [cache[k] for k in keys]

    def search(self, query: str, k: int = 3, kind: str | None = None) -> list[tuple[float, Chunk]]:
        q = self.embedder.embed([f"search_query: {query}"])[0]
        scored = [(cosine(q, v) + (KIND_BONUS if kind and c.kind == kind else 0.0), c)
                  for v, c in zip(self.vectors, self.chunks)]
        scored.sort(key=lambda sc: -sc[0])
        return scored[:k]
