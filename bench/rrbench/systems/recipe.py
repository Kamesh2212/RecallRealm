"""Configurable retrieval recipe: the plain-RAG baseline and RecallRealm prototypes.

Spec syntax (for --system):  recipe:key=value,key=value
  embed=minilm|bge-small|bge-base|nomic|...   embedding model ("none" = BM25 only)
  bm25=0|1          add a BM25 candidate list
  fuse=rrf          how lists are combined (rrf, k=60)
  chunk=0|N         0 = embed the whole doc; N = split doc into chunks of ~N chars on
                    turn boundaries, score each, doc score = best chunk (max-pool)
  rerank=MODEL      cross-encoder over the top `pool` docs (best chunk per doc)
  pool=50           candidates per list and rerank depth
Named presets are in PRESETS.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from rrbench.datasets import Doc
from rrbench.systems.base import MemorySystem
from rrbench.systems.embed import Embedder, Reranker

PRESETS = {
    # Plain RAG floor: the same method as MemPalace's published "raw" runs.
    "rag-minilm": "embed=minilm",
    "bm25": "embed=none,bm25=1",
    "rag-hybrid": "embed=minilm,bm25=1,fuse=rrf",
}

_TOKEN = re.compile(r"\w+", re.UNICODE)
_STOP = frozenset(
    "a an the and or but if of to in on at for with by from is are was were be been being i you he"
    " she it we they me him her us them my your his its our their this that these those do does did"
    " have has had not no so as what which who whom when where why how can could would should will"
    " just about than then there here".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(t)) for t in texts]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 1.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(texts)
        self.idf = {w: math.log((n - c + 0.5) / (c + 0.5) + 1) for w, c in df.items()}
        self.postings: dict[str, list[int]] = defaultdict(list)
        for i, tf in enumerate(self.tfs):
            for w in tf:
                self.postings[w].append(i)

    def scores(self, query: str) -> dict[int, float]:
        out: dict[int, float] = defaultdict(float)
        for w in set(tokenize(query)):
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i in self.postings[w]:
                f = self.tfs[i][w]
                norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
                out[i] += idf * f * (self.k1 + 1) / (f + norm)
        return out


def chunk_parts(parts: list[str], max_chars: int) -> list[str]:
    """Group consecutive turns into chunks of about max_chars; long turns are split."""
    chunks, cur, size = [], [], 0
    for p in parts:
        pieces = [p[i : i + max_chars] for i in range(0, len(p), max_chars)] or [""]
        for piece in pieces:
            if cur and size + len(piece) > max_chars:
                chunks.append("\n".join(cur))
                cur, size = [], 0
            cur.append(piece)
            size += len(piece) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks


class RecipeSystem(MemorySystem):
    def __init__(self, spec: str, name: str | None = None):
        super().__init__()
        raw = PRESETS.get(spec, spec)
        opts = dict(kv.split("=", 1) for kv in raw.split(",") if kv)
        self.embed_model = opts.get("embed", "minilm")
        self.use_bm25 = opts.get("bm25", "0") == "1"
        self.fuse = opts.get("fuse", "rrf")
        self.chunk = int(opts.get("chunk", "0"))
        self.rerank_model = opts.get("rerank", "")
        self.pool = int(opts.get("pool", "50"))
        self.rrf_k = int(opts.get("rrf_k", "60"))
        self.name = name or (spec if spec in PRESETS else f"recipe[{raw}]")
        self.embedder = Embedder(self.embed_model) if self.embed_model != "none" else None
        self.reranker = Reranker(self.rerank_model) if self.rerank_model else None

    def config(self) -> dict:
        return {
            "name": self.name,
            "embed": self.embedder.model if self.embedder else None,
            "bm25": self.use_bm25,
            "fuse": self.fuse,
            "chunk": self.chunk,
            "rerank": self.reranker.model if self.reranker else None,
            "pool": self.pool,
            "rrf_k": self.rrf_k,
        }

    def open(self, workdir: Path) -> None:
        self.docs: list[Doc] = []

    def ingest(self, docs: list[Doc]) -> None:
        self.docs = list(docs)
        # Retrieval units: whole docs, or chunks that point back to their doc.
        self.units: list[str] = []
        self.unit_doc: list[int] = []
        for di, d in enumerate(self.docs):
            texts = chunk_parts(d.parts or [d.text], self.chunk) if self.chunk else [d.text]
            for t in texts:
                self.units.append(t)
                self.unit_doc.append(di)
        self.vecs = self.embedder.passages(self.units) if self.embedder else None
        self.bm25 = BM25(self.units) if self.use_bm25 else None

    def _ranked_docs(self, unit_scores: dict[int, float]) -> list[tuple[int, int]]:
        """(doc, best unit) pairs, docs ordered by their best unit score."""
        best: dict[int, tuple[float, int]] = {}
        for u, s in unit_scores.items():
            d = self.unit_doc[u]
            if d not in best or s > best[d][0]:
                best[d] = (s, u)
        return [(d, u) for d, (s, u) in sorted(best.items(), key=lambda x: -x[1][0])]

    def search(self, query: str, k: int, query_time: str = "") -> list[str]:
        lists: list[list[tuple[int, int]]] = []
        if self.vecs is not None and len(self.units):
            q = self.embedder.query(query)
            sims = self.vecs @ q
            lists.append(self._ranked_docs(dict(enumerate(sims.tolist()))))
        if self.bm25 is not None:
            lists.append(self._ranked_docs(self.bm25.scores(query)))
        lists = [lst[: max(self.pool, k)] for lst in lists]

        if len(lists) == 1:
            fused = lists[0]
        else:
            rrf: dict[int, float] = defaultdict(float)
            rep: dict[int, int] = {}
            for lst in lists:
                for rank, (d, u) in enumerate(lst):
                    rrf[d] += 1.0 / (self.rrf_k + rank + 1)
                    rep.setdefault(d, u)  # first list (vector) picks the passage shown
            fused = [(d, rep[d]) for d, _ in sorted(rrf.items(), key=lambda x: -x[1])]

        if self.reranker is not None and fused:
            head = fused[: self.pool]
            scores = self.reranker.scores(query, [self.units[u] for _, u in head])
            head = [p for _, p in sorted(zip(scores, head), key=lambda x: -x[0])]
            fused = head + fused[self.pool :]

        return [self.docs[d].id for d, _ in fused[:k]]
