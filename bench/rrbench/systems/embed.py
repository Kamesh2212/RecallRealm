"""Local ONNX embedding and reranking (fastembed), with a persistent cache.

Embeddings are cached by (model, kind, sha1(text)) in SQLite, because the
LongMemEval haystacks reuse the same sessions across many questions.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
from pathlib import Path

import numpy as np

CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache"

ALIASES = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-small": "BAAI/bge-small-en-v1.5",
    "bge-base": "BAAI/bge-base-en-v1.5",
    "nomic": "nomic-ai/nomic-embed-text-v1.5",
    "arctic-m": "snowflake/snowflake-arctic-embed-m",
    "jina-small": "jinaai/jina-embeddings-v2-small-en",
    "mxbai": "mixedbread-ai/mxbai-embed-large-v1",
}
RERANK_ALIASES = {
    "ms-minilm": "Xenova/ms-marco-MiniLM-L-6-v2",
    "bge-rerank": "BAAI/bge-reranker-base",
    "jina-turbo": "jinaai/jina-reranker-v1-turbo-en",
    "jina-v2": "jinaai/jina-reranker-v2-base-multilingual",
}


def _threads() -> int:
    return int(os.environ.get("RRBENCH_THREADS", os.cpu_count() or 4))


class Embedder:
    _models: dict[str, object] = {}
    _lock = threading.Lock()

    def __init__(self, model: str):
        self.model = ALIASES.get(model, model)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(CACHE_DIR / "embeddings.sqlite", check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS emb(model TEXT, kind TEXT, h TEXT, v BLOB,"
            " PRIMARY KEY(model, kind, h))"
        )
        self.cache_hits = 0
        self.computed = 0

    def _get_model(self):
        with self._lock:
            if self.model not in self._models:
                from fastembed import TextEmbedding

                self._models[self.model] = TextEmbedding(
                    self.model, cache_dir=str(CACHE_DIR / "models"), threads=_threads()
                )
            return self._models[self.model]

    def _embed(self, texts: list[str], kind: str) -> np.ndarray:
        hs = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
        found: dict[str, np.ndarray] = {}
        for i in range(0, len(hs), 500):
            chunk = hs[i : i + 500]
            q = ",".join("?" * len(chunk))
            for h, v in self.db.execute(
                f"SELECT h, v FROM emb WHERE model=? AND kind=? AND h IN ({q})",
                [self.model, kind, *chunk],
            ):
                found[h] = np.frombuffer(v, dtype=np.float32)
        missing = [(h, t) for h, t in zip(hs, texts) if h not in found]
        self.cache_hits += len(texts) - len(missing)
        if missing:
            m = self._get_model()
            uniq = dict(missing)
            mt = list(uniq.values())
            gen = m.query_embed(mt) if kind == "query" else m.passage_embed(mt, batch_size=32)
            vecs = [np.asarray(v, dtype=np.float32) for v in gen]
            self.computed += len(vecs)
            rows = []
            for h, v in zip(uniq.keys(), vecs):
                v = v / (np.linalg.norm(v) or 1.0)
                found[h] = v
                rows.append((self.model, kind, h, v.tobytes()))
            self.db.executemany("INSERT OR REPLACE INTO emb VALUES (?,?,?,?)", rows)
            self.db.commit()
        return np.stack([found[h] for h in hs]) if hs else np.zeros((0, 1), np.float32)

    def passages(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "passage")

    def query(self, text: str) -> np.ndarray:
        # Never cached: query embedding is part of search latency.
        v = np.asarray(next(iter(self._get_model().query_embed([text]))), dtype=np.float32)
        return v / (np.linalg.norm(v) or 1.0)


class Reranker:
    _models: dict[str, object] = {}

    def __init__(self, model: str):
        self.model = RERANK_ALIASES.get(model, model)

    def _get(self):
        if self.model not in self._models:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._models[self.model] = TextCrossEncoder(
                self.model, cache_dir=str(CACHE_DIR / "models"), threads=_threads()
            )
        return self._models[self.model]

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._get().rerank(query, texts, batch_size=16)]
