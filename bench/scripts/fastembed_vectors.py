"""Embed texts with fastembed, for the engine's embedder parity test (#17).

Usage: python fastembed_vectors.py IN.json OUT.json
IN:  {"model": "bge-small", "cache": "<fastembed cache dir>", "passages": [...], "queries": [...]}
OUT: {"passages": [[float, ...], ...], "queries": [[float, ...], ...]}

Runs fastembed exactly as the harness does (rrbench.systems.embed), from local files only,
without the harness's embedding cache.
"""

import json
import sys

import numpy as np
from fastembed import TextEmbedding

from rrbench.systems.embed import ALIASES


def unit(v) -> list[float]:
    v = np.asarray(v, dtype=np.float32)
    return (v / (np.linalg.norm(v) or 1.0)).tolist()


def main(src: str, dst: str) -> None:
    job = json.load(open(src, encoding="utf-8"))
    model = TextEmbedding(
        ALIASES.get(job["model"], job["model"]), cache_dir=job["cache"], local_files_only=True
    )
    passages = [unit(v) for v in model.passage_embed(job["passages"], batch_size=32)]
    queries = [unit(next(iter(model.query_embed([q])))) for q in job["queries"]]
    json.dump({"passages": passages, "queries": queries}, open(dst, "w", encoding="utf-8"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
