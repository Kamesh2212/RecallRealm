"""Rank documents with the reference recipe's BM25, for the engine's parity test (#19).

Usage: python bm25_rank.py IN.json OUT.json
IN:  {"k": 10, "namespaces": [{"docs": ["..."], "queries": ["..."]}, ...]}
OUT: {"rankings": [[[[doc index, score], ...] per query] per namespace]}
"""

import json
import sys

from rrbench.systems.recipe import BM25


def main(src: str, dst: str) -> None:
    job = json.load(open(src, encoding="utf-8"))
    k = job["k"]
    out = []
    for ns in job["namespaces"]:
        bm = BM25(ns["docs"])
        per_query = []
        for q in ns["queries"]:
            scores = bm.scores(q)
            best = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
            per_query.append([[i, s] for i, s in best])
        out.append(per_query)
    json.dump({"rankings": out}, open(dst, "w", encoding="utf-8"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
