"""Brute-force top-k with numpy, for the exact-search parity test (rr-core tests/search.rs).

Usage: exact_topk.py DIR DIM K

Reads DIR/base.f16 (row i is chunk rowid i + 1, little-endian f16) and DIR/queries.f32, and
prints one line per query: "rowid:score" pairs, best first, ties by rowid.
"""

import sys
from pathlib import Path

import numpy as np


def main() -> None:
    d, dim, k = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    base = np.fromfile(d / "base.f16", dtype="<f2").reshape(-1, dim).astype(np.float64)
    queries = np.fromfile(d / "queries.f32", dtype="<f4").reshape(-1, dim).astype(np.float64)
    scores = queries @ base.T
    rowids = np.arange(1, base.shape[0] + 1)
    for row in scores:
        order = np.lexsort((rowids, -row))[:k]
        print(" ".join(f"{rowids[i]}:{row[i]:.9f}" for i in order))


if __name__ == "__main__":
    main()
