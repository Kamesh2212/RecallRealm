"""Build the 10k / 100k / 1M scale corpora into data/corpora/ (issue #5).

    python scripts/build_corpora.py            # all three
    python scripts/build_corpora.py 1m         # one size
"""

from __future__ import annotations

import json
import sys

from rrbench import corpus
from rrbench.datasets import DATA_DIR

SIZES = {"10k": 10_000, "100k": 100_000, "1m": 1_000_000}

for name in sys.argv[1:] or SIZES:
    m = corpus.generate(DATA_DIR / "corpora" / f"corpus-{name}", SIZES[name], corpus.SEED,
                        DATA_DIR / "longmemeval_m_cleaned.json", DATA_DIR / "locomo10.json",
                        corpus.default_code_roots(), 1000)
    print(name, json.dumps({k: m[k] for k in ("build_seconds", "chunks_nominal", "sources",
                                              "synthetic_chunks", "chunks_by_kind",
                                              "chunks_by_namespace")}), flush=True)
