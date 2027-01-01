"""RecallRealm itself, through its Python binding (`recallrealm`, built from crates/rr-py).

Spec syntax (for --system):  recallrealm:key=value,key=value

  embed=bge-small   models.embedder (`none`: no embedder, BM25 only)
  w_bm25=1          retrieval.w_bm25 (0 turns the BM25 list off)
  w_vector=1        retrieval.w_vector
  chunk=800         chunking.max_chars
  pool=50           retrieval.pool: sources each list keeps before fusion
  rrf_k=60          retrieval.rrf_k
  agg=max           retrieval.aggregation (max | top2)
  rerank=ms-minilm  models.reranker (`none`: no reranker)
  depth=20          retrieval.rerank_depth: fused sources the reranker rescores (0: off)
  maxtok=0          retrieval.rerank_max_tokens: tokens per reranked pair (0: model maximum)
  rbudget=3500      retrieval.rerank_budget_tokens: tokens reranked per search (0: no budget)
  profile=quality   retrieval.profile (quality | fast; fast skips the reranker)
  mmr=0.7           retrieval.mmr_lambda: packing's relevance/novelty trade-off (1: no MMR)
  merge=1           retrieval.merge_spans (0 | 1)
  pack=engine       the budget track's context: `engine` (Engine.pack) or `topk` (plain
                    top-k of `search`, truncated)

Keys left out keep the engine's defaults. `recallrealm` is imported only when a run opens the
system, so the harness and its tests work without the binding installed.
"""

from __future__ import annotations

import json
from pathlib import Path

from rrbench.datasets import Doc
from rrbench.systems.base import MemorySystem

NAMESPACE = "bench"


def parse_spec(spec: str) -> dict:
    """The engine config overrides for a `recallrealm:` spec (without the prefix)."""
    opts = dict(kv.split("=", 1) for kv in spec.split(",") if kv)
    cfg: dict = {}

    def put(section: str, key: str, value) -> None:
        cfg.setdefault(section, {})[key] = value

    for key, value in opts.items():
        if key == "embed":
            put("models", "embedder", None if value == "none" else value)
        elif key in ("w_bm25", "w_vector"):
            put("retrieval", key, float(value))
        elif key == "chunk":
            put("chunking", "max_chars", int(value))
        elif key == "pool":
            put("retrieval", "pool", int(value))
        elif key == "rrf_k":
            put("retrieval", "rrf_k", float(value))
        elif key == "agg":
            if value not in ("max", "top2"):
                raise SystemExit(f"recallrealm: agg must be max or top2, not {value!r}")
            put("retrieval", "aggregation", value)
        elif key == "rerank":
            put("models", "reranker", None if value == "none" else value)
        elif key == "depth":
            put("retrieval", "rerank_depth", int(value))
        elif key == "maxtok":
            put("retrieval", "rerank_max_tokens", int(value))
        elif key == "rbudget":
            put("retrieval", "rerank_budget_tokens", int(value))
        elif key == "profile":
            if value not in ("quality", "fast"):
                raise SystemExit(f"recallrealm: profile must be quality or fast, not {value!r}")
            put("retrieval", "profile", value)
        elif key == "mmr":
            put("retrieval", "mmr_lambda", float(value))
        elif key == "merge":
            if value not in ("0", "1"):
                raise SystemExit(f"recallrealm: merge must be 0 or 1, not {value!r}")
            put("retrieval", "merge_spans", value == "1")
        elif key == "pack":
            # How the adapter packs, not an engine setting.
            if value not in ("engine", "topk"):
                raise SystemExit(f"recallrealm: pack must be engine or topk, not {value!r}")
        else:
            raise SystemExit(f"recallrealm: unknown option {key!r}")
    return cfg


class RecallRealmSystem(MemorySystem):
    def __init__(self, spec: str, name: str | None = None):
        super().__init__()
        self.spec = spec
        self.overrides = parse_spec(spec)
        self.top_k = "pack=topk" in spec.split(",")
        self.name = name or (f"recallrealm[{spec}]" if spec else "recallrealm")
        self.engine = None
        self._config: dict | None = None

    def config(self) -> dict:
        return {"name": self.name, "spec": self.spec, "engine": self._config or self.overrides}

    def open(self, workdir: Path) -> None:
        import recallrealm

        self.engine = recallrealm.Engine(str(Path(workdir) / "rr"), self.overrides)
        self._config = json.loads(self.engine.config_json())
        self._config["version"] = getattr(recallrealm, "__version__", None)

    def ingest(self, docs: list[Doc]) -> None:
        batch = [
            {"id": d.id, "text": d.text, "time": d.time, "parts": d.parts, "speakers": d.speakers}
            for d in docs
        ]
        self.engine.ingest(NAMESPACE, batch)
        while self.engine.run_jobs() > 0:
            pass

    def search(self, query: str, k: int, query_time: str = "") -> list[str]:
        return self.engine.search(NAMESPACE, query, k, query_time)

    def pack(self, query: str, budget: int, query_time: str = "") -> list[tuple[str, str]]:
        if self.top_k:
            return super().pack(query, budget, query_time)
        passages = self.engine.pack(NAMESPACE, query, budget, query_time)
        return [(p["source"], p["text"]) for p in passages]

    def close(self) -> None:
        if self.engine is not None:
            self.engine.close()
            self.engine = None
