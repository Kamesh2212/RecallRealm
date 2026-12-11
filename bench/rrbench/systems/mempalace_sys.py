"""MemPalace adapter: its real storage and search code, in a throwaway palace.

Two modes:
- "mempalace":     docs are chunked by MemPalace's own miner chunker into drawers,
                   searched with `search_memories` (its production hybrid search:
                   vector + BM25 + closet boosts). This is MemPalace as users run it.
- "mempalace-raw": one drawer per doc, the setup of its published benchmark runs.

Isolation: MEMPALACE_CONFIG_DIR and the palace path point into the run's workdir,
so the user's real palace and config are never opened.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from rrbench.budget import truncate
from rrbench.datasets import Doc
from rrbench.systems.base import MemorySystem

#: Drawers fetched for packing; 8000 tokens are about 40 of them.
PACK_DRAWERS = 200


class MemPalaceSystem(MemorySystem):
    local_only = True

    def __init__(self, mode: str = "mempalace"):
        super().__init__()
        self.name = mode
        self.chunked = mode == "mempalace"

    def config(self) -> dict:
        import mempalace

        return {"name": self.name, "version": getattr(mempalace, "__version__", "?"),
                "chunked": self.chunked}

    def open(self, workdir: Path) -> None:
        workdir.mkdir(parents=True, exist_ok=True)
        os.environ["MEMPALACE_CONFIG_DIR"] = str(workdir / "config")
        os.environ.pop("MEMPALACE_PALACE_PATH", None)
        os.environ.pop("MEMPALACE_PALACE", None)
        self.palace = str(workdir / f"palace_{time.time_ns()}")
        from mempalace.palace import get_collection

        self.col = get_collection(self.palace, create=True)

    def ingest(self, docs: list[Doc]) -> None:
        from mempalace import miner

        ids, documents, metas = [], [], []
        for d in docs:
            if self.chunked:
                chunks = miner.chunk_text(d.text, d.id) or [{"content": d.text, "chunk_index": 0}]
            else:
                chunks = [{"content": d.text, "chunk_index": 0}]
            for c in chunks:
                idx = c["chunk_index"]
                ids.append(miner.make_drawer_id_from_chunk("bench", "general", d.id, idx))
                documents.append(c["content"])
                metas.append(
                    miner._build_drawer_metadata(
                        "bench", "general", d.id, idx, "rrbench", c["content"], None,
                        line_start=c.get("line_start"), line_end=c.get("line_end"),
                    )
                )
        for i in range(0, len(ids), 256):
            self.col.upsert(
                ids=ids[i : i + 256], documents=documents[i : i + 256], metadatas=metas[i : i + 256]
            )
        self.cost.notes["drawers"] = self.cost.notes.get("drawers", 0) + len(ids)

    def search(self, query: str, k: int, query_time: str = "") -> list[str]:
        from mempalace.searcher import search_memories

        n = min(max(k * 5, 50), 200) if self.chunked else k
        res = search_memories(query, self.palace, n_results=n)
        out, seen = [], set()
        for hit in res.get("results", []):
            src = hit.get("source_file") or (hit.get("metadata") or {}).get("source_file")
            if src and src not in seen:
                seen.add(src)
                out.append(src)
            if len(out) >= k:
                break
        if res.get("error"):
            self.cost.notes["errors"] = self.cost.notes.get("errors", 0) + 1
        return out

    def pack(self, query: str, budget: int, query_time: str = "") -> list[tuple[str, str]]:
        """Its drawers' own text in rank order, truncated to the budget."""
        from mempalace.searcher import search_memories

        res = search_memories(query, self.palace, n_results=PACK_DRAWERS)
        if res.get("error"):
            self.cost.notes["errors"] = self.cost.notes.get("errors", 0) + 1
        items = []
        for hit in res.get("results", []):
            src = hit.get("source_file") or (hit.get("metadata") or {}).get("source_file")
            items.append((src, hit["text"]))
        return truncate(items, budget)

    def close(self) -> None:
        self.col = None
