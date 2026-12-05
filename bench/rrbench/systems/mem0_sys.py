"""Mem0 adapter (open-source `mem0ai`), run fully locally.

Mem0 sends every added conversation through an LLM that extracts "memories"
(facts) and then decides ADD/UPDATE/DELETE against existing ones. Search runs
over those extracted memories. Each memory carries the doc id it came from
(metadata), so its hits map back to sessions for the retrieval track.

Local configuration (defaults; override with env vars):
  RRBENCH_MEM0_LLM       ollama model         (default: qwen3-agent:latest)
  RRBENCH_OLLAMA_URL     ollama URL           (default: http://localhost:11434)
  RRBENCH_MEM0_EMBED     fastembed model      (default: BAAI/bge-small-en-v1.5)
Vector store: embedded Qdrant in the run's workdir.

Privacy: Mem0's PostHog telemetry is ON by default upstream. It is forced off
here before mem0 is imported, and MEM0_DIR points inside the bench cache so
nothing is written to ~/.mem0.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ["MEM0_TELEMETRY"] = "False"
os.environ.setdefault(
    "MEM0_DIR", str(Path(__file__).resolve().parents[2] / ".cache" / "mem0_home")
)

from rrbench.datasets import Doc  # noqa: E402
from rrbench.systems.base import NO_THINK, MemorySystem, require_ollama, strip_think  # noqa: E402


class Mem0System(MemorySystem):
    name = "mem0"
    local_only = True  # with the local defaults above

    def __init__(self) -> None:
        super().__init__()
        self.llm_model = os.environ.get("RRBENCH_MEM0_LLM", "qwen3-agent:latest")
        self.ollama_url = os.environ.get("RRBENCH_OLLAMA_URL", "http://localhost:11434")
        self.embed_model = os.environ.get("RRBENCH_MEM0_EMBED", "BAAI/bge-small-en-v1.5")

    def config(self) -> dict:
        import mem0

        return {"name": self.name, "version": getattr(mem0, "__version__", "?"),
                "llm": f"ollama:{self.llm_model}", "embedder": f"fastembed:{self.embed_model}",
                "vector_store": "qdrant (embedded)", "infer": True, "thinking": not NO_THINK}

    def open(self, workdir: Path) -> None:
        from mem0 import Memory

        from rrbench.systems.embed import ALIASES

        require_ollama(self.ollama_url, self.llm_model)
        workdir.mkdir(parents=True, exist_ok=True)
        model = ALIASES.get(self.embed_model, self.embed_model)
        from fastembed import TextEmbedding

        dims = TextEmbedding.get_embedding_size(model) if hasattr(
            TextEmbedding, "get_embedding_size") else 384
        cfg = {
            "llm": {"provider": "ollama", "config": {
                "model": self.llm_model, "ollama_base_url": self.ollama_url,
                "temperature": 0.0, "max_tokens": 2000}},
            "embedder": {"provider": "fastembed", "config": {
                "model": model, "embedding_dims": dims}},
            "vector_store": {"provider": "qdrant", "config": {
                "collection_name": "bench", "path": str(workdir / "qdrant"),
                "embedding_model_dims": dims, "on_disk": True}},
            "history_db_path": str(workdir / "history.db"),
        }
        self.mem = Memory.from_config(cfg)
        self.user = f"u{time.time_ns()}"
        self._wrap_llm()

    def _wrap_llm(self) -> None:
        llm = self.mem.llm
        orig = llm.generate_response
        cost = self.cost

        def counted(messages, *a, **kw):
            cost.llm_calls += 1
            cost.llm_input_tokens += sum(len(str(m.get("content", ""))) for m in messages) // 4
            out = strip_think(orig(messages, *a, **kw))
            cost.llm_output_tokens += len(str(out)) // 4
            return out

        llm.generate_response = counted

        # Ollama's native switch; mem0's Ollama client does not expose it.
        if NO_THINK:
            chat = llm.client.chat
            llm.client.chat = lambda *a, **kw: chat(*a, **{**kw, "think": False})

    def ingest(self, docs: list[Doc]) -> None:
        failures = 0
        t0 = time.perf_counter()
        for i, d in enumerate(docs, 1):
            # LongMemEval speakers are roles; LoCoMo speakers are names already in the text.
            msgs = [{"role": s if s in ("user", "assistant") else "user", "content": p}
                    for p, s in zip(d.parts or [d.text], d.speakers or ["user"])]
            try:
                self.mem.add(msgs, user_id=self.user, metadata={"doc_id": d.id})
            except Exception as e:  # keep going; record how often extraction fails
                failures += 1
                self.cost.notes["last_error"] = repr(e)[:300]
            print(f"    add {i}/{len(docs)} {d.id}: {time.perf_counter() - t0:.0f}s, "
                  f"llm_calls={self.cost.llm_calls}, failures={failures}", flush=True)
        self.cost.notes["add_failures"] = self.cost.notes.get("add_failures", 0) + failures

    def search(self, query: str, k: int, query_time: str = "") -> list[str]:
        res = self.mem.search(query, top_k=max(k * 3, 30), filters={"user_id": self.user},
                              threshold=0.0)
        hits = res.get("results", res) if isinstance(res, dict) else res
        out, seen, untraced = [], set(), 0
        for h in hits:
            doc = (h.get("metadata") or {}).get("doc_id")
            if not doc:
                untraced += 1
                continue
            if doc not in seen:
                seen.add(doc)
                out.append(doc)
            if len(out) >= k:
                break
        self.cost.notes["untraced_hits"] = self.cost.notes.get("untraced_hits", 0) + untraced
        return out

    def close(self) -> None:
        try:
            self.mem.vector_store.client.close()
        except Exception:
            pass
        self.mem = None
