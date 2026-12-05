"""Graphiti adapter (the open-source engine behind Zep), run fully locally.

Graphiti turns each added episode (a session) into a temporal knowledge graph
with an LLM: it extracts entities and fact edges, deduplicates them and sets
validity intervals. Search is hybrid (BM25 + vector + graph) over fact edges.
Every edge lists the episodes it came from, which map back to doc ids.

Local configuration:
  graph store   embedded Relate store in the run's workdir (no Docker needed)
  LLM           Ollama through its OpenAI-compatible endpoint
                RRBENCH_GRAPHITI_LLM (default qwen3-agent:latest), RRBENCH_OLLAMA_URL
  embedder      fastembed (RRBENCH_GRAPHITI_EMBED, default bge-small)
  reranker      fastembed cross-encoder (ms-marco MiniLM)

Privacy: Graphiti's PostHog telemetry is ON by default upstream; it is forced
off here before graphiti_core is imported.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["GRAPHITI_TELEMETRY_ENABLED"] = "false"
# Graphiti fires up to 20 LLM requests at once; a single local GPU serves them one at a
# time, so queued requests time out and retry. One at a time matches the hardware.
os.environ.setdefault("SEMAPHORE_LIMIT", "1")

MAX_TOKENS = int(os.environ.get("RRBENCH_GRAPHITI_MAX_TOKENS", "4096"))
CALL_TIMEOUT_S = float(os.environ.get("RRBENCH_GRAPHITI_CALL_TIMEOUT", "600"))

from rrbench.datasets import Doc  # noqa: E402
from rrbench.systems.base import NO_THINK, MemorySystem, require_ollama  # noqa: E402
from rrbench.systems.embed import Embedder, Reranker  # noqa: E402


INT_LIST_MAX = int(os.environ.get("RRBENCH_GRAPHITI_INT_LIST_MAX", "16"))


def guard_schema(node, cap: int = INT_LIST_MAX):
    """Add maxItems to integer-list fields of a JSON schema, in place.

    Small local models can loop on fields like episode_indices ("0, 1, 2, ...
    829") until the token cap. Ollama turns the schema into a llama.cpp grammar,
    which enforces maxItems during decoding. Prompts are left untouched; with
    one episode per add_episode call the only valid value is [0], so the cap
    never removes a correct answer.
    """
    if isinstance(node, dict):
        if (node.get("type") == "array" and isinstance(node.get("items"), dict)
                and node["items"].get("type") == "integer" and "maxItems" not in node):
            node["maxItems"] = cap
        for v in node.values():
            guard_schema(v, cap)
    elif isinstance(node, list):
        for v in node:
            guard_schema(v, cap)
    return node


def parse_time(s: str) -> datetime:
    s = (s or "").strip()
    for fmt, cleaned in (
        ("%Y/%m/%d %H:%M", re.sub(r"\s*\(\w+\)\s*", " ", s)),  # 2023/05/20 (Sat) 02:21
        ("%I:%M %p on %d %B, %Y", s),  # 1:56 pm on 8 May, 2023
    ):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return datetime.now(timezone.utc)


class GraphitiSystem(MemorySystem):
    name = "graphiti"
    local_only = True

    def __init__(self) -> None:
        super().__init__()
        self.llm_model = os.environ.get("RRBENCH_GRAPHITI_LLM", "qwen3-agent:latest")
        self.base_url = os.environ.get("RRBENCH_OLLAMA_URL", "http://localhost:11434") + "/v1"
        self.embed_name = os.environ.get("RRBENCH_GRAPHITI_EMBED", "bge-small")

    def config(self) -> dict:
        import graphiti_core

        return {"name": self.name, "version": getattr(graphiti_core, "__version__", "?"),
                "llm": f"ollama:{self.llm_model}", "embedder": self.embed_name,
                "store": "relate (embedded)", "reranker": "ms-marco-MiniLM-L-6-v2",
                "thinking": not NO_THINK, "max_tokens": MAX_TOKENS,
                "call_timeout_s": CALL_TIMEOUT_S,
                "concurrency": int(os.environ["SEMAPHORE_LIMIT"])}

    def _clients(self):
        from graphiti_core.cross_encoder.client import CrossEncoderClient
        from graphiti_core.embedder.client import EmbedderClient
        from graphiti_core.llm_client.config import LLMConfig
        from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient

        emb = Embedder(self.embed_name)
        rr = Reranker("ms-minilm")
        cost = self.cost

        class FastEmbedder(EmbedderClient):
            async def create(self, input_data):
                text = input_data if isinstance(input_data, str) else str(input_data)
                return emb.passages([text])[0].tolist()

            async def create_batch(self, input_data_list):
                return [v.tolist() for v in emb.passages(list(input_data_list))]

        class FastReranker(CrossEncoderClient):
            async def rank(self, query, passages):
                scores = rr.scores(query, passages) if passages else []
                return sorted(zip(passages, scores), key=lambda x: -x[1])

        llm = OpenAIGenericClient(
            config=LLMConfig(api_key="ollama", model=self.llm_model, small_model=self.llm_model,
                             base_url=self.base_url, temperature=0.0)
        )
        orig = llm._generate_response

        t_start = time.perf_counter()

        async def counted(*a, **kw):
            cost.llm_calls += 1
            t0 = time.perf_counter()
            try:
                return await orig(*a, **kw)
            finally:
                print(f"      llm call {cost.llm_calls}: {time.perf_counter() - t0:.0f}s "
                      f"(total {time.perf_counter() - t_start:.0f}s)", flush=True)

        llm._generate_response = counted

        # A small local model can loop until Graphiti's 16k-token default; cap each
        # reply and time out stuck calls. Ollama's OpenAI endpoint honours
        # reasoning_effort="none" (turns Qwen3 thinking off).
        # No hidden retries: a timed-out call must show up, not silently run 3x.
        llm.client = llm.client.with_options(max_retries=0)
        create = llm.client.chat.completions.create
        trace = self.trace_path

        async def bounded(*a, **kw):
            import json

            kw["max_tokens"] = min(int(kw.get("max_tokens") or MAX_TOKENS), MAX_TOKENS)
            kw.setdefault("timeout", CALL_TIMEOUT_S)
            if NO_THINK:
                kw["reasoning_effort"] = "none"
            if isinstance(kw.get("response_format"), dict):
                guard_schema(kw["response_format"])
            t0 = time.perf_counter()
            rec = {"messages": kw.get("messages"), "max_tokens": kw["max_tokens"],
                   "response_format": str(kw.get("response_format"))[:300]}
            try:
                resp = await create(*a, **kw)
                rec["reply"] = resp.choices[0].message.content
                rec["finish"] = resp.choices[0].finish_reason
                rec["usage"] = resp.usage.model_dump() if resp.usage else None
                return resp
            except Exception as e:
                rec["error"] = repr(e)[:300]
                raise
            finally:
                rec["seconds"] = round(time.perf_counter() - t0, 1)
                if trace:
                    with open(trace, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, default=str) + "\n")
                print(f"        request: {rec['seconds']}s finish={rec.get('finish')} "
                      f"usage={rec.get('usage')} error={rec.get('error', '')[:80]}", flush=True)

        llm.client.chat.completions.create = bounded
        return llm, FastEmbedder(), FastReranker()

    def open(self, workdir: Path) -> None:
        from graphiti_core import Graphiti
        from graphiti_core.driver.relate_driver import RelateDriver

        require_ollama(self.base_url[: -len("/v1")], self.llm_model)
        workdir.mkdir(parents=True, exist_ok=True)
        self.loop = asyncio.new_event_loop()
        self.trace_path = Path(__file__).resolve().parents[2] / "results" / "graphiti-llm-trace.jsonl"
        llm, emb, rr = self._clients()
        driver = RelateDriver(str(workdir / "graph.relate"))
        self.g = Graphiti(graph_driver=driver, llm_client=llm, embedder=emb, cross_encoder=rr)
        self.loop.run_until_complete(self.g.build_indices_and_constraints())
        self.group = f"g{time.time_ns()}"
        self.episode_doc: dict[str, str] = {}

    def ingest(self, docs: list[Doc]) -> None:
        from graphiti_core.nodes import EpisodeType

        failures = 0
        t0 = time.perf_counter()
        for i, d in enumerate(sorted(docs, key=lambda d: parse_time(d.time)), 1):
            try:
                res = self.loop.run_until_complete(self.g.add_episode(
                    name=d.id, episode_body=d.text, source_description="conversation",
                    reference_time=parse_time(d.time), source=EpisodeType.message,
                    group_id=self.group))
                self.episode_doc[res.episode.uuid] = d.id
            except Exception as e:
                failures += 1
                self.cost.notes["last_error"] = repr(e)[:300]
            print(f"    add {i}/{len(docs)} {d.id}: {time.perf_counter() - t0:.0f}s, "
                  f"llm_calls={self.cost.llm_calls}, failures={failures}", flush=True)
        self.cost.notes["add_failures"] = self.cost.notes.get("add_failures", 0) + failures

    def search(self, query: str, k: int, query_time: str = "") -> list[str]:
        edges = self.loop.run_until_complete(
            self.g.search(query, group_ids=[self.group], num_results=max(k * 3, 30)))
        out, seen, untraced = [], set(), 0
        for e in edges:
            docs = [self.episode_doc[u] for u in (e.episodes or []) if u in self.episode_doc]
            if not docs:
                untraced += 1
            for doc in docs:
                if doc not in seen:
                    seen.add(doc)
                    out.append(doc)
            if len(out) >= k:
                break
        self.cost.notes["untraced_hits"] = self.cost.notes.get("untraced_hits", 0) + untraced
        return out[:k]

    def close(self) -> None:
        try:
            self.loop.run_until_complete(self.g.close())
        except Exception:
            pass
        self.loop.close()
