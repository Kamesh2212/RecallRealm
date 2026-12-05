"""Replay a traced Graphiti edge-extraction request against Ollama, with the schema guard.

    .venv-graphiti/Scripts/python scripts/replay_graphiti_call.py [trace_line_index]
"""

import json
import sys
import time
from pathlib import Path

from graphiti_core.prompts.extract_edges import ExtractedEdges
from openai import OpenAI

from rrbench.systems.graphiti_sys import guard_schema

idx = int(sys.argv[1]) if len(sys.argv) > 1 else 1
trace = Path(__file__).resolve().parents[1] / "results" / "graphiti-llm-trace.jsonl"
rec = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()][idx]

fmt = {"type": "json_schema", "json_schema": {"name": "ExtractedEdges",
                                              "schema": ExtractedEdges.model_json_schema()}}
guard_schema(fmt)
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama", max_retries=0)
t0 = time.perf_counter()
r = client.chat.completions.create(model="qwen3-agent:latest", messages=rec["messages"],
                                   temperature=0.0, max_tokens=4096, timeout=1200,
                                   response_format=fmt, reasoning_effort="none")
out = r.choices[0].message.content
print(f"{time.perf_counter() - t0:.0f}s finish={r.choices[0].finish_reason} "
      f"tokens={r.usage.completion_tokens}")
edges = json.loads(out)["edges"]
print(f"{len(edges)} edges; episode_indices: {[e['episode_indices'] for e in edges]}")
for e in edges[:5]:
    print(" -", e["fact"])
