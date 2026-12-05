"""The interface every memory system adapter implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from rrbench.datasets import Doc


@dataclass
class Cost:
    llm_calls: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    notes: dict = field(default_factory=dict)


class MemorySystem(ABC):
    """One memory system under test.

    Lifecycle per instance: open(workdir) → ingest(docs) → search(...)* → close().
    `search` returns doc ids (any granularity), best first. Systems that store
    derived memories (facts, graph edges) must map each hit back to the doc it
    came from; hits that cannot be traced are dropped and counted in cost.notes.
    """

    name: str = "base"
    #: True when the system makes no network or LLM calls in this configuration.
    local_only: bool = True

    def __init__(self) -> None:
        self.cost = Cost()

    def config(self) -> dict:
        """Everything needed to reproduce this run (models, parameters, versions)."""
        return {"name": self.name}

    @abstractmethod
    def open(self, workdir: Path) -> None: ...

    @abstractmethod
    def ingest(self, docs: list[Doc]) -> None: ...

    @abstractmethod
    def search(self, query: str, k: int, query_time: str = "") -> list[str]: ...

    def close(self) -> None:
        pass


def require_ollama(base_url: str, model: str) -> None:
    """Fail fast when the local LLM runtime or model is missing."""
    import json
    import urllib.request

    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/api/tags", timeout=5) as r:
            names = {m["name"] for m in json.load(r).get("models", [])}
    except OSError as e:
        raise SystemExit(f"Ollama is not reachable at {base_url}: {e}. Start it with `ollama serve`.")
    if model not in names and f"{model}:latest" not in names:
        raise SystemExit(f"Ollama model {model!r} not found; available: {sorted(names)}")


#: Qwen3 models "think" before answering by default, which is slow and not what
#: competitors' published setups use (non-reasoning models such as gpt-4o-mini).
#: Set RRBENCH_THINK=1 to keep thinking on.
NO_THINK = __import__("os").environ.get("RRBENCH_THINK", "0") != "1"


def strip_think(text):
    """Remove a leading <think>…</think> block from a model reply."""
    import re

    if isinstance(text, str):
        return re.sub(r"^\s*<think>.*?</think>\s*", "", text, flags=re.S)
    return text
