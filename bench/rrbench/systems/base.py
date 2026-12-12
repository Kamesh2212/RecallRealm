"""The interface every memory system adapter implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from rrbench.budget import truncate
from rrbench.datasets import Doc

#: Docs the default `pack` ranks; enough to fill the largest budget.
PACK_DOCS = 50


@dataclass
class Cost:
    notes: dict = field(default_factory=dict)


class MemorySystem(ABC):
    """One memory system under test.

    Lifecycle per instance: open(workdir) → ingest(docs) → search(...)* → close().
    `search` returns doc ids (any granularity), best first. Systems run fully
    locally and use no LLM.
    """

    name: str = "base"
    #: True when the system makes no network calls in this configuration.
    local_only: bool = True

    def __init__(self) -> None:
        self.cost = Cost()
        #: Text of every ingested doc by id, set by the budget track for the default `pack`.
        self.texts: dict[str, str] = {}

    def config(self) -> dict:
        """Everything needed to reproduce this run (models, parameters, versions)."""
        return {"name": self.name}

    @abstractmethod
    def open(self, workdir: Path) -> None: ...

    @abstractmethod
    def ingest(self, docs: list[Doc]) -> None: ...

    @abstractmethod
    def search(self, query: str, k: int, query_time: str = "") -> list[str]: ...

    def pack(self, query: str, budget: int, query_time: str = "") -> list[tuple[str, str]]:
        """The context for `query` within `budget` tokens, as (doc id, text). By default the
        plain top-k: whole docs in rank order, truncated."""
        ranked = self.search(query, PACK_DOCS, query_time)
        return truncate([(d, self.texts[d]) for d in ranked], budget)

    def close(self) -> None:
        pass
