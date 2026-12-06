"""The interface every memory system adapter implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from rrbench.datasets import Doc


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
