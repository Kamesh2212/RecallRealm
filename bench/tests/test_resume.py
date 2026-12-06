"""rrbench.run --resume: an interrupted run continues without redoing or losing work."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rrbench import run, splits
from rrbench.datasets import Doc, Instance, Query
from rrbench.systems.base import MemorySystem


def _instances(n: int = 6, queries_per: int = 2) -> list[Instance]:
    out = []
    for i in range(n):
        docs = [Doc(id=f"i{i}-d{j}", unit=f"i{i}-d{j}", text=f"doc {j}") for j in range(3)]
        qs = [Query(id=f"i{i}-q{k}", text="q", gold={f"i{i}-d0"}) for k in range(queries_per)]
        out.append(Instance("locomo", f"inst{i}", docs, qs))
    return out


class FakeSystem(MemorySystem):
    name = "fake"

    def __init__(self, crash_on: str | None = None):
        super().__init__()
        self.crash_on = crash_on
        self.ingested: list[str] = []

    def open(self, workdir: Path) -> None:
        pass

    def ingest(self, docs: list[Doc]) -> None:
        inst = docs[0].id.split("-")[0]
        if inst == self.crash_on:
            raise KeyboardInterrupt  # stands in for a stopped process
        self.ingested.append(inst)
        self.docs = docs

    def search(self, query: str, k: int, query_time: str = "") -> list[str]:
        return [d.id for d in self.docs][:k]


@pytest.fixture
def env(tmp_path, monkeypatch):
    insts = _instances()
    ids = {i.id for i in insts}
    split_file = tmp_path / "splits.json"
    split_file.write_text(json.dumps({"locomo": {"dev": sorted(ids), "test": []}}))
    monkeypatch.setattr(splits, "SPLITS_FILE", split_file)
    monkeypatch.setattr(run, "RESULTS", tmp_path / "results")

    def loader(granularity="session", limit=0, skip=0, ids=None):
        yield from (i for i in insts if ids is None or i.id in ids)

    monkeypatch.setitem(run.DATASETS, "locomo", loader)
    return tmp_path


def _use(monkeypatch, system):
    monkeypatch.setattr(run, "make_system", lambda name: system)


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_interrupted_run_resumes_without_redoing_finished_instances(env, monkeypatch):
    _use(monkeypatch, FakeSystem(crash_on="i3"))
    with pytest.raises(KeyboardInterrupt):
        run.main(["--system", "fake", "--dataset", "locomo"])
    (out,) = (env / "results" / "locomo-session").glob("*.jsonl")
    # Results are flushed per instance, so the three finished instances are on disk.
    assert {r["instance"] for r in _rows(out)} == {"inst0", "inst1", "inst2"}

    resumed = FakeSystem()
    _use(monkeypatch, resumed)
    run.main(["--system", "fake", "--dataset", "locomo", "--resume", str(out)])
    # inst2 was the last one in the file, so it is redone; inst0 and inst1 are kept.
    assert resumed.ingested == ["i2", "i3", "i4", "i5"]
    rows = _rows(out)
    assert len(rows) == 12 and len({r["qid"] for r in rows}) == 12
    summary = json.loads(out.with_suffix(".summary.json").read_text())
    assert summary["instances"] == 6 and summary["resumed_instances"] == 2
    assert summary["queries"] == 12


def test_partial_final_line_is_dropped(env, monkeypatch):
    out = env / "partial.jsonl"
    good = [{"instance": "inst0", "qid": "i0-q0", "latency_ms": 1.0},
            {"instance": "inst1", "qid": "i1-q0", "latency_ms": 1.0}]
    out.write_text("".join(json.dumps(r) + "\n" for r in good) + '{"instance": "inst1", "q')
    assert run.load_for_resume(out) == good[:1]
    assert _rows(out) == good[:1]


def test_resume_refuses_a_file_from_another_split(env, monkeypatch):
    out = env / "other.jsonl"
    rows = [{"instance": "elsewhere", "qid": "x", "latency_ms": 1.0},
            {"instance": "inst0", "qid": "y", "latency_ms": 1.0}]
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    _use(monkeypatch, FakeSystem())
    with pytest.raises(SystemExit):
        run.main(["--system", "fake", "--dataset", "locomo", "--resume", str(out)])
