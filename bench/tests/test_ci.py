"""The reduced CI suite (#6): names, suite ids, `--ids`, the regression check and data fetching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from rrbench import ci, fetch, run, splits
from rrbench.registry import make_system
from rrbench.systems.recallrealm_sys import RecallRealmSystem

SUITE = json.loads((Path(__file__).parent.parent / "ci_suite.json").read_text(encoding="utf-8"))


def test_bare_recallrealm_name():
    s = make_system("recallrealm")
    assert isinstance(s, RecallRealmSystem)
    assert s.overrides == make_system("recallrealm:").overrides == {}
    assert s.name == make_system("recallrealm:").name == "recallrealm"


def test_ci_suite_ids_are_dev_and_stratified():
    loc = SUITE["locomo"]["ids"]
    assert loc == ["conv-26", "conv-30"]
    assert set(loc) <= splits.ids_for("locomo", "dev")

    strata = SUITE["longmemeval"]["strata"]
    lme = [i for ids in strata.values() for i in ids]
    dev = splits.ids_for("longmemeval", "dev")
    assert len(lme) == len(set(lme)) == 100
    assert set(lme) <= dev
    # Every question type, answerable and abstention apart, with abstention in proportion.
    assert all(i.endswith("_abs") == key.endswith("_abs") for key, v in strata.items() for i in v)
    assert len({k.removesuffix("_abs") for k in strata}) == 6
    share = sum(i.endswith("_abs") for i in dev) / len(dev)
    assert abs(sum(i.endswith("_abs") for i in lme) - 100 * share) <= 1


def test_ids_outside_split_refused(tmp_path, capsys):
    f = tmp_path / "ids.json"
    test_id = min(splits.ids_for("longmemeval", "test"))
    for ids, message in (([test_id], "outside the dev split"), ([], "lists no ids")):
        f.write_text(json.dumps(ids), encoding="utf-8")
        with pytest.raises(SystemExit):
            run.main(["--system", "recallrealm", "--dataset", "longmemeval", "--ids", str(f)])
        assert message in capsys.readouterr().err


def _part(**over) -> dict:
    values = {
        "instances": 2,
        "queries": 300,
        "metric": "recall_frac@10",
        "primary": 0.8,
        "mrr": 0.6,
        "query_ms_p95": 100.0,
    }
    return {**values, **over}


def _check(**over) -> list[str]:
    return ci.check({"locomo": _part()}, {"locomo": _part(**over)})


def test_check_passes_within_tolerance():
    assert _check() == []
    assert _check(primary=0.785, mrr=0.585, query_ms_p95=150.0) == []
    assert _check(primary=0.9, mrr=0.9, query_ms_p95=1.0) == []


def test_check_fails_on_recall_drop():
    assert "recall_frac@10 fell" in _check(primary=0.784)[0]


def test_check_fails_on_mrr_drop():
    assert "MRR fell" in _check(mrr=0.584)[0]


def test_check_fails_on_slow_p95():
    assert "p95" in _check(query_ms_p95=150.1)[0]


def test_changed_suite_fails():
    assert "suite changed" in _check(queries=299)[0]
    assert "suite changed" in _check(instances=3)[0]


@pytest.fixture
def stub_parts(monkeypatch, tmp_path):
    """`ci.main` without an engine: canned values and a baseline path of its own."""
    path = tmp_path / "ci_baseline.json"
    monkeypatch.setattr(ci, "BASELINE_FILE", path)
    monkeypatch.setattr(ci, "run_part", lambda system, part, suite: _part())
    return path


def test_missing_baseline_fails(stub_parts, capsys):
    values = {"locomo": _part(), "longmemeval": _part()}
    for content in (None, {"locomo": _part()}):
        if content is not None:
            stub_parts.write_text(json.dumps(content), encoding="utf-8")
        with pytest.raises(SystemExit) as e:
            ci.main([])
        assert e.value.code == 1
        out = capsys.readouterr().out
        assert "longmemeval: no baseline entry" in out
        assert json.dumps(values, indent=2) in out
    # The baseline is never written by a run.
    assert json.loads(stub_parts.read_text(encoding="utf-8")) == {"locomo": _part()}
    stub_parts.write_text(json.dumps(values), encoding="utf-8")
    ci.main([])
    assert "PASSED" in capsys.readouterr().out


def test_fetch_rejects_wrong_hash(tmp_path):
    source = tmp_path / "source.json"
    source.write_bytes(b"[]")
    dest = tmp_path / "data" / "out.json"
    with pytest.raises(SystemExit, match="expected 000"):
        fetch.fetch(source.as_uri(), "0" * 64, dest)
    assert list(dest.parent.iterdir()) == []

    good = hashlib.sha256(b"[]").hexdigest()
    fetch.fetch(source.as_uri(), good, dest)
    assert dest.read_bytes() == b"[]"
    # Present with the right hash: nothing is downloaded again.
    source.unlink()
    fetch.fetch(source.as_uri(), good, dest)
