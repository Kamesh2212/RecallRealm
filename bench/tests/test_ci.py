"""The reduced CI suite (#6): names, suite ids, `--ids`, the regression check and data fetching."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rrbench import run, splits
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
    test_id = sorted(splits.ids_for("longmemeval", "test"))[0]
    for ids, message in (([test_id], "outside the dev split"), ([], "lists no ids")):
        f.write_text(json.dumps(ids), encoding="utf-8")
        with pytest.raises(SystemExit):
            run.main(["--system", "recallrealm", "--dataset", "longmemeval", "--ids", str(f)])
        assert message in capsys.readouterr().err
