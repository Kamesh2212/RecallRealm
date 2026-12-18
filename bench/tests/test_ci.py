"""The reduced CI suite (#6): names, suite ids, `--ids`, the regression check and data fetching."""

from __future__ import annotations

from rrbench.registry import make_system
from rrbench.systems.recallrealm_sys import RecallRealmSystem


def test_bare_recallrealm_name():
    s = make_system("recallrealm")
    assert isinstance(s, RecallRealmSystem)
    assert s.overrides == make_system("recallrealm:").overrides == {}
    assert s.name == make_system("recallrealm:").name == "recallrealm"
