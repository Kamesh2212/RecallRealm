"""Dev/test split: determinism, balance, disjointness, loader filtering, release gate."""

from __future__ import annotations

import json

import pytest

from rrbench import datasets, run, splits


def _lme_entry(qid: str, qtype: str) -> dict:
    return {
        "question_id": qid,
        "question_type": qtype,
        "question": f"q {qid}?",
        "answer": 7,
        "question_date": "2023/05/30",
        "haystack_session_ids": [f"{qid}-s1", f"{qid}-s2"],
        "haystack_dates": ["2023/05/01", "2023/05/02"],
        "haystack_sessions": [
            [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}],
            [{"role": "user", "content": "the answer is 7"}],
        ],
        "answer_session_ids": [f"{qid}-s2"],
    }


def _lme(n_per_type: int = 7) -> list[dict]:
    out = []
    for t in ("multi-session", "temporal-reasoning", "knowledge-update"):
        for i in range(n_per_type):
            out.append(_lme_entry(f"{t[:4]}{i}", t))
        out.append(_lme_entry(f"{t[:4]}x_abs", t))
    return out


def _locomo(n: int = 4) -> list[dict]:
    return [
        {
            "sample_id": f"conv-{i}",
            "conversation": {
                "session_1_date_time": "1 May 2023",
                "session_1": [{"speaker": "A", "dia_id": "D1:1", "text": "I like tea"}],
            },
            "qa": [{"question": "What does A like?", "answer": "tea", "evidence": ["D1:1"],
                    "category": 1}],
        }
        for i in range(n)
    ]


def test_longmemeval_split_is_deterministic_disjoint_and_complete():
    entries = _lme()
    a, b = splits.split_longmemeval(entries), splits.split_longmemeval(list(reversed(entries)))
    assert a == b
    dev, test = set(a["dev"]), set(a["test"])
    assert not dev & test
    assert dev | test == {e["question_id"] for e in entries}


def test_longmemeval_split_balances_types_and_abstention():
    entries = _lme()
    s = splits.split_longmemeval(entries)
    qtype = {e["question_id"]: e["question_type"] for e in entries}
    for t in set(qtype.values()):
        n_dev = sum(qtype[q] == t and not q.endswith("_abs") for q in s["dev"])
        n_test = sum(qtype[q] == t and not q.endswith("_abs") for q in s["test"])
        assert abs(n_dev - n_test) <= 1
    # Each one-question abstention stratum goes to dev (the odd one rounds up).
    assert sum(q.endswith("_abs") for q in s["dev"]) == 3


def test_different_seed_moves_questions():
    entries = _lme(20)
    assert splits.split_longmemeval(entries, 1) != splits.split_longmemeval(entries, 2)


def test_locomo_split_is_by_conversation():
    s = splits.split_locomo(_locomo(10))
    assert s["dev"] == [f"conv-{i}" for i in range(5)]
    assert s["test"] == [f"conv-{i}" for i in range(5, 10)]


@pytest.fixture
def split_env(tmp_path, monkeypatch):
    lme, loc = _lme(), _locomo()
    (tmp_path / "lme.json").write_text(json.dumps(lme), encoding="utf-8")
    (tmp_path / "loc.json").write_text(json.dumps(loc), encoding="utf-8")
    split_file = tmp_path / "splits.json"
    split_file.write_text(json.dumps(splits.build(lme, loc)), encoding="utf-8")
    monkeypatch.setattr(splits, "SPLITS_FILE", split_file)
    return tmp_path, split_file


def test_loaders_keep_only_the_split(split_env):
    tmp, split_file = split_env
    dev = splits.ids_for("longmemeval", "dev", split_file)
    got = [i.id for i in datasets.longmemeval(path=tmp / "lme.json", ids=dev)]
    assert set(got) == dev
    # skip and limit apply after the split filter
    assert len(list(datasets.longmemeval(path=tmp / "lme.json", ids=dev, skip=1, limit=2))) == 2

    loc_test = splits.ids_for("locomo", "test", split_file)
    got = [i.id for i in datasets.locomo(path=tmp / "loc.json", ids=loc_test)]
    assert got == ["conv-2", "conv-3"]


def test_longmemeval_m_shares_the_longmemeval_split(split_env):
    _, split_file = split_env
    assert splits.ids_for("longmemeval-m", "dev", split_file) == splits.ids_for(
        "longmemeval", "dev", split_file)
    assert splits.ids_for("locomo", "all", split_file) is None


def test_streamed_loader_matches_document_shape(split_env):
    tmp, _ = split_env
    inst = next(datasets.longmemeval(path=tmp / "lme.json", granularity="session"))
    assert [d.id for d in inst.docs] == [f"{inst.id}-s1", f"{inst.id}-s2"]
    assert inst.docs[0].text == "hello"  # user turns only, by default
    assert inst.queries[0].gold == {f"{inst.id}-s2"}
    assert inst.queries[0].answer == "7"


@pytest.mark.parametrize("split", ["test", "all"])
def test_held_out_questions_need_the_release_gate(split):
    with pytest.raises(SystemExit) as e:
        run.main(["--system", "bm25", "--dataset", "locomo", "--split", split])
    assert e.value.code == 2  # argparse error, before anything runs


def test_ranking_metric_pairs_with_primary():
    assert run.ranking_metric("recall_frac@10") == "recall_frac@1"
    assert run.ranking_metric("recall_any@5") == "recall_any@1"
