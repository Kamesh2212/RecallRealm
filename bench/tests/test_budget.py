"""The budget track (#26): token estimate, truncation, turn-level gold and its scoring."""

import json
from pathlib import Path

from rrbench.budget import estimate_tokens, score, truncate
from rrbench.datasets import Doc, locomo, longmemeval

FIXTURE = Path(__file__).parent / "fixtures" / "estimate_tokens.json"


def test_estimate_tokens_matches_rust():
    # The Rust test `estimate_tokens_matches_rrbench` reads the same file.
    for text, tokens in json.loads(FIXTURE.read_text(encoding="utf-8")):
        assert estimate_tokens(text) == tokens, text


def test_truncate_cuts_last_item():
    items = [("a", "x" * 8), ("b", "y" * 20), ("c", "z" * 4)]
    assert truncate(items, 4) == [("a", "x" * 8), ("b", "y" * 8)]
    assert truncate(items, 2) == [("a", "x" * 8)]
    assert truncate(items, 100) == items
    assert truncate(items, 0) == []


def test_locomo_evidence_maps_to_turns(tmp_path):
    session = lambda n, k: [
        {"speaker": "A", "dia_id": f"D{n}:{i}", "text": f"turn {n}.{i}"} for i in range(1, k + 1)
    ]
    data = [
        {
            "sample_id": "s",
            "conversation": {"session_1": session(1, 2), "session_2": session(2, 3)},
            "qa": [
                {"question": "q", "category": 1, "evidence": ["D2:3", "D1:1; D2:01", "D9:9"]},
            ],
        }
    ]
    path = tmp_path / "locomo.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    [inst] = locomo(path)
    assert inst.queries[0].evidence == [("session_2", 2), ("session_1", 0), ("session_2", 0)]


def test_lme_evidence_from_has_answer(tmp_path):
    data = [
        {
            "question_id": "q1",
            "question": "?",
            "question_type": "t",
            "answer_session_ids": ["s1"],
            "haystack_session_ids": ["s1"],
            "haystack_dates": ["2023/01/01"],
            "haystack_sessions": [
                [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "the answer", "has_answer": True},
                    {"role": "user", "content": "it is blue", "has_answer": True},
                ]
            ],
        }
    ]
    path = tmp_path / "lme.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    [inst] = longmemeval(path)
    # Index among the kept (user) turns.
    assert inst.queries[0].evidence == [("s1", 1)]


def _doc(*parts: str) -> Doc:
    return Doc(id="d", unit="d", text="\n".join(parts), parts=list(parts))


def test_ev_recall_full_and_partial_cover():
    docs = {"d": _doc("first turn", "second turn", "third turn")}
    gold = [("d", 0), ("d", 2)]
    assert score(gold, [("d", docs["d"].text)], docs) == (1.0, 1.0, 0)
    # The engine joins turns with a blank line.
    assert score(gold, [("d", "turn\n\nsecond turn\n\nthird turn")], docs) == (0.5, 0.7, 0)
    # Two pieces covering one turn together.
    assert score([("d", 0)], [("d", "first "), ("d", "st turn")], docs) == (1.0, 1.0, 0)
    assert score(gold, [], docs) == (0.0, 0.0, 0)


def test_unlocated_counted():
    docs = {"d": _doc("first turn")}
    packed = [("d", "not in the doc"), ("other", "first"), ("d", "first turn")]
    assert score([("d", 0)], packed, docs) == (1.0, 1.0, 2)
