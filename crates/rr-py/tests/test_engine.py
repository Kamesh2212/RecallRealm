"""Python binding: open, ingest, run_jobs, search, store lock, config."""

import json

import pytest

import recallrealm

# No embedder: BM25 only, so the tests need no model download.
NO_MODEL = {"models": {"embedder": None}}


def test_open_ingest_search(tmp_path):
    with recallrealm.Engine(str(tmp_path), {"retrieval": {"w_bm25": 0.5}, **NO_MODEL}) as e:
        assert (
            e.ingest(
                "personal",
                [
                    {
                        "id": "s1",
                        "text": "I moved to Lisbon.",
                        "parts": ["I moved to Lisbon."],
                        "speakers": ["user"],
                    }
                ],
            )
            == 1
        )
        assert e.search("personal", "where do I live?", 5) == []
        assert e.delete("personal", "s1") is True
        assert e.delete("personal", "s1") is False
        assert json.loads(e.config_json())["retrieval"]["w_bm25"] == 0.5
    with pytest.raises(RuntimeError, match="closed"):
        e.search("personal", "q", 1)


def test_run_jobs_then_search_finds_the_matching_doc(tmp_path):
    with recallrealm.Engine(str(tmp_path), NO_MODEL) as e:
        docs = [
            {
                "id": "lisbon",
                "text": "I moved to Lisbon last spring.",
                "parts": ["I moved to Lisbon last spring."],
                "speakers": ["user"],
            },
            {
                "id": "garden",
                "text": "The tomatoes in the garden are ripe.",
                "parts": ["The tomatoes in the garden are ripe."],
                "speakers": ["user"],
            },
        ]
        assert e.ingest("personal", docs) == 2
        total = 0
        while (n := e.run_jobs()) > 0:
            total += n
        assert total >= 2
        assert e.run_jobs() == 0
        assert e.search("personal", "when did I move to Lisbon?", 5)[0] == "lisbon"
        assert e.search("personal", "ripe tomatoes", 1) == ["garden"]


def test_second_open_fails_clearly(tmp_path):
    first = recallrealm.Engine(str(tmp_path))
    with pytest.raises(recallrealm.StoreLocked, match="in use by another RecallRealm engine"):
        recallrealm.Engine(str(tmp_path))
    first.close()
    recallrealm.Engine(str(tmp_path)).close()


def test_bad_input_raises_value_error(tmp_path):
    with recallrealm.Engine(str(tmp_path)) as e:
        with pytest.raises(ValueError, match="invalid namespace"):
            e.search("Not OK", "q", 1)
        with pytest.raises(ValueError, match="needs an 'id'"):
            e.ingest("personal", [{"text": "no id"}])
    with pytest.raises(ValueError, match="unknown field"):
        recallrealm.Engine(str(tmp_path / "x"), {"retrieval": {"typo": 1}})
