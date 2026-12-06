"""Python binding: open, ingest (stub), search (stub), store lock, config."""

import json

import pytest

import recallrealm


def test_open_ingest_search(tmp_path):
    with recallrealm.Engine(str(tmp_path), {"retrieval": {"w_bm25": 0.5}}) as e:
        assert e.ingest("personal", [{"id": "s1", "text": "I moved to Lisbon.",
                                      "parts": ["I moved to Lisbon."], "speakers": ["user"]}]) == 1
        assert e.search("personal", "where do I live?", 5) == []
        assert e.delete("personal", "s1") is True
        assert e.delete("personal", "s1") is False
        assert json.loads(e.config_json())["retrieval"]["w_bm25"] == 0.5
    with pytest.raises(RuntimeError, match="closed"):
        e.search("personal", "q", 1)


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
