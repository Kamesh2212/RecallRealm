"""The `recallrealm:` adapter: spec parsing (pure) and, when the binding is installed, a run."""

import pytest

from rrbench.datasets import Doc
from rrbench.registry import make_system
from rrbench.systems.recallrealm_sys import RecallRealmSystem, parse_spec


def test_parse_spec_maps_keys_to_engine_config():
    cfg = parse_spec("embed=bge-small,w_bm25=1,chunk=800,pool=30,rrf_k=60,agg=top2,w_vector=0.5")
    assert cfg == {
        "models": {"embedder": "bge-small"},
        "retrieval": {
            "w_bm25": 1.0,
            "w_vector": 0.5,
            "pool": 30,
            "rrf_k": 60.0,
            "aggregation": "top2",
        },
        "chunking": {"max_chars": 800},
    }


def test_parse_spec_none_embedder_and_empty():
    assert parse_spec("embed=none") == {"models": {"embedder": None}}
    assert parse_spec("") == {}


def test_parse_spec_reranker_keys():
    assert parse_spec("rerank=ms-minilm,depth=30,maxtok=256,profile=fast") == {
        "models": {"reranker": "ms-minilm"},
        "retrieval": {"rerank_depth": 30, "rerank_max_tokens": 256, "profile": "fast"},
    }
    assert parse_spec("rbudget=0") == {"retrieval": {"rerank_budget_tokens": 0}}
    assert parse_spec("rerank=none,profile=quality") == {
        "models": {"reranker": None},
        "retrieval": {"profile": "quality"},
    }


def test_parse_spec_packing_keys():
    assert parse_spec("mmr=1,merge=0,pack=topk") == {
        "retrieval": {"mmr_lambda": 1.0, "merge_spans": False}
    }
    assert parse_spec("merge=1") == {"retrieval": {"merge_spans": True}}
    assert make_system("recallrealm:pack=topk").top_k
    assert not make_system("recallrealm:mmr=1").top_k


@pytest.mark.parametrize(
    "spec", ["agg=mean", "typo=1", "profile=turbo", "merge=yes", "pack=other"]
)
def test_parse_spec_rejects_bad_options(spec):
    with pytest.raises(SystemExit):
        parse_spec(spec)


def test_registry_builds_the_adapter_without_importing_the_binding():
    s = make_system("recallrealm:embed=none,w_bm25=1")
    assert isinstance(s, RecallRealmSystem)
    assert s.config()["engine"] == {"models": {"embedder": None}, "retrieval": {"w_bm25": 1.0}}


def test_end_to_end_when_the_binding_is_installed(tmp_path):
    pytest.importorskip("recallrealm")
    s = make_system("recallrealm:embed=none")
    s.open(tmp_path)
    try:
        s.ingest(
            [
                Doc(
                    id="a",
                    unit="session",
                    text="I adopted a cat named Miso.",
                    parts=["I adopted a cat named Miso."],
                    speakers=["user"],
                ),
                Doc(
                    id="b",
                    unit="session",
                    text="We booked flights to Oslo.",
                    parts=["We booked flights to Oslo."],
                    speakers=["user"],
                ),
            ]
        )
        assert s.search("what is my cat called?", 2)[0] == "a"
        assert s.pack("cat", 2000) == [("a", "I adopted a cat named Miso.")]
        assert s.pack("cat", 1) == []
        assert s.config()["engine"]["models"]["embedder"] is None
    finally:
        s.close()
