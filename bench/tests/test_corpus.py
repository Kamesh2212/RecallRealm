"""Scale corpus generator: byte-identical output per seed, mix, namespaces, known-item queries."""

from __future__ import annotations

import json

import pytest

from rrbench import corpus


def _inputs(tmp_path):
    lme = []
    for q in range(6):
        sids = [f"s{q}-{i}" for i in range(5)] + ["shared"]
        lme.append({
            "haystack_session_ids": sids,
            "haystack_dates": [f"2023/05/0{i % 9 + 1} (Mon) 10:00" for i in range(6)],
            "haystack_sessions": [
                [{"role": "user", "content": f"I planted {i} tomato plants in the garden today, "
                                             f"and they are growing quickly in the sun. " * 12},
                 {"role": "assistant", "content": "That sounds lovely. Keep them watered well "
                                                  "during the hot afternoons of summer. " * 10}]
                for i in range(6)
            ],
        })
    (tmp_path / "lme.json").write_text(json.dumps(lme), encoding="utf-8")
    loc = [{"sample_id": "conv-1", "conversation": {
        "session_1_date_time": "1:56 pm on 8 May, 2023",
        "session_1": [{"speaker": "Ann", "text": "I adopted a grey cat from the shelter last "
                                                 "weekend and named her Pebble."}]}}]
    (tmp_path / "loc.json").write_text(json.dumps(loc), encoding="utf-8")
    code = tmp_path / "pkg"
    code.mkdir(exist_ok=True)
    for i in range(5):
        (code / f"m{i}.py").write_text(
            f'def handler_{i}(request):\n    """Return the parsed body of the incoming request '
            f'number {i} for the caller."""\n    return request.body\n' * 30, encoding="utf-8")
    (code / "README.md").write_text("This package parses incoming requests and returns their "
                                    "bodies to the caller quickly.\n" * 40, encoding="utf-8")
    return tmp_path / "lme.json", tmp_path / "loc.json", [code]


def _gen(tmp_path, name, chunks=120, seed=7):
    lme, loc, code = _inputs(tmp_path)
    m = corpus.generate(tmp_path / name, chunks, seed, lme, loc, code, n_queries=30)
    return m, (tmp_path / name)


def test_same_seed_gives_byte_identical_output(tmp_path):
    _, a = _gen(tmp_path, "a")
    _, b = _gen(tmp_path, "b")
    for f in ("sources.jsonl", "queries.jsonl", "manifest.json"):
        assert (a / f).read_bytes() == (b / f).read_bytes()
    _, c = _gen(tmp_path, "c", seed=8)
    assert (a / "sources.jsonl").read_bytes() != (c / "sources.jsonl").read_bytes()


def test_sizes_mix_namespaces_and_synthetic_fill(tmp_path):
    m, out = _gen(tmp_path, "x", chunks=400)
    assert m["chunks_nominal"] >= 400
    assert set(m["chunks_by_kind"]) == {"conversation", "code", "document"}
    assert "ns-tiny" in m["chunks_by_namespace"]
    assert m["chunks_by_namespace"]["ns-tiny"] <= corpus.TINY_CHUNKS
    # the small public pool runs out, so recombined sessions fill the rest and are flagged
    assert m["synthetic_chunks"] > 0
    rows = [json.loads(x) for x in (out / "sources.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(r["synthetic"] for r in rows) > 0
    assert len({r["id"] for r in rows}) == len(rows)
    # the shared session appears once even though every question lists it
    assert sum(r["title"] == "lme:shared" for r in rows) <= 1
    assert all(len(r["time"]) == 10 for r in rows)  # ISO dates


def test_queries_point_at_their_sentence(tmp_path):
    _, out = _gen(tmp_path, "q", chunks=200)
    rows = {json.loads(x)["id"]: json.loads(x)
            for x in (out / "sources.jsonl").read_text(encoding="utf-8").splitlines()}
    qs = [json.loads(x) for x in (out / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(qs) == 30
    for q in qs:
        src = rows[q["target"]]
        assert src["namespace"] == q["namespace"]
        text = src["turns"][q["turn"]]["content"] if "turn" in q else src["text"]
        sentence = text[q["offset"]: q["offset"] + q["length"]]
        assert len(q["text"].split()) == len(sentence.split()) - 1  # one word dropped
        assert set(q["text"].split()) <= set(sentence.split())


@pytest.mark.parametrize("s,iso", [("1:56 pm on 8 May, 2023", "2023-05-08"),
                                   ("10:04 am on 19 January, 2024", "2024-01-19"), ("", "")])
def test_locomo_dates(s, iso):
    assert corpus._locomo_date(s) == iso
