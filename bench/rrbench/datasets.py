"""Benchmark datasets, converted into one common shape.

An Instance is one isolated memory store: the documents to ingest and the
questions to ask against them. LongMemEval gives every question its own
haystack (one instance per question). LoCoMo gives one conversation with many
questions (one instance per conversation).

Every Doc has a `unit` — the id that gold evidence is expressed in (a session
id, or a dialog id). A system may return docs at any granularity; scoring maps
its ranked docs to units and deduplicates them, keeping first-seen order.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path


@dataclass
class Doc:
    id: str
    unit: str
    text: str
    time: str = ""
    parts: list[str] = field(default_factory=list)  # turns, for systems that chunk
    speakers: list[str] = field(default_factory=list)


@dataclass
class Query:
    id: str
    text: str
    gold: set[str]
    time: str = ""
    category: str = ""
    answer: str = ""
    # Turn-level gold: (doc id, index of the turn in `Doc.parts`). Session docs only.
    evidence: list[tuple[str, int]] = field(default_factory=list)


@dataclass
class Instance:
    dataset: str
    id: str
    docs: list[Doc]
    queries: list[Query]


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _select(items: Iterable[dict], key: str, ids: set[str] | None, skip: int, limit: int):
    """Keep items whose `key` is in `ids` (all if None), then apply skip and limit."""
    n = 0
    for i, item in enumerate(x for x in items if ids is None or x[key] in ids):
        if i < skip:
            continue
        if limit and n >= limit:
            return
        n += 1
        yield item


def _json_array(path: Path) -> Iterator[dict]:
    """Stream the items of a top-level JSON array. LongMemEval-M is several GB, too
    large to load at once, so it is parsed incrementally."""
    import ijson

    with open(path, "rb") as f:
        yield from ijson.items(f, "item", use_float=True)


# --------------------------------------------------------------------------- LongMemEval


def longmemeval(
    path: Path | None = None,
    granularity: str = "session",
    roles: str = "user",
    limit: int = 0,
    skip: int = 0,
    ids: set[str] | None = None,
    dataset: str = "longmemeval",
) -> Iterator[Instance]:
    """LongMemEval (cleaned), S by default; M via `path`. Gold = answer session ids.

    granularity: "session" (one doc per session) or "turn" (one doc per turn).
    roles: "user" (only user turns, as the published MemPalace runs do) or "all".
    ids: question ids to keep (a split); None keeps all. Applied before skip/limit.
    """
    path = Path(path or DATA_DIR / "longmemeval_s_cleaned.json")
    if not path.exists():
        raise SystemExit(f"{path} not found; see bench/README.md (Data).")
    for entry in _select(_json_array(path), "question_id", ids, skip, limit):
        docs: list[Doc] = []
        seen_sids: set[str] = set()
        evidence: list[tuple[str, int]] = []
        for sess, sid, date in zip(
            entry["haystack_sessions"], entry["haystack_session_ids"], entry["haystack_dates"]
        ):
            # A few haystacks list the same session id twice; keep the first copy so
            # every system ingests the identical, unique document set.
            if sid in seen_sids:
                continue
            seen_sids.add(sid)
            turns = [t for t in sess if roles == "all" or t["role"] == "user"]
            if not turns:
                continue
            texts = [t["content"] for t in turns]
            if granularity == "session":
                evidence += [(sid, i) for i, t in enumerate(turns) if t.get("has_answer")]
                docs.append(
                    Doc(
                        id=sid,
                        unit=sid,
                        text="\n".join(texts),
                        time=date,
                        parts=texts,
                        speakers=[t["role"] for t in turns],
                    )
                )
            else:
                for i, t in enumerate(turns):
                    docs.append(
                        Doc(
                            id=f"{sid}::t{i}",
                            unit=sid,
                            text=t["content"],
                            time=date,
                            parts=[t["content"]],
                            speakers=[t["role"]],
                        )
                    )
        q = Query(
            id=entry["question_id"],
            text=entry["question"],
            gold=set(entry["answer_session_ids"]),
            time=entry.get("question_date", ""),
            category=entry["question_type"],
            answer=str(entry.get("answer", "")),
            evidence=evidence,
        )
        yield Instance(dataset, entry["question_id"], docs, [q])


# --------------------------------------------------------------------------- LoCoMo


def _locomo_sessions(conv: dict) -> Iterator[tuple[int, str, list[dict]]]:
    n = 1
    while f"session_{n}" in conv:
        yield n, conv.get(f"session_{n}_date_time", ""), conv[f"session_{n}"]
        n += 1


def _dialog_ids(text: str) -> list[tuple[int, int]]:
    """Every dialog id in `text` (some evidence strings hold several) as (session, number)."""
    return [(int(a), int(b)) for a, b in re.findall(r"D(\d+):(\d+)", text)]


def _session_of(evidence_id: str) -> str | None:
    m = re.match(r"D(\d+):", evidence_id)
    return f"session_{m.group(1)}" if m else None


def locomo(
    path: Path | None = None,
    granularity: str = "session",
    limit: int = 0,
    skip: int = 0,
    skip_categories: tuple[int, ...] = (),
    ids: set[str] | None = None,
) -> Iterator[Instance]:
    """LoCoMo-10. Gold = evidence dialog ids (granularity "dialog") or their sessions.

    Text format matches the published MemPalace runs: `Speaker said, "text"`.
    ids: conversation sample ids to keep (a split); None keeps all.
    """
    path = path or DATA_DIR / "locomo10.json"
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for conv_entry in _select(data, "sample_id", ids, skip, limit):
        conv = conv_entry["conversation"]
        docs: list[Doc] = []
        # "D3:5" -> ("session_3", index of that dialog in the session).
        turn_of: dict[tuple[int, int], tuple[str, int]] = {}
        for n, date, dialogs in _locomo_sessions(conv):
            if granularity == "session":
                for i, dialog in enumerate(dialogs):
                    for key in _dialog_ids(dialog.get("dia_id", "")):
                        turn_of[key] = (f"session_{n}", i)
            lines = [f'{d.get("speaker", "?")} said, "{d.get("text", "")}"' for d in dialogs]
            speakers = [d.get("speaker", "?") for d in dialogs]
            if granularity == "session":
                docs.append(
                    Doc(
                        id=f"session_{n}",
                        unit=f"session_{n}",
                        text="\n".join(lines),
                        time=date,
                        parts=lines,
                        speakers=speakers,
                    )
                )
            else:
                for d, line in zip(dialogs, lines):
                    did = d.get("dia_id", f"D{n}:?")
                    docs.append(
                        Doc(id=did, unit=did, text=line, time=date, parts=[line],
                            speakers=[d.get("speaker", "?")])
                    )
        queries: list[Query] = []
        for i, qa in enumerate(conv_entry["qa"]):
            cat = qa.get("category")
            if cat in skip_categories:
                continue
            ev = [e.strip() for e in qa.get("evidence", []) if isinstance(e, str)]
            gold = set(ev) if granularity != "session" else {s for e in ev if (s := _session_of(e))}
            if not gold:
                continue
            queries.append(
                Query(
                    id=f"{conv_entry['sample_id']}#{i}",
                    text=qa["question"],
                    gold=gold,
                    category=str(cat),
                    answer=str(qa.get("answer", qa.get("adversarial_answer", ""))),
                    evidence=list(
                        dict.fromkeys(
                            turn_of[key] for e in ev for key in _dialog_ids(e) if key in turn_of
                        )
                    ),
                )
            )
        yield Instance("locomo", conv_entry["sample_id"], docs, queries)


DATASETS = {
    "longmemeval": longmemeval,
    # ~500 sessions per question instead of ~50: harder, and closer to real stores.
    "longmemeval-m": partial(
        longmemeval, path=DATA_DIR / "longmemeval_m_cleaned.json", dataset="longmemeval-m"
    ),
    "locomo": locomo,
}
