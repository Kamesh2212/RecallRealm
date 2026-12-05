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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator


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


@dataclass
class Instance:
    dataset: str
    id: str
    docs: list[Doc]
    queries: list[Query]


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# --------------------------------------------------------------------------- LongMemEval


def longmemeval(
    path: Path | None = None,
    granularity: str = "session",
    roles: str = "user",
    limit: int = 0,
    skip: int = 0,
) -> Iterator[Instance]:
    """LongMemEval-S (cleaned). Gold = answer session ids.

    granularity: "session" (one doc per session) or "turn" (one doc per turn).
    roles: "user" (only user turns, as the published MemPalace runs do) or "all".
    """
    path = path or DATA_DIR / "longmemeval_s_cleaned.json"
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data = data[skip:]
    if limit:
        data = data[:limit]
    for entry in data:
        docs: list[Doc] = []
        seen_sids: set[str] = set()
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
        )
        yield Instance("longmemeval", entry["question_id"], docs, [q])


# --------------------------------------------------------------------------- LoCoMo


def _locomo_sessions(conv: dict) -> Iterator[tuple[int, str, list[dict]]]:
    n = 1
    while f"session_{n}" in conv:
        yield n, conv.get(f"session_{n}_date_time", ""), conv[f"session_{n}"]
        n += 1


def _session_of(evidence_id: str) -> str | None:
    m = re.match(r"D(\d+):", evidence_id)
    return f"session_{m.group(1)}" if m else None


def locomo(
    path: Path | None = None,
    granularity: str = "session",
    limit: int = 0,
    skip: int = 0,
    skip_categories: tuple[int, ...] = (),
) -> Iterator[Instance]:
    """LoCoMo-10. Gold = evidence dialog ids (granularity "dialog") or their sessions.

    Text format matches the published MemPalace runs: `Speaker said, "text"`.
    """
    path = path or DATA_DIR / "locomo10.json"
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data = data[skip:]
    if limit:
        data = data[:limit]
    for conv_entry in data:
        conv = conv_entry["conversation"]
        docs: list[Doc] = []
        for n, date, dialogs in _locomo_sessions(conv):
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
                )
            )
        yield Instance("locomo", conv_entry["sample_id"], docs, queries)


DATASETS = {"longmemeval": longmemeval, "locomo": locomo}
