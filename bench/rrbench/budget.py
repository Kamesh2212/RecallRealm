"""The budget track (#26): how much gold evidence fits a system's context at a token budget.

Gold is turn-level (`Query.evidence`): a gold turn counts for `ev_recall@B` when the returned
texts cover all of it, and `ev_cov@B` is the mean covered fraction. Each returned text is located
in its document, so only verbatim text scores; one that is not found counts as `unlocated`.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path

from rrbench import metrics
from rrbench.datasets import Doc, Query

DEFAULT_BUDGETS = (1000, 2000, 4000, 8000)


def estimate_tokens(text: str) -> int:
    """ceil(chars / 4), chars being code points: `rr_core::pack::estimate_tokens`."""
    return (len(text) + 3) // 4


def truncate(items: list[tuple[str, str]], budget: int) -> list[tuple[str, str]]:
    """Plain top-k: the ranked (doc id, text) items, whole while they fit; the first that does
    not is cut to the remaining budget and ends the list."""
    out: list[tuple[str, str]] = []
    left = budget
    for doc_id, text in items:
        cost = estimate_tokens(text)
        if cost > left:
            if left > 0:
                out.append((doc_id, text[: left * 4]))
            break
        out.append((doc_id, text))
        left -= cost
    return out


def _collapse(text: str) -> tuple[str, list[int]]:
    """`text` with newline runs cut to one, and each kept character's index in `text`.

    Documents join turns with one newline and the engine's normaliser with two, so a passage
    over several turns is matched ignoring how many there are.
    """
    keep = [m.start() for m in re.finditer(r"[^\n]|(?<!\n)\n", text)]
    return "".join(text[i] for i in keep), keep


def turn_spans(doc: Doc) -> list[tuple[int, int]]:
    """Character interval of every part in `doc.text` (the parts joined by one newline)."""
    spans, at = [], 0
    for part in doc.parts:
        spans.append((at, at + len(part)))
        at += len(part) + 1
    return spans


def score(
    evidence: list[tuple[str, int]], packed: list[tuple[str, str]], docs: dict[str, Doc]
) -> tuple[float, float, int]:
    """(ev_recall, ev_cov, unlocated) of one packed context against the gold turns."""
    found: dict[str, list[tuple[int, int]]] = {}
    collapsed: dict[str, tuple[str, list[int]]] = {}
    unlocated = 0
    for doc_id, text in packed:
        doc = docs.get(doc_id)
        needle = _collapse(text)[0]
        if doc is None or not needle:
            unlocated += 1
            continue
        if doc_id not in collapsed:
            collapsed[doc_id] = _collapse(doc.text)
        hay, index = collapsed[doc_id]
        at = hay.find(needle)
        if at < 0:
            unlocated += 1
            continue
        found.setdefault(doc_id, []).append((index[at], index[at + len(needle) - 1] + 1))

    cover = []
    for doc_id, part in evidence:
        start, end = turn_spans(docs[doc_id])[part]
        seen, upto = 0, start
        for a, b in sorted(found.get(doc_id, [])):
            a, b = max(a, upto), min(b, end)
            if b > a:
                seen += b - a
                upto = b
        cover.append(seen / (end - start) if end > start else 1.0)
    if not cover:
        return math.nan, math.nan, unlocated
    return (
        sum(c >= 1.0 for c in cover) / len(cover),
        sum(cover) / len(cover),
        unlocated,
    )


def run(
    system,
    instances,
    budgets: list[int],
    out_path: Path,
    kept: list[dict],
    append: bool,
) -> tuple[list[dict], dict]:
    """Packs every question with turn-level gold at every budget. Returns (rows, summary).

    `search_ms` times one `search` of the same question, so `pack_ms` can be read against it.
    """
    rows: list[dict] = list(kept)
    skipped = 0
    with out_path.open("a" if append else "w", encoding="utf-8") as f:
        for n, inst in enumerate(instances, 1):
            work = Path(tempfile.mkdtemp(prefix="rrbench_"))
            try:
                system.open(work)
                system.ingest(inst.docs)
                docs = {d.id: d for d in inst.docs}
                system.texts = {d.id: d.text for d in inst.docs}
                for q in inst.queries:
                    if not _usable(q, docs):
                        skipped += 1
                        continue
                    rec = _query(system, q, inst.id, docs, budgets)
                    rows.append(rec)
                    f.write(json.dumps(rec) + "\n")
                f.flush()
            finally:
                system.close()
                shutil.rmtree(work, ignore_errors=True)
            print(f"[{n}] {inst.id}: {len(rows)} questions", flush=True)
    return rows, summarize(rows, budgets, skipped)


def _usable(q: Query, docs: dict[str, Doc]) -> bool:
    return bool(q.evidence) and all(d in docs for d, _ in q.evidence)


def _query(system, q: Query, instance: str, docs: dict[str, Doc], budgets: list[int]) -> dict:
    t0 = time.perf_counter()
    system.search(q.text, 10, q.time)
    rec: dict = {
        "instance": instance,
        "qid": q.id,
        "category": q.category,
        "search_ms": round((time.perf_counter() - t0) * 1000, 3),
        "unlocated": 0,
    }
    for budget in budgets:
        t0 = time.perf_counter()
        packed = system.pack(q.text, budget, q.time)
        rec[f"pack_ms@{budget}"] = round((time.perf_counter() - t0) * 1000, 3)
        recall, cov, unlocated = score(q.evidence, packed, docs)
        rec[f"ev_recall@{budget}"] = recall
        rec[f"ev_cov@{budget}"] = cov
        rec[f"tokens@{budget}"] = sum(estimate_tokens(t) for _, t in packed)
        rec["unlocated"] += unlocated
    return rec


def summarize(rows: list[dict], budgets: list[int], skipped: int) -> dict:
    def mean(key: str) -> float | None:
        return round(sum(r[key] for r in rows) / len(rows), 4) if rows else None

    ms = ["search_ms", *(f"pack_ms@{b}" for b in budgets)]
    return {
        "overall": {
            f"{m}@{b}": mean(f"{m}@{b}") for b in budgets for m in ("ev_recall", "ev_cov", "tokens")
        },
        "queries": len(rows),
        "skipped_without_turn_gold": skipped,
        "unlocated": sum(r["unlocated"] for r in rows),
        "perf": {
            f"{k}_p{p}": round(metrics.percentile([r[k] for r in rows], p), 2)
            for k in ms
            for p in (50, 95)
        },
    }
