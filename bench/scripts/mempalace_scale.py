"""MemPalace on a scale corpus (issue #29): ingest throughput, search latency, index rebuild.

    python scripts/mempalace_scale.py ingest  --corpus <dir> --work <dir> [--max-hours 2]
    python scripts/mempalace_scale.py measure --corpus <dir> --work <dir> [--runs 5]

`ingest` builds a palace with the harness's MemPalace adapter (its own chunker and embedder,
whole sources, one wing) and records it; `measure` searches it in fresh processes (a cold and a
warm pass each), then rebuilds the index of a copy with `mempalace.repair.rebuild_index`.
Results go to `<work>/<corpus name>/mempalace-*.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rrbench.datasets import Doc
from rrbench.systems.mempalace_sys import MemPalaceSystem

K = 10
SLICE = 100  # sources per adapter call, so the time limit is checked often


def docs(corpus: Path):
    with open(corpus / "sources.jsonl", encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            texts = [t["content"] for t in s.get("turns", [])]
            yield Doc(
                id=s["id"],
                unit=s["id"],
                text="\n".join(texts) if texts else s["text"],
                time=s["time"],
                parts=texts,
                speakers=[t["role"] for t in s.get("turns", [])],
            )


def queries(corpus: Path, n: int) -> list[str]:
    with open(corpus / "queries.jsonl", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f][:n]


def percentiles(ms: list[float]) -> dict:
    ms = sorted(ms)
    rank = lambda p: ms[max(1, math.ceil(p / 100 * len(ms))) - 1]
    return {f"p{p}": rank(p) for p in (50, 95, 99)}


def peak_rss_mb() -> float:
    import psutil

    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 1048576


def dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def adapter(work: Path, palace: str | None = None) -> MemPalaceSystem:
    """The adapter on a new palace under `work`, or on `palace`."""
    system = MemPalaceSystem("mempalace")
    if palace is None:
        system.open(work)
    else:
        os.environ["MEMPALACE_CONFIG_DIR"] = str(work / "config")
        system.palace = palace
    return system


def ingest(corpus: Path, work: Path, max_hours: float) -> dict:
    system = adapter(work / "mempalace")
    total = sum(1 for _ in docs(corpus))
    start = time.perf_counter()
    done, batch = 0, []
    for doc in docs(corpus):
        batch.append(doc)
        if len(batch) == SLICE or done + len(batch) == total:
            system.ingest(batch)
            done, batch = done + len(batch), []
            spent = time.perf_counter() - start
            drawers = system.cost.notes["drawers"]
            print(f"{done}/{total} sources, {drawers} drawers, {spent:.0f} s", file=sys.stderr)
            if spent > max_hours * 3600:
                break
    seconds = time.perf_counter() - start
    drawers = system.cost.notes["drawers"]
    return {
        "version": system.config()["version"],
        "palace": system.palace,
        "complete": done == total,
        "sources": done,
        "sources_total": total,
        "drawers": drawers,
        "total_s": seconds,
        "drawers_per_s": drawers / seconds,
        "palace_bytes": dir_bytes(Path(system.palace)),
        "peak_rss_mb": peak_rss_mb(),
    }


def search(corpus: Path, work: Path, palace: str, n: int) -> dict:
    """One process: a cold pass over the queries, then a warm one."""
    system = adapter(work / "mempalace", palace)
    out: dict = {}
    for name in ("cold", "warm"):
        ms = []
        for q in queries(corpus, n):
            start = time.perf_counter()
            system.search(q, K)
            ms.append((time.perf_counter() - start) * 1000)
        out.setdefault("first_search_ms", ms[0])
        out[name] = percentiles(ms)
    out["errors"] = system.cost.notes.get("errors", 0)
    out["peak_rss_mb"] = peak_rss_mb()
    return out


def median(runs: list):
    if isinstance(runs[0], dict):
        return {k: median([r[k] for r in runs]) for k in runs[0]}
    return sorted(runs)[(len(runs) - 1) // 2]


def rebuild(work: Path, palace: str) -> float:
    """Seconds `rebuild_index` takes on a copy of the palace."""
    from mempalace.repair import rebuild_index

    os.environ["MEMPALACE_CONFIG_DIR"] = str(work / "mempalace" / "config")
    copy = work / "mempalace" / "rebuild-copy"
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(palace, copy)
    lines: list[str] = []
    start = time.perf_counter()
    rebuild_index(str(copy), confirm_truncation_ok=True, progress=lines.append)
    seconds = time.perf_counter() - start
    print("\n".join(lines[-12:]), file=sys.stderr)
    shutil.rmtree(copy, ignore_errors=True)
    return seconds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", choices=["ingest", "measure", "search"])
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--max-hours", type=float, default=2.0)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--out", type=Path, help="(search) where to write the result")
    args = ap.parse_args()
    work = args.work.resolve() / args.corpus.name
    work.mkdir(parents=True, exist_ok=True)
    built = work / "mempalace-ingest.json"

    if args.command == "ingest":
        report = ingest(args.corpus, work, args.max_hours)
        built.write_text(json.dumps(report, indent=1), encoding="utf-8")
    elif args.command == "search":
        palace = json.loads(built.read_text(encoding="utf-8"))["palace"]
        report = search(args.corpus, work, palace, args.queries)
        args.out.write_text(json.dumps(report), encoding="utf-8")
    else:
        palace = json.loads(built.read_text(encoding="utf-8"))["palace"]
        runs = []
        for i in range(args.runs):
            out = work / f"mempalace-search-{i}.json"
            cmd = [sys.executable, __file__, "search", "--corpus", str(args.corpus)]
            cmd += ["--work", str(args.work), "--queries", str(args.queries), "--out", str(out)]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            runs.append(json.loads(out.read_text(encoding="utf-8")))
            print(f"run {i + 1}: {runs[-1]['warm']}", file=sys.stderr)
        report = {"search": {"median": median(runs), "runs": runs}}
        path = work / "mempalace-measure.json"
        path.write_text(json.dumps(report, indent=1), encoding="utf-8")
        report["rebuild_s"] = rebuild(work, palace)
        path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
