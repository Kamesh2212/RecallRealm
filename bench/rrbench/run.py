"""Run one memory system on one benchmark and write per-query results + a summary.

    uv run rrbench --system rag-minilm --dataset longmemeval --limit 50
    uv run --extra mempalace rrbench --system mempalace --dataset locomo
    uv run rrbench --system rag-minilm --dataset locomo --split test --release-gate

Runs use the dev split unless told otherwise. The test split (and "all", which
contains it) runs only with --release-gate: tune on dev, report test once.

Output: results/<dataset>-<granularity>/<system>-<split>-<timestamp>.jsonl (+ .summary.json)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import psutil

from rrbench import budget, metrics, splits, sysinfo
from rrbench.datasets import DATASETS
from rrbench.registry import make_system

RESULTS = Path(__file__).resolve().parent.parent / "results"
PRIMARY = {
    "longmemeval": "recall_any@5",
    "longmemeval-m": "recall_any@5",
    "locomo": "recall_frac@10",
}


def ranking_metric(primary: str) -> str:
    """The R@1 that goes with a primary metric (same recall definition, k = 1)."""
    return primary.split("@")[0] + "@1"


def _dir_size(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def load_for_resume(path: Path) -> list[dict]:
    """Rows of an interrupted run that can be kept.

    Results are flushed once per instance, so every instance except the last one
    in the file is complete. The last one may have been cut off mid-way (and its
    final line may be partial), so its rows are dropped and it is run again.
    The file is rewritten with only the kept rows before appending.
    """
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break  # a partial final line
    if rows:
        last = rows[-1]["instance"]
        rows = [r for r in rows if r["instance"] != last]
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--system", required=True)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--granularity", default="session",
                    help="longmemeval: session|turn   locomo: session|dialog")
    ap.add_argument("--limit", type=int, default=0, help="number of instances (0 = all)")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--ks", default="1,3,5,10,20")
    ap.add_argument("--track", default="retrieval", choices=["retrieval", "budget"],
                    help="budget: gold turns inside each system's context (session granularity)")
    ap.add_argument("--budgets", default=",".join(map(str, budget.DEFAULT_BUDGETS)),
                    help="token budgets of --track budget")
    ap.add_argument("--tag", default="", help="label appended to the output file name")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"],
                    help="question split (default dev); test and all need --release-gate")
    ap.add_argument("--ids", default="", metavar="JSON",
                    help="run only the instance ids in this JSON list; all must be in --split")
    ap.add_argument("--release-gate", action="store_true",
                    help="allow the held-out test split; use only for release-gate runs")
    ap.add_argument("--resume", default="", metavar="JSONL",
                    help="continue an interrupted run: keep its finished instances, run the rest,\n"
                         "append to the same file (use the same --system/--dataset/--split)")
    args = ap.parse_args(argv)
    if args.split != "dev" and not args.release_gate:
        ap.error(f"--split {args.split} includes held-out test questions; "
                 "tune on dev, and pass --release-gate only for a release-gate run")
    if args.track == "budget" and args.granularity != "session":
        ap.error("--track budget needs --granularity session")

    ks = sorted({1, *(int(x) for x in args.ks.split(","))})  # R@1 is always reported
    kmax = max(ks)
    system = make_system(args.system)
    loader = DATASETS[args.dataset]
    ids = splits.ids_for(args.dataset, args.split)
    if args.ids:
        wanted = set(json.loads(Path(args.ids).read_text(encoding="utf-8")))
        if not wanted:
            ap.error(f"--ids {args.ids} lists no ids")
        if ids is not None and not wanted <= ids:
            ap.error(f"--ids holds {len(wanted - ids)} ids outside the {args.split} split")
        ids = wanted
    instances = loader(granularity=args.granularity, limit=args.limit, skip=args.skip, ids=ids)

    track = "-budget" if args.track == "budget" else ""
    out_dir = RESULTS / f"{args.dataset}-{args.granularity}{track}"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    safe = re.sub(r"[^\w.=-]+", "_", system.name)
    out_path = out_dir / f"{safe}{('-' + args.tag) if args.tag else ''}-{args.split}-{stamp}.jsonl"

    kept: list[dict] = []
    if args.resume:
        out_path = Path(args.resume)
        kept = load_for_resume(out_path)
        finished = {r["instance"] for r in kept}
        if ids is not None and not finished <= ids:
            ap.error(f"{out_path} holds instances outside the {args.split} split")
        instances = (i for i in instances if i.id not in finished)
        print(f"resuming {out_path.name}: {len(finished)} instances kept", flush=True)

    if args.track == "budget":
        _run_budget(args, system, instances, out_path, kept)
        return

    proc = psutil.Process(os.getpid())
    rss_peak = proc.memory_info().rss
    ingest_secs, ingest_docs, query_ms, disk_bytes = 0.0, 0, [], []
    per_query: list[dict] = list(kept)
    t_start = time.perf_counter()

    n_inst = 0
    with out_path.open("a" if args.resume else "w", encoding="utf-8") as f:
        for n_inst, inst in enumerate(instances, 1):
            work = Path(tempfile.mkdtemp(prefix="rrbench_"))
            try:
                system.open(work)
                t0 = time.perf_counter()
                system.ingest(inst.docs)
                ingest_secs += time.perf_counter() - t0
                ingest_docs += len(inst.docs)
                disk_bytes.append(_dir_size(work))
                unit_of = {d.id: d.unit for d in inst.docs}
                for q in inst.queries:
                    t0 = time.perf_counter()
                    ranked = system.search(q.text, kmax, q.time)
                    query_ms.append((time.perf_counter() - t0) * 1000)
                    units = [unit_of.get(r, r) for r in ranked]
                    s = metrics.score(units, q.gold, ks)
                    rec = {"instance": inst.id, "qid": q.id, "category": q.category,
                           "gold": sorted(q.gold), "ranked": metrics.dedup_units(units)[:kmax],
                           "latency_ms": round(query_ms[-1], 3), **s}
                    per_query.append(rec)
                    f.write(json.dumps(rec) + "\n")
                f.flush()  # an interruption loses at most the current instance
                rss_peak = max(rss_peak, proc.memory_info().rss)
            finally:
                system.close()
                shutil.rmtree(work, ignore_errors=True)
            done = per_query and sum(r[PRIMARY[args.dataset]] for r in per_query) / len(per_query)
            print(f"[{n_inst}] {inst.id}: {len(inst.docs)} docs, {len(inst.queries)} q, "
                  f"running {PRIMARY[args.dataset]}={done:.3f}", flush=True)

    summary = summarize(per_query, ks)
    all_ms = [r["latency_ms"] for r in per_query]
    summary.update(
        system=system.config(),
        dataset=args.dataset,
        granularity=args.granularity,
        split=args.split,
        instances=len({r["instance"] for r in per_query}),
        resumed_instances=len({r["instance"] for r in kept}),
        queries=len(per_query),
        primary_metric=PRIMARY[args.dataset],
        primary=summary["overall"].get(PRIMARY[args.dataset]),
        r1_metric=ranking_metric(PRIMARY[args.dataset]),
        r1=summary["overall"].get(ranking_metric(PRIMARY[args.dataset])),
        mrr=summary["overall"].get("mrr"),
        perf={
            "wall_s": round(time.perf_counter() - t_start, 2),
            "ingest_s": round(ingest_secs, 2),
            "ingest_docs_per_s": round(ingest_docs / ingest_secs, 1) if ingest_secs else None,
            # Latency covers every query in the file, including ones kept from a resumed run.
            "query_ms_p50": round(metrics.percentile(all_ms, 50), 2),
            "query_ms_p95": round(metrics.percentile(all_ms, 95), 2),
            "query_ms_p99": round(metrics.percentile(all_ms, 99), 2),
            "rss_peak_mb": round(rss_peak / 2**20, 1),
            "store_bytes_median": sorted(disk_bytes)[len(disk_bytes) // 2] if disk_bytes else 0,
        },
        cost=vars(system.cost),
        local_only=system.local_only,
        machine=sysinfo.describe(),
        args=vars(args),
    )
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print_summary(summary, ks)
    print(f"\nper-query: {out_path}")


def _run_budget(args, system, instances, out_path: Path, kept: list[dict]) -> None:
    budgets = [int(b) for b in args.budgets.split(",")]
    rows, summary = budget.run(system, instances, budgets, out_path, kept, bool(args.resume))
    primary = f"ev_recall@{budgets[0]}"
    summary.update(
        system=system.config(),
        dataset=args.dataset,
        granularity=args.granularity,
        split=args.split,
        track="budget",
        instances=len({r["instance"] for r in rows}),
        primary_metric=primary,
        cost=vars(system.cost),
        machine=sysinfo.describe(),
        args=vars(args),
    )
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in
                      ("overall", "queries", "skipped_without_turn_gold", "unlocated", "perf")},
                     indent=2))
    print(f"\nper-query: {out_path}")


def summarize(rows: list[dict], ks: list[int]) -> dict:
    keys = [k for k in rows[0] if "@" in k or k == "mrr"] if rows else []
    overall = {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys}
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    cats = {c: {"n": len(v), **{k: round(sum(r[k] for r in v) / len(v), 4) for k in keys}}
            for c, v in sorted(by_cat.items())}
    return {"overall": overall, "by_category": cats}


def print_summary(s: dict, ks: list[int]) -> None:
    o = s["overall"]
    if not s["queries"]:
        print(f"\n== {s['system']['name']} on {s['dataset']}: no queries matched")
        return
    print(f"\n== {s['system']['name']} on {s['dataset']} ({s['granularity']}, {s['split']} split), "
          f"{s['queries']} queries ==")
    for k in ks:
        print(f"  @{k:<3} any={o[f'recall_any@{k}']:.3f}  frac={o[f'recall_frac@{k}']:.3f}  "
              f"all={o[f'recall_all@{k}']:.3f}  ndcg={o[f'ndcg@{k}']:.3f}")
    print(f"  PRIMARY {s['primary_metric']} = {s['primary']:.4f}   "
          f"{s['r1_metric']} = {s['r1']:.4f}   MRR = {s['mrr']:.4f}")
    p = s["perf"]
    print(f"  query p50/p95/p99 = {p['query_ms_p50']}/{p['query_ms_p95']}/{p['query_ms_p99']} ms;"
          f" ingest {p['ingest_docs_per_s']} docs/s; peak RSS {p['rss_peak_mb']} MB;"
          f" store {p['store_bytes_median'] / 1024:.0f} KB/instance")


if __name__ == "__main__":
    main()
