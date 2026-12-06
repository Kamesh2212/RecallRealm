"""Compare two or more runs on the same questions, with significance tests.

    uv run rrbench-compare results/longmemeval-session/A.jsonl results/longmemeval-session/B.jsonl
    uv run rrbench-compare --metric recall_frac@10 A.jsonl B.jsonl C.jsonl

The first file is the baseline. Each other file is tested against it on the
questions both runs answered: paired bootstrap on the metric, and an exact
McNemar test on hit/miss (metric > 0). By default three metrics are compared:
the primary one, its R@1, and MRR. Runs on different splits are refused.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rrbench import metrics


def load(path: str) -> tuple[dict, dict[str, dict]]:
    p = Path(path)
    rows = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["qid"]] = r
    summ_path = p.with_suffix(".summary.json")
    summ = json.loads(summ_path.read_text()) if summ_path.exists() else {}
    return summ, rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--metric", default="", help="comma-separated; default: primary, R@1, MRR")
    args = ap.parse_args(argv)

    runs = [load(f) for f in args.files]
    found = {s.get("split", "unknown") for s, _ in runs}
    if len(found) > 1:
        raise SystemExit(f"runs come from different splits {sorted(found)}; compare like with like")
    primary = runs[0][0].get("primary_metric", "recall_any@5")
    metrics_ = args.metric.split(",") if args.metric else [
        primary, primary.split("@")[0] + "@1", "mrr"]
    for i, metric in enumerate(metrics_):
        if i:
            print()
        _table(runs, args.files, metric)


def _table(runs: list[tuple[dict, dict]], files: list[str], metric: str) -> None:
    base_s, base = runs[0]
    name = lambda s, f: (s.get("system") or {}).get("name", Path(f).stem)  # noqa: E731
    print(f"metric: {metric}   baseline: {name(base_s, files[0])}\n")
    print(f"{'system':<44} {'n':>5} {'mean':>7} {'diff':>10} {'95% CI':>18} "
          f"{'p(boot)':>8} {'+/-':>9} {'p(McN)':>8} {'p95 ms':>8}")
    for (s, rows), f in zip(runs, files):
        common = sorted(set(rows) & set(base))
        a = [base[q][metric] for q in common]
        b = [rows[q][metric] for q in common]
        mean = sum(b) / len(b) if b else float("nan")
        p95 = (s.get("perf") or {}).get("query_ms_p95", "")
        if rows is base:
            print(f"{name(s, f):<44} {len(common):>5} {mean:>7.4f} {'-':>10} {'':>18} {'':>8} "
                  f"{'':>9} {'':>8} {p95:>8}")
            continue
        d, (lo, hi), p = metrics.paired_bootstrap(a, b)
        won, lost, pm = metrics.mcnemar_exact([x > 0 for x in a], [y > 0 for y in b])
        print(f"{name(s, f):<44} {len(common):>5} {mean:>7.4f} {d:>+10.4f} "
              f"{f'[{lo:+.4f},{hi:+.4f}]':>18} {p:>8.4f} {f'{won}/{lost}':>9} {pm:>8.4f} {p95:>8}")


if __name__ == "__main__":
    main()
