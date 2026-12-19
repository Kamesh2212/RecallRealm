"""The reduced dev-split benchmark CI runs on every engine change, and its regression gate.

    python -m rrbench.ci [--system recallrealm]

Runs both parts of ci_suite.json through rrbench.run and compares them with ci_baseline.json.
Exits non-zero if the primary metric or MRR drops more than TOLERANCE, search p95 exceeds
P95_FACTOR times the baseline, the suite changed, or there is no baseline. Nothing ever writes
the baseline: copy the JSON this prints into it, in a reviewed commit.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

from rrbench import run

BENCH = Path(__file__).resolve().parent.parent
SUITE_FILE = BENCH / "ci_suite.json"
BASELINE_FILE = BENCH / "ci_baseline.json"
PARTS = ("locomo", "longmemeval")

TOLERANCE = 0.015
P95_FACTOR = 1.5


def check(baseline: dict, current: dict) -> list[str]:
    """The failures of `current` against `baseline`, both `{part: values}`; empty is a pass."""
    failures = []
    for part, now in current.items():
        base = baseline.get(part)
        if base is None:
            failures.append(f"{part}: no baseline entry")
            continue
        changed = [k for k in ("instances", "queries", "metric") if base.get(k) != now[k]]
        if changed:
            failures.append(
                f"{part}: suite changed ("
                + ", ".join(f"{k} {base.get(k)} -> {now[k]}" for k in changed)
                + ")"
            )
            continue
        for key, label in (("primary", now["metric"]), ("mrr", "MRR")):
            if base[key] - now[key] > TOLERANCE + 1e-9:
                failures.append(f"{part}: {label} fell from {base[key]:.4f} to {now[key]:.4f}")
        if now["query_ms_p95"] > P95_FACTOR * base["query_ms_p95"]:
            failures.append(
                f"{part}: search p95 {now['query_ms_p95']} ms is over {P95_FACTOR} x "
                f"{base['query_ms_p95']} ms"
            )
    return failures


def table(baseline: dict, current: dict) -> str:
    lines = [f"{'part':<12} {'metric':<14} {'baseline':>10} {'run':>10} {'delta':>10}  verdict"]
    for part, now in current.items():
        base = baseline.get(part) or {}
        for key, label in (
            ("primary", now["metric"]),
            ("mrr", "MRR"),
            ("query_ms_p95", "p95 ms"),
        ):
            b, c = base.get(key), now[key]
            if b is None:
                lines.append(f"{part:<12} {label:<14} {'-':>10} {c:>10} {'-':>10}  NO BASELINE")
                continue
            if key == "query_ms_p95":
                bad = c > P95_FACTOR * b
            else:
                bad = b - c > TOLERANCE + 1e-9
            lines.append(
                f"{part:<12} {label:<14} {b:>10} {c:>10} {c - b:>+10.4f}  {'FAIL' if bad else 'ok'}"
            )
    return "\n".join(lines)


def run_part(system: str, part: str, suite: dict) -> dict:
    """Run one part of the suite and return its baseline-shaped values."""
    spec = suite[part]
    tag = f"ci{time.time_ns()}"
    argv = ["--system", system, "--dataset", part, "--granularity", spec["granularity"]]
    with tempfile.TemporaryDirectory() as tmp:
        if part == "locomo":
            # The file's first conversations are the dev ones; checked against the ids below.
            ids = spec["ids"]
            argv += ["--limit", str(len(ids))]
        else:
            ids = [i for group in spec["strata"].values() for i in group]
            ids_file = Path(tmp) / "ids.json"
            ids_file.write_text(json.dumps(ids), encoding="utf-8")
            argv += ["--ids", str(ids_file)]
        run.main(argv + ["--tag", tag])
    out_dir = run.RESULTS / f"{part}-{spec['granularity']}"
    (summary_path,) = out_dir.glob(f"*-{tag}-dev-*.summary.json")
    rows_path = summary_path.with_name(summary_path.name.replace(".summary.json", ".jsonl"))
    ran = {json.loads(line)["instance"] for line in rows_path.read_text("utf-8").splitlines()}
    if ran != set(ids):
        raise SystemExit(
            f"{part}: ran {len(ran)} instances, not the {len(ids)} of the suite "
            f"(missing {sorted(set(ids) - ran)}, extra {sorted(ran - set(ids))})"
        )
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "instances": s["instances"],
        "queries": s["queries"],
        "metric": s["primary_metric"],
        "primary": s["primary"],
        "mrr": s["mrr"],
        "query_ms_p95": s["perf"]["query_ms_p95"],
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--system", default="recallrealm")
    args = ap.parse_args(argv)

    suite = json.loads(SUITE_FILE.read_text(encoding="utf-8"))
    current = {part: run_part(args.system, part, suite) for part in PARTS}
    baseline = (
        json.loads(BASELINE_FILE.read_text(encoding="utf-8")) if BASELINE_FILE.exists() else {}
    )
    failures = check(baseline, current)

    print("\n" + table(baseline, current))
    print(f"\nthis run, as {BASELINE_FILE.name}:\n{json.dumps(current, indent=2)}")
    if failures:
        print("\nFAILED:\n" + "\n".join(f"  {f}" for f in failures))
        raise SystemExit(1)
    print("\nPASSED")


if __name__ == "__main__":
    main()
