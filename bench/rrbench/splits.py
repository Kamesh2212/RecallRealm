"""Fixed dev/test splits, so tuning never touches the questions we report on.

    python -m rrbench.splits build      # write splits.json from the data files (once)
    python -m rrbench.splits show       # print split sizes and category balance

The split file is committed. Code changes never move a question between splits;
only an explicit `build --force` does, and that must be a reviewed change.

- LoCoMo: by conversation. The first five conversations in the file are dev, the
  last five are test, so no conversation's questions appear in both.
- LongMemEval: by question, stratified by question type and by abstention
  (ids ending in "_abs"), shuffled with a fixed seed. LongMemEval-S and
  LongMemEval-M share the same 500 question ids, so one split serves both.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SPLITS_FILE = Path(__file__).resolve().parent.parent / "splits.json"
SEED = 2212
SPLITS = ("dev", "test")

#: Datasets that share another dataset's split.
SPLIT_KEY = {"longmemeval": "longmemeval", "longmemeval-m": "longmemeval", "locomo": "locomo"}


def split_longmemeval(entries: list[dict], seed: int = SEED) -> dict[str, list[str]]:
    """Half of each (question type, abstention) stratum to dev, the rest to test."""
    strata: dict[tuple[str, bool], list[str]] = defaultdict(list)
    for e in entries:
        qid = e["question_id"]
        strata[(e["question_type"], qid.endswith("_abs"))].append(qid)
    rng = random.Random(seed)
    dev, test = [], []
    for key in sorted(strata):
        ids = sorted(strata[key])
        rng.shuffle(ids)
        half = (len(ids) + 1) // 2
        dev += ids[:half]
        test += ids[half:]
    return {"dev": sorted(dev), "test": sorted(test)}


def split_locomo(conversations: list[dict]) -> dict[str, list[str]]:
    ids = [c["sample_id"] for c in conversations]
    half = len(ids) // 2
    return {"dev": ids[:half], "test": ids[half:]}


def build(lme_entries: list[dict], locomo_convs: list[dict], seed: int = SEED) -> dict:
    return {
        "seed": seed,
        "note": "Tune on dev only. Test runs only at release gates (rrbench.run --release-gate).",
        "longmemeval": split_longmemeval(lme_entries, seed),
        "locomo": split_locomo(locomo_convs),
    }


def load(path: Path | None = None) -> dict:
    path = path or SPLITS_FILE
    if not path.exists():
        raise SystemExit(f"{path} not found; run `python -m rrbench.splits build` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def ids_for(dataset: str, split: str, path: Path | None = None) -> set[str] | None:
    """Instance ids in `split` for `dataset`; None means every instance ("all")."""
    if split == "all":
        return None
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS} or 'all'")
    return set(load(path)[SPLIT_KEY[dataset]][split])


def _main(argv: list[str] | None = None) -> None:
    from rrbench.datasets import DATA_DIR

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", choices=["build", "show"])
    ap.add_argument("--force", action="store_true", help="overwrite an existing split file")
    args = ap.parse_args(argv)

    if args.command == "build":
        if SPLITS_FILE.exists() and not args.force:
            raise SystemExit(f"{SPLITS_FILE} exists; moving questions needs --force.")
        lme = json.loads((DATA_DIR / "longmemeval_s_cleaned.json").read_text(encoding="utf-8"))
        loc = json.loads((DATA_DIR / "locomo10.json").read_text(encoding="utf-8"))
        SPLITS_FILE.write_text(json.dumps(build(lme, loc), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {SPLITS_FILE}")

    s = load()
    lme = json.loads((DATA_DIR / "longmemeval_s_cleaned.json").read_text(encoding="utf-8"))
    qtype = {e["question_id"]: e["question_type"] for e in lme}
    for split in SPLITS:
        ids = s["longmemeval"][split]
        print(f"longmemeval {split}: {len(ids)} questions, "
              f"{sum(i.endswith('_abs') for i in ids)} abstention, "
              f"{dict(sorted(Counter(qtype[i] for i in ids).items()))}")
    for split in SPLITS:
        print(f"locomo {split}: {s['locomo'][split]}")


if __name__ == "__main__":
    _main()
