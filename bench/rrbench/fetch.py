"""Download the CI suite's datasets from pinned sources, checked by SHA-256.

    python -m rrbench.fetch

A file already in data/ with the right hash is kept. A download with another hash is deleted and
fails the run. The datasets are never committed: LoCoMo is licensed for non-commercial use.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

from rrbench.datasets import DATA_DIR

SOURCES = {
    "locomo10.json": (
        (
            "https://raw.githubusercontent.com/snap-research/locomo/"
            "cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc/data/locomo10.json"
        ),
        "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4",
    ),
    "longmemeval_s_cleaned.json": (
        (
            "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/"
            "98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json"
        ),
        "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
    ),
}


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url: str, digest: str, dest: Path) -> None:
    """Put the file at `url` in `dest`, which only ever holds content with that hash."""
    if dest.exists() and sha256(dest) == digest:
        print(f"{dest.name}: present, hash ok")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out)
        got = sha256(part)
        if got != digest:
            raise SystemExit(f"{dest.name}: sha256 {got} from {url}, expected {digest}")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    print(f"{dest.name}: downloaded, hash ok")


def main() -> None:
    for name, (url, digest) in SOURCES.items():
        fetch(url, digest, DATA_DIR / name)


if __name__ == "__main__":
    main()
