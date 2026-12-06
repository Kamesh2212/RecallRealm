"""Golden cases for the Rust chunker, made with the reference recipe's own chunk_parts.

Inputs come from a tiny LCG that tests/chunk.rs reimplements, so only settings, the chunk count
and a SHA-256 of the chunk texts are stored. Run from the repo root (bench must be importable):

    bench/.venv/Scripts/python crates/rr-core/tests/fixtures/chunk/make_golden.py
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "bench"))
from rrbench.systems.recipe import chunk_parts  # noqa: E402

ALPHABET = "abcdefghij klmnop\nqrstuvwxyz éüß—中文🎉"
LENGTHS = [1, 5, 20, 80, 200, 500, 900, 1500, 3000]
MAXES = [1, 7, 50, 200, 800, 1200]
M64 = (1 << 64) - 1


class Lcg:
    def __init__(self, seed: int):
        self.x = seed & M64

    def next(self, n: int) -> int:
        self.x = (self.x * 6364136223846793005 + 1442695040888963407) & M64
        return (self.x >> 33) % n


def case(seed: int) -> tuple[int, list[str]]:
    r = Lcg(seed)
    max_chars = MAXES[r.next(len(MAXES))]
    parts = []
    for _ in range(r.next(31)):
        n = 1 + r.next(LENGTHS[r.next(len(LENGTHS))])
        parts.append("".join(ALPHABET[r.next(len(ALPHABET))] for _ in range(n)))
    return max_chars, parts


def digest(chunks: list[str]) -> str:
    return hashlib.sha256("\0".join(chunks).encode()).hexdigest()


cases = []
for seed in range(500):
    max_chars, parts = case(seed)
    chunks = chunk_parts(parts, max_chars)
    cases.append({"seed": seed, "max_chars": max_chars, "n": len(chunks), "sha256": digest(chunks)})
out = Path(__file__).with_name("golden.json")
out.write_text(json.dumps(cases, indent=0) + "\n", encoding="utf-8")
print(f"{len(cases)} cases, {out.stat().st_size} bytes")
