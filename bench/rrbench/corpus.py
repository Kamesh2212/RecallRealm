"""Seeded scale corpora (10k / 100k / 1M chunks) for latency, disk and RAM measurements.

    python -m rrbench.corpus --chunks 100000 --out data/corpus-100k
    python -m rrbench.corpus --chunks 1000000 --out data/corpus-1m --code-root <dir> ...

Built only from public data: LongMemEval-M and LoCoMo conversations, and the source code and
docs of pinned open-source packages (the bench environment with the mempalace extra, versions
fixed by uv.lock). No personal data.

A "chunk" here is a nominal 800 characters (the reference recipe's chunk size), so a corpus of
N chunks holds about N * 800 characters. The engine's own chunker decides the real count.

Output directory:
  sources.jsonl   one source per line: id, namespace, kind (conversation|code|document),
                  time, title, synthetic, and turns [{role, content}] or text
  queries.jsonl   queries with known targets (see `make_queries`)
Documents (README-style .md/.rst/.txt files) are scarce in the pinned packages: under 100
chunks, so "document" is a small share at every size.
  manifest.json   seed, sizes per kind and namespace, input digests, output sha256

The same seed and the same inputs give byte-identical output. Input digests are recorded so a
different input set is visible in the manifest.

Public text runs out at about 680k chunks (about 640k of conversation, the rest code and docs),
so code is about 15% of a 10k or 100k corpus but only a few percent at 1M. Beyond that the
generator adds recombined sessions (`synthetic: true`): new sessions built from turns of other
sessions, so text repeats at turn level. Disk and compression figures at 1M include them; the
manifest reports their share.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

CHUNK_CHARS = 800
SEED = 2212
MIX = {"code": 0.15, "document": 0.05}  # the rest is conversation
MAX_FILE_BYTES = 200_000  # skip generated or vendored giants
#: Namespace sizes, as shares of the corpus: halving shares plus one tiny namespace, so filtered
#: search is tested from "most of the store" down to a few dozen chunks.
NAMESPACES = 8
TINY_CHUNKS = 40


@dataclass
class Item:
    kind: str
    title: str
    time: str = ""
    turns: list[dict] = field(default_factory=list)
    text: str = ""
    synthetic: bool = False

    def chars(self) -> int:
        return len(self.text) if self.text else sum(len(t["content"]) for t in self.turns)

    def chunks(self) -> int:
        return max(1, math.ceil(self.chars() / CHUNK_CHARS))


# --------------------------------------------------------------------------- inputs


class Digest:
    """sha256 over everything read, in read order."""

    def __init__(self) -> None:
        self.h = hashlib.sha256()
        self.bytes = 0

    def add(self, b: bytes) -> None:
        self.h.update(b)
        self.bytes += len(b)

    def hex(self) -> str:
        return self.h.hexdigest()


def _lme_date(s: str) -> str:
    m = re.match(r"(\d{4})/(\d{2})/(\d{2})", s or "")
    return f"{m[1]}-{m[2]}-{m[3]}" if m else ""


_MONTHS = {m: i for i, m in enumerate(
    "january february march april may june july august september october november december"
    .split(), 1)}


def _locomo_date(s: str) -> str:
    """'1:56 pm on 8 May, 2023' -> '2023-05-08'."""
    m = re.search(r"(\d{1,2}) (\w+),? (\d{4})", s or "")
    if not m or m[2].lower() not in _MONTHS:
        return ""
    return f"{m[3]}-{_MONTHS[m[2].lower()]:02d}-{int(m[1]):02d}"


def lme_sessions(path: Path, digest: Digest) -> Iterator[Item]:
    """Unique LongMemEval sessions in file order (the file repeats sessions across questions)."""
    import ijson

    seen: set[str] = set()
    with open(path, "rb") as f:
        digest.add(f"{path.name}:{path.stat().st_size}".encode())
        for e in ijson.items(f, "item"):
            for sid, sess, d in zip(
                e["haystack_session_ids"], e["haystack_sessions"], e["haystack_dates"]
            ):
                if sid in seen:
                    continue
                seen.add(sid)
                turns = [{"role": t["role"], "content": t["content"]} for t in sess]
                if turns:
                    yield Item("conversation", f"lme:{sid}", _lme_date(d), turns)


def locomo_sessions(path: Path, digest: Digest) -> Iterator[Item]:
    raw = path.read_bytes()
    digest.add(raw)
    for conv in json.loads(raw):
        c = conv["conversation"]
        n = 1
        while f"session_{n}" in c:
            turns = [{"role": d.get("speaker", "?"), "content": d.get("text", "")}
                     for d in c[f"session_{n}"]]
            if turns:
                yield Item("conversation", f"locomo:{conv['sample_id']}:s{n}",
                           _locomo_date(c.get(f"session_{n}_date_time", "")), turns)
            n += 1


def files(roots: list[Path], suffixes: tuple[str, ...], kind: str, digest: Digest) -> list[Item]:
    out = []
    for root in roots:
        paths = sorted(p for p in root.rglob("*") if p.suffix in suffixes and p.is_file())
        for p in paths:
            if p.stat().st_size > MAX_FILE_BYTES:
                continue
            raw = p.read_bytes()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if not text.strip():
                continue
            digest.add(p.relative_to(root).as_posix().encode() + b"\0" + raw)
            out.append(Item(kind, f"{root.name}/{p.relative_to(root).as_posix()}", text=text))
    return out


# --------------------------------------------------------------------------- selection


def take(pool: list[Item], budget: int) -> tuple[list[Item], int]:
    """Items from the front of `pool` until `budget` chunks are reached."""
    out, n = [], 0
    for it in pool:
        if n >= budget:
            break
        out.append(it)
        n += it.chunks()
    return out, n


def recombined(convs: list[Item], budget: int, rng: random.Random) -> list[Item]:
    """New sessions from turns of other sessions, until `budget` chunks are added."""
    turns = [t for c in convs for t in c.turns]
    dates = [c.time for c in convs if c.time] or [""]
    out, n, i = [], 0, 0
    while n < budget and turns:
        k = rng.randint(6, 20)
        it = Item("conversation", f"recombined:{i}", rng.choice(dates),
                  [turns[rng.randrange(len(turns))] for _ in range(k)], synthetic=True)
        out.append(it)
        n += it.chunks()
        i += 1
    return out


def namespace_shares(n: int = NAMESPACES) -> list[float]:
    w = [2.0 ** -i for i in range(n)]
    s = sum(w)
    return [x / s for x in w]


def assign_namespaces(items: list[Item], total: int, rng: random.Random) -> list[str]:
    """ns-0 .. ns-7 with halving shares of chunks, plus ns-tiny with about TINY_CHUNKS chunks."""
    order = list(range(len(items)))
    rng.shuffle(order)
    shares = namespace_shares()
    caps = [s * max(0, total - TINY_CHUNKS) for s in shares]
    ns = [""] * len(items)
    filled = [0.0] * len(caps)
    tiny = 0
    for idx in order:
        c = items[idx].chunks()
        if tiny + c <= TINY_CHUNKS:
            ns[idx], tiny = "ns-tiny", tiny + c
            continue
        # the namespace furthest below its share takes the item
        j = min(range(len(caps)), key=lambda j: (filled[j] / caps[j]) if caps[j] else math.inf)
        ns[idx] = f"ns-{j}"
        filled[j] += c
    return ns


# --------------------------------------------------------------------------- queries


_SENT = re.compile(r"[^.!?\n]{40,240}[.!?]?")


def make_queries(sources: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Known-item queries: a sentence copied from one source, with one word dropped.

    The target is that source and the sentence's character offset in its text (for
    conversations, the offset within the turn). Queries are spread evenly over namespaces, so
    the tiny namespace gets as many as the largest one: filtered search is tested where it is
    hardest. Use them for recall@100 of approximate vs exact search, and for latency.
    """
    by_ns: dict[str, list[int]] = {}
    for i, s in enumerate(sources):
        by_ns.setdefault(s["namespace"], []).append(i)
    names = sorted(by_ns)
    out: list[dict] = []
    attempts = 0
    while len(out) < n and attempts < n * 50:
        attempts += 1
        ns = names[len(out) % len(names)]
        s = sources[rng.choice(by_ns[ns])]
        if s["kind"] == "conversation":
            ti = rng.randrange(len(s["turns"]))
            text, where = s["turns"][ti]["content"], {"turn": ti}
        else:
            text, where = s["text"], {}
        sents = list(_SENT.finditer(text))
        if not sents:
            continue
        m = rng.choice(sents)
        words = m.group().split()
        if len(words) < 6:
            continue
        del words[rng.randrange(len(words))]
        out.append({"qid": f"q{len(out)}", "namespace": ns, "text": " ".join(words),
                    "target": s["id"], **where, "offset": m.start(), "length": len(m.group())})
    return out


# --------------------------------------------------------------------------- build


def build(
    chunks: int,
    seed: int,
    convs: list[Item],
    code: list[Item],
    docs: list[Item],
    n_queries: int,
) -> tuple[list[dict], list[dict], dict]:
    rng = random.Random(seed)
    for pool in (convs, code, docs):
        rng.shuffle(pool)
    picked_code, n_code = take(code, int(chunks * MIX["code"]))
    picked_docs, n_docs = take(docs, int(chunks * MIX["document"]))
    picked_conv, n_conv = take(convs, chunks - n_code - n_docs)
    synth = recombined(convs, chunks - n_code - n_docs - n_conv, rng)
    items = picked_conv + synth + picked_code + picked_docs
    total = sum(it.chunks() for it in items)
    ns = assign_namespaces(items, total, rng)

    start = date(2023, 1, 1)
    sources = []
    for i, (it, n) in enumerate(zip(items, ns)):
        when = it.time or (start + timedelta(days=rng.randrange(365))).isoformat()
        rec = {"id": f"src-{i:07d}", "namespace": n, "kind": it.kind, "time": when,
               "title": it.title, "synthetic": it.synthetic}
        if it.turns:
            rec["turns"] = it.turns
        else:
            rec["text"] = it.text
        sources.append(rec)
    sources.sort(key=lambda r: r["id"])
    queries = make_queries(sources, n_queries, rng)

    per_kind: Counter = Counter()
    per_ns: Counter = Counter()
    for it, n in zip(items, ns):
        per_kind[it.kind] += it.chunks()
        per_ns[n] += it.chunks()
    stats = {
        "chunks_requested": chunks,
        "chunks_nominal": total,
        "chunk_chars": CHUNK_CHARS,
        "sources": len(sources),
        "chunks_by_kind": dict(sorted(per_kind.items())),
        "chunks_by_namespace": dict(sorted(per_ns.items())),
        "synthetic_chunks": sum(it.chunks() for it in synth),
        "queries": len(queries),
    }
    return sources, queries, stats


def write_jsonl(path: Path, rows: list[dict]) -> str:
    h = hashlib.sha256()
    with open(path, "wb") as f:
        for r in rows:
            b = (json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
            h.update(b)
            f.write(b)
    return h.hexdigest()


def generate(
    out: Path,
    chunks: int,
    seed: int,
    lme_path: Path | None,
    locomo_path: Path | None,
    code_roots: list[Path],
    n_queries: int,
) -> dict:
    t0 = time.perf_counter()
    dig = {k: Digest() for k in ("longmemeval", "locomo", "code", "documents")}
    convs: list[Item] = []
    if lme_path:
        convs += list(lme_sessions(lme_path, dig["longmemeval"]))
    if locomo_path:
        convs += list(locomo_sessions(locomo_path, dig["locomo"]))
    code = files(code_roots, (".py",), "code", dig["code"])
    docs = files(code_roots, (".md", ".rst", ".txt"), "document", dig["documents"])

    sources, queries, stats = build(chunks, seed, convs, code, docs, n_queries)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": seed,
        **stats,
        "inputs": {k: {"bytes": d.bytes, "sha256": d.hex()} for k, d in dig.items()},
        "code_roots": [p.name for p in code_roots],
        "outputs": {
            "sources.jsonl": write_jsonl(out / "sources.jsonl", sources),
            "queries.jsonl": write_jsonl(out / "queries.jsonl", queries),
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    manifest["build_seconds"] = round(time.perf_counter() - t0, 1)  # not written: not stable
    return manifest


def default_code_roots() -> list[Path]:
    """Source of pinned packages in the bench environment (versions fixed by uv.lock)."""
    site = Path(__file__).resolve().parents[1] / ".venv" / "Lib" / "site-packages"
    if not site.exists():  # Linux/macOS layout
        site = next((Path(__file__).resolve().parents[1] / ".venv" / "lib").glob(
            "python*/site-packages"), site)
    # Hand-written code only: generated API clients (e.g. kubernetes) would skew compression.
    names = ["numpy", "pygments", "onnxruntime", "huggingface_hub", "chromadb", "pydantic",
             "opentelemetry", "_pytest", "rich", "PIL", "google", "fastembed", "tqdm",
             "requests", "urllib3", "psutil", "ijson"]
    return [site / n for n in names if (site / n).is_dir()]


def main(argv: list[str] | None = None) -> None:
    from rrbench.datasets import DATA_DIR

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--chunks", type=int, required=True, help="nominal chunks (800 chars each)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--code-root", type=Path, action="append",
                    help="directory of public source code/docs (repeatable); default: pinned "
                         "packages in bench/.venv")
    args = ap.parse_args(argv)
    m = generate(args.out, args.chunks, args.seed, DATA_DIR / "longmemeval_m_cleaned.json",
                 DATA_DIR / "locomo10.json", args.code_root or default_code_roots(), args.queries)
    print(json.dumps({k: m[k] for k in ("chunks_nominal", "sources", "synthetic_chunks",
                                        "chunks_by_kind", "queries", "build_seconds")}, indent=1))


if __name__ == "__main__":
    main()
