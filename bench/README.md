# rrbench â€” RecallRealm benchmark harness

Runs every memory system on the **same data, machine and metrics**, and compares them with
significance tests. Step 0 of the roadmap (see `docs/benchmarks/scorecard.md`).

## Layout

```
rrbench/
  datasets.py        LongMemEval-S/M and LoCoMo â†’ one Instance/Doc/Query shape
  splits.py          fixed dev/test split (splits.json, committed)
  metrics.py         recall_any / recall_frac / recall_all / NDCG / MRR, bootstrap, McNemar
  run.py             run one system on one benchmark â†’ per-query JSONL + summary JSON
  ci.py              the reduced suite CI runs, and its regression gate (ci_suite.json)
  fetch.py           pinned dataset downloads
  compare.py         paired comparison of runs (baseline first)
  corpus.py          seeded scale corpora (10k / 100k / 1M chunks) for latency, disk, RAM
  systems/
    base.py          MemorySystem interface: open â†’ ingest â†’ search â†’ close
    recipe.py        plain-RAG baselines and RecallRealm retrieval prototypes
    recallrealm_sys.py  the RecallRealm engine, through its Python binding
    embed.py         local ONNX embeddings/rerankers (fastembed) + embedding cache
    mempalace_sys.py MemPalace 3.12.0, real code, throwaway palace
data/                datasets (not in git)
results/             run outputs (not in git)
.cache/              models and embedding cache (not in git)
```

## Environments

| Env | Create | Systems |
|---|---|---|
| `.venv` | `uv sync --extra mempalace` | recipes, `mempalace`, `mempalace-raw` |
| `.venv` + binding | `$env:VIRTUAL_ENV=".venv"; uvx --from "maturin>=1.9,<2" maturin develop --uv --release -m ../crates/rr-py/Cargo.toml` | `recallrealm:<opts>` |

`recallrealm:` runs the engine itself through its Python binding (`recallrealm`), built from
`crates/rr-py` into the bench venv by the command above (PowerShell; in bash, `VIRTUAL_ENV=.venv uvx ...`).
`uv run --with maturin maturin develop` installs into a throwaway environment instead. Rebuild after
engine changes. Options:
`embed` (`none` for BM25 only), `w_bm25`, `w_vector`, `chunk`, `pool`, `rrf_k`, `agg` (`max|top2`),
`rerank` (`none` turns the default `ms-minilm` reranker off), `depth`, `maxtok`, `profile` (`quality|fast`);
see `rrbench/systems/recallrealm_sys.py`. The binding is imported only when such a run starts.

**Budget track** (`--track budget --budgets 1000,2000,4000,8000`, session granularity): how much
turn-level gold evidence is inside each system's context at a token budget (`ev_recall@B`,
`ev_cov@B`; tokens are `ceil(chars/4)`). `recallrealm:` packs with `Engine.pack`;
`recallrealm:pack=topk` and `mempalace` truncate their ranked results. Compare runs with
`rrbench-compare --metric ev_recall@2000`. Packing options: `mmr`, `merge`, `pack`.

No LLM is used anywhere in the harness: RecallRealm is LLM-free, and so is the system it competes
with (MemPalace). LLM-based memory systems (Mem0, Zep/Graphiti, Letta) are out of scope; their
adapters were removed after one measurement round (see FINDINGS.md).

## Data

| File | Source |
|---|---|
| `data/longmemeval_s_cleaned.json` | huggingface.co/datasets/xiaowu0162/longmemeval-cleaned |
| `data/longmemeval_m_cleaned.json` | same repository (2.55 GiB; streamed, never loaded whole) |
| `data/locomo10.json` | github.com/snap-research/locomo (`data/locomo10.json`) |

## Scale corpora

`python scripts/build_corpora.py` writes `data/corpora/corpus-{10k,100k,1m}/` (`sources.jsonl`,
`queries.jsonl`, `manifest.json`) from LongMemEval-M, LoCoMo and the source of pinned packages in
`.venv` (install with `uv sync --extra mempalace`). Same seed and inputs give byte-identical files;
the manifest records input digests and output sha256. One chunk is a nominal 800 characters.

| Corpus | Sources | Code | Recombined | Build |
|---|---|---|---|---|
| 10k | 742 | 17% | 0% | 17 s |
| 100k | 7,488 | 15% | 0% | 21 s |
| 1M | 72,616 | 4% | 29% | 28 s |

Namespaces ns-0 â€¦ ns-7 halve in size (50% of chunks down to 0.4%), plus ns-tiny with 40 chunks.
`queries.jsonl` holds 1,000 known-item queries (a sentence from one source with one word
dropped), spread evenly over namespaces, for recall@100 of approximate vs exact search. Public
text runs out at about 680k chunks, so 29% of the 1M corpus is recombined sessions (turns
reused from other sessions, flagged `synthetic`).

## Splits

`splits.json` fixes which questions are **dev** and which are **test**:

- LoCoMo: conversations conv-26, 30, 41, 42, 43 are dev; conv-44, 47, 48, 49, 50 are test.
- LongMemEval: 251 dev / 249 test questions, stratified by question type and abstention, seed 2212.
  LongMemEval-S and -M share the same question ids and therefore the same split.

`--limit N` takes the first N questions **in file order**. LongMemEval's file is grouped by question
type, so a limited run covers only one or two types: use it for smoke tests, never for numbers.
An interrupted run continues with `--resume <file>.jsonl` (results are flushed per instance).

Every run uses **dev** by default. Tune on dev only. `--split test` (or `all`) is refused unless
`--release-gate` is passed, and test results must never feed back into tuning. Moving a question
between splits needs `python -m rrbench.splits build --force` and a reviewed commit.

## Run

```
.venv/Scripts/python -m rrbench.run --system rag-minilm --dataset longmemeval
.venv/Scripts/python -m rrbench.run --system mempalace --dataset locomo --granularity dialog
.venv/Scripts/python -m rrbench.run --system "recipe:embed=bge-small,bm25=1,chunk=1200,rerank=ms-minilm" --dataset longmemeval
.venv/Scripts/python -m rrbench.compare results/longmemeval-session/A.jsonl results/longmemeval-session/B.jsonl
.venv/Scripts/python -m rrbench.run --system rag-minilm --dataset locomo --granularity dialog --split test --release-gate
```

## Metrics

Definitions match MemPalace's published runs so numbers line up:

- **LongMemEval R@k** (S and M) = `recall_any@k`: any gold session among the top k sessions.
- **LoCoMo R@k** = `recall_frac@k`: fraction of gold evidence found in the top k.

Summaries and `rrbench.compare` always report the primary metric, its R@1 and MRR, because R@k
saturates on small haystacks and ranking is where systems differ. Runs from different splits are
never compared. Every run also records `recall_all`, NDCG, query latency p50/p95/p99, ingest rate, peak RSS,
store size on disk, and the machine description.

## CI suite

`.github/workflows/bench.yml` runs a reduced dev-split benchmark on every change to `crates/`,
`bench/` or the Cargo files, with the engine's default settings:

```
.venv/Scripts/python -m rrbench.fetch     # pinned datasets into data/, checked by SHA-256
.venv/Scripts/python -m rrbench.ci        # or --system "recallrealm:<opts>"
```

`ci_suite.json` fixes the suite: LoCoMo dialog on conv-26 and conv-30, and 100 LongMemEval-S dev
questions (session) stratified by type and abstention. `rrbench.ci` fails when, against
`ci_baseline.json`, the primary metric or MRR is more than 0.015 lower, search p95 is over 1.5 x,
the suite's instance or query counts differ, or there is no baseline.

The baseline is never updated automatically. To change it (a deliberate quality trade-off or a new
suite), copy the JSON printed by the CI run into `ci_baseline.json` and get it reviewed. Take it
from CI, not from a local machine: p95 depends on the hardware.

## Fairness rules

- Same docs, questions and gold for every system.
- Every system runs fully locally, with no network calls and no LLM.
- The recipe embedding cache speeds up repeat runs; use quality numbers from it, and take
  ingest throughput only from cold-cache runs.
- "Beats" means a significant difference in `rrbench.compare`, not just a higher mean.
