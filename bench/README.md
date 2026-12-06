# rrbench — RecallRealm benchmark harness

Runs every memory system on the **same data, machine and metrics**, and compares them with
significance tests. Step 0 of the roadmap (see `docs/benchmarks/scorecard.md`).

## Layout

```
rrbench/
  datasets.py        LongMemEval-S/M and LoCoMo → one Instance/Doc/Query shape
  splits.py          fixed dev/test split (splits.json, committed)
  metrics.py         recall_any / recall_frac / recall_all / NDCG / MRR, bootstrap, McNemar
  run.py             run one system on one benchmark → per-query JSONL + summary JSON
  compare.py         paired comparison of runs (baseline first)
  systems/
    base.py          MemorySystem interface: open → ingest → search → close
    recipe.py        plain-RAG baselines and RecallRealm retrieval prototypes
    embed.py         local ONNX embeddings/rerankers (fastembed) + embedding cache
    mempalace_sys.py MemPalace 3.12.0, real code, throwaway palace
    mem0_sys.py      Mem0 (mem0ai) with a local LLM via Ollama
    graphiti_sys.py  Graphiti (Zep's engine), embedded store, local LLM via Ollama
data/                datasets (not in git)
results/             run outputs (not in git)
.cache/              models and embedding cache (not in git)
```

## Environments

Each competitor has its own virtual environment so dependency trees never mix:

| Env | Create | Systems |
|---|---|---|
| `.venv` | `uv sync --extra mempalace` | recipes, `mempalace`, `mempalace-raw` |
| `.venv-mem0` | `UV_PROJECT_ENVIRONMENT=.venv-mem0 uv sync --extra mem0` | `mem0` |
| `.venv-graphiti` | `UV_PROJECT_ENVIRONMENT=.venv-graphiti uv sync --extra graphiti` | `graphiti` |

## Data

| File | Source |
|---|---|
| `data/longmemeval_s_cleaned.json` | huggingface.co/datasets/xiaowu0162/longmemeval-cleaned |
| `data/longmemeval_m_cleaned.json` | same repository (2.55 GiB; streamed, never loaded whole) |
| `data/locomo10.json` | github.com/snap-research/locomo (`data/locomo10.json`) |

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
.venv-mem0/Scripts/python -m rrbench.run --system mem0 --dataset locomo --limit 1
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
store size on disk, LLM calls (for LLM-based systems), and the machine description.

## Fairness rules

- Same docs, questions and gold for every system. Systems that store derived memories
  (Mem0 facts, Graphiti edges) are scored by mapping each hit back to the doc it came from;
  hits that cannot be traced are counted (`untraced_hits`).
- Competitors run fully locally by default (Ollama for LLMs). Their upstream telemetry
  (Mem0 and Graphiti both default to PostHog) is switched off by the adapters.
- The recipe embedding cache speeds up repeat runs; use quality numbers from it, and take
  ingest throughput only from cold-cache runs.
- "Beats" means a significant difference in `rrbench.compare`, not just a higher mean.
