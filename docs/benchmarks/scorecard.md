# Benchmark scorecard

RecallRealm's main competitor is **MemPalace**: the goal is to beat it on every measurable axis. A capability ships only when this scorecard shows it helps. Every row is measured on the **same machine, corpus and harness** for RecallRealm and every system it is compared with.

**No LLMs.** RecallRealm uses no generative language model anywhere: not on the write path, not in retrieval, not in enrichment, and not in this harness. The only models are small local encoders of the kind MemPalace also uses (embedder, cross-encoder reranker, entity tagger). Systems that need an LLM to build or read memory (Mem0, Zep/Graphiti, Letta, Cognee and similar) are out of scope; RecallRealm does not aim to beat them on their LLM-judged answer metrics.

## Systems compared

| System | Kind | Notes for the harness |
|---|---|---|
| MemPalace v3.12.0 | Local, verbatim, hybrid search | The main competitor; published retrieval numbers to re-measure |
| Plain RAG baseline | Embedding + BM25, no memory logic | Sanity floor: every system should beat it |

Another LLM-free, local memory system joins the table when it has a working adapter.

## Method

- **Harness:** Python, one adapter per system, identical inputs, each system in its recommended local configuration.
- **Two tracks:**
  1. **Retrieval track:** recall@k, R@1, MRR and NDCG of the gold evidence.
  2. **Budget track:** evidence recall inside a fixed token budget (how much gold evidence the packed context contains at 1k, 2k, 4k and 8k tokens), so packing is judged on what a caller actually receives. No answering model or judge is used.
- **Published numbers are not enough.** Published results use different metrics and settings, and some are disputed. A result counts only from our own run.
- **Dev/test split.** Every benchmark has a fixed, seeded split committed in `bench/`. All tuning (models, chunking, fusion weights, reranker, packing) uses the **dev** split only. The **test** split runs only at release gates, once per gate, for RecallRealm and MemPalace alike, and its results are never used for tuning. The split is in `bench/splits.json`: LoCoMo conversations 1–5 dev, 6–10 test; LongMemEval-S and LongMemEval-M share one question split (251 dev / 249 test), stratified by question type and abstention.
- **Ranking, not only recall.** R@1 and MRR are reported next to every R@k; at small haystacks R@k saturates and ranking is where systems differ.
- **Significance:** paired bootstrap or McNemar tests on per-question results. "Beats" means statistically significant, not a higher number.
- **Hardware:** recorded with every run (CPU, RAM, disk, OS, GPU if used). Primary target: CPU-only laptop.
- **Runs:** 5 runs per latency figure. Report p50, p95 and p99. Cold start and warm start are reported separately.
- **Modes:** every run is local, with no network calls. Personal data is never used for benchmark runs.
- **CI:** a reduced suite runs on every change. The full suite runs before every release.

## 1. Public benchmarks

| Benchmark | Retrieval metric | Budget metric | MemPalace (our run) | RecallRealm | Target |
|---|---|---|---|---|---|
| LongMemEval (500 q) | R@5, R@1, MRR | Evidence recall @ token budget | — | — | beat MemPalace |
| LongMemEval-M (~500 sessions per question) | R@5, R@1, MRR | Evidence recall @ token budget | — | — | beat MemPalace |
| LoCoMo (1,986 q) | R@10, R@1, MRR | Evidence recall @ token budget | — | — | beat MemPalace |
| ConvoMem | Avg recall | — | — | — | beat MemPalace |
| MemBench | R@5 | — | — | — | beat MemPalace |

A per-system breakdown is kept in `bench/results/`. MemPalace's published retrieval numbers (v3.12.0 README: LongMemEval R@5 96.6%, LoCoMo R@10 88.9%, ConvoMem 92.9%, MemBench R@5 80.3%) are the first reference points, to be re-measured in phase 0.

## 2. New benchmark families

Built in phase 0. Each set has ground-truth evidence spans, so recall and precision can be scored.

| Family | What it tests | Metric |
|---|---|---|
| Multi-hop | Answers needing 2–3 linked memories | Evidence recall@10 |
| Current vs past | "What is X now?" vs "What was X in March?" | Current (or dated) evidence ranked first |
| Change history | "What changed and why?" | Evidence recall, ordering accuracy |
| Abstention | Questions with no supporting memory | Correct-abstain rate (nothing above the score threshold), false-hit rate |
| Contradiction | Conflicting statements across time and sources | Conflict surfaced rate |
| Context leakage | Same terms in different projects | Off-context results in top-10 |
| Procedures | "How do I repeat that workflow?" | Evidence recall, step order |

## 3. Performance

| Measure | MemPalace | Target |
|---|---|---|
| Hook call latency p95 | measure (MemPalace budget: 500 ms) | ≤ 50 ms |
| Synchronous ingest of one hook payload | — | ≤ 10 ms |
| Wake-up context build | measure (MemPalace budget: 100 ms) | ≤ 30 ms |
| Search p95 at 10k / 100k / 1M chunks, no reranker | measure | ≤ 20 / 50 / 100 ms |
| Search p95 at 100k chunks, with reranker | measure | ≤ 150 ms |
| Ingest throughput, CPU-only (chunks/s, L1 complete) | measure | higher than MemPalace |
| Cold start of the daemon | measure | ≤ 300 ms excluding model load |
| Index rebuild time per 100k chunks | measure | lower than MemPalace |

**Measured (engine).** Search p95 at 1M chunks, no reranker, vector stage only (full pipeline measured in #29): 3.1 ms unfiltered and about 74 ms worst filtered, against the target of ≤ 100 ms. Targets are unchanged. Source: [ADR-0003](../adr/0003-vector-index.md), implementation notes for #21.

## 4. Efficiency

| Measure | Target |
|---|---|
| Disk per 1,000 memories (all files) | lower than MemPalace |
| Idle RAM of the daemon, models unloaded | lower than MemPalace |
| Idle RAM of the daemon, models loaded | report |
| RAM at 1M chunks | report; budget set after phase 1 |
| LLM calls (ingest and query) | 0, always |
| Provenance coverage of derived items | 100% |

## 5. Activation and graph costs

| Measure | Target |
|---|---|
| Nodes touched per activation query p95 | ≤ node budget (default 2,000) |
| Activation stage latency p95 | ≤ 20 ms at 1M chunks |
| Multi-hop gain over the default path | positive, at no more than +30 ms p95 |
