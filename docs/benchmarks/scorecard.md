# Benchmark scorecard

RecallRealm's goal is to outperform **every comparable memory system for AI**, not one tool. A capability ships only when this scorecard shows it helps. Every row is measured on the **same machine, corpus and harness** for RecallRealm and every competitor.

## Competitors

| System | Kind | Notes for the harness |
|---|---|---|
| MemPalace | Local, verbatim, hybrid search | First competitor measured; published retrieval numbers |
| Mem0 / OpenMemory | LLM-extracted facts + vector search (+ optional graph) | Uses an LLM on ingest; run with a local LLM and, separately, its default provider |
| Zep / Graphiti | Temporal knowledge graph | Uses an LLM on ingest; Graphiti is open source and can run locally |
| Letta (MemGPT) | Agent-managed tiered memory | Memory is edited by the agent itself; measured end to end |
| Cognee | Graph + vector memory pipeline | LLM-built graph |
| LangMem | LangChain/LangGraph memory toolkit | Library, measured through its store |
| Supermemory | Memory API | Hosted by default; measured only if a self-hosted path exists |
| MemOS, MemoryOS, A-MEM, MIRIX, Memobase | Research and open-source memory systems | Added when they install and run reproducibly |
| HippoRAG 2 | Graph retrieval (PPR) | The closest prior art to our activation stage |
| Plain RAG baseline | Embedding + BM25, no memory logic | Sanity floor: every system should beat it |

The list is reviewed before every release. A new system joins as soon as it has a working adapter. Built-in memory in hosted assistants (ChatGPT, Claude, Gemini) cannot be run on our harness, so it is not scored.

## Method

- **Harness:** Python, one adapter per system, identical inputs. Each competitor runs in its **recommended configuration**, and also in a **local-only configuration** where possible.
- **Three tracks,** because systems publish different things:
  1. **Retrieval track:** recall@k and NDCG of evidence. Only for systems that return their retrieved evidence.
  2. **Answer track:** end-to-end question answering. Every system's retrieved context goes to the **same answering model with the same prompt**, and is graded by the **same judge**. This removes the answering model as a variable.
  3. **Cost track:** LLM calls and tokens per 1,000 ingested messages and per query, ingest time, and money spent where a paid API is involved.
- **Published numbers are not enough.** Competitors' published results use different metrics, judges and settings, and some are disputed. A result counts only from our own run.
- **Dev/test split.** Every benchmark has a fixed, seeded split committed in `bench/`. All tuning (models, chunking, fusion weights, reranker, packing) uses the **dev** split only. The **test** split runs only at release gates, once per gate, for RecallRealm and every competitor alike, and its results are never used for tuning. The split is in `bench/splits.json`: LoCoMo conversations 1–5 dev, 6–10 test; LongMemEval-S and LongMemEval-M share one question split (251 dev / 249 test), stratified by question type and abstention.
- **Ranking, not only recall.** R@1 and MRR are reported next to every R@k; at small haystacks R@k saturates and ranking is where systems differ.
- **Significance:** paired bootstrap or McNemar tests on per-question results. "Beats" means statistically significant, not a higher number.
- **Hardware:** recorded with every run (CPU, RAM, disk, OS, GPU if used). Primary target: CPU-only laptop.
- **Runs:** 5 runs per latency figure. Report p50, p95 and p99. Cold start and warm start are reported separately.
- **Modes:** RecallRealm is measured in its default mode (no API calls). Any mode that uses an LLM is reported separately, with the number of calls.
- **Data:** only public benchmark data is sent to any hosted competitor API, and only with the owner's API key and consent. Personal data is never used for competitor runs.
- **CI:** a reduced suite runs on every change. The full suite runs before every release.

## 1. Public benchmarks

| Benchmark | Retrieval metric | Answer metric | Best competitor (our run) | RecallRealm | Target |
|---|---|---|---|---|---|
| LongMemEval (500 q) | R@5 | Judge accuracy | — | — | best of all |
| LongMemEval-M (~500 sessions per question) | R@5, R@1 | Judge accuracy | — | — | best of all |
| LoCoMo (1,986 q) | R@10 | Judge accuracy | — | — | best of all |
| ConvoMem | Avg recall | — | — | — | best of all |
| MemBench | R@5 | Accuracy | — | — | best of all |

A per-system breakdown is kept in `bench/results/`. MemPalace's published retrieval numbers (v3.12.0 README: LongMemEval R@5 96.6%, LoCoMo R@10 88.9%, ConvoMem 92.9%, MemBench R@5 80.3%) are the first reference points, to be re-measured in phase 0.

## 2. New benchmark families

Built in phase 0. Each set has ground-truth evidence spans, so recall and precision can be scored.

| Family | What it tests | Metric |
|---|---|---|
| Multi-hop | Answers needing 2–3 linked memories | Evidence recall@10 |
| Current vs past | "What is X now?" vs "What was X in March?" | Exact-match accuracy |
| Change history | "What changed and why?" | Evidence recall, ordering accuracy |
| Abstention | Questions with no supporting memory | Correct-abstain rate, false-answer rate |
| Contradiction | Conflicting statements across time and sources | Conflict surfaced rate |
| Context leakage | Same terms in different projects | Off-context results in top-10 |
| Procedures | "How do I repeat that workflow?" | Evidence recall, step accuracy |

## 3. Performance

| Measure | Best competitor | Target |
|---|---|---|
| Hook call latency p95 | measure (MemPalace budget: 500 ms) | ≤ 50 ms |
| Synchronous ingest of one hook payload | — | ≤ 10 ms |
| Wake-up context build | measure (MemPalace budget: 100 ms) | ≤ 30 ms |
| Search p95 at 10k / 100k / 1M chunks, no reranker | measure | ≤ 20 / 50 / 100 ms |
| Search p95 at 100k chunks, with reranker | measure | ≤ 150 ms |
| Ingest throughput, CPU-only (chunks/s, L1 complete) | measure | higher than every competitor |
| Cold start of the daemon | measure | ≤ 300 ms excluding model load |
| Index rebuild time per 100k chunks | measure | lower than every competitor |

## 4. Efficiency

| Measure | Target |
|---|---|
| Disk per 1,000 memories (all files) | lower than every competitor |
| Idle RAM of the daemon, models unloaded | lower than every competitor |
| Idle RAM of the daemon, models loaded | report |
| RAM at 1M chunks | report; budget set after phase 1 |
| LLM calls per 1,000 ingested chunks (L2) | fewer than every LLM-based competitor |
| LLM calls per query | 0 in default mode |
| Provenance coverage of derived items | 100% |

## 5. Activation and graph costs

| Measure | Target |
|---|---|
| Nodes touched per activation query p95 | ≤ node budget (default 2,000) |
| Activation stage latency p95 | ≤ 20 ms at 1M chunks |
| Multi-hop gain over the default path | positive, at no more than +30 ms p95 |
