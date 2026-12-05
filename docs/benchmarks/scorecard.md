# Benchmark scorecard

RecallRealm ships a capability only when this scorecard shows it helps. Every row is measured on the **same machine, corpus and harness** for both RecallRealm and the reference system (MemPalace).

## Method

- **Harness:** Python. It drives RecallRealm through its Python SDK and the reference system through its own API, with identical inputs.
- **Hardware:** recorded with every run (CPU, RAM, disk, OS, GPU if used). Primary target: CPU-only laptop.
- **Runs:** 5 runs per latency figure. Report p50, p95 and p99. Cold start and warm start are reported separately.
- **Modes:** RecallRealm is measured in its default mode (no API calls). Any mode that uses an LLM is reported separately, with the number of calls.
- **CI:** a reduced suite runs on every change. The full suite runs before every release.

## 1. Retrieval quality — public benchmarks

| Benchmark | Metric | Reference (published) | Reference (our run) | RecallRealm | Target |
|---|---|---|---|---|---|
| LongMemEval (500 q) | R@5 | 96.6% | — | — | higher |
| LoCoMo (1,986 q) | R@10, no rerank | 88.9% | — | — | higher |
| ConvoMem (250 items) | Avg recall | 92.9% | — | — | higher |
| MemBench (8,500 items) | R@5 | 80.3% | — | — | higher |

Published reference numbers are from the reference system's README (v3.12.0). The "our run" column must be filled in during phase 0 before anything is claimed.

## 2. Retrieval quality — new benchmark families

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

| Measure | Reference budget | Target |
|---|---|---|
| Hook call latency p95 | 500 ms | ≤ 50 ms |
| Synchronous ingest of one hook payload | — | ≤ 10 ms |
| Wake-up context build | 100 ms | ≤ 30 ms |
| Search p95 at 10k / 100k / 1M chunks, no reranker | measure | ≤ 20 / 50 / 100 ms |
| Search p95 at 100k chunks, with reranker | measure | ≤ 150 ms |
| Ingest throughput, CPU-only (chunks/s, L1 complete) | measure | higher than reference |
| Cold start of the daemon | measure | ≤ 300 ms excluding model load |
| Index rebuild time per 100k chunks | measure | lower than reference |

## 4. Efficiency

| Measure | Target |
|---|---|
| Disk per 1,000 memories (all files) | lower than reference |
| Idle RAM of the daemon | lower than reference |
| RAM at 1M chunks | report; budget set after phase 1 |
| LLM calls per 1,000 ingested chunks (L2) | report; must stay below a set ratio |
| LLM calls per query | 0 in default mode |
| Provenance coverage of derived items | 100% |

## 5. Activation and graph costs

| Measure | Target |
|---|---|
| Nodes touched per activation query p95 | ≤ node budget (default 2,000) |
| Activation stage latency p95 | ≤ 20 ms at 1M chunks |
| Multi-hop gain over the default path | positive, at no more than +30 ms p95 |
