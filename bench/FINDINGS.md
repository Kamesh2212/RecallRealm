# Step 0 findings (local, in progress)

Machine: Windows 11, Intel 16 logical / 10 physical cores, 23.7 GB RAM,
RTX 3050 6 GB laptop GPU. Everything ran locally.

Retrieval track only: RecallRealm uses no LLM, so there is no answer generation or LLM judge. Paired tests: bootstrap
(10k) and exact McNemar; "+/-" = questions won/lost against the baseline.

## LongMemEval-S (session level, primary R@5 = recall_any@5)

| System | n | R@5 | R@1 | MRR | search p50 | notes |
|---|---|---|---|---|---|---|
| MemPalace 3.12.0 (full pipeline) | 500 | 96.2% | 87.6% | 0.918 | 70 ms | 4.5 GB peak RSS |
| Plain RAG (MiniLM, = MemPalace "raw" 96.6% claim) | 500 | 96.6% | 80.6% | 0.874 | 12 ms | R@1 -7.0 pts vs MemPalace, p<0.001 |
| recipe bge-small | 100 | 96.0% | 77.0% | 0.853 | 17 ms | R@1 -14 pts vs MemPalace (same 100), p=0.003 |
| recipe MiniLM + BM25 (RRF) | 100 | 99.0% | 92.0% | 0.947 | 32 ms* | ties MemPalace on R@1, +2 pts R@5 (n.s.) |

MemPalace's published 96.6% is the plain-RAG number; its own pipeline mainly buys
ranking (R@1, MRR), not recall.

## LoCoMo (all 10 conversations, 1982 questions)

Dialog level (primary R@10 = recall_frac@10) separates systems far better than
session level, where 19-32 sessions and top-10 make recall easy.

| System | R@10 | R@1 | MRR | search p50 | vs MemPalace |
|---|---|---|---|---|---|
| MemPalace | 60.8% | 31.3% | 0.429 | 98 ms | - |
| Plain RAG MiniLM | 47.9% | 20.1% | 0.308 | 4 ms | -12.9 pts, p<0.001 |
| recipe bge-small | 61.6% | 31.8% | 0.431 | 17 ms | +0.7 (n.s.), 6x faster |
| recipe bge-base | 61.0% | 30.8% | 0.427 | 144 ms* | +0.1 (n.s.) |
| recipe MiniLM + BM25 | 54.6% | 25.7% | 0.380 | 34 ms* | -6.2, p<0.001 |

Session level: MemPalace 92.6%, plain RAG MiniLM 60.2% (MiniLM sees only the
first 256 tokens of a whole session; MemPalace chunks into drawers). Chunking
long sessions matters: the chunk=800 recipes test this.

\* latency measured while two screening jobs shared the CPU; re-measured in the
final runs.

## LLM-based systems (measured once, now out of scope)

These runs used Qwen3 8B on Ollama (thinking off), with Mem0 and Graphiti telemetry forced off.
On 2026-12-06 the project dropped LLMs entirely and made MemPalace the competitor; the Mem0 and
Graphiti adapters were removed. The results are kept as a record.

**Mem0** (mem0ai, Ollama Qwen3 8B, fastembed bge-small, embedded Qdrant),
LoCoMo conversation 1 only (197 questions, session level): R@10 91.3%, R@1
54.3%, MRR 0.682, search p50 79 ms. Ingest: 31 min for 19 sessions (19 LLM
calls, ~192k input tokens). All 10 conversations or LongMemEval would take days
on this machine. MemPalace on the same conversation is in the scorecard compare.

**Graphiti / Zep** (graphiti-core, embedded Relate store, same LLM): could not
complete even LoCoMo conversation 1 on an 8B local model.
- Default 20 parallel LLM requests queue at a single local GPU, time out and
  retry silently (fixed with SEMAPHORE_LIMIT=1, no hidden retries).
- Edge extraction then degenerates: Qwen3 8B fills `episode_indices` with
  "0, 1, 2, ... 829" until the 4096-token cap (963 s for one call,
  finish=length; trace in results/graphiti-llm-trace.jsonl). A maxItems
  schema guard did not stop it within 15 min.
- At ~4.5 tokens/s, even a clean run is ~19 sessions x ~8 calls x 1-3 min,
  i.e. 4-8 h per conversation.

Takeaway for RecallRealm: systems that need an LLM to write memory are slow,
costly and fragile on consumer hardware with local models; Graphiti is not
usable at all in that setting. RecallRealm's write path stays LLM-free.

## LongMemEval-M (dev split, session level)

Added in #2. About 476 sessions per question instead of about 50; same 500 question ids as
LongMemEval-S, so the same dev/test split (251 dev questions).

| System | n | R@5 | R@1 | MRR | search p95 | notes |
|---|---|---|---|---|---|---|
| Plain RAG (MiniLM) | 251 | 82.1% | 53.8% | 0.668 | 77 ms | on the S dev split: R@5 96.4%, R@1 81.3% |
| MemPalace 3.12.0 | 25 | 96.0% | 88.0% | 0.920 | 77 ms | **not representative**, see below |

- M is much harder than S: plain RAG loses 14 pts R@5 and 28 pts R@1. Weakest categories:
  single-session-preference (R@5 60%), temporal-reasoning (73%), single-session-user (77%).
- The MemPalace row only shows that M runs end to end. `--limit 25` takes the first 25 dev
  questions in file order, and the file is grouped by question type, so all 25 are
  single-session-assistant. On those 25, MemPalace and plain RAG are tied question for
  question (paired difference 0). A full MemPalace run on M dev takes about 2 hours
  (~30 s per question, 20 sessions/s ingest, 523 MB peak RSS, 11.6 MB store per question).
- The plain RAG run was stopped at 154 questions for a restart and resumed; the joined file
  covers exactly the 251 dev questions. `rrbench.run --resume` now does this directly.

## Next

- Remaining screening: bge-base (+BM25, +chunk=800, +rerankers).
- Run the best recipe on all 500 LongMemEval questions and all of LoCoMo,
  then the final scorecard.
