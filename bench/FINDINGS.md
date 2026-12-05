# Step 0 findings (local, in progress)

Machine: Windows 11, Intel 16 logical / 10 physical cores, 23.7 GB RAM,
RTX 3050 6 GB laptop GPU. LLM for LLM-based systems: Qwen3 8B (qwen3-agent) on
Ollama, thinking off, 34%/66% CPU/GPU split. Everything ran locally; Mem0 and
Graphiti telemetry forced off.

Retrieval track only (no answer generation yet). Paired tests: bootstrap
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

## LLM-based competitors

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

## Next

- Remaining screening: bge-base (+BM25, +chunk=800, +rerankers).
- Run the best recipe on all 500 LongMemEval questions and all of LoCoMo,
  then the final scorecard.
