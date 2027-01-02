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

## Scale: latency and throughput at 10k / 100k / 1M chunks (#29)

Measure only; no engine behaviour changed.

**Machine.** Intel Core i5-13450HX (16 logical processors), 24 GB RAM, Windows 11 Home, CPU
only, benchmark processes at below-normal priority. The laptop was not reserved for the
benchmark: it may have been in use, and the run was paused and resumed several times. At 1M,
single runs of the same variant varied a lot (`ns-0`: 10,685 to 15,639 s), so read the 1M
figures as rough.

**Commands** (`<corpora>` is `bench/data/corpora`, `<work>` a directory outside the repo):

```
cargo build --release -p rr-core --example scale
scale ingest  --corpus <corpora>/corpus-10k --work <work>
scale build   --corpus <corpora>/corpus-10k --work <work>          # also corpus-100k
scale build   --corpus <corpora>/corpus-1m --work <work> --synthetic-misses
scale measure --corpus <corpora>/corpus-<size> --work <work>       # 1000 queries, median of 5 runs
scale measure --corpus <corpora>/corpus-100k --work <work> --rerank
python bench/scripts/mempalace_scale.py ingest  --corpus <corpora>/corpus-<size> --work <work>
python bench/scripts/mempalace_scale.py measure --corpus <corpora>/corpus-<size> --work <work>
```

**What was measured.** Chunks: 11,987 / 120,011 / 1,193,310. At 1M, 85.7% of the vectors are
synthetic (a cached real vector plus noise), so the 1M figures are latency and size only, never
recall. Queries are embedded by the real embedder inside the timed search. "Cold" is the first
pass of a fresh process (the OS file cache is not dropped), "warm" the second. Variants:
`unfiltered` (each query in its own namespace; there is no cross-namespace search), `ns-tiny`,
`ns-0` (about half the store) and a time `window`. MemPalace 3.12.0 searches its whole palace
with no filter, so it searches more than RecallRealm does.

### Search latency, no reranker (ms)

| Size | Variant | Eligible chunks | Cold p95 | Warm p50 | Warm p95 | Warm p99 | First search after open | Target p95 |
|---|---|---|---|---|---|---|---|---|
| 10k | unfiltered | 1,337 | 34.0 | 8.5 | 34.5 | 38.4 | 291 | ≤ 20, missed |
| 10k | ns-tiny | 51 | 8.9 | 6.7 | 9.0 | 10.1 | 262 | met |
| 10k | ns-0 | 5,951 | 38.8 | 35.0 | 39.6 | 41.4 | 288 | ≤ 20, missed |
| 10k | window | 196 | 27.3 | 8.7 | 28.0 | 32.8 | 360 | ≤ 20, missed |
| 100k | unfiltered | 13,381 | 378.6 | 32.1 | 377.8 | 396.0 | 720 | ≤ 50, missed |
| 100k | ns-tiny | 48 | 19.6 | 10.2 | 19.5 | 22.8 | 342 | met |
| 100k | ns-0 | 60,229 | 402.6 | 380.8 | 404.3 | 411.4 | 718 | ≤ 50, missed |
| 100k | window | 1,890 | 347.0 | 25.0 | 347.6 | 364.4 | 697 | ≤ 50, missed |
| 1M | unfiltered | 133,056 | 4,942 | 359 | 4,711 | 5,674 | 10,425 | ≤ 100, missed |
| 1M | ns-tiny | 47 | 155 | 63 | 162 | 209 | 1,800 | ≤ 100, missed |
| 1M | ns-0 | 598,894 | 8,904 | 5,249 | 10,012 | 16,140 | 11,271 | ≤ 100, missed |
| 1M | window | 9,560 | 4,484 | 321 | 4,525 | 4,986 | 5,991 | ≤ 100, missed |
| 10k | MemPalace | all | 49.5 | 42.1 | 49.3 | 52.1 | 1,992 | |
| 100k | MemPalace | all | 52.3 | 43.5 | 50.9 | 54.7 | 2,295 | |

### Warm p95 by stage (ms)

| Size, variant | encode | filter | vector | bm25 | fuse | rerank |
|---|---|---|---|---|---|---|
| 10k unfiltered | 8.0 | 0.1 | 0.7 | 1.6 | 26.8 | |
| 10k ns-0 | 9.3 | 0.1 | 0.8 | 1.7 | 30.2 | |
| 100k unfiltered | 10.3 | 0.1 | 23.5 | 12.2 | 343.1 | |
| 100k ns-0 | 11.1 | 0.1 | 26.5 | 12.9 | 366.2 | |
| 1M unfiltered | 11.8 | 0.1 | 37.9 | 151.1 | 4,591 | |
| 1M ns-tiny | 11.9 | 0.1 | 4.3 | 149.3 | 0.3 | |
| 1M ns-0 | 16.2 | 0.1 | 86.6 | 225.3 | 9,739 | |
| 100k unfiltered, reranker | 8.2 | 0.1 | 24.0 | 13.0 | 351.9 | 606.7 |

### Store, open, writes

| Measure | 10k | 100k | 1M |
|---|---|---|---|
| Open time | 19 ms | 211 ms | 3.0 s |
| Peak RSS of the search process | 191 MiB | 387 MiB | 2,504 MiB |
| Store on disk | 21 MB | 271 MB | 2.68 GB |
| HNSW index rebuild | no index (below `hnsw_min`) | 2.4 s | 131 s |
| Delete one source, p50 / p95 (5 deletes; before part F) | 144 / 304 ms | 849 / 973 ms | 18.9 / 29.3 s |
| Delete one source, p50 / p95 (30 deletes, after part F) | 26 / 65 ms (before review round 1) | 46 / 84 ms | 89 / 170 ms |
| Synchronous `ingest` of one small document, p50 / p95 | 0.47 / 0.65 ms | 0.17 / 0.25 ms | 1.3 / 2.1 ms |
| MemPalace store on disk | 103 MB | 1,025 MB | not run |
| MemPalace rebuild (`repair`) | 555 s | 5,606 s | not run |

The two rebuilds do **not** do the same work. RecallRealm rebuilds the HNSW index from the
vectors already stored. MemPalace's `repair` reads every drawer's text and embeds it again, into
a temporary collection and then into the rebuilt one.

**Cold ingest throughput, corpus-10k (742 sources), real embedder:** RecallRealm 28.1 chunks/s
(11,987 chunks in 426 s, of which the synchronous `ingest` calls took 0.75 s), MemPalace 45.2
drawers/s (13,604 drawers in 301 s).

**Reranker on (default config), 100k unfiltered:** warm p95 878 ms (p50 436, p99 1,071; cold p95
875), peak RSS 619 MiB.

### After the source-lookup fix (#29 part B1)

`Engine::sources_of` now joins `chunk c CROSS JOIN source s`, so the candidate rowids drive the
query (plan: `c` by primary key, `s` by primary key, then the `max(version)` subquery). Same
machine, same stores, same `scale` tool (10k and 100k 5 runs, 1M 3 runs, rerank 3 runs). The
"after" runs were made while the laptop was busier than for "before" (the untouched `encode`
stage is 1.5 to 2 times slower), and the 100k run was paused and resumed once, so read the
totals as an upper bound. Parity: LoCoMo dialog dev (997 queries) and LME-S session dev (251)
return identical ranked lists to the old query: 0 queries differ.

Warm p95 (ms), before to after; `fuse` is the stage that held the lookup:

| Size | Variant | Total before | Total after | `fuse` before | `fuse` after | Largest stage now |
|---|---|---|---|---|---|---|
| 10k | unfiltered | 34.5 | 33.5 | 26.8 | 2.8 | `encode` 27.0 |
| 10k | ns-0 | 39.6 | 21.9 | 30.2 | 2.3 | `encode` 15.4 |
| 10k | window | 28.0 | 21.4 | 19.1 | 1.5 | `encode` 17.2 |
| 100k | unfiltered | 377.8 | 64.3 | 343.1 | 2.4 | `vector` 41.2 |
| 100k | ns-0 | 404.3 | 86.1 | 366.2 | 2.5 | `vector` 53.4 |
| 100k | window | 347.6 | 34.0 | 332.8 | 1.7 | `bm25` 19.1 |
| 100k | unfiltered, reranker | 878.1 | 892.9 | 351.9 | 1.6 | `rerank` 867.9 |
| 1M | unfiltered | 4,711 | 339 | 4,591 | 11.0 | `bm25` 288 |
| 1M | ns-0 | 10,012 | 517 | 9,739 | 12.4 | `bm25` 365 |
| 1M | window | 4,525 | 268 | 4,445 | 5.7 | `bm25` 240 |

`ns-tiny` did not use the lookup (`fuse` 0.2 to 0.8 ms before and after); its totals moved only
with machine load. Cold p95 at 100k ns-0 was 434 ms (before 403): vector and encode spikes
(p99 about 5 s) in the resumed run, not `fuse`. At 1M `fuse` is still 11 to 12 ms for the two
big variants, a little over the 10 ms mark; the lookup now costs page reads. Not redesigned here.
The reranker run: `rerank` is now the whole cost (868 ms of 893).

### Keyword postings file (#29 part B2)

`keyword.rrk` (ADR-0004, implementation note) replaces the per-occurrence FTS5 read in the `bm25`
stage. Same stores and `scale` tool (100k 5 runs, 1M 3 runs, median); "before" is the FTS5 path.
At 100k, before and after ran on the same laptop in the same session. At 1M, "before" is the
part B1 run (busy laptop, `encode` 1.5 to 2 times slower), so read it as an upper bound. The
"after" runs were quieter: `encode` p50 7.5 to 12.9 ms at 1M.

Warm p95 of the `bm25` stage (ms), and total search p95:

| Size | Variant | `bm25` before | `bm25` after | Total before | Total after |
|---|---|---|---|---|---|
| 100k | unfiltered | 31.7 | 1.1 | 85.9 | 47.6 |
| 100k | ns-0 | 21.8 | 2.2 | 101.5 | 81.4 |
| 100k | ns-tiny | 29.1 | 0.4 | 45.0 | 11.2 |
| 100k | window | 25.9 | 2.3 | 47.1 | 24.4 |
| 1M | unfiltered | 288 | 7.4 | 339 | 63.2 |
| 1M | ns-0 | 365 | 20.6 (runs 35.7 / 20.1 / 20.6) | 517 | 127 |
| 1M | ns-tiny | 149 | 1.0 | 162 | 32.3 |
| 1M | window | 240 | 8.0 | 268 | 31.8 |

- **Target (`bm25` p95 at 1M <= 20 ms):** met for unfiltered, ns-tiny and window. **ns-0 is
  borderline: median 20.6 ms, one run 35.7**; `encode` p50 was 9.6 ms there, so the machine was
  close to quiet. Reported as missed by a hair. The remaining cost is scoring about 550k
  postings (p95) in a half-store namespace, not reading (read plus decode about 6 ms): the next
  step would be top-k pruning (WAND/MaxScore), out of scope here.
- **Total search at 1M** is still over the 100 ms target for ns-0 (127 ms): `vector` is now
  the largest stage (87 ms), then `encode`.
- **File and build.** 100k: 19.7 MB, 2.2 s inside `run_jobs`. 1M: 167 MB (380k terms), 26 s.
  Peak RSS of the process with the build: 100k 241 vs 240 MB without, 1M 2,503 vs 2,502 MB, so
  the build adds about 1 to 2 MB (it streams; the largest term's list is held). Open reads the
  header and block index: 0.6 ms at 1M, about 100 KB resident, plus the tail (at most 10,000
  chunks of postings).
- **Delete one source** (`Engine::delete` now removes the file; the next `run_jobs` rebuilds it):
  100k p50 1,043 to 883 ms; 1M p50 18.9 s (B1) to 17.5 s. A first version rewrote the file on
  every delete (purge) and cost 5.6 s at 100k and 82 s at 1M; dropping it instead removed that.
- **Ingest.** Synchronous ingest of one note, p50 0.28 to 0.17 ms (100k) and 7.2 to 0.57 ms
  (1M, noisy). corpus-10k is under `keyword.postings_min` (20,000), so it never builds a file:
  the only added work in `run_jobs` is one `SELECT sum(docs) FROM kw_stat` per call. Measured now
  with the real model: 18.5 chunks/s (11,987 chunks, 649 s; the B1 baseline was 28.1 chunks/s,
  426 s). That gap is not from this change (no file, same code path, synchronous ingest 0.85 s as
  before); embedding speed on this laptop varies with load. An A/B run later (3 alternating
  runs each, 854 chunks) gave 29.4 chunks/s before this change and 28.8 after, so it did not
  slow ingest.
- **Parity.** `postings_match_fts_after_random_changes` (random adds, rewrites, deletes,
  `run_jobs`, reopen, 3 namespaces, stop words on and off, filters that reject most chunks, ties
  at the k-th place) compares rowids and `f64::to_bits` with the FTS5 path. `postings_match_fts_on_locomo` (ignored,
  needs `RR_LOCOMO`): all 1,986 LoCoMo questions, 0 differ. The Python-recipe test
  `recipe_parity_on_locomo` (ignored; needs `RR_LOCOMO`, `RR_PY`, `RR_BENCH`) was wrongly noted here as
  unable to run: `bench/scripts/bm25_rank.py` is in the checkout. It ran in part F, see below. The
  end-to-end rrbench dev-split comparison was not re-run.

### Faster ingest: embedding batches (#29 part C)

Embedding is about 99% of cold ingest. `Embedder::embed` ran batches of 32 texts sorted by byte
length. It now tokenises a call's texts once, sorts them by token count and pads each batch of 4
itself, the same way the tokenizer did. Same model, tokenisation, truncation and pooling.

Every 14th source of corpus-10k (53 sources, 818 chunks), alternating runs, chunks/s:

| Build | Run 1 | Run 2 |
|---|---|---|
| before (32, by bytes) | 26.6 | 28.3 |
| by tokens, batch 8 | 44.2 | 48.2 |
| by tokens, batch 6 | 43.7 | 48.6 |
| by tokens, batch 4 | 51.4 | 51.5 |

Full corpus-10k, one run each, back to back: RecallRealm 49.1 chunks/s (11,987 chunks in 244 s,
synchronous `ingest` 0.71 s), MemPalace 3.12.0 42.0 drawers/s (13,604 drawers in 324 s). The
chunk and drawer sizes differ, so total time is the fairer figure: 244 s against 324 s.

- **Same vectors:** `batched_vectors_equal_one_at_a_time` (40 mixed texts, a CLS and a
  mean-pooling model) requires cosine >= 0.999999 against one text at a time.
- **Retrieval:** LoCoMo dialog dev (997 queries), `main` against this change: every metric is
  identical (recall_frac@10 0.7375, recall_frac@1 0.4577, MRR 0.6028).
- **Single query:** `scale search` on the 818-chunk store, 4 alternating runs each, `encode` p50
  8.9 to 9.9 ms before and 8.7 to 9.3 ms after (cold), within noise.

### Faster filtered vector search (#29 part D)

Changes: the exact f16 scan runs on up to 8 threads; a filter is searched exactly when it
accepts at most `exact_max` (250,000) chunks or less than `exact_share` (0.4, was 0.5) of the
live ones; above that HNSW uses a list of `max(3,200, 1280 * live / accepted)` (was 8,192).

Old = `main`'s engine, new = this change, both built into the same folder and alternated, on
copies of the stores, 1,000 queries; medians of 5 runs (100k), 3 (1M), 8 (1M `ns-0`). Same
laptop as above. `ns-1` (25% of the store) is a new variant.

`vector` p95 ms, old -> new (total p95):

| variant | 100k | 1M |
|---|---|---|
| unfiltered | 63.3 -> 3.2 (78 -> 20) | 51.5 -> 20.7 (71 -> 42) |
| ns-tiny | 0.8 -> 1.3 (15.6 -> 15.4) | 3.1 -> 1.5 (12 -> 11) |
| ns-0 | 46.2 -> 5.3 (58 -> 24) | 59.6 -> 23.5 (84 -> 50) |
| ns-1 | 9.5 -> 3.4 (26 -> 22) | 51.9 -> 28.3 (72 -> 64) |
| window | 2.3 -> 1.8 (19 -> 17) | 10.5 -> 5.0 (30 -> 34) |

- Targets for `ns-0` `vector` p95 (<= 10 ms at 100k, <= 25 ms at 1M): met. The 1M margin is
  thin. Per-run new p95: 23.7, 17.8, 49.6, 24.1, 22.9, 23.3, 23.8, 23.4; in the 49.6 run the
  old build was slow too (108 ms).
- `ns-tiny` at 100k: `vector` 0.5 ms slower at p95, total unchanged.
- "unfiltered" is not an unfiltered vector search: every engine search filters by namespace.
  The truly unfiltered route is only `Engine::vector_search`; its routing is unchanged and its
  exact scan is now parallel.

**Parallel callers.** 4 processes on 4 store copies (2 on 2 at 1M, for memory): this shows CPU
and memory contention between scan threads, not callers sharing one engine. Callers sharing an
engine would queue: the vectors `Mutex` is held for the whole vector search, and `Engine` is not
`Sync`. Medians of 3 runs, `vector` p95 (total p95), old -> new:

| callers | ns-0 | ns-1 |
|---|---|---|
| 100k, 4 | 104.8 -> 10.5 (129 -> 52) | 13.1 -> 6.4 (38 -> 45) |
| 1M, 2 | 63.2 -> 26.3 (87 -> 54) | 102.9 -> 30.8 (129 -> 68) |

**Recall** of the index route against the exact scan, filtered, worst over shares 40-100%, with
random filters and filters that follow the vectors' clusters:

| data | recall@100, k=100 | recall@100, k=400 | recall@400, k=400 |
|---|---|---|---|
| 1M synthetic, random | 0.9938 | 0.9941 | 0.9931 |
| 1M synthetic, cluster | 0.9935 | 0.9935 | 0.9811 |
| 120k real (corpus-100k) | 0.9959 | 0.9971 | 0.9968 |

Recall on the real 1M store was not measured. LoCoMo dialog dev (997 queries): ranked lists and
every metric are identical to `main` (recall_frac@10 0.7375, recall_frac@1 0.4577, MRR 0.6028).

### Reranker token budget and token-sorted batches (#29 part E)

Changes: pairs run in batches of 4 by token count (was 8, by byte length), and a search scores
sources in fused order only until their pairs reach `retrieval.rerank_budget_tokens` (3,500),
never fewer than 10. Budget 0 reranks what `main` did.

Quality, dev split, `main`'s engine -> this change (paired bootstrap p):

| set | metric | main | new | p |
|---|---|---|---|---|
| LoCoMo dialog (997) | R@10 | 0.7375 | 0.7363 | 0.61 |
| | R@1 | 0.4577 | 0.4599 | 0.47 |
| | MRR | 0.6028 | 0.6030 | 0.94 |
| LongMemEval-S session (251) | R@5 | 0.9721 | 0.9681 | 0.72 |
| | R@1 | 0.9084 | 0.9084 | 1.00 |
| | MRR | 0.9357 | 0.9363 | 0.84 |

Mean pairs scored per query (of the sources that would have been reranked): LoCoMo 68.6 of
85.0, LongMemEval-S 24.1 of 47.1, corpus-100k (100 queries) 23.1 of 63.5, at 3,437 / 3,426 /
3,176 tokens.

Speed at corpus-100k, unfiltered, reranker on, i5-13450HX laptop, CPU only. Old and new
builds alternated from one folder on one copy of the store; medians of 5 runs of 100 queries
with 1,000 ms between searches (`scale search --pause-ms 1000`), and of 3 runs of 300 queries
back to back. Warm pass, ms:

| build | pacing | total p50 | total p95 | rerank p50 | rerank p95 |
|---|---|---|---|---|---|
| `main` | 1,000 ms | 417 | 631 | 401 | 618 |
| new | 1,000 ms | 151 | 165 | 131 | 143 |
| `main` | back to back | 417 | 648 | 399 | 634 |
| new | back to back | 148 | 165 | 130 | 143 |

**Missed:** total p95 165 ms (target 150), rerank p95 143 ms (target 125). Tokenising takes
about 2 ms of the rerank stage; ONNX inference is the rest. The token budget was left at 3,500.

**Gap to the offline scorer.** A Python onnxruntime scorer over the same model, batching and
budget had predicted 105 / 110 ms (p50 / p95). To find the difference, throwaway builds were run
paced (100 queries), each variant once per round, next to that scorer as a control on a dump of
the engine's own 100 queries (not the query set behind 105 / 110). Runs with other processes
using more than one core were repeated. Warm p95, round 1 / round 2, ms:

| run | total p95 | rerank p95 |
|---|---|---|
| control (offline scorer, onnxruntime 1.32.0) | - | 121 / 141 |
| engine as committed (onnxruntime 1.31.0) | 172 / 211 | 152 / 183 |
| embedder intra-op spinning off | 212 / 213 | 180 / 185 |
| embedder and reranker spinning off | 213 / 138 | 185 / 121 |
| reranker 6 intra-op threads | 239 / 123 | 215 / 102 |
| reranker 8 intra-op threads | 222 / 132 | 197 / 112 |
| reranker 10 intra-op threads | 210 / 137 | 182 / 119 |

No change was kept. Engine runs fall into two groups, about 125-175 and 210-250 ms, and the same
setting lands in both (6 threads: 239 and 123). The slow stretch lasted several consecutive runs
with other processes nearly idle, and `encode` slowed with it (about 12 ms against 10), so it
looks like the machine's own speed state; the cause was not established. The variants therefore
cannot be ranked, and how much of the gap to the control is the engine's remains open.
Onnxruntime versions were not swapped.

### Fast delete (#29 part F)

`Engine::delete` cost 11-15 s at 1M. Causes, by step (timed copy of `main`, 3 deletes): FTS5 `optimize`
of `kw` 8.3-8.8 s (rewrites the whole index), `Vectors::purge` 2.7-4.1 s (rewrites the whole `.rrv`),
the `delete_source` transaction 0.3-2.3 s (deleting a `span` scanned all of `chunk`). Fixes:
migration 0012 (two indexes on `chunk(span_first)`, `chunk(span_last)`; `kw` and `kw_code` as plain
contentless tables with FTS5 `secure-delete`), an in-place erase of vector records (kind byte 4,
then zero), and a scrub that runs `optimize` only when a separator of a deleted word could stay
(ADR-0004, ADR-0012). Old build (`main`) medians of 3 (100k) and 2 (1M) alternating runs of `scale delete`, 30 deletes of
`ns-0` sources on a copy of the store; new build (after review round 1) medians of 3 (100k) and 2 (1M):

| | 100k old | 100k new | 1M old | 1M new |
|---|---|---|---|---|
| delete p50 | 1,091 ms | 46 ms | 12,875 ms | 89 ms |
| delete p95 | 1,312 ms | 84 ms | 15,295 ms | 170 ms |
| delete max | 1,824 ms | 95 ms | 16,046 ms | 237 ms |
| largest source (143-185 KB text) | 5,549 ms | 409 ms | 118,889 ms | 622 ms |
| search p50 / p95 after the first delete, before `run_jobs` | 20 / 33 ms | 21 / 38 ms | 77 / 203 ms | 85 / 188 ms |
| `run_jobs` after the deletes (HNSW rebuild, postings) | 4.8 s | 4.2 s | 110 s | 109 s |
| migration: open + `run_jobs` re-index | n/a | 1 s + 23 s | n/a | 14 s + 262 s |

- **Separators.** `optimize` does nothing on an index of one segment, so the first version of part F
  (which ran it when a separator of a deleted word stayed) fixed the first leak and could miss later
  ones; its 6-7 s at delete 3 of the 1M runs was that one `optimize`, and the p95 it reported was too
  good. Now each leaking separator is moved in place to the first live term after it (no rewrite), and
  a table is rewritten only when that is impossible (two segments, `optimize`, drop the dummy row).
  Per run: at 1M, 1 of the 30 deletes had a separator repaired (3 in all with the largest source) and
  0 fell back to a rewrite; at 100k none of the 30 did (1 repaired, in the largest source). `kw_code` is checked the same
  way (non-ASCII code only: an ASCII trigram is 3 bytes).
- **Migration** queues an `index` job for every chunk and the store is searchable for keywords only as
  `run_jobs` works through them. The job claim query read every pending job for each claim of 64 (0.8 s
  at 1M pending jobs): the re-index was 193k of 1.19M chunks in 1 h (about 5 h in all, extrapolated), so
  the claim walks the table in id order now (`NOT INDEXED`); 262 s after (100k: 123 s before, 23 s after). Claim with 1M pending jobs:
  about 800 to 105 ms (the rest is the commit); 1M backed off 298 to 260 ms; 1M pending of another kind
  nothing claimable 0.1 to 30 ms (slower: the old plan found no job of the kind through `job_target`).
- **Ingest (AC5).** corpus-10k, 12,187 chunks, real model, 2 alternating runs each: 49.65 and 50.07
  chunks/s before, 49.65 and 49.67 after. Synchronous ingest of a small note while the corpus's jobs are
  queued, p95 of 200: 0.31 and 0.26 ms before, 0.26 and 0.37 ms after (noise at this size).
- **Parity (AC3).** Both LoCoMo tests ran on the final build (commands in PR 75): `postings_match_fts_on_locomo`
  1,986 queries, 0 differ; `recipe_parity_on_locomo` 1,986 queries, top-1 agreement 1.0000, top-10 overlap
  1.0000, max |score diff| 7.11e-15. `churn_keeps_the_index_sound_and_equal_to_a_fresh_one`
  checks `integrity-check` and postings equal to a fresh index after random adds, appends, rewrites,
  deletes and code sources.
- **Machine.** CPU load before each run 3-41% (other programs were running); medians of alternating runs.
  The bundled SQLite 3.53.2 is needed: Python's 3.43.1 reported corruption in one secure-delete run.

### Targets missed and the stage behind each

Part B's results; after part D, search p95 at 100k and 1M is met (table above).

| Target | Result | Stage |
|---|---|---|
| Search p95 ≤ 20 / 50 / 100 ms | 40 / 404 / 10,012 ms (worst variant) | `fuse` |
| Search p95 ≤ 100 ms at 1M, `ns-tiny` | 162 ms before part B2; 32 ms after | `bm25` (149 ms before, 1.0 ms after) |
| Search p95 at 100k with reranker ≤ 150 ms | 878 ms; 165 ms after part E, still missed | `rerank` (607 ms) and `fuse` (352 ms); after part E `rerank` (143 ms) |
| Delete one source p95 ≤ 150 ms at 100k, ≤ 500 ms at 1M (architect's) | 1,312 / 15,295 ms before part F; 84 / 170 ms after, met | FTS5 `optimize`, `.rrv` rewrite, span scan |
| Ingest throughput higher than MemPalace | 28.1 vs 45.2 chunks/s before part C; 49.1 vs 42.0 after (244 s vs 324 s), met | embedding jobs |

- **Why `fuse` is slow:** it includes `Engine::sources_of` (`crates/rr-core/src/engine.rs`).
  SQLite drives the join from `source` by namespace and scans all of the namespace, instead of
  starting from the candidate rowids. In a read-only test on the 100k store (Python sqlite 3.43,
  `ns-0`, 700 rowids), `chunk c CROSS JOIN source s` took 3.6 ms instead of 322 ms and returned
  the same rows. Fixed in part B1, see "After the source-lookup fix".
- With the reranker on, `rerank` alone was over the 150 ms target until part E.
- Met: synchronous ingest ≤ 10 ms at all sizes; rebuild time lower than MemPalace (see the
  caveat above).
- Not built, so not measured: hook call latency, wake-up context build, daemon cold start.
- Also seen: the engine stores no event time for a date without a time of day, so the tool
  appends `T00:00:00Z` to the corpora's dates.

## Next

- Remaining screening: bge-base (+BM25, +chunk=800, +rerankers).
- Run the best recipe on all 500 LongMemEval questions and all of LoCoMo,
  then the final scorecard.
