# RecallRealm — System Design

**Status:** Approved for the core engine (issue #1) · **Builds on:** the initial project report ("Hybrid Cognitive Memory System — Project Requirements, Design Principles, Architecture and Technical Decisions")
**Main competitor:** MemPalace v3.12.0, a local, LLM-free, verbatim memory system ([the scorecard](../benchmarks/scorecard.md)). RecallRealm uses no LLMs, so systems that need an LLM to build or read memory (Mem0, Zep/Graphiti, Letta and similar) are out of scope.

This design keeps the project report's concepts and adds what the report was missing: measurable targets, a concrete data model, retrieval algorithms, an operations model, security, and a tech stack. The reasoning behind each change is in [../review/project-report-review.md](../review/project-report-review.md). Individual decisions are recorded as ADRs in [../adr/](../adr/).

---

## 1. Goal

Build a local-first memory system for people and AI agents that **outperforms MemPalace on every measurable axis**: retrieval quality, latency, throughput, storage, memory footprint, cost, and capability, **without any LLM**. It must keep the strengths of the best local systems:

- original text is stored word for word and is always the evidence;
- it runs on the user's machine with zero external API calls by default;
- it is cheap to run.

RecallRealm serves four uses, all from one store:

1. Personal memory — a person's life, preferences, people, conversations, history.
2. Agent memory — task history, outcomes, failed approaches, learned procedures.
3. Knowledge memory — documents and conversations connected across domains.
4. Cognitive functions — association, recall, consolidation, context, and change over time.

**Thesis (from the project report, kept):** one canonical memory, many derived representations, selective enrichment, bounded associative computation, adaptive retrieval, evidence-grounded answers.

## 2. Non-negotiable principles

1. **Verbatim evidence.** Source text is stored once, unchanged. Everything else is derived and points back to it.
2. **Local-first.** No content leaves the machine. No telemetry.
3. **Derived data is rebuildable.** Vectors, keyword indexes, graph edges, taxonomies and activation state can all be regenerated from the canonical store.
4. **Bounded computation.** Every retrieval stage has a budget: nodes visited, candidates, tokens, milliseconds.
5. **No LLMs.** No generative language model anywhere: not on the write path, not in enrichment, not in retrieval, not in the benchmark harness. The only models are small local encoders (embedder, cross-encoder reranker, entity tagger, classifiers) run through ONNX.
6. **Selective work.** No expensive retrieval stage unless the query needs it.
7. **Measured, not assumed.** A capability ships only if the benchmark harness shows it helps. Infrastructure changes ship only if they win on the harness.
8. **The user can always delete.** Immutability applies to RecallRealm, not to the user (see §11).

## 3. Targets

Every number is measured on the same machine, the same corpus and the same harness for RecallRealm and MemPalace. Full scorecard and method: [../benchmarks/scorecard.md](../benchmarks/scorecard.md).

| Measure | MemPalace (published) | Target |
|---|---|---|
| LongMemEval R@5, no API calls | 96.6% | higher |
| LoCoMo R@10, no rerank | 88.9% | higher |
| ConvoMem average recall | 92.9% | higher |
| MemBench R@5 | 80.3% | higher |
| Hook call latency p95 | budget 500 ms | ≤ 50 ms |
| Wake-up context build | budget 100 ms | ≤ 30 ms |
| Search p95 at 100k memories | to measure | ≤ 50 ms without reranker; ≤ 150 ms with |
| Disk per 1,000 memories | to measure | lower |
| Idle RAM | to measure | lower |
| Ingest throughput (CPU-only) | to measure | higher |

New benchmark families that MemPalace does not publish (multi-hop, current-vs-past state, abstention, contradiction, context leakage) get a baseline first, and then must improve release over release.

## 4. Architecture overview

```
 clients: MCP server · CLI · Python SDK · hooks (Claude Code, Codex, Gemini, …) · localhost HTTP (optional)
                                   │  IPC (named pipe / Unix socket)
                                   ▼
 ┌──────────────────────────── daemon (single writer) ─────────────────────────────┐
 │  write path:  redact → normalise → segment → append (WAL) → enqueue jobs        │
 │  job workers: L1 index (embed, FTS, entities, dates) → L2 enrich → L3 consolidate│
 │  read path:   route → candidates (vector, BM25, graph, time) → RRF → filters     │
 │               → PPR activation (if needed) → rerank → pack → results + trace    │
 └──────────────────────────────────────────────────────────────────────────────────┘
          │                         │                              │
   memory.db (SQLite, WAL)    vectors-<model>.rrv (the vector  models/ (ONNX, GGUF via
   sources, spans, entities,  copy of record, append-only);  local runtime; loaded
   edges, events, facts,      hnsw-<model>.rri (HNSW index,   on first use, unloaded
   context, jobs, FTS5        derived from the .rrv log,     when idle)
                              rebuildable from it)
```

- **One engine owns a store.** An exclusive lock file decides whether the engine runs embedded (inside the SDK, harness or CLI) or as the daemon. All writes go through whichever holds the lock. This removes the lock and index-divergence problems seen in MemPalace (ADR-0008).
- **Why a daemon at all.** Writes alone would not need one; warm models and a loaded index do, because loading them takes seconds and the hook budget is 50 ms. Models load on first use and unload after an idle timeout, so the idle daemon stays small.
- **One file is the truth.** `memory.db` holds all canonical data and all small derived data. The vectors live beside it in one `vectors-<model>.rrv` log per model (the vector copy of record, with an optional f16 copy in SQLite), and each has an `hnsw-<model>.rri` index derived from that log. Any vector file can always be rebuilt by re-embedding the text.
- **Clients are thin.** A hook call is a small native binary that sends one IPC message and exits. Without a running engine, a client can still run keyword search by opening SQLite read-only.

## 5. Data model

### 5.1 Granularity (resolves the project report's open question 5)

| Layer | What it is | Text stored? |
|---|---|---|
| **Source** | A transcript, file or document with a stable identity in a namespace; an append-only log of its normalised text | Yes, once, word for word, losslessly compressed (zstd) in small blocks |
| **Span** | A message, paragraph or code block inside a source, addressed by offsets into the normalised text | No — offsets into the source |
| **Chunk** | The retrieval unit: one or more adjacent spans, sized for the embedding model | No — a span range |
| **Derived items** | Entities, mentions, facts, events, procedures, edges, context tags | Only short labels; every item links to spans |

**What "verbatim" means.** A source's canonical content is its normalised text: the exact contents of each message or block, unescaped, in order, as UTF-8. Formatting of the container (JSON escaping, field order) is not part of the text. The raw file can also be kept as a separate compressed blob for exact export (ADR-0009).

**Growing sources.** When a source is ingested again, a new suffix is appended to it; a rewrite that is not an extension creates a new linked version. A transcript re-ingested after every turn therefore stores each turn once.

Source text is split into independent zstd blocks of about 4–16 KB. Compression is lossless and checked against `sha256`. Reading one chunk decompresses only the blocks it overlaps, never the whole source. Whether a compression dictionary is used, and how, is decided by measurement; deleted text must never survive in one (ADR-0002).

Text is never duplicated. The keyword index is contentless FTS5 with `contentless_delete=1`: it stores only tokens, and its rows can be deleted without the original text (ADR-0004). (MemPalace stores each chunk's text twice.)

### 5.2 Core tables (sketch)

```
source(id, namespace, identity, kind, uri, sha256, length, author, created_at, recorded_at)
source_version(source_id, version, previous_version, reason)  -- a rewrite that is not an append
source_block(source_id, seq, byte_start, byte_end, zstd_blob, checksum)  -- normalised text, lossless
source_raw(source_id, zstd_blob)                          -- optional raw file, for exact export
span(id, source_id, start, end, role, speaker, seq, event_time, line_start, line_end)
chunk(id, source_id, span_first, span_last, token_count, chunker)
vector(chunk_id, model_id, dim, f16_blob)                 -- optional; the default keeps vectors only in the index file
model(id, name, version, dim, kind)                       -- embedding / reranker / extractor versions
entity(id, type, canonical_name, namespace)
alias(entity_id, text, source)                            -- entity resolution, reversible
mention(entity_id, span_id, start, end, method, confidence)
edge(id, src, predicate, dst, weight, kind, confidence, valid_from, valid_to, recorded_at,
     superseded_by, origin)                               -- origin: asserted | extracted | inferred | user
evidence(edge_or_fact_id, span_id)                        -- provenance, many-to-many
event(id, type, title, event_time, time_precision, outcome, status)
event_participant(event_id, entity_id, role)
procedure(id, title, steps_json, preconditions, successes, failures, version)
context(id, kind, name, parent_id)                        -- project / task / goal / domain / audience
context_tag(target_id, context_id, confidence)
usage(target_id, used_at, kind)                           -- feeds retention prior (§9)
job(id, kind, target_id, state, attempts, not_before)     -- background work queue (outbox)
```

Every row that is not canonical has an `origin`, a `confidence`, and evidence links. Nothing is overwritten. A changed fact gets a new row, and the old row gets `valid_to` and `superseded_by` set.

### 5.3 Time (from the project report, kept)

Three times are stored separately: **event time** (when it happened), **recorded time** (when RecallRealm learned it), **valid time** (when it was true, as an interval). Each time also stores its precision: day, month or "around". Questions about "what did we believe in March" filter by recorded time. Questions about "what was true in March" filter by valid time.

### 5.4 Ontology

Start small and grow:

- Entity types: person, organisation, project, concept, artifact (file, repo, document), place, tool.
- About 15 relationship types: `works_on`, `member_of`, `owns`, `decided`, `depends_on`, `part_of`, `is_a`, `causes`, `replaces`, `prefers`, `uses`, `located_in`, `authored`, `mentions`, `related_to(label)`.

`related_to` carries a free-text label. Labels that appear often get promoted to proper types later, without changing the schema.

## 6. Write path

1. **Redact.** Detect and mask secrets (API keys, tokens, private keys) before anything is stored. Masking is reversible only if the user opts in.
2. **Normalise.** Convert supported transcript formats, documents and code into normalised text and a common span structure. Code is split along its syntax (tree-sitter), not by character count.
3. **Append.** Compare with the stored source of the same identity: store only a new suffix, or a new version for a rewrite. Write blocks, spans and chunks in one transaction. Return to the caller right away. This is the only synchronous step; target ≤ 10 ms for a typical hook payload.
4. **Enqueue jobs.** L1 indexing jobs go into the `job` table in the same transaction. If the process crashes, nothing is lost and no job is duplicated.

IDs are derived from the namespace, the content hash and offsets, so re-ingesting the same content is a no-op, and the same text in two namespaces stays two independent records.

## 7. Progressive enrichment

| Level | Work | Trigger | Runs where |
|---|---|---|---|
| L0 | Source, spans, hashes, timestamps | Always, synchronous | Daemon |
| L1 | Embeddings, FTS, entity mentions (GLiNER-class model), date parsing, context tags from path, project and session | Always, background, seconds | Local ONNX on CPU (GPU optional) |
| L2 | Facts, events, decisions, state changes, procedures | Only when a cheap classifier flags the chunk as a decision, change, commitment, preference or procedure | Rules and patterns over L1 entities and dates, plus small local classifiers (ONNX); the verbatim span is the record |
| L3 | Cross-memory links, taxonomy, contradiction checks, consolidation | Scheduled, idle-time, budgeted | Co-occurrence statistics + small NLI cross-encoder (ONNX) |

- Every derived item shows its enrichment status and confidence.
- Extracted structure is an index over verbatim spans; it is never presented as a settled fact without its source span.
- Contradiction checks run only on facts that share a subject and relationship type.

## 8. Read path

### 8.1 Routing

A rule set plus a small local classifier reads the query and decides:

- **intent**: fact, episode, change history, association, procedure, or open search;
- **entities** in the query;
- **time constraints** ("last Tuesday", "current", "in March");
- **context** (active project, task).

There is no LLM call in routing. If the classifier is unsure, it falls back to the default path: vector + BM25 + RRF + rerank. That path alone must already beat MemPalace's retrieval.

### 8.2 Stages

1. **Candidates, in parallel, each with a budget.** Vector ANN (top 100), BM25 (top 100), entity lookup to linked chunks, a time-window scan when a time constraint is present.
2. **Hard filters,** pushed down into each candidate list: namespace, context scope, valid-time window, deleted items. The vector index applies them during its search (ADR-0003), and FTS applies them in its query. Filtering after fusion would silently shrink the candidate pool for small namespaces.
3. **Fuse** the lists with weighted Reciprocal Rank Fusion. RRF uses ranks, not raw scores, so it needs no calibration (replaces the project report's seven-weight formula). The per-list weights are tuned on the dev split only (ADR-0006).
4. **Activation (only for association, multi-hop or "why" queries).** Personalized PageRank by the push method over the entity–event–chunk graph, seeded by query entities and top candidates. Bounded by residual threshold ε and a node budget. Edges are weighted by type, confidence, and node specificity (an IDF-like penalty for hub nodes such as "user"). See ADR-0007.
5. **Rerank** the top 30–50 with a local cross-encoder. A retention prior (§9) and time relevance are added as small, bounded adjustments.
6. **Pack.** Fill the caller's token budget with MMR (maximal marginal relevance, to avoid near-duplicates). Merge adjacent spans into one passage. Attach the facts and timeline the router asked for.
7. **Return with provenance.** Every returned item carries its source, span offsets, and a trace explaining why it ranked where it did.

### 8.3 Fallbacks

- If the vector index is missing or behind, use exact vector search over the missing rows, plus BM25 and graph. The index catches up from its high-water mark in the background; a full rebuild is needed only after a model change or corruption.
- If a model is unavailable, skip the stage and report it in the trace.
- Search never fails because a derived structure is broken.

### 8.4 Later: learned ranking

Once the benchmark set has enough labelled queries, a small learning-to-rank model (LambdaMART class) replaces hand-set adjustments in stage 5.

## 9. Retention and working memory

- **Nothing is deleted for relevance reasons.** "Forgetting" is a ranking prior only.
- The prior is ACT-R base-level activation: `B = ln Σⱼ tⱼ^(−d)`, where `tⱼ` is the time since the j-th use and `d ≈ 0.5`. Each retrieval that the user or agent actually uses adds a use. This captures recency, frequency and spacing without a decay job.
- **Wake-up context** is built in three tiers within a fixed token budget, cached and invalidated when its inputs change:
  1. a stable profile (identity, durable preferences);
  2. the active project or task working set;
  3. recent session state.
- **Working memory** is per session, bounded, and temporary. It never becomes a second copy of the archive.
- **Consolidation** (L3) creates or revises derived summaries of recurring facts, stable procedures and changed preferences. These are index nodes that point to evidence. They are never shown as if they were the user's words.

## 10. Procedural memory

A procedure stores its steps, preconditions, the episodes it came from, and outcome counts. Its confidence is a Beta(successes + 1, failures + 1) estimate. Agents see the confidence and the evidence before relying on a procedure. A procedure that keeps failing is marked stale; it is never deleted silently.

## 11. Security and privacy

- **Secret redaction** at ingest (§6).
- **Retrieved memories are data, not instructions.** Every result delivered to an AI is wrapped and labelled as quoted memory, to defend against memory poisoning (stored text that tries to instruct the agent).
- **Real deletion.** Deleting a source removes its text, spans, chunks, derived items, keyword index rows and vector rows in one transaction, and records the deleted chunks so their vectors are removed from the `.rrv` files (rewritten without them) and the `.rri` index is deleted until rebuilt. `secure_delete` overwrites the freed pages, the WAL is checkpointed and truncated, and the content hashes are deleted with their rows, so the text cannot be confirmed by guessing. Migration backups made before the deletion keep the old text (a known limit). This reconciles "immutable evidence" with the user's right to delete. Per-source keys ("crypto-shredding") are deferred until backups or sync exist, because only those copies cannot be rewritten (ADR-0012).
- **Optional encryption at rest** for the whole database (SQLCipher).
- **Namespaces** separate users and agents. Context scope is enforced as a filter, not a ranking hint.
- **No telemetry, ever.**

## 12. Interfaces and compatibility

- **MCP server** exposing a tool set that is a superset of MemPalace's tools, so existing agent prompts keep working.
- **CLI** for ingest, search, explain, export, rebuild, doctor.
- **Python SDK** (PyO3) for integrations and the benchmark harness.
- **Hooks** as small native binaries for Claude Code, Codex, Gemini and others.
- **Importer:** one command imports a MemPalace palace — drawers, wings, rooms, knowledge-graph facts, hallways and tunnels — and keeps drawer IDs as aliases.
- **Export** to JSONL and Markdown at any time. The user owns the data.

## 13. Tech stack

Summary (rationale in the ADRs):

| Layer | Choice | ADR |
|---|---|---|
| Core runtime | Rust, tokio. One engine per store (embedded or daemon, decided by a lock file) | 0001, 0008 |
| Canonical store | SQLite (WAL) via rusqlite, bundled, `secure_delete` on | 0002 |
| Keyword search | Contentless SQLite FTS5 (`contentless_delete=1`). Tantivy if benchmarks require it | 0004 |
| Vector index | usearch HNSW (`hnsw-<model>.rri`, loaded into RAM, not mmap yet) with int8 codes, f16 rescoring and filtered search; caught up from the `.rrv` log by high-water mark. Exact f16 scan of the `.rrv` file as fallback and for small or highly filtered stores | 0003 |
| Embeddings | ONNX Runtime (`ort`). Model chosen by benchmark among bge-small / bge-m3, EmbeddingGemma-300M, nomic-embed v1.5, Qwen3-Embedding-0.6B. Matryoshka preferred. Every vector versioned | 0005 |
| Reranker | Small cross-encoder via ONNX, int8 | 0006 |
| Entities and dates | GLiNER-class model via ONNX, rule-based date parser | 0010 |
| Structured enrichment | Rules plus small ONNX classifiers and an NLI cross-encoder. No LLM | 0010 |
| Graph algorithms | In-memory CSR adjacency built from SQLite, PPR-push | 0007 |
| Interfaces | MCP (`rmcp`), CLI (`clap`), Python (PyO3 / maturin), localhost HTTP (`axum`, optional) | — |
| Security | Secret redaction, deletion with `secure_delete`, optional SQLCipher. Per-source keys when backups or sync ship | 0012 |
| Testing | `criterion`, `proptest`, `insta`. Python benchmark harness running both systems | — |
| Packaging | `cargo-dist` single binaries for Windows, macOS and Linux. Models fetched on first run, checksum-verified | — |

## 14. Roadmap (revised)

| Phase | Work | Exit criterion |
|---|---|---|
| **0 — Harness and baseline** | Benchmark harness with adapters for MemPalace and a plain RAG baseline, measured on the same machine. Corpora for LongMemEval, LoCoMo, ConvoMem, MemBench, plus new multi-hop, time, abstention and context-leakage sets | Reproducible baseline scorecard |
| **1 — Core store and default retrieval** | Daemon, schema, write path, L1 indexing, vector + BM25 + RRF + reranker, packing, MCP/CLI, importer | Beats MemPalace on retrieval quality (and evidence recall at a token budget) on the public benchmarks, and on latency, storage and RAM |
| **2 — Entities, graph, time** | Entity resolution, typed edges with provenance, three-time model, supersession | Current-vs-past and contradiction benchmarks above baseline |
| **3 — Episodes and procedures** | L2 enrichment (rules + classifiers), decision and event records, procedure records with outcomes | Episode and "what changed" questions answerable with evidence |
| **4 — Association** | PPR-push activation, routing for association and multi-hop queries | Multi-hop benchmark above baseline at fixed latency budget |
| **5 — Context and consolidation** | Context scopes, leakage filters, retention prior, L3 consolidation, taxonomy views | Context-leakage benchmark above baseline |
| **6 — Learned ranking** | Learning-to-rank over all signals | Improves every benchmark over phase 5 |

Security (§11) and the importer are part of phase 1, not afterthoughts.

Phase 1 is built in two steps. First the **core engine** as a library with a Python binding, measured through the harness from the start (GitHub milestones E1–E5, issues #7–#31). Then, only if the engine's held-out scorecard (#31) is a go, the daemon, CLI, MCP server, hooks and importer on top of it.

## 15. Risks

| Risk | Safeguard |
|---|---|
| Overengineering | Phase exit criteria are benchmark wins. No phase starts until the previous one meets its criterion |
| Graph noise from co-occurrence | Typed edges, confidence, evidence, specificity weighting. Co-occurrence edges are kept as a separate, low-weight kind |
| Wrong extracted facts | Confidence, evidence links, assertion vs inference flag, user correction tools |
| Bad entity merges | Merges are reversible and logged. Ambiguous cases stay unmerged |
| Activation flooding hub nodes | PPR with degree normalisation, specificity penalty, node budget |
| Index drift | Single writer, outbox jobs, model-versioned vectors, `doctor` consistency check |
| Latency creep | Per-stage budgets enforced in code. p95 tracked in CI |
| Memory poisoning | Results labelled as data. Optional source-trust levels |
| Rust slows iteration | Prototype ranking ideas in the Python harness first. Port to Rust once proven |

## 16. Open questions

1. **Target scale for the first release.** Decided in #1: 1M chunks on a CPU-only laptop (16 GB RAM), with search p95 ≤ 100 ms without reranker.
2. Is multi-device sync in scope for the first release, or later? Proposed: later, using append-only log shipping. Crypto-shredding arrives with it (ADR-0012).
3. Final embedding and reranker models: decided by benchmark on the dev split (#4, #17, #25).
4. Exact token budgets for the wake-up tiers.
5. **GPU.** Decided in #1: CPU-only is the first-class target that every number is measured on; GPU (CUDA, DirectML, CoreML) is an optional speed-up for ingest and reranking, never required.
6. Licence for the project.
