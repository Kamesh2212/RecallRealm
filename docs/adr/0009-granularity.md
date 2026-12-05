# ADR-0009: Memory granularity — Source → Span → Chunk → derived items

**Status:** Accepted (amended in review, issue #1)

## Context
The project report left open whether the canonical unit is a chunk, message, event or fact. Storage size, provenance, deduplication and retrieval all depend on this choice.

Review found two gaps in the first draft:
- Spans were byte offsets into the raw file. In a JSON or JSONL transcript, message text is stored escaped (`\n`, `é`), so a message is not a byte range of the raw file.
- Agent transcripts grow every turn. With IDs taken from the whole file's hash, re-ingesting a transcript after each turn would store the whole conversation again each time.

## Decision
- **Source:** a transcript, file or document with a stable identity (path, session id or caller-supplied key) inside a namespace. Its canonical content is its **normalised text**: the exact contents of each message or block, unescaped, in order, as UTF-8. Text is stored once, compressed (ADR-0002).
- **What "verbatim" means:** every message's or block's content is stored exactly as written. Formatting of the container (JSON escaping, field order, whitespace between records) is not part of the text. The raw file may additionally be kept as a separate compressed blob for exact export.
- **Sources are append-only logs.** When a source with the same identity is ingested again:
  - if the stored text is a prefix of the new text, only the new suffix is appended (new spans and chunks, same source);
  - otherwise the source was rewritten, and a new **version** is created and linked to the previous one.
- **Span:** a message, paragraph or code block, addressed by offsets into the normalised text. Spans store no text.
- **Chunk:** the retrieval unit; a range of adjacent spans sized for the embedding model. A chunk records the chunker settings that made it, so chunking can change without touching sources.
- **Derived items:** entities, mentions, facts, events, procedures and edges. Each links to its evidence spans, not to chunks.
- **IDs** are derived from the namespace, the content hash and offsets. Identical content in the same namespace is stored once; the same content in two namespaces is two independent records.

## Consequences
- Text is never duplicated, including by the keyword index (ADR-0004).
- A transcript re-ingested after N new turns stores only those N turns.
- Deleting a source in one namespace never affects another namespace.
- Answers can quote exact spans and merge adjacent spans into one passage.
