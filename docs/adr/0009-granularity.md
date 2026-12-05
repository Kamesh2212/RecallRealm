# ADR-0009: Memory granularity — Source → Span → Chunk → derived items

**Status:** Proposed

## Context
The project report left open whether the canonical unit is a chunk, message, event or fact. Storage size, provenance, deduplication and retrieval all depend on this choice.

## Decision
- **Source:** an immutable transcript, file or document. Text is stored once, zstd-compressed, with a SHA-256 hash.
- **Span:** a message, paragraph or code block, addressed by byte offsets into its source. Spans store no text.
- **Chunk:** the retrieval unit; a range of adjacent spans sized to the embedding model's context.
- **Derived items:** entities, mentions, facts, events, procedures and edges. Each links to its evidence spans.
- IDs are content-derived, so re-ingesting identical content does nothing.

## Consequences
- Text is never duplicated, including by the keyword index (ADR-0004).
- Chunk sizes can be changed and re-indexed without touching sources.
- Answers can quote exact spans and merge adjacent spans into one passage.
