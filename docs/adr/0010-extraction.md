# ADR-0010: Extraction — local encoders and rules, no LLM

**Status:** Proposed (amended 2026-12-06: no LLMs in the project)

## Context
The project report rules out an LLM call on every write, but does not say how entities, dates, facts and events are extracted. The project owner has since decided that RecallRealm uses no generative language model anywhere, like MemPalace. Extraction therefore has to come from rules and small local encoder models.

## Decision
- **L1 (always, background):**
  - entities with a GLiNER-class model through ONNX;
  - dates and times with a rule-based parser;
  - context tags from the path, project, session and speaker.
- **Selection:** a small classifier flags chunks that contain decisions, state changes, commitments, preferences or procedures.
- **L2 (only flagged chunks):** rules and patterns over the L1 entities and dates, plus small ONNX classifiers, label the span (decision, change, commitment, preference, procedure step) and link it to its entities and time. The record is the verbatim span plus labels; no text is generated.
- **No LLM** — local or external, default or opt-in.
- **Contradictions:** a small natural-language-inference cross-encoder (ONNX) checks spans that share a subject and relationship type.

## Consequences
- The write path stays fast, and enrichment never rewrites or paraphrases what the user said.
- Extraction recall is lower than an LLM's on free-form text; the retrieval path must not depend on it (it boosts ranking, never gates it).
- Every extracted item records its method, model version and confidence, and can be re-extracted later with a better model.
