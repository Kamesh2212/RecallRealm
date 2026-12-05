# ADR-0010: Extraction — local models first, LLM only where it pays

**Status:** Proposed

## Context
The project report rules out an LLM call on every write, but does not say how entities, dates, facts and events are extracted.

## Decision
- **L1 (always, background):**
  - entities with a GLiNER-class model through ONNX;
  - dates and times with a rule-based parser;
  - context tags from the path, project, session and speaker.
- **Selection:** a small classifier flags chunks that contain decisions, state changes, commitments, preferences or procedures.
- **L2 (only flagged chunks):** a local LLM, reached through an OpenAI-compatible endpoint (Ollama, llama.cpp, LM Studio or vLLM), with output **forced into a JSON schema**. The default model is 4–8B class.
- **External providers** only if the user adds their own key. Never enabled by default, never a silent fallback.
- **Contradictions:** a small natural-language-inference model checks facts that share a subject and relationship type.

## Consequences
- The write path stays fast; enrichment cost scales with important content, not total content.
- Every extracted item records its method, model version and confidence, and can be re-extracted later with a better model.
