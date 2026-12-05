# ADR-0012: Security and privacy baseline

**Status:** Proposed

## Context
Transcripts contain secrets, personal data, and text that can try to instruct agents. The project report leaves security as an open question.

## Decision
- **Secret redaction at ingest.** Pattern- and entropy-based detection of keys, tokens and private keys, masked before storage.
- **Memory-poisoning defence.** Every memory returned to an AI is wrapped and labelled as quoted data, never as instructions. Sources can carry a trust level.
- **Real deletion.** Each source's content is encrypted with its own key. Deleting the source destroys that key ("crypto-shredding"), tombstones the row, and removes its derived items, vectors and index entries.
- **Optional encryption at rest** for the whole store with SQLCipher.
- **Namespaces** separate users and agents. Context scope is enforced as a filter.
- **No telemetry** and no network access except model downloads and user-configured providers.

## Consequences
- Immutable evidence and the user's right to delete both hold.
- Per-source encryption adds a small CPU cost on read; it is measured on the scorecard.
