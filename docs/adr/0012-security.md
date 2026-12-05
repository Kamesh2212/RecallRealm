# ADR-0012: Security and privacy baseline

**Status:** Accepted (amended in review, issue #1)

## Context
Transcripts contain secrets, personal data, and text that can try to instruct agents. The project report leaves security as an open question.

The first draft encrypted each source with its own key and deleted by destroying the key ("crypto-shredding"). Review found that in phase 1 this costs a lot and protects little:
- The keyword index holds plaintext tokens and the vectors are unencrypted. Text can largely be reconstructed from its embeddings (Morris et al., 2023, "Text Embeddings Reveal (Almost) As Much As Text"). So per-source keys do not protect data at rest; only whole-store encryption does.
- Their one benefit is deletion, and inside a single store file, overwriting deleted rows achieves the same.
- Crypto-shredding matters for copies that cannot be rewritten, such as backups and sync logs, and sync is not in the first release.

## Decision
- **Secret redaction at ingest.** Pattern- and entropy-based detection of keys, tokens and private keys, masked before storage.
- **Memory-poisoning defence.** Every memory returned to an AI is wrapped and labelled as quoted data, never as instructions. Sources can carry a trust level.
- **Real deletion (first release).** Deleting a source removes its versions, blocks, spans, chunks, derived items, keyword index rows (ADR-0004), vectors and index entries in one operation. `PRAGMA secure_delete=ON` overwrites the freed pages, and the WAL is checkpointed and truncated afterwards. The stored content hash is erased, so a deleted text cannot be confirmed by guessing it. Deleted text must not survive in a compression dictionary (ADR-0002).
- **Crypto-shredding is deferred** until backups or sync ship. It will then cover those copies.
- **Optional encryption at rest** for the whole store with SQLCipher.
- **Namespaces** separate users and agents. IDs include the namespace (ADR-0009). Context scope is enforced as a filter.
- **No telemetry** and no network access except model downloads and user-configured providers.

## Consequences
- Immutable evidence and the user's right to delete both hold: nothing is changed in place, and only the user deletes.
- No per-read decryption cost in the first release.
- Deletion is verified by a test that scans the database, WAL and index files for fragments of the deleted text.
