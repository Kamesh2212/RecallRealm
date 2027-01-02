# ADR-0012: Security and privacy baseline

**Status:** Accepted (amended in review, issue #1); implemented by #14, #15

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

## Implementation notes (issue #14)
- Redaction catches 620 of 620 secrets in the test set, with no false alarms. A 200-draw sweep caught 6,192 of 6,200. Hook append takes p95 4.9 ms.

## Implementation notes (issue #15)
- Deletion is one IMMEDIATE transaction. It flushes queued unindex jobs, unindexes the chunks, cancels their jobs, and records their rowids in `pending_vector_removal`. Then it deletes the sources, and foreign-key cascades remove the rest, including `redaction.original`.
- Migration 0008 adds `rowid_floor`, so chunk rowids are never reused.
- After the transaction, the deleted vectors are erased from every `.rrv` file in place (#29 F): the kind byte of each add record becomes 4 (`erased`), then the rest of the record is zeroed, with `sync_data` after each step. One byte cannot tear, so a crash never breaks the record chain; replay skips erased records and finishes the zeroing of one a crash left half done. Replaced and removed add records are erased too. The file is rewritten (temporary file, fsync, rename) only when erased and dead records pass a quarter of it. The `.rri` file is deleted. FTS5 `secure-delete` zeroes the removed postings (ADR-0004), and a separator of a deleted word left in the b-tree index is moved in place, or the table rewritten (ADR-0004). `wal_checkpoint(TRUNCATE)` runs. `secure_delete` is on.
- Mixed builds: an older build reads kind 4 as a damaged tail and cuts the file there, so never open a store with both an old and a new build.
- Every deletion also deletes whole any vector file set aside as corrupt (`vectors-<id>.rrv.corrupt-*`) and any leftover `.rrv.purge` temp file (#56). They are derived data, and a corrupt file cannot be parsed reliably to purge single records.
- Tests scan every file in the store directory (since #56; `memory.lock` is only checked to be empty) for every 8-byte window of the deleted text, and for the deleted vectors' bytes.
- Known limit: migration backups (`memory.db.v<N>-*`) keep the old text.
