-- Hard filters (#24).
-- When the store learned each chunk, unix ms. NULL on rows written before this migration: use
-- `source.recorded_at` then (an append's chunks are newer than their source row).
ALTER TABLE chunk ADD COLUMN recorded_at INTEGER;

-- Chunks that left search: replaced by an append, retired by a rewrite (the old version's chunks
-- stay as evidence, ADR-0002) or deleted. Written in the same transaction as the change, read by
-- the in-memory filter table to catch up without a full reload. Rowids only, never text.
-- AUTOINCREMENT: a seq is never reused after the log is pruned, so a reader can detect a gap.
CREATE TABLE chunk_retired (
    seq   INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk INTEGER NOT NULL
);
