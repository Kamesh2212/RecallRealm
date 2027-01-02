-- Deleting a span checks every chunk that references it (`span_first`, `span_last`). Without an
-- index that is a scan of the whole `chunk` table per deleted span (#29 part F).
CREATE INDEX chunk_span_first ON chunk(span_first);
CREATE INDEX chunk_span_last ON chunk(span_last);

-- Keyword tables without `contentless_delete`, with FTS5 `secure-delete` (persistent): a delete
-- then zeroes the postings it removes in place, so no `optimize` (a rewrite of the whole index)
-- is needed to erase deleted text. A plain contentless table is deleted from with the exact body
-- that was indexed (`INSERT INTO kw(kw, rowid, body) VALUES ('delete', ...)`), which the engine
-- rebuilds from the stored text.
--
-- The new tables start empty: every chunk that was indexed, or waiting to be, is queued again.
-- Queued `unindex` jobs are kept (see below).
CREATE TEMP TABLE reindex AS
    SELECT DISTINCT c.rowid AS chunk FROM chunk c
    WHERE c.rowid IN (SELECT rowid FROM kw_doc)
       OR c.rowid IN (SELECT target_id FROM job WHERE kind = 'index');
-- `unindex` jobs stay: the engine's handler also removes the chunk's vector, and the keyword
-- part returns false for a chunk that is not indexed (the new tables start empty).
DELETE FROM job WHERE kind = 'index';
DROP TABLE kw_instance;
DROP TABLE kw;
DROP TABLE kw_code;
CREATE VIRTUAL TABLE kw USING fts5(
    body, content = '', tokenize = "ascii tokenchars '_'"
);
INSERT INTO kw(kw, rank) VALUES ('secure-delete', 1);
CREATE VIRTUAL TABLE kw_instance USING fts5vocab(kw, instance);
CREATE VIRTUAL TABLE kw_code USING fts5(
    body, content = '', tokenize = 'trigram'
);
INSERT INTO kw_code(kw_code, rank) VALUES ('secure-delete', 1);
DELETE FROM kw_doc;
DELETE FROM kw_stat;
UPDATE kw_gen SET removed = removed + 1 WHERE id = 1;
-- The postings file described the old index: make it stale.
DELETE FROM keyword_postings;
INSERT INTO job(kind, target_id, created_at)
    SELECT 'index', chunk, CAST(strftime('%s', 'now') AS INTEGER) * 1000 FROM reindex ORDER BY chunk;
DROP TABLE reindex;

-- A replaced chunk (an append re-chunks the tail) is deleted from `chunk` before its `unindex`
-- job runs, and the job needs the text the chunk was indexed from. An append only extends the
-- text, so this range of the source still reads the same bytes.
CREATE TABLE chunk_unindex (
    chunk     INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL,
    start     INTEGER NOT NULL,
    "end"     INTEGER NOT NULL
);
