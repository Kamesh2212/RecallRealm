-- Core tables of the canonical store (design §5.2). Entity, edge and event tables come in phase 2.
-- The optional f16 `vector` table is created only when that option is enabled (ADR-0003).

-- One row per version of a source. A rewrite that is not an append becomes a new row with
-- version + 1, linked to the previous one in source_version.
CREATE TABLE source (
    id          INTEGER PRIMARY KEY,
    namespace   TEXT    NOT NULL,
    identity    TEXT    NOT NULL,          -- stable name of the source in its namespace
    version     INTEGER NOT NULL DEFAULT 1,
    kind        TEXT    NOT NULL,          -- conversation | document | code | note
    uri         TEXT,
    sha256      BLOB    NOT NULL,          -- of the normalised text
    length      INTEGER NOT NULL,          -- bytes of normalised text
    author      TEXT,
    created_at  INTEGER,                   -- event time of the source, unix ms
    recorded_at INTEGER NOT NULL,          -- when the store learned it, unix ms
    UNIQUE (namespace, identity, version)
);

CREATE TABLE source_version (
    source_id          INTEGER PRIMARY KEY REFERENCES source(id) ON DELETE CASCADE,
    previous_source_id INTEGER NOT NULL REFERENCES source(id),
    reason             TEXT    NOT NULL
);

-- Normalised text in independent zstd frames of about 4-16 KB, split on UTF-8 boundaries.
CREATE TABLE source_block (
    source_id  INTEGER NOT NULL REFERENCES source(id) ON DELETE CASCADE,
    seq        INTEGER NOT NULL,
    byte_start INTEGER NOT NULL,
    byte_end   INTEGER NOT NULL,
    zstd_blob  BLOB    NOT NULL,
    checksum   BLOB    NOT NULL,
    PRIMARY KEY (source_id, seq)
) WITHOUT ROWID;

-- Optional raw file, for exact export.
CREATE TABLE source_raw (
    source_id INTEGER PRIMARY KEY REFERENCES source(id) ON DELETE CASCADE,
    zstd_blob BLOB NOT NULL
);

CREATE TABLE span (
    rowid      INTEGER PRIMARY KEY,
    id         BLOB    NOT NULL UNIQUE,    -- SpanId: H(namespace, content hash, offsets)
    source_id  INTEGER NOT NULL REFERENCES source(id) ON DELETE CASCADE,
    start      INTEGER NOT NULL,
    "end"      INTEGER NOT NULL,
    role       TEXT,
    speaker    TEXT,
    seq        INTEGER NOT NULL,
    event_time INTEGER,
    line_start INTEGER,
    line_end   INTEGER,
    CHECK (start < "end")
);
CREATE INDEX span_source ON span(source_id, seq);

-- The retrieval unit: a range of adjacent spans of one source. Its integer rowid is the key of
-- the keyword and vector indexes.
CREATE TABLE chunk (
    rowid       INTEGER PRIMARY KEY,
    id          BLOB    NOT NULL UNIQUE,
    source_id   INTEGER NOT NULL REFERENCES source(id) ON DELETE CASCADE,
    span_first  INTEGER NOT NULL REFERENCES span(rowid),
    span_last   INTEGER NOT NULL REFERENCES span(rowid),
    token_count INTEGER NOT NULL,
    chunker     TEXT    NOT NULL
);
CREATE INDEX chunk_source ON chunk(source_id);

CREATE TABLE model (
    id      INTEGER PRIMARY KEY,
    name    TEXT    NOT NULL,
    version TEXT    NOT NULL,
    dim     INTEGER,
    kind    TEXT    NOT NULL,              -- embedder | reranker | extractor
    UNIQUE (name, version, kind)
);

-- Outbox: background jobs written in the same transaction as the data they act on.
CREATE TABLE job (
    id         INTEGER PRIMARY KEY,
    kind       TEXT    NOT NULL,
    target_id  INTEGER NOT NULL,
    state      TEXT    NOT NULL DEFAULT 'pending'
               CHECK (state IN ('pending', 'running', 'done', 'failed')),
    attempts   INTEGER NOT NULL DEFAULT 0,
    not_before INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL
);
