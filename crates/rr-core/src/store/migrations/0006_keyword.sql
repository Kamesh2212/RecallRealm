-- Keyword index (#19, ADR-0004): contentless FTS5, so the text is stored once, in the source
-- blocks, and rows are deleted by chunk rowid without the original text.
-- The engine tokenises (lowercase, no diacritics, word characters and `_`) and inserts its
-- tokens joined by spaces; the `ascii` tokeniser then splits exactly there.
CREATE VIRTUAL TABLE kw USING fts5(
    body, content = '', contentless_delete = 1, tokenize = "ascii tokenchars '_'"
);
-- Postings with positions, for BM25 with configurable k1/b computed by the engine.
CREATE VIRTUAL TABLE kw_instance USING fts5vocab(kw, instance);

-- Per indexed chunk: its namespace and token counts (all tokens / without stop words).
CREATE TABLE kw_doc (
    rowid       INTEGER PRIMARY KEY,           -- chunk rowid
    namespace   TEXT    NOT NULL,
    len         INTEGER NOT NULL,
    len_content INTEGER NOT NULL
);
CREATE INDEX kw_doc_namespace ON kw_doc(namespace);

-- Collection statistics per namespace, kept with the rows.
CREATE TABLE kw_stat (
    namespace   TEXT    PRIMARY KEY,
    docs        INTEGER NOT NULL,
    len         INTEGER NOT NULL,
    len_content INTEGER NOT NULL
);

-- Substring search over code: trigrams of the raw text, for code sources only.
CREATE VIRTUAL TABLE kw_code USING fts5(
    body, content = '', contentless_delete = 1, tokenize = 'trigram'
);
