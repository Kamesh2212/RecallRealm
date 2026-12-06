-- Keyword search at scale (#19): the engine keeps each indexed chunk's namespace and lengths in
-- memory and refreshes them from what changed. `seq` orders kw_doc writes; `removed` counts
-- removals, which force a full reload.
ALTER TABLE kw_doc ADD COLUMN seq INTEGER NOT NULL DEFAULT 0;
CREATE INDEX kw_doc_seq ON kw_doc(seq);

CREATE TABLE kw_gen (
    id      INTEGER PRIMARY KEY CHECK (id = 1),
    seq     INTEGER NOT NULL,
    removed INTEGER NOT NULL
);
INSERT INTO kw_gen(id, seq, removed) VALUES (1, 0, 0);
