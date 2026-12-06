-- Deletion (#15).
-- Chunk rowids are the key of the keyword and vector indexes and must never be reused, or a chunk
-- inserted after the newest source was deleted would land below the vectors' high-water mark and
-- never be embedded. `rowid_floor` remembers the highest rowid ever deleted.
CREATE TABLE rowid_floor (
    name  TEXT PRIMARY KEY,
    floor INTEGER NOT NULL
) WITHOUT ROWID;

-- Chunks whose vectors still have to be removed from the vector file (and the SQLite copy). Written
-- in the deleting transaction; cleared after the removal, and processed again on open if a crash
-- came in between.
CREATE TABLE pending_vector_removal (
    chunk INTEGER PRIMARY KEY
) WITHOUT ROWID;
