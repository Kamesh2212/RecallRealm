-- High-water marks of derived indexes (ADR-0003): the highest chunk rowid each index has
-- absorbed. On open, an index behind the store catches up from its mark instead of rebuilding;
-- an index ahead of the store means the index file and the database do not belong together.
CREATE TABLE index_state (
    name       TEXT    PRIMARY KEY,        -- fts | vector:<model id>
    high_water INTEGER NOT NULL DEFAULT 0,
    updated_at INTEGER NOT NULL
);

-- The job runner picks the oldest due pending job.
CREATE INDEX job_due ON job(state, not_before, id);
