-- Write path (#13).
-- The input's own id for a message (LoCoMo dia_id, Claude Code uuid), for citing it back.
ALTER TABLE span ADD COLUMN external_id TEXT;
-- A chunk's byte range in the normalised text: a chunk can start or end inside a long span.
ALTER TABLE chunk ADD COLUMN start INTEGER NOT NULL DEFAULT 0;
ALTER TABLE chunk ADD COLUMN "end" INTEGER NOT NULL DEFAULT 0;
CREATE INDEX chunk_source_start ON chunk(source_id, start);
CREATE INDEX job_target ON job(kind, target_id);
