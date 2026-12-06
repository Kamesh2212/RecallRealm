-- Background job runner (#16): leases, retry bookkeeping and the dead-letter reason.
-- A job is 'running' only while its lease holds; an expired lease means the worker died and the
-- job can be claimed again. 'failed' is the dead-letter state. Finished jobs are deleted.
ALTER TABLE job ADD COLUMN lease_until INTEGER NOT NULL DEFAULT 0;  -- unix ms
ALTER TABLE job ADD COLUMN worker TEXT;
ALTER TABLE job ADD COLUMN last_error TEXT;

CREATE INDEX job_ready ON job(state, not_before);
CREATE INDEX job_target_order ON job(target_id, id);
