//! Background job runner (ADR-0008): workers take jobs from the outbox that ingest fills.
//!
//! - **Claim and lease.** A worker claims a batch in one write transaction and holds each job
//!   for [`Policy::lease_ms`]. A job whose lease expired belongs to a worker that died; it can be
//!   claimed again. Every claim increments `attempts`, which also fences the result: a worker
//!   whose lease was taken over cannot complete or fail the job any more.
//! - **Order per target.** A job is not claimed while an earlier job on the same target is
//!   unfinished, so an `unindex` never overtakes the `index` of the same chunk.
//! - **Retry and dead letter.** A failed job waits an exponential backoff and is retried; after
//!   [`Policy::max_attempts`] it is left in state `failed` with its last error. A job that
//!   crashes its worker every time ends there too, through expired leases.
//! - **Poison isolation.** A handler that panics on a batch is re-run one job at a time, so one
//!   bad job does not fail its batch-mates.
//!
//! Handlers must be idempotent and must tolerate a target that no longer exists: a job can run
//! twice (a worker died after the effect but before completing), and data can change between
//! enqueue and run.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use rusqlite::{Connection, Transaction, TransactionBehavior, params, params_from_iter};

use crate::error::Result;
use crate::store::{Store, now_ms};

/// A claimed job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Job {
    /// Row id in the `job` table.
    pub id: i64,
    /// What to do (`index`, `unindex`, …).
    pub kind: String,
    /// The row the job acts on.
    pub target_id: i64,
    /// Which attempt this is, from 1. Also the fence for completing or failing the job.
    pub attempt: i64,
}

/// The result of one job.
pub type Outcome = std::result::Result<(), String>;

/// Runs jobs of one kind.
pub trait Handler: Send + Sync {
    /// Runs a batch and returns one outcome per job, in order. Must be idempotent.
    fn run(&self, conn: &Connection, jobs: &[Job]) -> Vec<Outcome>;
}

impl<F> Handler for F
where
    F: Fn(&Connection, &[Job]) -> Vec<Outcome> + Send + Sync,
{
    fn run(&self, conn: &Connection, jobs: &[Job]) -> Vec<Outcome> {
        self(conn, jobs)
    }
}

/// Handlers by job kind.
pub type Handlers = BTreeMap<String, Arc<dyn Handler>>;

/// Leases, retries and batching.
#[derive(Clone, Debug)]
pub struct Policy {
    /// How long a claim holds before another worker may take the job over.
    pub lease_ms: i64,
    /// Attempts before a job is left as `failed`.
    pub max_attempts: i64,
    /// Wait before the first retry; doubles per attempt.
    pub backoff_ms: i64,
    /// Longest wait between retries.
    pub backoff_max_ms: i64,
    /// Most jobs claimed at once.
    pub batch: usize,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            lease_ms: 60_000,
            max_attempts: 5,
            backoff_ms: 1_000,
            backoff_max_ms: 300_000,
            batch: 64,
        }
    }
}

impl Policy {
    /// The wait after failed attempt `attempt` (from 1).
    pub fn backoff(&self, attempt: i64) -> i64 {
        let doublings = (attempt - 1).clamp(0, 40) as u32;
        self.backoff_ms
            .saturating_mul(1i64 << doublings.min(62))
            .min(self.backoff_max_ms)
    }
}

/// What one [`run_once`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Jobs claimed.
    pub claimed: usize,
    /// Completed and removed.
    pub done: usize,
    /// Failed, to be retried after a backoff.
    pub retried: usize,
    /// Failed for the last time: left in the dead-letter state.
    pub dead: usize,
    /// Results dropped because another worker had taken the job over.
    pub stale: usize,
}

impl std::ops::AddAssign for Stats {
    fn add_assign(&mut self, o: Self) {
        self.claimed += o.claimed;
        self.done += o.done;
        self.retried += o.retried;
        self.dead += o.dead;
        self.stale += o.stale;
    }
}

fn placeholders(n: usize, from: usize) -> String {
    (from..from + n)
        .map(|i| format!("?{i}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// The query of [`claim`]. `NOT INDEXED` walks the table in id order and stops after the batch:
/// with an index on `state` SQLite plans a multi-index OR plus a sort, which reads every pending
/// job for each claim (about 1 s per claim at 1M pending jobs).
///
/// The walk is in id order, so jobs it cannot take (another kind, backed off) cost about 30 ms per
/// 1M skipped. Anyone adding a job kind that is claimed separately should add an index on
/// `job(kind, id)`.
pub(crate) fn claim_sql(k: &str) -> String {
    format!(
        "SELECT id, kind, target_id, attempts FROM job j NOT INDEXED
         WHERE kind IN ({k})
           AND (state = 'pending' AND not_before <= ?1 OR state = 'running' AND lease_until < ?1)
           AND NOT EXISTS (
               SELECT 1 FROM job e
               WHERE e.target_id = j.target_id AND e.id < j.id AND e.kind IN ({k})
                 AND e.state IN ('pending', 'running'))
         ORDER BY id LIMIT ?2"
    )
}

/// Claims up to [`Policy::batch`] runnable jobs of the given kinds for `worker` at time `now`
/// (unix ms), oldest first.
pub fn claim(
    conn: &Connection,
    worker: &str,
    kinds: &[&str],
    now: i64,
    p: &Policy,
) -> Result<Vec<Job>> {
    if kinds.is_empty() || p.batch == 0 {
        return Ok(Vec::new());
    }
    let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let k = placeholders(kinds.len(), 3);
    // a worker died holding a job that has no attempts left: dead letter
    tx.execute(
        &format!(
            "UPDATE job SET state = 'failed', last_error = 'lease expired: the worker stopped during the job'
             WHERE state = 'running' AND lease_until < ?1 AND attempts >= ?2 AND kind IN ({k})"
        ),
        params_from_iter(
            [rusqlite::types::Value::from(now), p.max_attempts.into()]
                .into_iter()
                .chain(kinds.iter().map(|s| rusqlite::types::Value::from(s.to_string()))),
        ),
    )?;
    let sql = claim_sql(&k);
    let mut jobs: Vec<Job> = tx
        .prepare(&sql)?
        .query_map(
            params_from_iter(
                [rusqlite::types::Value::from(now), (p.batch as i64).into()]
                    .into_iter()
                    .chain(
                        kinds
                            .iter()
                            .map(|s| rusqlite::types::Value::from(s.to_string())),
                    ),
            ),
            |r| {
                Ok(Job {
                    id: r.get(0)?,
                    kind: r.get(1)?,
                    target_id: r.get(2)?,
                    attempt: r.get::<_, i64>(3)? + 1,
                })
            },
        )?
        .collect::<rusqlite::Result<_>>()?;
    {
        let mut up = tx.prepare_cached(
            "UPDATE job SET state = 'running', attempts = ?2, lease_until = ?3, worker = ?4
             WHERE id = ?1",
        )?;
        for j in &jobs {
            up.execute(params![j.id, j.attempt, now + p.lease_ms, worker])?;
        }
    }
    tx.commit()?;
    jobs.sort_by_key(|j| j.id);
    Ok(jobs)
}

/// Records the outcomes of claimed jobs in one transaction; a result for a job another worker
/// has since claimed is dropped (counted as stale).
pub fn record(
    conn: &Connection,
    results: &[(Job, Outcome)],
    now: i64,
    p: &Policy,
) -> Result<Stats> {
    let mut s = Stats::default();
    let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    {
        let mut done = tx.prepare_cached(
            "DELETE FROM job WHERE id = ?1 AND state = 'running' AND attempts = ?2",
        )?;
        let mut retry = tx.prepare_cached(
            "UPDATE job SET state = 'pending', not_before = ?3, lease_until = 0, last_error = ?4
             WHERE id = ?1 AND state = 'running' AND attempts = ?2",
        )?;
        let mut dead = tx.prepare_cached(
            "UPDATE job SET state = 'failed', lease_until = 0, last_error = ?3
             WHERE id = ?1 AND state = 'running' AND attempts = ?2",
        )?;
        for (j, outcome) in results {
            let changed = match outcome {
                Ok(()) => {
                    let n = done.execute(params![j.id, j.attempt])?;
                    s.done += n;
                    n
                }
                Err(e) if j.attempt >= p.max_attempts => {
                    let n = dead.execute(params![j.id, j.attempt, e])?;
                    s.dead += n;
                    n
                }
                Err(e) => {
                    let n =
                        retry.execute(params![j.id, j.attempt, now + p.backoff(j.attempt), e])?;
                    s.retried += n;
                    n
                }
            };
            s.stale += usize::from(changed == 0);
        }
    }
    tx.commit()?;
    Ok(s)
}

fn panic_text(e: Box<dyn std::any::Any + Send>) -> String {
    let msg = e
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| e.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".into());
    format!("handler panicked: {msg}")
}

/// Runs `handler` on `jobs`, isolating a job that panics.
fn run_isolated(handler: &dyn Handler, conn: &Connection, jobs: &[Job]) -> Vec<Outcome> {
    match catch_unwind(AssertUnwindSafe(|| handler.run(conn, jobs))) {
        Ok(out) if out.len() == jobs.len() => out,
        Ok(out) => {
            let e = format!(
                "handler returned {} outcomes for {} jobs",
                out.len(),
                jobs.len()
            );
            jobs.iter().map(|_| Err(e.clone())).collect()
        }
        Err(e) if jobs.len() == 1 => vec![Err(panic_text(e))],
        Err(_) => jobs
            .iter()
            .flat_map(|j| run_isolated(handler, conn, std::slice::from_ref(j)))
            .collect(),
    }
}

/// Claims one batch, runs it and records the outcomes.
pub fn run_once(
    conn: &Connection,
    worker: &str,
    handlers: &Handlers,
    now: i64,
    p: &Policy,
) -> Result<Stats> {
    let kinds: Vec<&str> = handlers.keys().map(String::as_str).collect();
    let jobs = claim(conn, worker, &kinds, now, p)?;
    if jobs.is_empty() {
        return Ok(Stats::default());
    }
    let mut by_kind: BTreeMap<&str, Vec<Job>> = BTreeMap::new();
    for j in &jobs {
        by_kind.entry(j.kind.as_str()).or_default().push(j.clone());
    }
    let mut results = Vec::with_capacity(jobs.len());
    for (kind, batch) in by_kind {
        let out = run_isolated(handlers[kind].as_ref(), conn, &batch);
        results.extend(batch.into_iter().zip(out));
    }
    let mut s = record(conn, &results, now, p)?;
    s.claimed = jobs.len();
    Ok(s)
}

/// Runs batches until no job is runnable at `now`; returns the totals.
pub fn drain(
    conn: &Connection,
    worker: &str,
    handlers: &Handlers,
    now: i64,
    p: &Policy,
) -> Result<Stats> {
    let mut total = Stats::default();
    loop {
        let s = run_once(conn, worker, handlers, now, p)?;
        if s.claimed == 0 {
            return Ok(total);
        }
        total += s;
    }
}

/// Jobs by state (`pending`, `running`, `failed`).
pub fn counts(conn: &Connection) -> Result<BTreeMap<String, i64>> {
    let mut st = conn.prepare("SELECT state, count(*) FROM job GROUP BY state")?;
    let out = st
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    Ok(out)
}

/// Puts dead-lettered jobs back in the queue with fresh attempts; returns how many.
pub fn requeue_failed(conn: &Connection) -> Result<usize> {
    Ok(conn.execute(
        "UPDATE job SET state = 'pending', attempts = 0, not_before = 0, lease_until = 0
         WHERE state = 'failed'",
        [],
    )?)
}

/// A pool of worker threads, each with its own connection to the store.
pub struct Pool {
    stop: Arc<AtomicBool>,
    threads: Vec<JoinHandle<Result<Stats>>>,
}

impl Pool {
    /// Starts `workers` threads on the store at `db`. An idle worker checks for new jobs every
    /// `idle`.
    pub fn start(
        db: impl AsRef<Path>,
        workers: usize,
        handlers: Handlers,
        policy: Policy,
        idle: Duration,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let handlers = Arc::new(handlers);
        let db: PathBuf = db.as_ref().to_owned();
        let threads = (0..workers)
            .map(|i| {
                let (stop, handlers, policy, db) =
                    (stop.clone(), handlers.clone(), policy.clone(), db.clone());
                std::thread::spawn(move || {
                    let store = Store::open(&db)?;
                    let name = format!("{}:{i}", std::process::id());
                    let mut total = Stats::default();
                    while !stop.load(Ordering::Relaxed) {
                        let s = run_once(store.conn(), &name, &handlers, now_ms(), &policy)?;
                        total += s;
                        if s.claimed == 0 {
                            std::thread::park_timeout(idle);
                        }
                    }
                    Ok(total)
                })
            })
            .collect();
        Self { stop, threads }
    }

    /// Wakes idle workers (new jobs were enqueued).
    pub fn notify(&self) {
        for t in &self.threads {
            t.thread().unpark();
        }
    }

    /// Stops the workers after their current batch; returns their summed stats.
    pub fn stop(self) -> Result<Stats> {
        self.stop.store(true, Ordering::Relaxed);
        self.notify();
        let mut total = Stats::default();
        for t in self.threads {
            let s = t.join().expect("job worker thread panicked")?;
            total += s;
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::claim_sql;
    use crate::store::Store;

    /// The claim reads jobs in id order and stops at the batch: no sort and no multi-index OR on
    /// `job j` (those read every pending job per claim).
    #[test]
    fn claim_walks_jobs_in_id_order() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::open(dir.path().join("m.db")).unwrap();
        let sql = claim_sql("?3, ?4");
        let plan: Vec<String> = store
            .conn()
            .prepare(&format!("EXPLAIN QUERY PLAN {sql}"))
            .unwrap()
            .query_map(rusqlite::params![0, 64, "a", "b"], |r| {
                r.get::<_, String>(3)
            })
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        let plan = plan.join(" | ");
        assert!(plan.contains("SCAN j"), "{plan}");
        assert!(!plan.contains("TEMP B-TREE"), "{plan}");
        assert!(!plan.contains("MULTI-INDEX OR"), "{plan}");
        assert!(
            plan.contains("job_target"),
            "per-target check lost its index: {plan}"
        );
    }
}
