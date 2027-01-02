//! Background job runner: batching, retries with backoff, dead letters, poison jobs, duplicate
//! claims, per-target order, restarts, a worker pool, and a worker process killed mid-job.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rr_core::jobs::{self, Handlers, Job, Outcome, Policy, Pool};
use rr_core::store::Store;
use rusqlite::Connection;

const T0: i64 = 1_000_000;

fn policy() -> Policy {
    Policy {
        lease_ms: 10_000,
        max_attempts: 4,
        backoff_ms: 100,
        backoff_max_ms: 1_000,
        batch: 16,
    }
}

fn enqueue(c: &Connection, kind: &str, targets: impl IntoIterator<Item = i64>) {
    let mut st = c
        .prepare("INSERT INTO job(kind, target_id, created_at) VALUES (?1, ?2, 0)")
        .unwrap();
    for t in targets {
        st.execute(rusqlite::params![kind, t]).unwrap();
    }
}

fn handlers(pairs: Vec<(&str, Arc<dyn jobs::Handler>)>) -> Handlers {
    pairs.into_iter().map(|(k, h)| (k.to_owned(), h)).collect()
}

fn state(c: &Connection, id: i64) -> Option<(String, i64, i64, Option<String>)> {
    c.query_row(
        "SELECT state, attempts, not_before, last_error FROM job WHERE id = ?1",
        [id],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
    )
    .ok()
}

fn count(c: &Connection) -> i64 {
    c.query_row("SELECT count(*) FROM job", [], |r| r.get(0))
        .unwrap()
}

/// A handler that records each target it runs, through an idempotent write in the store.
fn effect_handler() -> Arc<dyn jobs::Handler> {
    Arc::new(|c: &Connection, jobs: &[Job]| -> Vec<Outcome> {
        jobs.iter()
            .map(|j| {
                c.execute(
                    "INSERT INTO effect(target) VALUES (?1) ON CONFLICT DO UPDATE SET runs = runs + 1",
                    [j.target_id],
                )
                .map(|_| ())
                .map_err(|e| e.to_string())
            })
            .collect()
    })
}

fn with_effect_table(c: &Connection) {
    c.execute_batch(
        "CREATE TABLE IF NOT EXISTS effect(target INTEGER PRIMARY KEY, runs INTEGER NOT NULL DEFAULT 1)",
    )
    .unwrap();
}

#[test]
fn drains_in_batches_and_removes_finished_jobs() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("m.db")).unwrap();
    let c = store.conn();
    enqueue(c, "index", 0..1000);
    let sizes = Arc::new(Mutex::new(Vec::new()));
    let seen = sizes.clone();
    let h = handlers(vec![(
        "index",
        Arc::new(move |_: &Connection, jobs: &[Job]| -> Vec<Outcome> {
            seen.lock().unwrap().push(jobs.len());
            jobs.iter().map(|_| Ok(())).collect()
        }),
    )]);
    let s = jobs::drain(c, "w", &h, T0, &policy()).unwrap();
    assert_eq!(
        (s.claimed, s.done, s.retried, s.dead, s.stale),
        (1000, 1000, 0, 0, 0)
    );
    assert_eq!(count(c), 0);
    let sizes = sizes.lock().unwrap();
    assert!(
        sizes.iter().all(|&n| n <= 16) && sizes.len() == 63,
        "{sizes:?}"
    );
}

#[test]
fn failures_back_off_then_dead_letter_and_can_be_requeued() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("m.db")).unwrap();
    let c = store.conn();
    enqueue(c, "index", [7]);
    let p = policy();
    let fail = handlers(vec![(
        "index",
        Arc::new(|_: &Connection, jobs: &[Job]| -> Vec<Outcome> {
            jobs.iter()
                .map(|j| Err(format!("boom {}", j.attempt)))
                .collect()
        }),
    )]);
    let mut now = T0;
    for attempt in 1..=3 {
        let s = jobs::run_once(c, "w", &fail, now, &p).unwrap();
        assert_eq!(s.retried, 1);
        let (st, n, not_before, err) = state(c, 1).unwrap();
        let wait = 100 << (attempt - 1);
        assert_eq!(
            (st.as_str(), n, not_before),
            ("pending", attempt, now + wait)
        );
        assert_eq!(err.as_deref(), Some(format!("boom {attempt}").as_str()));
        // not runnable before the backoff ends
        assert_eq!(
            jobs::run_once(c, "w", &fail, now + wait - 1, &p)
                .unwrap()
                .claimed,
            0
        );
        now += wait;
    }
    let s = jobs::run_once(c, "w", &fail, now, &p).unwrap();
    assert_eq!(s.dead, 1);
    assert_eq!(state(c, 1).unwrap().0, "failed");
    assert_eq!(
        jobs::run_once(c, "w", &fail, now + 1_000_000, &p)
            .unwrap()
            .claimed,
        0
    );
    assert_eq!(jobs::counts(c).unwrap()["failed"], 1);
    // backoff is capped
    assert_eq!(p.backoff(30), 1_000);

    assert_eq!(jobs::requeue_failed(c).unwrap(), 1);
    let ok = handlers(vec![("index", effect_handler())]);
    with_effect_table(c);
    assert_eq!(jobs::drain(c, "w", &ok, now, &p).unwrap().done, 1);
    assert_eq!(count(c), 0);
}

#[test]
fn a_poison_job_does_not_fail_its_batch_mates() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("m.db")).unwrap();
    let c = store.conn();
    with_effect_table(c);
    enqueue(c, "index", 1..=10);
    let good = effect_handler();
    let h = handlers(vec![(
        "index",
        Arc::new(move |c: &Connection, jobs: &[Job]| -> Vec<Outcome> {
            assert!(!jobs.iter().any(|j| j.target_id == 5), "poison target 5");
            good.run(c, jobs)
        }),
    )]);
    let p = policy();
    let mut now = T0;
    for _ in 0..p.max_attempts {
        jobs::drain(c, "w", &h, now, &p).unwrap();
        now += p.backoff_max_ms;
    }
    let targets: Vec<i64> = c
        .prepare("SELECT target FROM effect ORDER BY target")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(targets, [1, 2, 3, 4, 6, 7, 8, 9, 10]);
    let (st, attempts, _, err) = state(c, 5).unwrap();
    assert_eq!((st.as_str(), attempts), ("failed", 4));
    assert!(err.unwrap().contains("poison target 5"));
    assert_eq!(count(c), 1);
}

#[test]
fn a_taken_over_claim_cannot_complete() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("m.db")).unwrap();
    let c = store.conn();
    enqueue(c, "index", [1]);
    let p = policy();
    let a = jobs::claim(c, "a", &["index"], T0, &p).unwrap();
    // still leased: nobody else gets it
    assert!(
        jobs::claim(c, "b", &["index"], T0 + p.lease_ms - 1, &p)
            .unwrap()
            .is_empty()
    );
    // the lease ran out (worker a looks dead): b takes it over
    let b = jobs::claim(c, "b", &["index"], T0 + p.lease_ms + 1, &p).unwrap();
    assert_eq!((a[0].id, a[0].attempt, b[0].id, b[0].attempt), (1, 1, 1, 2));
    // a comes back: its result is dropped, success or failure
    for outcome in [Ok(()), Err("late".to_owned())] {
        let s = jobs::record(c, &[(a[0].clone(), outcome)], T0, &p).unwrap();
        assert_eq!((s.stale, s.done, s.retried), (1, 0, 0));
        assert_eq!(state(c, 1).unwrap().0, "running");
    }
    let s = jobs::record(c, &[(b[0].clone(), Ok(()))], T0, &p).unwrap();
    assert_eq!((s.done, s.stale), (1, 0));
    assert_eq!(count(c), 0);
}

#[test]
fn jobs_on_one_target_run_in_order() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("m.db")).unwrap();
    let c = store.conn();
    enqueue(c, "index", [1, 2]);
    enqueue(c, "unindex", [1]);
    let p = policy();
    let kinds = ["index", "unindex"];
    let first = jobs::claim(c, "a", &kinds, T0, &p).unwrap();
    assert_eq!(
        first
            .iter()
            .map(|j| (j.kind.as_str(), j.target_id))
            .collect::<Vec<_>>(),
        [("index", 1), ("index", 2)]
    );
    // the unindex of target 1 waits for its index
    assert!(jobs::claim(c, "b", &kinds, T0, &p).unwrap().is_empty());
    jobs::record(c, &[(first[0].clone(), Ok(()))], T0, &p).unwrap();
    let next = jobs::claim(c, "b", &kinds, T0, &p).unwrap();
    assert_eq!((next[0].kind.as_str(), next[0].target_id), ("unindex", 1));
}

#[test]
fn claims_survive_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("m.db");
    let p = policy();
    {
        let store = Store::open(&db).unwrap();
        enqueue(store.conn(), "index", 1..=3);
        assert_eq!(
            jobs::claim(store.conn(), "a", &["index"], T0, &p)
                .unwrap()
                .len(),
            3
        );
    } // the process "stops" holding three claims
    let store = Store::open(&db).unwrap();
    let c = store.conn();
    with_effect_table(c);
    let h = handlers(vec![("index", effect_handler())]);
    assert_eq!(jobs::drain(c, "b", &h, T0 + 1, &p).unwrap().claimed, 0);
    let s = jobs::drain(c, "b", &h, T0 + p.lease_ms + 1, &p).unwrap();
    assert_eq!(s.done, 3);
    assert_eq!(count(c), 0);
}

#[test]
fn a_pool_runs_every_job_exactly_once() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("m.db");
    let store = Store::open(&db).unwrap();
    with_effect_table(store.conn());
    enqueue(store.conn(), "index", 0..3000);
    let runs: Arc<Mutex<HashMap<i64, u32>>> = Arc::default();
    let seen = runs.clone();
    let h = handlers(vec![(
        "index",
        Arc::new(move |_: &Connection, jobs: &[Job]| -> Vec<Outcome> {
            let mut m = seen.lock().unwrap();
            for j in jobs {
                *m.entry(j.target_id).or_default() += 1;
            }
            jobs.iter().map(|_| Ok(())).collect()
        }),
    )]);
    let pool = Pool::start(&db, 4, h, Policy::default(), Duration::from_millis(5));
    let t = std::time::Instant::now();
    while count(store.conn()) > 0 {
        assert!(t.elapsed() < Duration::from_secs(60), "pool stalled");
        std::thread::sleep(Duration::from_millis(10));
    }
    let s = pool.stop().unwrap();
    eprintln!("pool: {s:?} in {:?}", t.elapsed());
    let runs = runs.lock().unwrap();
    assert_eq!(runs.len(), 3000);
    assert!(runs.values().all(|&n| n == 1));
    assert_eq!((s.done, s.stale), (3000, 0));
}

// ---- crash mid-job -----------------------------------------------------------------------------

/// Child process for `killed_worker_loses_no_job`: runs jobs; in batch number `RR_JOB_STALL`
/// it writes the effects, drops a marker file and blocks, to be killed mid-job.
#[test]
#[ignore = "child process of killed_worker_loses_no_job"]
fn job_kill_worker() {
    let Ok(dir) = std::env::var("RR_JOB_KILL_DIR") else {
        return;
    };
    let stall: usize = std::env::var("RR_JOB_STALL").unwrap().parse().unwrap();
    let marker = Path::new(&dir).join("in-job");
    let store = Store::open(Path::new(&dir).join("m.db")).unwrap();
    let c = store.conn();
    let effect = effect_handler();
    let batches = std::sync::atomic::AtomicUsize::new(0);
    let h = handlers(vec![(
        "index",
        Arc::new(move |c: &Connection, jobs: &[Job]| -> Vec<Outcome> {
            let out = effect.run(c, jobs);
            if batches.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1 == stall {
                std::fs::write(&marker, b"").unwrap();
                std::thread::sleep(Duration::from_secs(600));
            }
            out
        }),
    )]);
    let p = Policy {
        batch: 4,
        ..policy()
    };
    // each round's worker runs later than the last one's leases, like a restarted worker
    let now: i64 = std::env::var("RR_JOB_NOW").unwrap().parse().unwrap();
    loop {
        jobs::run_once(c, "child", &h, now, &p).unwrap();
    }
}

#[test]
fn killed_worker_loses_no_job() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("m.db");
    {
        let store = Store::open(&db).unwrap();
        with_effect_table(store.conn());
        enqueue(store.conn(), "index", 0..400);
    }
    let exe = std::env::current_exe().unwrap();
    let marker = dir.path().join("in-job");
    let lease = policy().lease_ms;
    for round in 0..5i64 {
        let _ = std::fs::remove_file(&marker);
        let mut child = std::process::Command::new(&exe)
            .args([
                "job_kill_worker",
                "--exact",
                "--ignored",
                "--test-threads=1",
            ])
            .env("RR_JOB_KILL_DIR", dir.path())
            .env("RR_JOB_STALL", (1 + round * 3).to_string())
            .env("RR_JOB_NOW", (T0 + round * 2 * lease).to_string())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let t = std::time::Instant::now();
        while !marker.exists() {
            assert!(
                t.elapsed() < Duration::from_secs(60),
                "worker never reached the stall"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        child.kill().unwrap();
        child.wait().unwrap();
        // killed holding one batch: its effects landed, the jobs are still claimed
        let store = Store::open(&db).unwrap();
        let running: i64 = store
            .conn()
            .query_row(
                "SELECT count(*) FROM job WHERE state = 'running'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(running, 4, "round {round}");
    }
    let store = Store::open(&db).unwrap();
    let c = store.conn();
    let h = handlers(vec![("index", effect_handler())]);
    let s = jobs::drain(c, "parent", &h, T0 + 5 * 2 * lease, &policy()).unwrap();
    let done: i64 = c
        .query_row("SELECT count(*) FROM effect", [], |r| r.get(0))
        .unwrap();
    let reruns: i64 = c
        .query_row("SELECT coalesce(sum(runs - 1), 0) FROM effect", [], |r| {
            r.get(0)
        })
        .unwrap();
    eprintln!(
        "killed 5 workers mid-job; parent finished {} jobs; {reruns} jobs ran twice",
        s.done
    );
    assert_eq!(count(c), 0, "every job finished");
    assert_eq!(done, 400, "every target's effect is there");
    // each killed batch's effects landed but were never recorded, so they ran again
    assert_eq!(reruns, 5 * 4);
}

/// The claim takes exactly the runnable jobs of its kinds, oldest first, whatever else is queued:
/// due pending, backed-off pending, expired and live leases, dead letters, a kind nobody handles,
/// and a job behind an older one on the same target.
#[test]
fn claim_takes_the_right_jobs_in_id_order() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("m.db")).unwrap();
    let c = store.conn();
    let p = policy();
    let add = |kind: &str, target: i64, state: &str, not_before: i64, lease: i64, attempts: i64| {
        c.execute(
            "INSERT INTO job(kind, target_id, state, not_before, lease_until, attempts, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0)",
            rusqlite::params![kind, target, state, not_before, lease, attempts],
        )
        .unwrap();
        c.last_insert_rowid()
    };
    let due = add("index", 1, "pending", 0, 0, 0);
    let _backed_off = add("index", 2, "pending", T0 + 500, 0, 1);
    let expired = add("index", 3, "running", 0, T0 - 1, 1);
    let _live = add("index", 4, "running", 0, T0 + 5_000, 1);
    let _failed = add("index", 5, "failed", 0, 0, 4);
    let _other_kind = add("nohandler", 6, "pending", 0, 0, 0);
    let behind = add("index", 1, "pending", 0, 0, 0); // same target as `due`
    let due2 = add("index", 7, "pending", 0, 0, 0);
    let dead = add("index", 8, "running", 0, T0 - 1, 4); // no attempts left
    let got = jobs::claim(c, "w", &["index"], T0, &p).unwrap();
    let ids: Vec<i64> = got.iter().map(|j| j.id).collect();
    assert_eq!(ids, vec![due, expired, due2]);
    assert_eq!(got[1].attempt, 2);
    assert!(!ids.contains(&behind) && !ids.contains(&dead));
    assert_eq!(state(c, dead).unwrap().0, "failed");
    // A batch limit stops the walk.
    let small = Policy { batch: 1, ..p };
    enqueue(c, "index", 100..110);
    let first = jobs::claim(c, "w2", &["index"], T0 + 1_000_000, &small).unwrap();
    assert_eq!(first.len(), 1);
}
