//! Gate timing for #29 B2: build `keyword.rrk` from a COPY of a store's memory.db, then time
//! the posting reads and accumulation of the first N queries (p50/p95 per query, ms).
//! usage: postings_probe <memory.db> <queries.jsonl> [n]
use std::collections::HashMap;
use std::time::Instant;

use rr_core::keyword::{is_stop, tokens};
use rr_core::postings::{Reader, build};
use rusqlite::Connection;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let db = std::path::PathBuf::from(&a[1]);
    let n: usize = a.get(3).map_or(1000, |s| s.parse().unwrap());
    let conn = Connection::open(&db).unwrap();
    let path = db.with_file_name("keyword.rrk");
    let t = Instant::now();
    let meta = build(&conn, &path, 0).unwrap();
    println!(
        "build {:?}: {meta:?}, {} MB",
        t.elapsed(),
        std::fs::metadata(&path).unwrap().len() >> 20
    );
    let t = Instant::now();
    let r = Reader::open(&path).unwrap();
    println!("open {:?}", t.elapsed());
    // namespace + length of every chunk, as the DocTable holds them
    let mut ns: Vec<u32> = Vec::new();
    let mut ids: HashMap<String, u32> = HashMap::new();
    let mut st = conn.prepare("SELECT rowid, namespace FROM kw_doc").unwrap();
    let mut rows = st.query([]).unwrap();
    while let Some(row) = rows.next().unwrap() {
        let rid = row.get::<_, i64>(0).unwrap() as usize;
        let name: String = row.get(1).unwrap();
        let next = ids.len() as u32 + 1;
        let id = *ids.entry(name).or_insert(next);
        if rid >= ns.len() {
            ns.resize(rid + 1, 0);
        }
        ns[rid] = id;
    }
    let qs: Vec<(String, String)> = std::fs::read_to_string(&a[2])
        .unwrap()
        .lines()
        .take(n)
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            (
                v["namespace"].as_str().unwrap().to_owned(),
                v["text"].as_str().unwrap().to_owned(),
            )
        })
        .collect();
    let mut acc = vec![0f64; ns.len()];
    for pass in 0..2 {
        let mut ms = Vec::new();
        let mut occ = 0usize;
        for (nsname, q) in &qs {
            let id = ids[nsname];
            let t = Instant::now();
            let mut terms: Vec<String> = tokens(q).into_iter().filter(|t| !is_stop(t)).collect();
            terms.sort();
            terms.dedup();
            let mut buf = Vec::new();
            let mut touched = Vec::new();
            for term in &terms {
                buf.clear();
                r.get(term, nsname, &mut buf).unwrap();
                let mut df = 0;
                for &(d, tf) in &buf {
                    if ns[d as usize] == id {
                        df += 1;
                        if acc[d as usize] == 0.0 {
                            touched.push(d);
                        }
                        acc[d as usize] += f64::from(tf) / (1.0 + df as f64);
                    }
                }
                occ += buf.len();
            }
            for d in touched {
                acc[d as usize] = 0.0;
            }
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "pass {pass}: p50 {:.2} ms  p95 {:.2} ms  max {:.2}  avg postings/query {}",
            ms[ms.len() / 2],
            ms[ms.len() * 95 / 100],
            ms[ms.len() - 1],
            occ / qs.len()
        );
    }
}
