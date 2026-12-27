//! Timing probe for #29 B2 on a COPY of a store that has `keyword.rrk`: for the first N queries
//! of one namespace, the time of reading+decoding postings, accumulating scores and `top_k`.
//! usage: postings_probe <store dir> <queries.jsonl> <namespace> [n]
use std::collections::HashMap;
use std::time::Instant;

use rr_core::keyword::{is_stop, tokens};
use rr_core::postings::{Reader, path};
use rusqlite::Connection;

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p) as usize]
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&a[1]);
    let want = &a[3];
    let n: usize = a.get(4).map_or(1000, |s| s.parse().unwrap());
    let conn = Connection::open(dir.join("memory.db")).unwrap();
    let r = Reader::open(&path(&dir)).unwrap();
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
    let qs: Vec<String> = std::fs::read_to_string(&a[2])
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .filter(|v| v["namespace"] == want.as_str())
        .take(n)
        .map(|v| v["text"].as_str().unwrap().to_owned())
        .collect();
    let id = ids[want.as_str()];
    let mut acc = vec![0f64; ns.len()];
    for pass in 0..2 {
        let (mut get, mut accu, mut top, mut tot, mut posts) =
            (vec![], vec![], vec![], vec![], vec![]);
        for q in &qs {
            let t0 = Instant::now();
            let mut terms: Vec<String> = tokens(q).into_iter().filter(|t| !is_stop(t)).collect();
            terms.sort();
            terms.dedup();
            let (mut tg, mut ta) = (0.0, 0.0);
            let mut touched = Vec::new();
            let mut np = 0;
            let mut buf = Vec::new();
            for term in &terms {
                buf.clear();
                let t = Instant::now();
                r.get(term, want, &mut buf).unwrap();
                tg += t.elapsed().as_secs_f64();
                let t = Instant::now();
                np += buf.len();
                let mut df = 0u32;
                for &(d, _) in &buf {
                    if ns[d as usize] == id {
                        df += 1;
                    }
                }
                let w = (1000000.0 / (f64::from(df) + 0.5)).ln();
                for &(d, tf) in &buf {
                    if ns[d as usize] == id {
                        if acc[d as usize] == 0.0 {
                            touched.push(d);
                        }
                        acc[d as usize] += w * f64::from(tf) * 2.2 / (f64::from(tf) + 1.2);
                    }
                }
                ta += t.elapsed().as_secs_f64();
            }
            let t = Instant::now();
            let mut scores: Vec<(i64, f64)> = touched
                .iter()
                .map(|&d| (d, std::mem::take(&mut acc[d as usize])))
                .collect();
            scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
            scores.truncate(400);
            let tt = t.elapsed().as_secs_f64();
            get.push(tg * 1e3);
            accu.push(ta * 1e3);
            top.push(tt * 1e3);
            tot.push(t0.elapsed().as_secs_f64() * 1e3);
            posts.push(np as f64);
        }
        println!(
            "pass {pass} {want}: n={} postings p50 {:.0} p95 {:.0}",
            qs.len(),
            pct(&mut posts.clone(), 0.5),
            pct(&mut posts, 0.95)
        );
        for (name, mut v) in [
            ("read+decode", get),
            ("accumulate", accu),
            ("top_k(sort)", top),
            ("total", tot),
        ] {
            println!(
                "  {name:12} p50 {:.2} p95 {:.2} max {:.2} ms",
                pct(&mut v, 0.5),
                pct(&mut v, 0.95),
                pct(&mut v, 1.0)
            );
        }
    }
}
