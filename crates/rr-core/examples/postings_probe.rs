//! Timing probe for #29 B2 on a COPY of a store: build `keyword.rrk` from `<dir>/memory.db` if
//! there is none, then time a purge (the rewrite a delete does) and the reads of the first N
//! queries of `queries.jsonl`. usage: postings_probe <dir> [queries.jsonl n]
use std::time::Instant;

use rr_core::postings;
use rusqlite::Connection;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&a[1]);
    let conn = Connection::open(dir.join("memory.db")).unwrap();
    if !postings::path(&dir).exists() {
        let t = Instant::now();
        let m = postings::rebuild(&conn, &dir).unwrap();
        println!("build {:?}: {m:?}", t.elapsed());
    }
    println!(
        "size {} MB",
        std::fs::metadata(postings::path(&dir)).unwrap().len() >> 20
    );
    let t = Instant::now();
    postings::purge(&conn, &dir).unwrap();
    println!("purge {:?}", t.elapsed());
}
