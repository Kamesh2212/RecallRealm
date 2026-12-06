//! Text codec: lossless round trip, block limits, range reads, corruption detection.

use proptest::prelude::*;
use rr_core::Error;
use rr_core::codec::{self, Dictionary, MAX_BLOCK, MIN_BLOCK};
use rr_core::store::{Store, text};
use rusqlite::params;

/// Arbitrary UTF-8 of up to ~150 KB: lines of any characters, sometimes without line breaks.
fn big_text() -> impl Strategy<Value = String> {
    (prop::collection::vec("\\PC{0,80}", 0..2000), any::<bool>())
        .prop_map(|(lines, nl)| lines.join(if nl { "\n" } else { "" }))
}

fn char_boundaries(s: &str) -> Vec<usize> {
    let mut v: Vec<usize> = s.char_indices().map(|(i, _)| i).collect();
    v.push(s.len());
    v
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn arbitrary_utf8_round_trips_exactly(text in big_text(), a in any::<prop::sample::Index>(), b in any::<prop::sample::Index>()) {
        let blocks = codec::encode(&text, &Dictionary::None).unwrap();
        for (i, blk) in blocks.iter().enumerate() {
            let len = blk.byte_end - blk.byte_start;
            prop_assert!(len <= MAX_BLOCK);
            prop_assert!(len >= MIN_BLOCK - 3 || i + 1 == blocks.len(), "block {i} is {len} bytes");
        }
        prop_assert_eq!(codec::decode_all(&blocks, &Dictionary::None, &codec::sha256(&text)).unwrap(), text.clone());

        let cuts = char_boundaries(&text);
        let (s, e) = (cuts[a.index(cuts.len())], cuts[b.index(cuts.len())]);
        let (s, e) = (s.min(e), s.max(e));
        prop_assume!(s < e);
        let overlapping: Vec<_> = blocks.iter().filter(|b| b.byte_end > s && b.byte_start < e).cloned().collect();
        prop_assert_eq!(codec::read_range(&overlapping, &Dictionary::None, s, e).unwrap(), &text[s..e]);
    }
}

#[test]
fn ranges_inside_a_character_are_refused() {
    let text = "é".repeat(10);
    let blocks = codec::encode(&text, &Dictionary::None).unwrap();
    assert!(matches!(
        codec::read_range(&blocks, &Dictionary::None, 1, 4),
        Err(Error::InvalidSpan { .. })
    ));
}

#[test]
fn corruption_is_detected() {
    let text = "a fairly repetitive line of text\n".repeat(2000);
    let mut blocks = codec::encode(&text, &Dictionary::None).unwrap();
    assert!(blocks.len() > 3);
    let sha = codec::sha256(&text);
    blocks[1].checksum[0] ^= 1;
    assert!(matches!(
        codec::decode_all(&blocks, &Dictionary::None, &sha),
        Err(Error::Corrupt(_))
    ));
    blocks[1].checksum[0] ^= 1;
    let n = blocks[2].zstd.len();
    blocks[2].zstd[n / 2] ^= 0xff;
    assert!(matches!(
        codec::decode_all(&blocks, &Dictionary::None, &sha),
        Err(Error::Corrupt(_))
    ));
    // a range that avoids the damaged block still reads
    let first = &blocks[..1];
    assert_eq!(
        codec::read_range(first, &Dictionary::None, 0, 10).unwrap(),
        &text[..10]
    );
}

#[test]
fn dictionary_round_trips() {
    let samples: Vec<String> = (0..200)
        .map(|i| format!("user said: the meeting {i} moved to Tuesday\n"))
        .collect();
    let dict = zstd::dict::from_samples(&samples, 4096).unwrap();
    let dict = Dictionary::Raw(dict);
    let text = "user said: the meeting 7 moved to Tuesday\n".repeat(400);
    let blocks = codec::encode(&text, &dict).unwrap();
    assert_eq!(
        codec::decode_all(&blocks, &dict, &codec::sha256(&text)).unwrap(),
        text
    );
}

#[test]
fn store_reads_ranges_and_whole_text() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("memory.db")).unwrap();
    let c = store.conn();
    let text: String = (0..3000)
        .map(|i| format!("turn {i}: ünïcödé and plain text\n"))
        .collect();
    c.execute(
        "INSERT INTO source(namespace, identity, kind, sha256, length, recorded_at)
         VALUES ('personal', 's', 'conversation', ?1, ?2, 0)",
        params![&codec::sha256(&text)[..], text.len() as i64],
    )
    .unwrap();
    let id = c.last_insert_rowid();
    text::put_text(c, id, &text, &Dictionary::None).unwrap();
    assert_eq!(text::read_all(c, id, &Dictionary::None).unwrap(), text);
    let s = text.find("turn 1500:").unwrap();
    let e = s + "turn 1500: ünïcödé".len();
    assert_eq!(
        text::read_range(c, id, s, e, &Dictionary::None).unwrap(),
        "turn 1500: ünïcödé"
    );
    assert_eq!(text::read_raw(c, id).unwrap(), None);
    text::put_raw(c, id, b"{\"raw\": \"file\"}").unwrap();
    assert_eq!(
        text::read_raw(c, id).unwrap().as_deref(),
        Some(&b"{\"raw\": \"file\"}"[..])
    );
    assert!(store.doctor().unwrap().is_ok());
}
