//! Chunker: same boundaries as the reference recipe, size limits, overlap and headers.

use proptest::prelude::*;
use rr_core::chunk::{Chars, Chunker, header};
use rr_core::normalise::{self, Format, Options, SEPARATOR, Span};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// The LCG of tests/fixtures/chunk/make_golden.py.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as usize
    }
}

fn case(seed: u64) -> (usize, Vec<String>) {
    let alphabet: Vec<char> = "abcdefghij klmnop\nqrstuvwxyz éüß—中文🎉".chars().collect();
    let lengths = [1, 5, 20, 80, 200, 500, 900, 1500, 3000];
    let maxes = [1, 7, 50, 200, 800, 1200];
    let mut r = Lcg(seed);
    let max = maxes[r.next(maxes.len())];
    let parts = (0..r.next(31))
        .map(|_| {
            let cap = lengths[r.next(lengths.len())];
            let n = 1 + r.next(cap);
            (0..n).map(|_| alphabet[r.next(alphabet.len())]).collect()
        })
        .collect();
    (max, parts)
}

/// Parts as a normalised source: joined by the separator, one span each.
fn source(parts: &[String]) -> (String, Vec<Span>) {
    let text = parts.join(SEPARATOR);
    let mut spans = Vec::new();
    let mut at = 0;
    for p in parts {
        spans.push(Span {
            start: at,
            end: at + p.len(),
            role: None,
            speaker: None,
            event_time: None,
            external_id: None,
            line_start: 0,
            line_end: 0,
        });
        at += p.len() + SEPARATOR.len();
    }
    (text, spans)
}

fn chunker(max: usize, overlap: usize) -> Chunker {
    Chunker {
        max,
        overlap,
        measure: Chars,
    }
}

#[test]
fn same_boundaries_as_the_reference_recipe() {
    let golden: Value = serde_json::from_str(include_str!("fixtures/chunk/golden.json")).unwrap();
    let cases = golden.as_array().unwrap();
    assert_eq!(cases.len(), 500);
    for c in cases {
        let (max, parts) = case(c["seed"].as_u64().unwrap());
        assert_eq!(
            max as u64,
            c["max_chars"].as_u64().unwrap(),
            "generator drifted"
        );
        let (text, spans) = source(&parts);
        let chunks = chunker(max, 0).chunk(&text, &spans);
        let texts: Vec<String> = chunks.iter().map(|ch| ch.embed_text(&text, "")).collect();
        assert_eq!(
            texts.len() as u64,
            c["n"].as_u64().unwrap(),
            "seed {}",
            c["seed"]
        );
        let digest = Sha256::digest(texts.join("\0").as_bytes());
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, c["sha256"].as_str().unwrap(), "seed {}", c["seed"]);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn chunks_tile_the_spans_within_the_limit(parts in prop::collection::vec(r"\PC{1,300}", 0..25), max in 1usize..400) {
        let (text, spans) = source(&parts);
        let chunks = chunker(max, 0).chunk(&text, &spans);
        // pieces in order, no gaps or repeats, covering every span exactly
        let pieces: Vec<_> = chunks.iter().flat_map(|c| c.pieces.clone()).collect();
        let mut rebuilt: Vec<String> = vec![String::new(); spans.len()];
        let mut prev_end = 0;
        for c in &chunks {
            prop_assert!(c.size <= max, "size {} > {}", c.size, max);
            prop_assert_eq!(c.size, c.embed_text(&text, "").chars().count());
            for p in &c.pieces {
                prop_assert!(p.start >= prev_end);
                prev_end = p.end;
                let si = spans.iter().position(|s| s.start <= p.start && p.end <= s.end).unwrap();
                prop_assert!(c.spans.contains(&si));
                rebuilt[si].push_str(&text[p.clone()]);
            }
        }
        prop_assert_eq!(rebuilt, parts);
        prop_assert_eq!(pieces.is_empty(), spans.is_empty());
    }

    #[test]
    fn overlap_repeats_trailing_pieces_and_respects_the_limit(parts in prop::collection::vec("[a-z ]{1,60}", 1..30), max in 20usize..200, overlap in 0usize..4) {
        let (text, spans) = source(&parts);
        let plain = chunker(max, 0).chunk(&text, &spans);
        let over = chunker(max, overlap).chunk(&text, &spans);
        prop_assert!(over.len() >= plain.len());
        for w in over.windows(2) {
            prop_assert!(w[1].size <= max);
            // every chunk starts with a suffix of the previous one's pieces (or right after it)
            let prev = &w[0].pieces;
            let shared = w[1].pieces.iter().take_while(|p| prev.contains(p)).count();
            prop_assert!(shared <= overlap);
            prop_assert_eq!(&w[1].pieces[..shared], &prev[prev.len() - shared..]);
            // progress: each chunk adds at least one new piece
            prop_assert!(w[1].pieces.len() > shared);
        }
        let last = |cs: &[rr_core::chunk::Chunk]| cs.last().map(|c| c.range().end);
        prop_assert_eq!(last(&over), last(&plain));
    }
}

#[test]
fn header_names_date_and_speakers() {
    let loc = r#"[{"sample_id": "c", "conversation": {"speaker_a": "Ann", "speaker_b": "Bo",
        "session_1_date_time": "1:56 pm on 8 May, 2023",
        "session_1": [{"speaker": "Ann", "dia_id": "D1:1", "text": "hi"},
                      {"speaker": "Bo", "dia_id": "D1:2", "text": "hello"},
                      {"speaker": "Ann", "dia_id": "D1:3", "text": "bye"}]}}]"#;
    let s =
        &normalise::normalise(Format::Locomo, "x", loc.as_bytes(), Options::default()).unwrap()[0];
    let h = header(s.created_at, &s.spans);
    assert_eq!(h, "Date: 2023/05/08 (Mon) 13:56\nSpeakers: Ann, Bo\n");
    let ch = &chunker(800, 0).chunk(&s.text, &s.spans)[0];
    assert_eq!(
        ch.embed_text(&s.text, &h),
        "Date: 2023/05/08 (Mon) 13:56\nSpeakers: Ann, Bo\nhi\nhello\nbye"
    );
    assert_eq!(ch.range(), 0..s.text.len());
    assert_eq!(header(None, &[]), "");
}

#[test]
fn describe_records_the_settings() {
    assert_eq!(chunker(800, 1).describe(), "v1:chars:max=800:overlap=1");
}
