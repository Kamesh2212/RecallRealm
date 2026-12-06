//! Normalisers: snapshots per format; every span's text equals the original content exactly.

use std::fmt::Write;
use std::path::Path;

use proptest::prelude::*;
use rr_core::normalise::{self, Format, Options, SEPARATOR, Source};
use serde_json::Value;

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/normalise")
            .join(name),
    )
    .unwrap()
}

fn run(format: Format, name: &str, opts: Options) -> Vec<Source> {
    let input = fixture(name);
    assert_eq!(
        normalise::detect(name, &input),
        Some(format),
        "detect {name}"
    );
    let out = normalise::normalise(format, name, &input, opts).unwrap();
    for s in &out {
        check_invariants(s);
    }
    out
}

/// Spans are in order, non-overlapping, on char boundaries and with valid line numbers.
fn check_invariants(s: &Source) {
    let mut prev = 0;
    for sp in &s.spans {
        assert!(prev <= sp.start && sp.start < sp.end && sp.end <= s.text.len());
        assert!(s.text.is_char_boundary(sp.start) && s.text.is_char_boundary(sp.end));
        let nl = |o: usize| {
            s.text.as_bytes()[..o]
                .iter()
                .filter(|&&b| b == b'\n')
                .count()
        };
        let line = |o: usize| nl(o) as u32 + 1;
        assert_eq!(
            (sp.line_start, sp.line_end),
            (line(sp.start), line(sp.end - 1))
        );
        prev = sp.end;
    }
}

fn render(sources: &[Source]) -> String {
    let mut out = String::new();
    for s in sources {
        writeln!(
            out,
            "== {} ({:?}, created_at={:?}, {} bytes)",
            s.identity,
            s.kind,
            s.created_at,
            s.text.len()
        )
        .unwrap();
        for sp in &s.spans {
            let tag = [&sp.role, &sp.speaker, &sp.external_id]
                .iter()
                .filter_map(|x| x.as_deref())
                .collect::<Vec<_>>()
                .join(" ");
            writeln!(
                out,
                "[{}..{} L{}-{} {tag} t={:?}] {:?}",
                sp.start,
                sp.end,
                sp.line_start,
                sp.line_end,
                sp.event_time,
                s.span_text(sp)
            )
            .unwrap();
        }
    }
    out
}

#[test]
fn text_snapshot() {
    let mut all = run(Format::Text, "notes.txt", Options::default());
    all.extend(run(Format::Text, "crlf.txt", Options::default()));
    insta::assert_snapshot!(render(&all));
    // documents keep the file's text unchanged
    assert_eq!(all[0].text.as_bytes(), &fixture("notes.txt")[..]);
}

#[test]
fn markdown_snapshot() {
    let out = run(
        Format::Markdown,
        "readme.md",
        Options {
            keep_raw: true,
            ..Options::default()
        },
    );
    assert_eq!(out[0].raw.as_deref(), Some(&fixture("readme.md")[..]));
    insta::assert_snapshot!(render(&out));
}

#[test]
fn longmemeval_matches_input_exactly() {
    let out = run(Format::LongMemEval, "lme.json", Options::default());
    insta::assert_snapshot!(render(&out));
    let raw: Value = serde_json::from_slice(&fixture("lme.json")).unwrap();
    // first occurrence of each session, non-empty turns, in order
    let mut expected: Vec<(String, Vec<String>)> = Vec::new();
    for e in raw.as_array().unwrap() {
        for (sid, turns) in e["haystack_session_ids"]
            .as_array()
            .unwrap()
            .iter()
            .zip(e["haystack_sessions"].as_array().unwrap())
        {
            let sid = sid.as_str().unwrap().to_owned();
            if expected.iter().any(|(s, _)| *s == sid) {
                continue;
            }
            let texts = turns
                .as_array()
                .unwrap()
                .iter()
                .map(|t| t["content"].as_str().unwrap().to_owned())
                .filter(|t| !t.is_empty())
                .collect();
            expected.push((sid, texts));
        }
    }
    let got: Vec<(String, Vec<String>)> = out
        .iter()
        .map(|s| {
            (
                s.identity.clone(),
                s.spans
                    .iter()
                    .map(|sp| s.span_text(sp).to_owned())
                    .collect(),
            )
        })
        .collect();
    assert_eq!(got, expected);
}

#[test]
fn locomo_matches_input_exactly() {
    let out = run(Format::Locomo, "locomo.json", Options::default());
    insta::assert_snapshot!(render(&out));
    let raw: Value = serde_json::from_slice(&fixture("locomo.json")).unwrap();
    let conv = &raw[0]["conversation"];
    for s in &out {
        let key = s.identity.split_once('/').unwrap().1;
        let want: Vec<&str> = conv[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["text"].as_str().unwrap())
            .collect();
        let got: Vec<&str> = s.spans.iter().map(|sp| s.span_text(sp)).collect();
        assert_eq!(got, want);
    }
    assert_eq!(
        out.iter().map(|s| s.identity.as_str()).collect::<Vec<_>>(),
        ["conv-1/session_1", "conv-1/session_2", "conv-1/session_10"]
    );
}

#[test]
fn claude_code_snapshot_and_tool_io() {
    let plain = run(Format::ClaudeCode, "claude.jsonl", Options::default());
    let tools = run(
        Format::ClaudeCode,
        "claude.jsonl",
        Options {
            include_tool_io: true,
            ..Options::default()
        },
    );
    insta::assert_snapshot!(render(&[plain[0].clone(), tools[0].clone()]));
    assert!(
        !plain[0].text.contains("private reasoning")
            && !plain[0].text.contains("subagent")
            && !plain[0].text.contains("<meta>")
    );
}

#[test]
fn growing_transcript_is_an_append() {
    let input = String::from_utf8(fixture("claude.jsonl")).unwrap();
    let full = &normalise::normalise(
        Format::ClaudeCode,
        "t",
        input.as_bytes(),
        Options::default(),
    )
    .unwrap()[0];
    let mut prev = String::new();
    // every cut, including mid-line (a transcript being written)
    for cut in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
        let part = &normalise::normalise(
            Format::ClaudeCode,
            "t",
            &input.as_bytes()[..cut],
            Options::default(),
        )
        .unwrap()[0];
        assert!(full.text.starts_with(&part.text), "cut {cut}");
        assert!(part.text.starts_with(&prev), "cut {cut} shrank");
        assert_eq!(part.spans[..], full.spans[..part.spans.len()]);
        prev = part.text.clone();
    }
}

#[test]
fn bad_input_is_a_format_error() {
    for (f, bad) in [
        (Format::LongMemEval, "[{}]"),
        (Format::Locomo, "[1]"),
        (Format::ClaudeCode, "{oops\n{}\n"),
        (Format::Text, "\u{0}\u{ff}"),
    ] {
        let bytes: Vec<u8> = if f == Format::Text {
            vec![0xff, 0xfe]
        } else {
            bad.as_bytes().to_vec()
        };
        assert!(
            matches!(
                normalise::normalise(f, "x", &bytes, Options::default()),
                Err(rr_core::Error::Format { .. })
            ),
            "{f:?}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Every non-blank line of a document lies inside exactly one span.
    #[test]
    fn documents_cover_every_non_blank_line(lines in prop::collection::vec(prop_oneof!["[ \t]{0,3}", "\\PC{1,40}", Just("```".to_owned()), Just("# h".to_owned())], 0..60), md in any::<bool>()) {
        let text = lines.join("\n");
        let f = if md { Format::Markdown } else { Format::Text };
        let s = &normalise::normalise(f, "doc", text.as_bytes(), Options::default()).unwrap()[0];
        check_invariants(s);
        prop_assert_eq!(&s.text, &text);
        let mut off = 0;
        for line in text.split('\n') {
            if !line.trim().is_empty() {
                let n = s.spans.iter().filter(|sp| sp.start <= off && off + line.len() <= sp.end).count();
                prop_assert_eq!(n, 1, "line {:?}", line);
            }
            off += line.len() + 1;
        }
    }

    /// Conversation spans are the messages exactly, joined by the separator.
    #[test]
    fn conversation_round_trip(turns in prop::collection::vec("\\PC{0,60}", 0..20)) {
        let entry = serde_json::json!([{
            "haystack_session_ids": ["s"], "haystack_dates": ["2023/05/30 (Tue) 23:40"],
            "haystack_sessions": [turns.iter().map(|t| serde_json::json!({"role": "user", "content": t})).collect::<Vec<_>>()],
        }]);
        let s = &normalise::normalise(Format::LongMemEval, "x", entry.to_string().as_bytes(), Options::default()).unwrap()[0];
        let kept: Vec<&str> = turns.iter().map(String::as_str).filter(|t| !t.is_empty()).collect();
        prop_assert_eq!(s.spans.iter().map(|sp| s.span_text(sp)).collect::<Vec<_>>(), kept.clone());
        prop_assert_eq!(&s.text, &kept.join(SEPARATOR));
    }
}

/// The real benchmark files, when present (`RR_LME`, `RR_LOCOMO`): every turn comes back exactly.
#[test]
#[ignore = "needs the benchmark data; set RR_LME / RR_LOCOMO"]
fn real_datasets_round_trip() {
    for (var, format, field) in [
        ("RR_LME", Format::LongMemEval, "content"),
        ("RR_LOCOMO", Format::Locomo, "text"),
    ] {
        let Ok(path) = std::env::var(var) else {
            continue;
        };
        let bytes = std::fs::read(&path).unwrap();
        let t = std::time::Instant::now();
        let out = normalise::normalise(format, &path, &bytes, Options::default()).unwrap();
        let took = t.elapsed();
        let spans: usize = out.iter().map(|s| s.spans.len()).sum();
        for s in &out {
            check_invariants(s);
        }
        // independent count of non-empty turns over unique sessions
        let raw: Value = serde_json::from_slice(&bytes).unwrap();
        let mut seen = std::collections::HashSet::new();
        let mut turns = 0;
        for e in raw.as_array().unwrap() {
            let sessions: Vec<&Value> = if format == Format::LongMemEval {
                e["haystack_session_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .zip(e["haystack_sessions"].as_array().unwrap())
                    .filter(|(id, _)| seen.insert(id.as_str().unwrap().to_owned()))
                    .map(|(_, s)| s)
                    .collect()
            } else {
                e["conversation"]
                    .as_object()
                    .unwrap()
                    .iter()
                    .filter(|(k, v)| k.starts_with("session_") && v.is_array())
                    .map(|(_, v)| v)
                    .collect()
            };
            turns += sessions
                .iter()
                .flat_map(|s| s.as_array().unwrap())
                .filter(|t| !t[field].as_str().unwrap().is_empty())
                .count();
        }
        eprintln!(
            "{var}: {} sources, {spans} spans, {:.1} MB in {took:?}",
            out.len(),
            bytes.len() as f64 / 1e6
        );
        assert_eq!(spans, turns);
    }
}
