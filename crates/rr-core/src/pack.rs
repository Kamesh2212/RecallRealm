//! Packing (design §8.2 step 6): pick chunks with MMR until the token budget is full and merge
//! adjacent spans of one source into one passage. Pure: no store, no model.

use std::collections::{HashMap, HashSet};

/// Estimated tokens of `text`: `ceil(chars / 4)`, chars being Unicode scalar values.
pub fn estimate_tokens(text: &str) -> usize {
    tokens_of(text.chars().count())
}

fn tokens_of(chars: usize) -> usize {
    chars.div_ceil(4)
}

/// The lowercased alphanumeric words of `text`.
fn words(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

fn similarity(a: (&str, &HashSet<String>), b: (&str, &HashSet<String>)) -> f32 {
    if a.0 == b.0 {
        return 1.0;
    }
    let common = a.1.intersection(b.1).count();
    let union = a.1.len() + b.1.len() - common;
    if union == 0 {
        return 0.0;
    }
    common as f32 / union as f32
}

/// Jaccard similarity of the two texts' word sets; identical texts score 1.
pub fn jaccard(a: &str, b: &str) -> f32 {
    similarity((a, &words(a)), (b, &words(b)))
}

/// A chunk that may be packed.
#[derive(Debug, Clone)]
pub struct Cand {
    /// The chunk's rowid.
    pub rowid: i64,
    /// Which source (one version of it) the chunk is from; only chunks of one source merge.
    pub source_ix: i64,
    /// `seq` of the chunk's first span.
    pub span_first_seq: i64,
    /// `seq` of the chunk's last span.
    pub span_last_seq: i64,
    /// Byte offset of the chunk in its source.
    pub start: usize,
    /// End byte offset (exclusive).
    pub end: usize,
    /// `source[start..end]`.
    pub text: String,
    /// Relevance; higher is better, never negative.
    pub rel: f32,
}

/// One passage of the packed result: a chunk, or merged chunks of one source.
#[derive(Debug, Clone, PartialEq)]
pub struct Selected {
    /// Indices into the candidates, in the order they were selected.
    pub members: Vec<usize>,
    /// Start byte offset of the passage.
    pub start: usize,
    /// End byte offset (exclusive).
    pub end: usize,
    /// Estimated tokens; at least those of the real text (gaps are counted in bytes).
    pub tokens: usize,
}

/// The passages `members` (in selection order) form, ordered by their first selected member.
/// With `merge`, chunks of one source whose spans overlap or are adjacent become one passage.
pub fn group(cands: &[Cand], members: &[usize], merge: bool) -> Vec<Selected> {
    // (selection position, candidate), in text order within each source.
    let mut by_pos: Vec<(usize, usize)> = members.iter().copied().enumerate().collect();
    by_pos.sort_by_key(|&(_, c)| (cands[c].source_ix, cands[c].start, cands[c].end));

    let mut groups: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut last: Option<(i64, i64)> = None; // (source, highest span seq) of the open group
    for (pos, c) in by_pos {
        let cand = &cands[c];
        match (&mut last, groups.last_mut()) {
            (Some((source, seq)), Some(group))
                if merge && *source == cand.source_ix && cand.span_first_seq <= *seq + 1 =>
            {
                group.push((pos, c));
                *seq = (*seq).max(cand.span_last_seq);
            }
            _ => {
                groups.push(vec![(pos, c)]);
                last = Some((cand.source_ix, cand.span_last_seq));
            }
        }
    }
    groups.sort_by_key(|g| g.iter().map(|&(pos, _)| pos).min());
    groups
        .into_iter()
        .map(|mut g| {
            let (mut start, mut end, mut chars) = (usize::MAX, 0, 0);
            for &(_, c) in &g {
                let cand = &cands[c];
                if start == usize::MAX {
                    (start, end) = (cand.start, cand.end);
                    chars = cand.text.chars().count();
                } else if cand.end > end {
                    chars += match cand.text.get(end.saturating_sub(cand.start)..) {
                        // The gap's bytes are never fewer than its chars.
                        _ if cand.start >= end => cand.start - end + cand.text.chars().count(),
                        Some(rest) => rest.chars().count(),
                        None => cand.text.chars().count(),
                    };
                    end = cand.end;
                }
            }
            g.sort_unstable();
            Selected {
                members: g.into_iter().map(|(_, c)| c).collect(),
                start,
                end,
                tokens: tokens_of(chars),
            }
        })
        .collect()
}

/// Fills `budget` tokens by maximal marginal relevance: each step takes the candidate with the
/// highest `λ·rel' − (1−λ)·max_sim` among those that still fit (a chunk is never cut). `rel'`
/// is `rel` min-max scaled over the candidates: RRF scores are too close together to weigh
/// against similarity as they are.
/// While `λ < 1`, a candidate identical in words to a selected one (similarity 1) is dropped.
pub fn select(cands: &[Cand], budget: usize, lambda: f32, merge: bool) -> Vec<Selected> {
    let lambda = lambda.clamp(0.0, 1.0);
    let rel_max = cands
        .iter()
        .map(|c| c.rel)
        .fold(f32::NEG_INFINITY, f32::max);
    let rel_min = cands.iter().map(|c| c.rel).fold(f32::INFINITY, f32::min);
    let scaled = |rel: f32| {
        if rel_max > rel_min {
            (rel - rel_min) / (rel_max - rel_min)
        } else {
            1.0
        }
    };
    let sets: Vec<HashSet<String>> = cands.iter().map(|c| words(&c.text)).collect();
    let mut max_sim = vec![0.0f32; cands.len()];
    let mut open = vec![true; cands.len()];
    let mut members: Vec<usize> = Vec::new();
    // Selected candidates and the tokens of their passages, per source.
    let mut sources: HashMap<i64, (Vec<usize>, usize)> = HashMap::new();
    let mut total = 0usize;

    loop {
        let mut best: Option<(usize, f32, usize, usize)> = None; // (cand, mmr, total, source tokens)
        for (i, cand) in cands.iter().enumerate() {
            if !open[i] {
                continue;
            }
            let mmr = lambda * scaled(cand.rel) - (1.0 - lambda) * max_sim[i];
            if best.is_some_and(|(_, b, ..)| mmr <= b) {
                continue;
            }
            let (mut same, before) = sources.get(&cand.source_ix).cloned().unwrap_or_default();
            same.push(i);
            let after: usize = group(cands, &same, merge).iter().map(|p| p.tokens).sum();
            let new_total = total - before + after;
            if new_total <= budget {
                best = Some((i, mmr, new_total, after));
            }
        }
        let Some((i, _, new_total, after)) = best else {
            break;
        };
        open[i] = false;
        total = new_total;
        members.push(i);
        let entry = sources.entry(cands[i].source_ix).or_default();
        entry.0.push(i);
        entry.1 = after;
        for j in 0..cands.len() {
            if !open[j] {
                continue;
            }
            let sim = similarity((&cands[i].text, &sets[i]), (&cands[j].text, &sets[j]));
            max_sim[j] = max_sim[j].max(sim);
            if lambda < 1.0 && max_sim[j] >= 1.0 {
                open[j] = false;
            }
        }
    }
    group(cands, &members, merge)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Chunk `seq` of `source`: spans `seq`, at byte `start`.
    fn cand(source: i64, seq: i64, start: usize, text: &str, rel: f32) -> Cand {
        Cand {
            rowid: source * 1000 + seq,
            source_ix: source,
            span_first_seq: seq,
            span_last_seq: seq,
            start,
            end: start + text.len(),
            text: text.into(),
            rel,
        }
    }

    fn total(s: &[Selected]) -> usize {
        s.iter().map(|p| p.tokens).sum()
    }

    fn order(s: &[Selected]) -> Vec<usize> {
        s.iter().flat_map(|p| p.members.clone()).collect()
    }

    #[test]
    fn estimate_tokens_counts_chars_not_bytes() {
        assert_eq!(estimate_tokens(""), 0);
        assert_eq!(estimate_tokens("a"), 1);
        assert_eq!(estimate_tokens("éééé"), 1);
        assert_eq!(estimate_tokens("ééééé"), 2);
    }

    /// rrbench's `test_estimate_tokens_matches_rust` reads the same file.
    #[test]
    fn estimate_tokens_matches_rrbench() {
        let fixture = include_str!("../../../bench/tests/fixtures/estimate_tokens.json");
        let cases: Vec<(String, usize)> = serde_json::from_str(fixture).unwrap();
        assert!(cases.len() > 5);
        for (text, tokens) in cases {
            assert_eq!(estimate_tokens(&text), tokens, "{text:?}");
        }
    }

    #[test]
    fn jaccard_of_word_sets() {
        assert_eq!(jaccard("The cat.", "the CAT"), 1.0);
        assert_eq!(jaccard("a b", "b c"), 1.0 / 3.0);
        assert_eq!(jaccard("...", "!!!"), 0.0);
        assert_eq!(jaccard("...", "..."), 1.0);
    }

    #[test]
    fn select_never_exceeds_budget() {
        let mut state = 7u64;
        let mut rnd = move |n: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) % n
        };
        for _ in 0..200 {
            let mut cands = Vec::new();
            for source in 0..1 + rnd(4) as i64 {
                let mut at = 0;
                for seq in 0..1 + rnd(8) as i64 {
                    let text = "é word ".repeat(1 + rnd(12) as usize) + &seq.to_string();
                    let c = cand(source, seq, at, &text, rnd(100) as f32 / 100.0);
                    at = c.end + rnd(4) as usize;
                    if rnd(3) > 0 {
                        cands.push(c);
                    }
                }
            }
            let budget = rnd(150) as usize;
            for merge in [true, false] {
                let out = select(&cands, budget, rnd(11) as f32 / 10.0, merge);
                assert!(total(&out) <= budget, "{} > {budget}", total(&out));
                // Nothing that still fits on its own is left behind when nothing was taken.
                if out.is_empty() {
                    assert!(cands.iter().all(|c| estimate_tokens(&c.text) > budget));
                }
            }
        }
    }

    #[test]
    fn select_lambda_one_is_relevance_order() {
        let cands = [
            cand(1, 0, 0, "same words here", 0.2),
            cand(2, 0, 0, "same words here", 0.9),
            cand(3, 0, 0, "other", 0.5),
        ];
        assert_eq!(order(&select(&cands, 100, 1.0, true)), [1, 2, 0]);
    }

    #[test]
    fn select_skips_near_duplicate() {
        let cands = [
            cand(1, 0, 0, "I moved to Lisbon.", 0.9),
            cand(2, 0, 0, "i moved to lisbon", 0.8),
            cand(3, 0, 0, "the garden has basil", 0.1),
        ];
        assert_eq!(order(&select(&cands, 100, 0.7, true)), [0, 2]);
    }

    #[test]
    fn select_mmr_prefers_the_novel_chunk() {
        let cands = [
            cand(1, 0, 0, "red boat painted today", 1.0),
            cand(2, 0, 0, "red boat painted yesterday", 0.95),
            cand(3, 0, 0, "budget meeting thursday", 0.8),
            cand(4, 0, 0, "unrelated filler", 0.0),
        ];
        assert_eq!(order(&select(&cands, 100, 0.7, true)), [0, 2, 1, 3]);
    }

    #[test]
    fn select_keeps_a_higher_rank_over_a_far_lower_novel_chunk() {
        // RRF-sized scores: ranks 0, 1, 10 and 40 with k = 60.
        let cands = [
            cand(1, 0, 0, "flight to Oslo booked", 1.0 / 60.0),
            cand(2, 0, 0, "hotel in Oslo booked", 1.0 / 61.0),
            cand(3, 0, 0, "basil needs more water", 1.0 / 70.0),
            cand(4, 0, 0, "the cat sleeps", 1.0 / 100.0),
        ];
        assert_eq!(order(&select(&cands, 100, 0.7, true)), [0, 1, 2, 3]);
    }

    #[test]
    fn select_merges_adjacent_and_overlapping_spans() {
        // Text "hello world\nsecond turn": adjacent spans, then an overlapping chunk.
        let cands = [
            cand(1, 1, 12, "second turn", 0.9),
            cand(1, 0, 0, "hello world", 0.8),
            cand(1, 1, 19, "turn", 0.7),
            cand(1, 3, 40, "far away", 0.6),
            cand(2, 2, 24, "other source", 0.5),
        ];
        let out = select(&cands, 100, 1.0, true);
        assert_eq!(out.len(), 3);
        assert_eq!((out[0].start, out[0].end), (0, 23));
        assert_eq!(out[0].members, [0, 1, 2]);
        assert_eq!(out[0].tokens, 6); // 23 chars
        assert_eq!(out[1].members, [3]);
        assert_eq!(out[2].members, [4]);
    }

    #[test]
    fn select_merge_off_keeps_separate() {
        let cands = [
            cand(1, 0, 0, "hello world", 0.9),
            cand(1, 1, 12, "second turn", 0.8),
        ];
        let out = select(&cands, 100, 1.0, false);
        assert_eq!(out.len(), 2);
        assert_eq!(total(&out), 6);
    }

    #[test]
    fn select_skips_chunk_too_big_and_continues() {
        let long = "long ".repeat(40);
        let cands = [
            cand(1, 0, 0, "first one", 0.9),
            cand(2, 0, 0, &long, 0.8),
            cand(3, 0, 0, "third", 0.7),
        ];
        assert_eq!(order(&select(&cands, 10, 1.0, true)), [0, 2]);
    }

    #[test]
    fn select_tiny_budget_returns_empty() {
        let cands = [cand(1, 0, 0, "more than one token", 0.9)];
        assert!(select(&cands, 1, 0.7, true).is_empty());
        assert!(select(&cands, 0, 0.7, true).is_empty());
        assert!(select(&[], 100, 0.7, true).is_empty());
    }
}
