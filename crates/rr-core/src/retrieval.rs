//! The default retrieval path's pure parts (issue #23, ADR-0006, design §8.2): chunk-to-source
//! aggregation and weighted Reciprocal Rank Fusion. No I/O, so every rule here is unit-tested.

use std::collections::HashMap;

use crate::config::Aggregation;

/// Ranks sources by their chunks' scores, best first.
///
/// `hits` are (chunk rowid, score) pairs from one candidate list. A source's score is its best
/// chunk's score ([`Aggregation::Max`]), or the mean of its best two ([`Aggregation::Top2`]; the
/// single score when it has one chunk). Chunks missing from `source_of` (replaced, deleted or in
/// another namespace) are skipped. Ties keep the order in which sources first appear in `hits`.
pub fn aggregate(
    hits: &[(i64, f64)],
    source_of: &HashMap<i64, String>,
    agg: Aggregation,
) -> Vec<(String, f64)> {
    // Per source, in first-appearance order: its best and second-best chunk scores.
    let mut order: Vec<&str> = Vec::new();
    let mut best: HashMap<&str, (f64, Option<f64>)> = HashMap::new();
    for &(chunk, score) in hits {
        let Some(source) = source_of.get(&chunk) else {
            continue;
        };
        match best.get_mut(source.as_str()) {
            None => {
                order.push(source);
                best.insert(source, (score, None));
            }
            Some((first, second)) => {
                if score > *first {
                    *second = Some(*first);
                    *first = score;
                } else if second.is_none_or(|s| score > s) {
                    *second = Some(score);
                }
            }
        }
    }
    let mut ranked: Vec<(String, f64)> = order
        .into_iter()
        .map(|source| {
            let (first, second) = best[source];
            let score = match (agg, second) {
                (Aggregation::Top2, Some(second)) => (first + second) / 2.0,
                _ => first,
            };
            (source.to_string(), score)
        })
        .collect();
    // Stable sort: equal scores keep first appearance.
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked
}

/// Weighted RRF over ranked source lists: a source scores `Σ w / (rrf_k + rank)`, rank 1-based
/// in each list. Lists with weight 0 are skipped. Best first; ties keep the order in which
/// sources first appear across the lists, taken in order.
pub fn fuse<T: Clone + Eq + std::hash::Hash>(lists: &[(f32, Vec<T>)], rrf_k: f32) -> Vec<(T, f32)> {
    let mut order: Vec<&T> = Vec::new();
    let mut score: HashMap<&T, f64> = HashMap::new();
    for (weight, list) in lists {
        if *weight == 0.0 {
            continue;
        }
        for (i, source) in list.iter().enumerate() {
            let add = f64::from(*weight) / (f64::from(rrf_k) + (i + 1) as f64);
            match score.get_mut(source) {
                Some(s) => *s += add,
                None => {
                    order.push(source);
                    score.insert(source, add);
                }
            }
        }
    }
    let mut fused: Vec<(&T, f64)> = order.into_iter().map(|s| (s, score[s])).collect();
    fused.sort_by(|a, b| b.1.total_cmp(&a.1));
    fused
        .into_iter()
        .map(|(s, v)| (s.clone(), v as f32))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    fn sources(pairs: &[(i64, &str)]) -> HashMap<i64, String> {
        pairs.iter().map(|&(c, s)| (c, s.to_string())).collect()
    }

    #[test]
    fn fuse_matches_hand_computed_scores() {
        let lists = [(1.0, names(&["a", "b", "c"])), (0.5, names(&["b", "d"]))];
        let got = fuse(&lists, 60.0);
        let b = (1.0 / 62.0 + 0.5 / 61.0) as f32;
        let a = (1.0 / 61.0) as f32;
        let c = (1.0 / 63.0) as f32;
        let d = (0.5 / 62.0) as f32;
        assert_eq!(
            got,
            vec![
                ("b".to_string(), b),
                ("a".to_string(), a),
                ("c".to_string(), c),
                ("d".to_string(), d),
            ]
        );
    }

    #[test]
    fn fuse_skips_zero_weight_list() {
        let lists = [(0.0, names(&["x", "y"])), (1.0, names(&["a", "b"]))];
        let got = fuse(&lists, 60.0);
        assert_eq!(
            got,
            vec![
                ("a".to_string(), (1.0 / 61.0) as f32),
                ("b".to_string(), (1.0 / 62.0) as f32),
            ]
        );
        assert!(fuse(&[(0.0, names(&["x"]))], 60.0).is_empty());
    }

    #[test]
    fn fuse_ties_keep_first_appearance() {
        // a and b tie (both rank 1 once, rank 2 once); c and d tie (rank 3 in one list each).
        let lists = [
            (1.0, names(&["a", "b", "c"])),
            (1.0, names(&["b", "a", "d"])),
        ];
        let got: Vec<String> = fuse(&lists, 60.0).into_iter().map(|(s, _)| s).collect();
        assert_eq!(got, names(&["a", "b", "c", "d"]));
    }

    #[test]
    fn aggregate_max_takes_best_chunk() {
        let src = sources(&[(1, "a"), (2, "b"), (3, "a"), (4, "b")]);
        let hits = [(1, 0.9), (2, 0.8), (3, 0.7), (4, 0.95)];
        let got = aggregate(&hits, &src, Aggregation::Max);
        assert_eq!(got, vec![("b".to_string(), 0.95), ("a".to_string(), 0.9)]);
    }

    #[test]
    fn aggregate_top2_means_best_two_and_single_chunk_keeps_its_score() {
        let src = sources(&[(1, "a"), (2, "a"), (3, "a"), (4, "b")]);
        let hits = [(1, 0.5), (2, 0.9), (3, 0.7), (4, 0.75)];
        let got = aggregate(&hits, &src, Aggregation::Top2);
        assert_eq!(got, vec![("a".to_string(), 0.8), ("b".to_string(), 0.75)]);
    }

    #[test]
    fn aggregate_skips_unknown_chunks() {
        let src = sources(&[(2, "b")]);
        let hits = [(1, 0.9), (2, 0.5), (3, 0.4)];
        let got = aggregate(&hits, &src, Aggregation::Max);
        assert_eq!(got, vec![("b".to_string(), 0.5)]);
    }

    #[test]
    fn aggregate_ties_keep_first_appearance() {
        let src = sources(&[(1, "x"), (2, "y"), (3, "z")]);
        let hits = [(2, 0.5), (1, 0.5), (3, 0.5)];
        let got: Vec<String> = aggregate(&hits, &src, Aggregation::Max)
            .into_iter()
            .map(|(s, _)| s)
            .collect();
        assert_eq!(got, names(&["y", "x", "z"]));
    }
}
