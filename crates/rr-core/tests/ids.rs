//! Span id properties (ADR-0009) and pinned values.

use proptest::prelude::*;
use rr_core::Error;
use rr_core::id::{ContentHash, Namespace, SpanId};

fn ns(s: &str) -> Namespace {
    Namespace::new(s).unwrap()
}

#[test]
fn pinned_id_never_changes() {
    // Changing the derivation would orphan every stored id; this value must stay fixed.
    let text = "I moved to Lisbon in May.";
    let id = SpanId::derive(
        &ns("personal"),
        &ContentHash::of(text.as_bytes()),
        text.len(),
        0,
        9,
    )
    .unwrap();
    insta::assert_snapshot!(id.to_string());
}

#[test]
fn namespace_rules() {
    assert!(Namespace::new("agent.task-1_x").is_ok());
    for bad in ["", "Upper", "white space", "slash/ns", &"a".repeat(65)] {
        assert!(
            matches!(Namespace::new(bad), Err(Error::InvalidNamespace { .. })),
            "{bad:?}"
        );
    }
    insta::assert_snapshot!(Namespace::new("Bad Name").unwrap_err().to_string());
}

#[test]
fn bad_spans_are_rejected() {
    let h = ContentHash::of(b"hello");
    for (s, e) in [(2, 2), (3, 1), (0, 6)] {
        let got = SpanId::derive(&ns("a"), &h, 5, s, e);
        assert!(
            matches!(got, Err(Error::InvalidSpan { start, end, len: 5 }) if start == s && end == e),
            "{got:?}"
        );
    }
}

proptest! {
    #[test]
    fn same_input_same_id(text in ".{1,200}", a in 0usize..200, b in 1usize..201) {
        let (s, e) = (a.min(b), a.max(b));
        prop_assume!(s < e && e <= text.len());
        let h = ContentHash::of(text.as_bytes());
        let one = SpanId::derive(&ns("n"), &h, text.len(), s, e).unwrap();
        prop_assert_eq!(one, SpanId::derive(&ns("n"), &h, text.len(), s, e).unwrap());
    }

    #[test]
    fn namespace_and_offsets_change_the_id(text in ".{2,200}", n1 in "[a-z]{1,8}", n2 in "[a-z]{1,8}") {
        prop_assume!(n1 != n2);
        let h = ContentHash::of(text.as_bytes());
        let len = text.len();
        let base = SpanId::derive(&ns(&n1), &h, len, 0, len).unwrap();
        prop_assert_ne!(base, SpanId::derive(&ns(&n2), &h, len, 0, len).unwrap());
        prop_assert_ne!(base, SpanId::derive(&ns(&n1), &h, len, 1, len).unwrap());
    }
}
