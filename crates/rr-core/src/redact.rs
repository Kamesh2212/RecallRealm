//! Secret redaction at ingest (ADR-0012): keys, tokens, private keys and credentials are masked
//! before anything is stored.
//!
//! A secret is replaced by a mask of the same byte length (`[secret:kind]` followed by `*`), so
//! span offsets do not move and a growing transcript still appends. Detection combines
//! provider-specific patterns, values assigned to secret-sounding names, and an entropy check for
//! unlabelled random-looking tokens that skips hex digests, UUIDs and long base64 content.

use std::sync::LazyLock;

use regex::Regex;

use crate::normalise::Source;

/// A masked secret.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Redaction {
    /// Byte range in the normalised text.
    pub start: usize,
    /// End of the range (exclusive).
    pub end: usize,
    /// Which rule found it.
    pub kind: &'static str,
    /// The original text, kept only when the user opted in to reversible redaction.
    pub original: Option<String>,
}

struct Rule {
    kind: &'static str,
    re: Regex,
    /// Capture group holding the secret (0 = whole match).
    group: usize,
}

fn rule(kind: &'static str, pattern: &str, group: usize) -> Rule {
    Rule {
        kind,
        re: Regex::new(pattern).expect("valid redaction pattern"),
        group,
    }
}

static RULES: LazyLock<Vec<Rule>> = LazyLock::new(|| {
    vec![
        rule(
            "private_key",
            r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?-----END (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----",
            0,
        ),
        rule(
            "aws_access_key",
            r"\b(?:AKIA|ASIA|AGPA|AIDA|AROA|ANPA|ANVA|AIPA)[0-9A-Z]{16}\b",
            0,
        ),
        rule(
            "github_token",
            r"\b(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_[A-Za-z0-9_]{60,255})\b",
            0,
        ),
        rule("gitlab_token", r"\bglpat-[A-Za-z0-9_\-]{20,}", 0),
        rule("slack_token", r"\bxox[abposr]-[A-Za-z0-9\-]{10,}", 0),
        rule(
            "stripe_key",
            r"\b(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{16,}\b",
            0,
        ),
        rule("google_api_key", r"\bAIza[0-9A-Za-z_\-]{35}", 0),
        rule("anthropic_key", r"\bsk-ant-[A-Za-z0-9_\-]{20,}", 0),
        rule(
            "openai_key",
            r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{20,}",
            0,
        ),
        rule("huggingface_token", r"\bhf_[A-Za-z0-9]{30,}\b", 0),
        rule("npm_token", r"\bnpm_[A-Za-z0-9]{36}\b", 0),
        rule(
            "jwt",
            r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}",
            0,
        ),
        rule(
            "bearer_token",
            r"(?i)\b(?:bearer|token)\s+([A-Za-z0-9._~+/\-]{20,}=*)",
            1,
        ),
        // user:password@host in a URL: the password only
        rule(
            "connection_string",
            r"\b[a-zA-Z][a-zA-Z0-9+.\-]*://[^\s:/@]*:([^\s@/]{3,})@[^\s/]+",
            1,
        ),
        rule(
            "assigned_secret",
            r#"(?i)\bpassword\s+(?:is|was)\s+["']?([^\s"']{6,})"#,
            1,
        ),
        // NAME=value / "name": "value" for secret-sounding names
        rule(
            "assigned_secret",
            r#"(?i)(?:api[_\-]?key|apikey|secret(?:[_\-]?key)?|client[_\-]?secret|access[_\-]?key(?:[_\-]?id)?|auth[_\-]?token|access[_\-]?token|refresh[_\-]?token|token|password|passwd|pwd|private[_\-]?key)["']?\s*(?:=|:|=>)\s*["']?([^\s"'`,;]{6,})"#,
            1,
        ),
    ]
});

/// Candidates for the entropy check: long runs of token characters.
static TOKEN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[A-Za-z0-9+/_\-=]{24,}").unwrap());
static UUID: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
        .unwrap()
});

/// Values that name a secret instead of being one.
fn placeholder(v: &str) -> bool {
    let l = v.to_ascii_lowercase();
    v.starts_with('<')
        || v.starts_with("${")
        || v.starts_with('$')
        || v.starts_with("{{")
        || v.starts_with('%')
        || v.chars()
            .all(|c| matches!(c, '*' | 'x' | 'X' | '.' | '-' | '_' | '•'))
        || [
            "your",
            "example",
            "changeme",
            "placeholder",
            "redacted",
            "dummy",
            "process.env",
            "os.environ",
            "getenv",
            "secret:",
        ]
        .iter()
        .any(|p| l.contains(p))
        || [
            "none",
            "null",
            "true",
            "false",
            "undefined",
            "required",
            "optional",
        ]
        .contains(&l.as_str())
        || v.contains('(')
        || v.contains('[')
        || IDENT_PATH.is_match(v) && !looks_random(v) && !mixed_wordless(v)
}

/// A variable, a dotted path or a bare word: the value is code or prose, not a literal secret.
static IDENT_PATH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:[A-Za-z_][A-Za-z0-9_]*\.)+[A-Za-z_][A-Za-z0-9_]*$|^[A-Za-z_]+$").unwrap()
});

/// Shannon entropy in bits per character.
pub fn entropy(s: &str) -> f64 {
    let mut counts = [0u32; 256];
    let mut n = 0u32;
    for b in s.bytes() {
        counts[b as usize] += 1;
        n += 1;
    }
    if n == 0 {
        return 0.0;
    }
    counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / n as f64;
            -p * p.log2()
        })
        .sum()
}

/// Random-looking: mixed case, and letters that do not read as words. Random letters are about
/// one-fifth vowels; English words and identifiers built from them are about two-fifths.
fn looks_random(t: &str) -> bool {
    let core = t.trim_end_matches('=');
    let upper = core.bytes().any(|b| b.is_ascii_uppercase());
    let lower = core.bytes().any(|b| b.is_ascii_lowercase());
    let digits = core.bytes().filter(|b| b.is_ascii_digit()).count();
    let letters = core.bytes().filter(|b| b.is_ascii_alphabetic()).count();
    let longest_alpha = core
        .split(|c: char| !c.is_ascii_alphabetic())
        .map(str::len)
        .max()
        .unwrap_or(0);
    upper
        && lower
        && (digits >= 2 && (longest_alpha < 16 || wordless(core))
            || wordless(core) && (digits >= 1 || letters >= 20)
            || digits >= 3 && core.len() >= 32 && entropy(core) >= 4.5)
}

/// Mixed case letters that do not read as words.
fn mixed_wordless(t: &str) -> bool {
    t.bytes().any(|b| b.is_ascii_uppercase())
        && t.bytes().any(|b| b.is_ascii_lowercase())
        && wordless(t)
}

/// Letters that do not read as words: few vowels, or many all-consonant triples. Random letters
/// are about one-fifth vowels and form a consonant triple about half the time; words and the
/// identifiers built from them are about two-fifths vowels and rarely do.
fn wordless(t: &str) -> bool {
    let is_vowel = |b: u8| b"aeiouAEIOU".contains(&b);
    let letters = t.bytes().filter(|b| b.is_ascii_alphabetic()).count();
    if letters < 8 {
        return false;
    }
    let vowels = t.bytes().filter(|&b| is_vowel(b)).count();
    let (mut triples, mut consonant) = (0usize, 0usize);
    for run in t.split(|c: char| !c.is_ascii_alphabetic()) {
        for w in run.as_bytes().windows(3) {
            triples += 1;
            consonant += usize::from(w.iter().all(|&b| !is_vowel(b)));
        }
    }
    (vowels as f64) < 0.3 * letters as f64
        || triples > 0 && consonant as f64 >= 0.3 * triples as f64
}

/// An unlabelled token that looks like a random credential rather than a digest, an id or
/// encoded content.
fn random_secret(t: &str) -> bool {
    let core = t.trim_end_matches('=');
    let len = core.len();
    if !(24..=128).contains(&len) || UUID.is_match(t) {
        return false;
    }
    if core.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false; // hex digests and ids: at most 4 bits per character
    }
    looks_random(core) && entropy(core) >= 4.2
}

/// Whether `start..end` is one line of a wrapped base64 block (MIME, PEM bodies, data dumps):
/// a neighbouring line is also a long base64 run.
fn in_base64_block(text: &str, start: usize, end: usize) -> bool {
    let line_start = text[..start].rfind('\n').map_or(0, |i| i + 1);
    let line_end = text[end..].find('\n').map_or(text.len(), |i| end + i);
    if text[line_start..line_end].trim() != &text[start..end] {
        return false;
    }
    let is_b64_line = |l: &str| {
        let l = l.trim();
        l.len() >= 40
            && l.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"+/=".contains(&b))
    };
    let prev = text[..line_start.saturating_sub(1)].rsplit('\n').next();
    let next = text.get(line_end + 1..).and_then(|t| t.split('\n').next());
    prev.is_some_and(is_b64_line) && line_start > 0
        || next.is_some_and(is_b64_line) && line_end < text.len()
}

/// Finds the secrets in `text`, as non-overlapping ranges in order.
pub fn find(text: &str) -> Vec<(usize, usize, &'static str)> {
    let mut found: Vec<(usize, usize, &'static str)> = Vec::new();
    for r in RULES.iter() {
        for c in r.re.captures_iter(text) {
            let Some(m) = c.get(r.group) else { continue };
            if r.group > 0 && placeholder(m.as_str()) {
                continue;
            }
            if matches!(r.kind, "openai_key" | "bearer_token") && !looks_random(m.as_str()) {
                continue;
            }
            if r.kind == "assigned_secret"
                && m.as_str().len() < 8
                && !m.as_str().chars().any(|c| c.is_ascii_digit())
            {
                continue; // short plain words after "password:" in prose
            }
            found.push((m.start(), m.end(), r.kind));
        }
    }
    // Base64 content (images, files) comes in long runs; only short runs are candidates.
    for m in TOKEN.find_iter(text) {
        let before = text[..m.start()].chars().next_back();
        let after = text[m.end()..].chars().next();
        let embedded = before.is_some_and(|c| c.is_alphanumeric())
            || after.is_some_and(|c| c.is_alphanumeric());
        if !embedded && !in_base64_block(text, m.start(), m.end()) && random_secret(m.as_str()) {
            found.push((m.start(), m.end(), "high_entropy"));
        }
    }
    // keep the earliest, then longest, of overlapping findings
    found.sort_by_key(|&(s, e, _)| (s, std::cmp::Reverse(e)));
    let mut out: Vec<(usize, usize, &'static str)> = Vec::new();
    for f in found {
        match out.last_mut() {
            Some(last) if f.0 < last.1 => last.1 = last.1.max(f.1),
            _ => out.push(f),
        }
    }
    out
}

/// The same-length mask for a secret of `len` bytes.
fn mask(kind: &str, len: usize) -> String {
    let label = format!("[secret:{kind}]");
    match len.checked_sub(label.len()) {
        Some(pad) => label + &"*".repeat(pad),
        None => "*".repeat(len),
    }
}

/// Masks the secrets in a source's text in place; returns what was masked.
pub fn redact(src: &mut Source, keep_originals: bool) -> Vec<Redaction> {
    let found = find(&src.text);
    if found.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(found.len());
    for &(start, end, kind) in &found {
        let original = keep_originals.then(|| src.text[start..end].to_owned());
        src.text.replace_range(start..end, &mask(kind, end - start));
        out.push(Redaction {
            start,
            end,
            kind,
            original,
        });
    }
    // the raw input holds the same secrets (escaped differently): drop it rather than keep them
    src.raw = None;
    out
}
