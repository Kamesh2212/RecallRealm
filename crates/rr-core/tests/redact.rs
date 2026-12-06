//! Secret redaction: precision and recall on a fixture set of true secrets and look-alikes, and
//! no fixture secret reaching the database.
//!
//! Secrets are generated at test time from templates (a seeded generator), so no real-looking
//! credential is committed. In a template, `⟦…⟧` marks a secret and `{X:n}` draws `n` characters
//! from alphabet `X`.

use rr_core::normalise::{self, Format, Options};
use rr_core::redact;

const CASES: &[&str] = &[
    // ---- true secrets ----
    "export AWS_ACCESS_KEY_ID=⟦AKIA{U:16}⟧",
    "aws_secret_access_key = ⟦{B:40}⟧",
    "creds: ⟦ASIA{U:16}⟧ / ⟦{B:40}⟧ expire at noon",
    "git remote set-url origin https://⟦ghp_{A:36}⟧@github.com/me/repo.git",
    "GITHUB_TOKEN: ⟦github_pat_{A:22}_{A:59}⟧",
    "curl -H \"Authorization: Bearer ⟦{A:40}⟧\" https://api.example.com/v1",
    "OPENAI_API_KEY=⟦sk-proj-{A:48}⟧",
    "client = Anthropic(api_key=\"⟦sk-ant-api03-{A:80}⟧\")",
    "STRIPE_SECRET_KEY=⟦sk_live_{A:24}⟧",
    "the bot uses ⟦xoxb-{D:12}-{D:13}-{A:24}⟧ for posting",
    "maps key ⟦AIza{A:35}⟧ is restricted to our domain",
    "DATABASE_URL=postgres://admin:⟦{A:16}⟧@db.internal:5432/prod",
    "mongodb+srv://app:⟦{A:20}⟧@cluster0.example.net/test",
    "⟦-----BEGIN RSA PRIVATE KEY-----\n{B:64}\n{B:64}\n{B:20}==\n-----END RSA PRIVATE KEY-----⟧",
    "id_ed25519:\n⟦-----BEGIN OPENSSH PRIVATE KEY-----\n{B:70}\n{B:70}\n-----END OPENSSH PRIVATE KEY-----⟧",
    "session cookie ⟦eyJ{A:20}.eyJ{A:40}.{A:43}⟧",
    "{\"username\": \"kam\", \"password\": \"⟦{A:14}⟧\"}",
    "DB_PASSWORD=⟦hunter2-{L:6}⟧",
    "the wifi password is ⟦Tr0ub4dor&{D:2}⟧",
    "here is the key, keep it safe: ⟦{A:32}⟧",
    "HF_TOKEN=⟦hf_{A:34}⟧",
    "//registry.npmjs.org/:_authToken=⟦npm_{A:36}⟧",
    "gitlab ci uses ⟦glpat-{A:20}⟧",
    "api_key: ⟦{H:32}⟧",
    "SECRET_KEY = '⟦{B:50}⟧'",
    "x-api-key: ⟦{A:40}⟧",
    "REDIS_URL=redis://:⟦{A:24}⟧@cache:6379/0",
    "client_secret=⟦{A:30}⟧&grant_type=client_credentials",
    "token ⟦{A:32}.{A:12}⟧",
    "set access_token: '⟦{A:12}{D:4}{A:12}⟧'",
    // ---- look-alikes that must stay ----
    "commit {H:40} fixed the flaky test",
    "image digest sha256:{H:64}",
    "request id {H:8}-{H:4}-{H:4}-{H:4}-{H:12} failed with 500",
    "md5 of the file is {H:32}",
    "<img src=\"data:image/png;base64,{B:400}\">",
    "Content-Transfer-Encoding: base64\n\n{B:76}\n{B:76}\n{B:76}\n{B:40}==",
    "password: <your-password>",
    "API_KEY=${API_KEY}",
    "token = os.environ[\"TOKEN\"]",
    "const token = await getToken(user.id);",
    "secret: false",
    "\"token_count\": 1234, \"password_min_length\": 12",
    "I forgot my password: it was something with my dog's name",
    "Bearer authentication-mechanism-overview is in the docs",
    "pip install scikit-learn; see sk-learn-tutorial-for-beginners",
    "the class AbstractSingletonProxyFactoryBean2x is deprecated",
    "open src/components/UserProfile2/index.tsx and assets/img/Logo2024v3/banner.png",
    "npm install @types/node@20.11.5 typescript@5.4.2",
    "ssh deploy@10.0.12.7 -p 2222, then email ops-team@example.com",
    "password_reset_url = https://example.com/reset",
    "the api key is stored in API_KEY, never in code",
    "export TOKEN=$(vault read -field=token secret/app)",
    "SGVsbG8gV29ybGQh is base64 for a greeting",
    "get_user_by_email_address_and_tenant_identifier(db, email)",
    "PRIVATE_KEY_PATH=~/.ssh/id_ed25519",
    "access_key: required",
    "uuid {H:8}-{H:4}-{H:4}-{H:4}-{H:12} and trace {H:32}",
    "ConfigurationManagerV2Service3 handles the reload",
    "the password is required for every login",
    "Use Bearer tokens (RFC 6750); never log them.",
];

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

fn alphabet(x: char) -> &'static str {
    match x {
        'U' => "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        'L' => "abcdefghijklmnopqrstuvwxyz0123456789",
        'D' => "0123456789",
        'H' => "0123456789abcdef",
        'B' => "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
        _ => "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
    }
}

/// Expands a template: the text and the byte ranges of its secrets.
fn expand(template: &str, rng: &mut Lcg) -> (String, Vec<(usize, usize)>) {
    let mut out = String::new();
    let mut secrets = Vec::new();
    let mut open = None;
    let mut chars = template.chars().peekable();
    while let Some(c) = chars.next() {
        // a placeholder is `{X:n}`: an uppercase letter, then a colon
        let mut ahead = chars.clone();
        let is_spec =
            ahead.next().is_some_and(|c| c.is_ascii_uppercase()) && ahead.next() == Some(':');
        match c {
            '⟦' => open = Some(out.len()),
            '⟧' => secrets.push((open.take().unwrap(), out.len())),
            '{' if is_spec => {
                let spec: String = chars.by_ref().take_while(|&c| c != '}').collect();
                let (x, n) = spec.split_once(':').unwrap();
                let a: Vec<char> = alphabet(x.chars().next().unwrap()).chars().collect();
                for _ in 0..n.parse::<usize>().unwrap() {
                    out.push(a[rng.next(a.len())]);
                }
            }
            c => out.push(c),
        }
    }
    (out, secrets)
}

/// Every case expanded, `draws` times per template (`RR_DRAWS` overrides, for a larger sweep).
fn fixtures(draws: usize) -> Vec<(String, Vec<(usize, usize)>)> {
    let mut rng = Lcg(20261206);
    let mut out = Vec::new();
    let draws = std::env::var("RR_DRAWS").map_or(draws, |v| v.parse().unwrap());
    for _ in 0..draws {
        for t in CASES {
            out.push(expand(t, &mut rng));
        }
    }
    out
}

#[test]
fn precision_and_recall_on_the_fixture_set() {
    let (mut tp, mut fp, mut fn_) = (0, 0, 0);
    let mut misses = Vec::new();
    let mut false_alarms = Vec::new();
    for (text, secrets) in fixtures(20) {
        let found = redact::find(&text);
        for &(s, e) in &secrets {
            // a secret counts as caught only if a finding covers all of it
            if found.iter().any(|&(fs, fe, _)| fs <= s && e <= fe) {
                tp += 1;
            } else {
                fn_ += 1;
                misses.push(text[s..e].to_owned());
            }
        }
        for &(fs, fe, kind) in &found {
            if !secrets.iter().any(|&(s, e)| fs < e && s < fe) {
                fp += 1;
                false_alarms.push(format!("{kind}: {:?} in {text:?}", &text[fs..fe]));
            }
        }
    }
    let precision = tp as f64 / (tp + fp) as f64;
    let recall = tp as f64 / (tp + fn_) as f64;
    eprintln!(
        "redaction: {tp} caught, {fn_} missed, {fp} false alarms; precision {precision:.3}, recall {recall:.3}"
    );
    for m in &misses {
        eprintln!("  missed: {m:?}");
    }
    for f in &false_alarms {
        eprintln!("  false alarm: {f}");
    }
    // Look-alikes are never masked. A few random secrets made only of letters that happen to read
    // like words are missed: without a dictionary they cannot be told from identifiers.
    assert_eq!(fp, 0, "no look-alike may be masked");
    assert!(recall >= 0.995, "recall {recall:.4}");
}

#[test]
fn masks_keep_length_and_offsets() {
    let mut rng = Lcg(7);
    let (text, secrets) = expand(CASES[11], &mut rng);
    let mut src = normalise::normalise(Format::Text, "f", text.as_bytes(), Options::default())
        .unwrap()
        .remove(0);
    let spans = src.spans.clone();
    let red = redact::redact(&mut src, false);
    assert_eq!(src.text.len(), text.len());
    assert_eq!(src.spans, spans);
    assert_eq!((red[0].start, red[0].end), secrets[0]);
    assert!(red[0].original.is_none());
    assert!(!src.text.contains(&text[secrets[0].0..secrets[0].1]));
    assert!(
        src.text.contains("[secret:connection_string]")
            || src.text[secrets[0].0..secrets[0].1]
                .bytes()
                .all(|b| b == b'*')
    );
    // opt-in keeps the original for reversal
    let mut again = normalise::normalise(Format::Text, "f", text.as_bytes(), Options::default())
        .unwrap()
        .remove(0);
    let red = redact::redact(&mut again, true);
    assert_eq!(
        red[0].original.as_deref(),
        Some(&text[secrets[0].0..secrets[0].1])
    );
}

#[test]
fn no_fixture_secret_reaches_the_database() {
    let dir = tempfile::tempdir().unwrap();
    let cases = fixtures(5);
    {
        let mut eng = rr_core::Engine::open(dir.path(), rr_core::Config::default()).unwrap();
        let docs: Vec<rr_core::Document> = cases
            .iter()
            .enumerate()
            .map(|(i, (text, _))| rr_core::Document {
                id: format!("d{i}"),
                text: text.clone(),
                ..Default::default()
            })
            .collect();
        eng.ingest("personal", &docs).unwrap();
        // stored text, decompressed, holds no secret
        let c = eng.store().conn();
        let ids: Vec<i64> = c
            .prepare("SELECT id FROM source")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(ids.len(), cases.len());
        let all: String = ids
            .iter()
            .map(|&id| {
                rr_core::store::text::read_all(c, id, &rr_core::codec::Dictionary::None).unwrap()
            })
            .collect::<Vec<_>>()
            .join("\n");
        for (text, secrets) in &cases {
            for &(s, e) in secrets {
                assert!(
                    !all.contains(&text[s..e]),
                    "secret stored: {:?}",
                    &text[s..e]
                );
            }
        }
        let n: i64 = c
            .query_row("SELECT count(*) FROM redaction", [], |r| r.get(0))
            .unwrap();
        assert!(n >= cases.iter().map(|c| c.1.len()).sum::<usize>() as i64);
        let originals: i64 = c
            .query_row(
                "SELECT count(*) FROM redaction WHERE original IS NOT NULL",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(originals, 0, "originals are kept only on opt-in");
    }
    // and no file in the store directory holds one as plain bytes
    for entry in std::fs::read_dir(dir.path()).unwrap() {
        let bytes = std::fs::read(entry.unwrap().path()).unwrap();
        for (text, secrets) in &cases {
            for &(s, e) in secrets {
                let secret = &text.as_bytes()[s..e];
                assert!(
                    !bytes.windows(secret.len()).any(|w| w == secret),
                    "secret in a store file"
                );
            }
        }
    }
}
