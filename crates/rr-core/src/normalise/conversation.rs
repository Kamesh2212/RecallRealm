//! Conversations: LongMemEval, LoCoMo and Claude Code transcripts.

use std::borrow::Cow;
use std::collections::HashSet;

use serde::Deserialize;
use serde::de::IgnoredAny;

use serde_json::Value;

use super::{Builder, Format, Kind, Meta, Options, Source, format_error, time};
use crate::error::Result;

fn parse(format: Format, input: &str) -> Result<Vec<Value>> {
    match serde_json::from_str(input).map_err(|e| format_error(format, e))? {
        Value::Array(items) => Ok(items),
        one @ Value::Object(_) => Ok(vec![one]),
        _ => Err(format_error(
            format,
            "expected an object or a list of objects",
        )),
    }
}

fn str_field<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

/// LongMemEval: each entry lists its haystack sessions; a session shared by several entries
/// becomes one source (the first copy wins).
pub fn longmemeval(input: &str) -> Result<Vec<Source>> {
    let f = Format::LongMemEval;
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for entry in parse(f, input)? {
        let ids = entry.get("haystack_session_ids").and_then(Value::as_array);
        let sessions = entry.get("haystack_sessions").and_then(Value::as_array);
        let (Some(ids), Some(sessions)) = (ids, sessions) else {
            return Err(format_error(
                f,
                "entry without haystack_session_ids/haystack_sessions",
            ));
        };
        if ids.len() != sessions.len() {
            return Err(format_error(
                f,
                "haystack_session_ids and haystack_sessions differ in length",
            ));
        }
        let dates = entry.get("haystack_dates").and_then(Value::as_array);
        for (i, (sid, turns)) in ids.iter().zip(sessions).enumerate() {
            let sid = sid
                .as_str()
                .ok_or_else(|| format_error(f, "session id is not a string"))?;
            if !seen.insert(sid.to_owned()) {
                continue;
            }
            let when = dates
                .and_then(|d| d.get(i))
                .and_then(Value::as_str)
                .and_then(time::longmemeval);
            let mut b = Builder::default();
            for turn in turns.as_array().into_iter().flatten() {
                let content = str_field(turn, "content").ok_or_else(|| {
                    format_error(f, format!("session {sid}: turn without content"))
                })?;
                b.message(
                    content,
                    Meta {
                        role: str_field(turn, "role").map(str::to_owned),
                        event_time: when,
                        ..Meta::default()
                    },
                );
            }
            out.push(b.finish(sid.to_owned(), Kind::Conversation, when));
        }
    }
    Ok(out)
}

/// LoCoMo: one source per `session_N` of each sample, identity `<sample_id>/session_N`.
pub fn locomo(input: &str) -> Result<Vec<Source>> {
    let f = Format::Locomo;
    let mut out = Vec::new();
    for sample in parse(f, input)? {
        let sample_id = str_field(&sample, "sample_id").unwrap_or("sample");
        let conv = sample
            .get("conversation")
            .and_then(Value::as_object)
            .ok_or_else(|| format_error(f, format!("{sample_id}: no conversation")))?;
        let mut sessions: Vec<(u32, &str)> = conv
            .keys()
            .filter_map(|k| Some((k.strip_prefix("session_")?.parse().ok()?, k.as_str())))
            .collect();
        sessions.sort();
        for (n, key) in sessions {
            let when = conv
                .get(&format!("{key}_date_time"))
                .and_then(Value::as_str)
                .and_then(time::locomo);
            let mut b = Builder::default();
            for turn in conv[key].as_array().into_iter().flatten() {
                let text = str_field(turn, "text").ok_or_else(|| {
                    format_error(f, format!("{sample_id}/{key}: turn without text"))
                })?;
                b.message(
                    text,
                    Meta {
                        speaker: str_field(turn, "speaker").map(str::to_owned),
                        external_id: str_field(turn, "dia_id").map(str::to_owned),
                        event_time: when,
                        ..Meta::default()
                    },
                );
            }
            out.push(b.finish(format!("{sample_id}/session_{n}"), Kind::Conversation, when));
        }
    }
    Ok(out)
}

/// The fields of a transcript record the normaliser reads; everything else is skipped without
/// being built (tool outputs can be large).
#[derive(Deserialize)]
struct Record<'a> {
    #[serde(rename = "type", borrow)]
    kind: Option<Cow<'a, str>>,
    #[serde(rename = "isSidechain", default)]
    sidechain: bool,
    #[serde(rename = "isMeta", default)]
    meta: bool,
    #[serde(rename = "sessionId", borrow)]
    session: Option<Cow<'a, str>>,
    #[serde(borrow)]
    timestamp: Option<Cow<'a, str>>,
    #[serde(borrow)]
    uuid: Option<Cow<'a, str>>,
    #[serde(borrow)]
    message: Option<Message<'a>>,
}

#[derive(Deserialize)]
struct Message<'a> {
    #[serde(borrow)]
    role: Option<Cow<'a, str>>,
    #[serde(borrow)]
    content: Option<Content<'a>>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content<'a> {
    #[serde(borrow)]
    Text(Cow<'a, str>),
    #[serde(borrow)]
    Blocks(Vec<Block<'a>>),
    Other(IgnoredAny),
}

#[derive(Deserialize)]
struct Block<'a> {
    #[serde(rename = "type", borrow)]
    kind: Option<Cow<'a, str>>,
    #[serde(borrow)]
    text: Option<Cow<'a, str>>,
    #[serde(borrow)]
    name: Option<Cow<'a, str>>,
    input: Option<Value>,
    content: Option<Value>,
}

/// Text of a tool result's `content` (a string or a list of text blocks).
fn tool_result_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| str_field(p, "text"))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Claude Code transcript: user and assistant messages of the main thread, one span per text
/// block. Thinking is never kept; tool calls and results only with
/// [`Options::include_tool_io`]. A truncated last line (a transcript still being written) is
/// skipped, so it is picked up as an append once complete.
pub fn claude_code(name: &str, input: &str, opts: Options) -> Result<Source> {
    let f = Format::ClaudeCode;
    let mut b = Builder::default();
    let mut session: Option<String> = None;
    let mut first_time = None;
    let lines: Vec<&str> = input.lines().filter(|l| !l.trim().is_empty()).collect();
    for (i, line) in lines.iter().enumerate() {
        let rec: Record = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(_) if i + 1 == lines.len() && !input.ends_with('\n') => break,
            Err(e) => return Err(format_error(f, format!("line {}: {e}", i + 1))),
        };
        let kind = rec.kind.as_deref().unwrap_or("");
        if !matches!(kind, "user" | "assistant") || rec.sidechain || rec.meta {
            continue;
        }
        if session.is_none() {
            session = rec.session.as_deref().map(str::to_owned);
        }
        let when = rec.timestamp.as_deref().and_then(time::iso8601);
        first_time = first_time.or(when);
        let uuid = rec.uuid.as_deref().map(str::to_owned);
        let Some(msg) = rec.message else { continue };
        let role = msg.role.as_deref().unwrap_or(kind);
        let meta = |role: &str| Meta {
            role: Some(role.to_owned()),
            event_time: when,
            external_id: uuid.clone(),
            ..Meta::default()
        };
        match msg.content {
            Some(Content::Text(s)) => b.message(&s, meta(role)),
            Some(Content::Blocks(parts)) => {
                for p in parts {
                    match p.kind.as_deref() {
                        Some("text") => b.message(p.text.as_deref().unwrap_or(""), meta(role)),
                        Some("tool_use") if opts.include_tool_io => {
                            let call = p.input.map(|v| v.to_string()).unwrap_or_default();
                            let tool = p.name.as_deref().unwrap_or("tool");
                            b.message(&format!("{tool} {call}"), meta("tool_use"));
                        }
                        Some("tool_result") if opts.include_tool_io => {
                            let text = p.content.as_ref().map(tool_result_text).unwrap_or_default();
                            b.message(&text, meta("tool_result"));
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    let identity = session.unwrap_or_else(|| name.to_owned());
    Ok(b.finish(identity, Kind::Conversation, first_time))
}
