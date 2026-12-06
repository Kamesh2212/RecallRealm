//! Normalisers: supported inputs to normalised text and spans (ADR-0009).
//!
//! A source's normalised text is the exact content of each message or block, unescaped, in
//! order, joined by [`SEPARATOR`]. Spans address the content by byte offsets, so for every span
//! `&text[span.start..span.end]` is the message exactly as written. Because the separator only
//! goes *between* messages, the text of a transcript's first `n` messages is a prefix of the text
//! of all of them: a growing transcript re-ingested later is an append, not a rewrite.

mod blocks;
mod conversation;
pub mod time;

use serde::Serialize;

use crate::error::{Error, Result};

/// Placed between consecutive messages or blocks of a conversation.
pub const SEPARATOR: &str = "\n\n";

/// A supported input format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Format {
    /// Plain text; spans are paragraphs.
    Text,
    /// Markdown; spans are headings, paragraphs and fenced code blocks.
    Markdown,
    /// LongMemEval JSON (a list of entries); one source per haystack session.
    LongMemEval,
    /// LoCoMo JSON (a list of samples); one source per session.
    Locomo,
    /// Claude Code transcript (JSONL); one source per file.
    ClaudeCode,
}

/// What a source is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Kind {
    /// A conversation or agent transcript.
    Conversation,
    /// A document.
    Document,
    /// Source code (also indexed as trigrams, for identifier substrings).
    Code,
}

impl Kind {
    /// The value stored in `source.kind`.
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Conversation => "conversation",
            Kind::Document => "document",
            Kind::Code => "code",
        }
    }
}

/// A message or block of a normalised source.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Span {
    /// Start byte offset into the normalised text.
    pub start: usize,
    /// End byte offset (exclusive).
    pub end: usize,
    /// `user`, `assistant`, … for conversations.
    pub role: Option<String>,
    /// Named speaker, where the input has one.
    pub speaker: Option<String>,
    /// When it was said or written, unix ms.
    pub event_time: Option<i64>,
    /// The input's own id for the message (LoCoMo `dia_id`, Claude Code `uuid`).
    pub external_id: Option<String>,
    /// First line (1-based) of the span in the normalised text.
    pub line_start: u32,
    /// Last line (1-based) of the span.
    pub line_end: u32,
}

/// One source, normalised.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Source {
    /// Stable name of the source within its namespace.
    pub identity: String,
    /// What it is.
    pub kind: Kind,
    /// Event time of the source, unix ms.
    pub created_at: Option<i64>,
    /// Normalised text.
    pub text: String,
    /// Spans in order.
    pub spans: Vec<Span>,
    /// The input file as given, for exact export, when asked for and the file is one source.
    #[serde(skip)]
    pub raw: Option<Vec<u8>>,
}

impl Source {
    /// The exact text of a span.
    pub fn span_text(&self, span: &Span) -> &str {
        &self.text[span.start..span.end]
    }
}

/// Normaliser options.
#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// Keep tool calls and tool results of agent transcripts (as their own spans).
    pub include_tool_io: bool,
    /// Keep the input bytes in [`Source::raw`] for single-source formats.
    pub keep_raw: bool,
}

/// Builds normalised text and spans one message at a time.
#[derive(Default)]
pub(crate) struct Builder {
    text: String,
    spans: Vec<Span>,
    lines_before: u32,
    counted_to: usize,
}

/// Metadata of a message.
#[derive(Default)]
pub(crate) struct Meta {
    pub role: Option<String>,
    pub speaker: Option<String>,
    pub event_time: Option<i64>,
    pub external_id: Option<String>,
}

impl Builder {
    fn line_at(&mut self, offset: usize) -> u32 {
        self.lines_before += self.text.as_bytes()[self.counted_to..offset]
            .iter()
            .filter(|&&b| b == b'\n')
            .count() as u32;
        self.counted_to = offset;
        self.lines_before + 1
    }

    /// Appends a message (after a separator). Empty messages are skipped: they have no span.
    pub fn message(&mut self, content: &str, meta: Meta) {
        if content.is_empty() {
            return;
        }
        if !self.text.is_empty() {
            self.text.push_str(SEPARATOR);
        }
        let start = self.text.len();
        self.text.push_str(content);
        self.span(start, self.text.len(), meta);
    }

    /// Takes `text` as the whole normalised text (documents); add spans with [`Builder::span`].
    pub fn with_text(text: String) -> Self {
        Builder {
            text,
            ..Default::default()
        }
    }

    /// Records a span over `start..end` of the text built so far.
    pub fn span(&mut self, start: usize, end: usize, meta: Meta) {
        debug_assert!(start < end && end <= self.text.len());
        let line_start = self.line_at(start);
        let line_end = self.line_at(end - 1);
        self.spans.push(Span {
            start,
            end,
            role: meta.role,
            speaker: meta.speaker,
            event_time: meta.event_time,
            external_id: meta.external_id,
            line_start,
            line_end,
        });
    }

    pub fn finish(self, identity: String, kind: Kind, created_at: Option<i64>) -> Source {
        Source {
            identity,
            kind,
            created_at,
            text: self.text,
            spans: self.spans,
            raw: None,
        }
    }
}

pub(crate) fn format_error(format: Format, detail: impl std::fmt::Display) -> Error {
    Error::Format {
        format: format!("{format:?}"),
        detail: detail.to_string(),
    }
}

pub(crate) fn utf8(format: Format, input: &[u8]) -> Result<&str> {
    let input = input.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(input);
    std::str::from_utf8(input).map_err(|e| format_error(format, format!("not UTF-8: {e}")))
}

/// Normalises `input` (the bytes of the file called `name`) into one or more sources.
pub fn normalise(format: Format, name: &str, input: &[u8], opts: Options) -> Result<Vec<Source>> {
    let mut out = match format {
        Format::Text => vec![blocks::text(name, utf8(format, input)?)],
        Format::Markdown => vec![blocks::markdown(name, utf8(format, input)?)],
        Format::LongMemEval => conversation::longmemeval(utf8(format, input)?)?,
        Format::Locomo => conversation::locomo(utf8(format, input)?)?,
        Format::ClaudeCode => vec![conversation::claude_code(name, utf8(format, input)?, opts)?],
    };
    if opts.keep_raw && out.len() == 1 {
        out[0].raw = Some(input.to_vec());
    }
    Ok(out)
}

/// Guesses the format from the file name and its first bytes.
pub fn detect(name: &str, input: &[u8]) -> Option<Format> {
    let lower = name.to_ascii_lowercase();
    let ext = lower.rsplit_once('.').map_or("", |(_, e)| e);
    match ext {
        "md" | "markdown" => return Some(Format::Markdown),
        "txt" | "text" => return Some(Format::Text),
        "jsonl" => return Some(Format::ClaudeCode),
        "json" => {}
        _ => return None,
    }
    let head = std::str::from_utf8(&input[..input.len().min(64 * 1024)])
        .unwrap_or_else(|e| std::str::from_utf8(&input[..e.valid_up_to()]).unwrap_or_default());
    if head.contains("\"haystack_sessions\"") {
        Some(Format::LongMemEval)
    } else if head.contains("\"conversation\"") && head.contains("\"speaker_a\"") {
        Some(Format::Locomo)
    } else {
        None
    }
}
