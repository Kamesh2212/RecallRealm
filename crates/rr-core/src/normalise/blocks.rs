//! Documents: the file's text is the normalised text; spans are its blocks.

use super::{Builder, Kind, Meta, Source};

/// Lines of `text` as (start, end-without-line-break) byte offsets.
fn lines(text: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, b) in text.bytes().enumerate() {
        if b == b'\n' {
            out.push((start, i));
            start = i + 1;
        }
    }
    if start < text.len() {
        out.push((start, text.len()));
    }
    out
}

fn trim_cr(text: &str, (s, e): (usize, usize)) -> (usize, usize) {
    if e > s && text.as_bytes()[e - 1] == b'\r' {
        (s, e - 1)
    } else {
        (s, e)
    }
}

fn blank(text: &str, (s, e): (usize, usize)) -> bool {
    text[s..e].trim().is_empty()
}

/// Plain text: paragraphs are runs of non-blank lines.
pub fn text(name: &str, input: &str) -> Source {
    let mut b = Builder::with_text(input.to_owned());
    let mut open: Option<usize> = None;
    let mut last_end = 0;
    for line in lines(input) {
        if blank(input, line) {
            if let Some(s) = open.take() {
                b.span(s, last_end, Meta::default());
            }
        } else {
            open.get_or_insert(line.0);
            last_end = trim_cr(input, line).1;
        }
    }
    if let Some(s) = open {
        b.span(s, last_end, Meta::default());
    }
    b.finish(name.to_owned(), Kind::Document, None)
}

fn fence(line: &str) -> Option<(char, usize)> {
    let t = line.trim_start_matches(' ');
    if line.len() - t.len() > 3 {
        return None;
    }
    let c = t.chars().next().filter(|c| *c == '`' || *c == '~')?;
    let n = t.chars().take_while(|x| *x == c).count();
    (n >= 3).then_some((c, n))
}

fn heading(line: &str) -> bool {
    let t = line.trim_start_matches(' ');
    let n = t.chars().take_while(|c| *c == '#').count();
    line.len() - t.len() <= 3
        && (1..=6).contains(&n)
        && t[n..]
            .chars()
            .next()
            .is_none_or(|c| c == ' ' || c == '\t' || c == '\r')
}

/// Markdown: ATX headings, fenced code blocks (blank lines and all) and paragraphs.
pub fn markdown(name: &str, input: &str) -> Source {
    let mut b = Builder::with_text(input.to_owned());
    let ls = lines(input);
    let mut para: Option<(usize, usize)> = None;
    let flush = |b: &mut Builder, para: &mut Option<(usize, usize)>| {
        if let Some((s, e)) = para.take() {
            b.span(s, e, Meta::default());
        }
    };
    let mut i = 0;
    while i < ls.len() {
        let line = trim_cr(input, ls[i]);
        let txt = &input[line.0..line.1];
        if let Some((c, n)) = fence(txt) {
            flush(&mut b, &mut para);
            let mut j = i + 1;
            let mut end = line.1;
            while j < ls.len() {
                let l = trim_cr(input, ls[j]);
                if !blank(input, l) {
                    end = l.1;
                }
                j += 1;
                if fence(&input[l.0..l.1]).is_some_and(|(c2, n2)| c2 == c && n2 >= n)
                    && input[l.0..l.1].trim().chars().all(|x| x == c)
                {
                    break;
                }
            }
            b.span(line.0, end, Meta::default());
            i = j;
            continue;
        }
        if blank(input, line) {
            flush(&mut b, &mut para);
        } else if heading(txt) {
            flush(&mut b, &mut para);
            b.span(line.0, line.1, Meta::default());
        } else {
            para = Some((para.map_or(line.0, |p| p.0), line.1));
        }
        i += 1;
    }
    flush(&mut b, &mut para);
    b.finish(name.to_owned(), Kind::Document, None)
}
