//! Tiny syntax highlighter for the API client snippets (shell/curl, Python, TypeScript).
//!
//! Produces an `egui` `LayoutJob` with real token coloring: keywords, strings, numbers,
//! command-line flags, call sites, keyword arguments / object keys, punctuation and comments.

use eframe::egui::{Color32, FontId, text::LayoutJob, text::TextFormat};

use crate::theme::p;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    Shell,
    Python,
    TypeScript,
}

const PY_KEYWORDS: &[&str] = &[
    "from", "import", "as", "def", "return", "None", "True", "False", "for", "in", "if", "else",
    "with", "async", "await", "print",
];
const TS_KEYWORDS: &[&str] = &[
    "const", "let", "var", "await", "async", "function", "return", "new", "import", "from",
    "export", "if", "else", "true", "false", "null",
];
const SHELL_COMMANDS: &[&str] = &["curl"];

#[derive(Clone, Copy)]
enum Tok {
    Plain,
    Keyword,
    Str,
    Num,
    Flag,
    Func,
    Key,
    Punct,
    Comment,
}

fn color(tok: Tok) -> Color32 {
    let pal = p();
    match tok {
        Tok::Plain => pal.text,
        Tok::Keyword => pal.syn_keyword,
        Tok::Str => pal.syn_string,
        Tok::Num => pal.syn_number,
        Tok::Flag | Tok::Key => pal.syn_flag,
        Tok::Func => pal.syn_func,
        Tok::Punct => pal.syn_punct,
        Tok::Comment => pal.syn_comment,
    }
}

/// Highlights `code` into a wrapped `LayoutJob`.
pub fn highlight(
    code: &str,
    lang: Lang,
    font: FontId,
    line_height: f32,
    wrap_width: f32,
) -> LayoutJob {
    let mut job = LayoutJob::default();
    job.wrap.max_width = wrap_width;
    let push = |job: &mut LayoutJob, text: &str, tok: Tok| {
        job.append(
            text,
            0.0,
            TextFormat {
                font_id: font.clone(),
                color: color(tok),
                line_height: Some(line_height),
                ..Default::default()
            },
        );
    };

    let chars: Vec<char> = code.chars().collect();
    let mut i = 0;
    let mut at_line_start = true;
    while i < chars.len() {
        let c = chars[i];

        // Newlines / whitespace.
        if c == '\n' {
            push(&mut job, "\n", Tok::Plain);
            at_line_start = true;
            i += 1;
            continue;
        }
        if c.is_whitespace() {
            let start = i;
            while i < chars.len() && chars[i].is_whitespace() && chars[i] != '\n' {
                i += 1;
            }
            push(&mut job, &collect(&chars[start..i]), Tok::Plain);
            continue;
        }

        // Comments.
        let is_comment = match lang {
            Lang::Python | Lang::Shell => c == '#',
            Lang::TypeScript => c == '/' && chars.get(i + 1) == Some(&'/'),
        };
        if is_comment {
            let start = i;
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            push(&mut job, &collect(&chars[start..i]), Tok::Comment);
            continue;
        }

        // Strings.
        if c == '"' || c == '\'' || c == '`' {
            let start = i;
            i += 1;
            while i < chars.len() && chars[i] != c {
                if chars[i] == '\\' {
                    i += 1;
                }
                i += 1;
            }
            i = (i + 1).min(chars.len());
            let s = collect(&chars[start..i]);
            // Inside a shell single-quoted JSON body, highlight the JSON structure too.
            if lang == Lang::Shell && c == '\'' {
                push_json_body(&mut job, &s, &push);
            } else {
                push(&mut job, &s, Tok::Str);
            }
            at_line_start = false;
            continue;
        }

        // Numbers.
        if c.is_ascii_digit() {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '.') {
                i += 1;
            }
            push(&mut job, &collect(&chars[start..i]), Tok::Num);
            at_line_start = false;
            continue;
        }

        // Shell flags.
        if lang == Lang::Shell
            && c == '-'
            && chars
                .get(i + 1)
                .is_some_and(|n| n.is_ascii_alphabetic() || *n == '-')
        {
            let start = i;
            while i < chars.len() && !chars[i].is_whitespace() {
                i += 1;
            }
            push(&mut job, &collect(&chars[start..i]), Tok::Flag);
            at_line_start = false;
            continue;
        }

        // Identifiers.
        if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let word = collect(&chars[start..i]);
            let next = chars[i..]
                .iter()
                .find(|ch| !ch.is_whitespace() || **ch == '\n');
            let tok = match lang {
                Lang::Shell if at_line_start && SHELL_COMMANDS.contains(&word.as_str()) => {
                    Tok::Func
                }
                Lang::Shell => Tok::Plain,
                Lang::Python if PY_KEYWORDS.contains(&word.as_str()) => Tok::Keyword,
                Lang::TypeScript if TS_KEYWORDS.contains(&word.as_str()) => Tok::Keyword,
                _ if next == Some(&'(') => Tok::Func,
                Lang::Python if next == Some(&'=') && chars.get(i + 1) != Some(&'=') => Tok::Key,
                Lang::TypeScript if next == Some(&':') => Tok::Key,
                _ => Tok::Plain,
            };
            push(&mut job, &word, tok);
            at_line_start = false;
            continue;
        }

        // Punctuation.
        push(&mut job, &c.to_string(), Tok::Punct);
        at_line_start = false;
        i += 1;
    }
    job
}

/// Highlights a single-quoted JSON body: keys, string values and structure.
fn push_json_body(job: &mut LayoutJob, s: &str, push: &impl Fn(&mut LayoutJob, &str, Tok)) {
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '"' {
            let start = i;
            i += 1;
            while i < chars.len() && chars[i] != '"' {
                if chars[i] == '\\' {
                    i += 1;
                }
                i += 1;
            }
            i = (i + 1).min(chars.len());
            let text = collect(&chars[start..i]);
            let is_key = chars[i..]
                .iter()
                .find(|ch| !ch.is_whitespace())
                .is_some_and(|ch| *ch == ':');
            push(job, &text, if is_key { Tok::Key } else { Tok::Str });
        } else if c.is_whitespace() {
            let start = i;
            while i < chars.len() && chars[i].is_whitespace() {
                i += 1;
            }
            push(job, &collect(&chars[start..i]), Tok::Plain);
        } else {
            push(job, &c.to_string(), Tok::Punct);
            i += 1;
        }
    }
}

fn collect(chars: &[char]) -> String {
    chars.iter().collect()
}
