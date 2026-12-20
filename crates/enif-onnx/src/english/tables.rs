//! Embedded Apache-2.0 hand-written tables from `dizione/data/*.txt` (port of `dizione/tables.py`).

use std::collections::HashMap;
use std::sync::LazyLock;

use fancy_regex::Regex;

use super::convert::{from_text, is_arpabet};
use super::symbols::Phone;
use crate::german::re::re;

pub const ABBREVIATIONS_TXT: &str = include_str!("../../data/dizione/abbreviations.txt");
pub const CHAT_TXT: &str = include_str!("../../data/dizione/chat.txt");
pub const ENDINGS_TXT: &str = include_str!("../../data/dizione/endings.txt");
pub const EXCEPTIONS_TXT: &str = include_str!("../../data/dizione/exceptions.txt");
pub const FUNCTION_WORDS_TXT: &str = include_str!("../../data/dizione/function_words.txt");
pub const HOMOGRAPH_RULES_TXT: &str = include_str!("../../data/dizione/homograph_rules.txt");
pub const LETTERS_TXT: &str = include_str!("../../data/dizione/letters.txt");
pub const PHRASES_TXT: &str = include_str!("../../data/dizione/phrases.txt");
pub const UNITS_TXT: &str = include_str!("../../data/dizione/units.txt");

#[derive(Debug, Clone)]
pub struct FunctionWordEntry {
    pub kind: String,
    pub form: Vec<Phone>,
    pub final_form: Option<Vec<Phone>>,
}

#[derive(Debug, Clone)]
pub struct PhraseEntry {
    pub kind: String,
    pub forms: Vec<Vec<Phone>>,
    pub final_form: Option<Vec<Phone>>,
}

#[derive(Debug, Clone)]
pub enum PronunciationEntry {
    Arpabet(Vec<String>),
    Phones(Vec<Phone>),
}

/// Splits non-comment rows on tabs or two-or-more spaces.
pub fn rows(text: &str) -> Vec<(usize, Vec<String>)> {
    static COLUMNS: LazyLock<Regex> = LazyLock::new(|| re(r"\t+| {2,}"));
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut cols = Vec::new();
        let mut start = 0;
        for m in COLUMNS.find_iter(trimmed).filter_map(Result::ok) {
            cols.push(trimmed[start..m.start()].trim().to_string());
            start = m.end();
        }
        cols.push(trimmed[start..].trim().to_string());
        out.push((idx + 1, cols));
    }
    out
}

pub fn function_words() -> HashMap<String, FunctionWordEntry> {
    let mut table = HashMap::new();
    for (_, cols) in rows(FUNCTION_WORDS_TXT) {
        let form = from_text(&cols[2]).expect("valid embedded function_words.txt");
        let final_form = cols
            .get(3)
            .map(|s| from_text(s).expect("valid final form in function_words.txt"));
        table.insert(
            cols[0].clone(),
            FunctionWordEntry {
                kind: cols[1].clone(),
                form,
                final_form,
            },
        );
    }
    table
}

pub fn phrases() -> HashMap<Vec<String>, PhraseEntry> {
    let mut table = HashMap::new();
    for (_, cols) in rows(PHRASES_TXT) {
        let key: Vec<String> = cols[0].split_whitespace().map(ToOwned::to_owned).collect();
        let forms: Vec<Vec<Phone>> = cols[2]
            .split('|')
            .map(|part| from_text(part).expect("valid embedded phrases.txt"))
            .collect();
        let final_form = cols
            .get(3)
            .map(|s| from_text(s).expect("valid final form in phrases.txt"));
        table.insert(
            key,
            PhraseEntry {
                kind: cols[1].clone(),
                forms,
                final_form,
            },
        );
    }
    table
}

fn parse_pronunciation(text: &str) -> PronunciationEntry {
    let symbols: Vec<&str> = text.split_whitespace().collect();
    if is_arpabet(&symbols) {
        PronunciationEntry::Arpabet(symbols.into_iter().map(ToOwned::to_owned).collect())
    } else {
        PronunciationEntry::Phones(from_text(text).expect("valid pronunciation table"))
    }
}

pub fn exceptions() -> HashMap<String, PronunciationEntry> {
    let mut table = HashMap::new();
    for (_, cols) in rows(EXCEPTIONS_TXT) {
        if cols.len() == 2 && cols[0].split_whitespace().count() == 1 {
            table.insert(cols[0].to_lowercase(), parse_pronunciation(&cols[1]));
        }
    }
    table
}

pub fn names() -> HashMap<Vec<String>, Vec<PronunciationEntry>> {
    let mut table = HashMap::new();
    for (_, cols) in rows(EXCEPTIONS_TXT) {
        if cols.len() != 2 {
            continue;
        }
        let words: Vec<String> = cols[0]
            .to_lowercase()
            .split_whitespace()
            .map(ToOwned::to_owned)
            .collect();
        if words.len() < 2 {
            continue;
        }
        let parts: Vec<PronunciationEntry> = cols[1]
            .split('|')
            .map(|p| parse_pronunciation(p.trim()))
            .collect();
        if parts.len() == words.len() {
            table.insert(words, parts);
        }
    }
    table
}

pub fn mapping(text: &str) -> HashMap<String, String> {
    rows(text)
        .into_iter()
        .map(|(_, cols)| (cols[0].clone(), cols.get(1).cloned().unwrap_or_default()))
        .collect()
}
