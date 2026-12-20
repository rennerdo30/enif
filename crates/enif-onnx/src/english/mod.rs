//! English text front end for tiny-voca (`n4ze3m/tiny-voca`): pure-Rust port of the Apache-2.0
//! `n4ze3m/dizione` phonemizer and `tiny-voca` sentence splitting.

pub mod align;
pub mod convert;
pub mod engine;
pub mod g2p;
pub mod homographs;
pub mod ipa;
pub mod morphology;
pub mod normalize;
pub mod sentence;
pub mod symbols;
pub mod tables;

use std::collections::HashMap;
use std::sync::LazyLock;

use fancy_regex::Regex;

pub use engine::Phonemizer;
pub use symbols::{default_symbol_ids, format_tokens, tokenize};

use crate::german::re::{is_match, re};
use crate::german::tokens::Tokens;

const CLOSING_QUOTES: [char; 7] = ['"', '\'', '”', '’', ')', ']', '»'];

/// Text to model tokens. `None` when the text has nothing to pronounce.
pub fn phonemize(
    phonemizer: &Phonemizer,
    symbol_ids: &HashMap<String, i64>,
    text: &str,
) -> Option<Tokens> {
    if text.trim().is_empty() {
        return None;
    }
    let pieces = phonemizer.pieces(text);
    tokenize(&pieces, symbol_ids)
}

/// Appends a full stop when `text` ends without a sentence/clause mark (matching `tiny_voca.infer.finished`).
pub fn finished(text: &str) -> String {
    let body = text.trim_end_matches(|c: char| c.is_whitespace() || c == '\u{FEFF}');
    if body.is_empty() {
        return text.to_string();
    }
    let last = body
        .split(|c: char| c.is_whitespace() || c == '\u{FEFF}')
        .next_back()
        .unwrap_or("");
    let marked = if last.chars().any(char::is_alphanumeric) {
        last.trim_end_matches(CLOSING_QUOTES)
            .chars()
            .next_back()
            .is_some_and(|c| ".!?…,;:".contains(c))
    } else {
        last.chars().any(|c| ".!?…".contains(c)) || matches!(last, "," | ";" | ":")
    };
    if marked {
        text.to_string()
    } else {
        format!("{body}.")
    }
}

/// Splits `text` into sentences without breaking after titles or initials (matching `tiny_voca.infer.sentences`).
pub fn sentences(text: &str) -> Vec<String> {
    static SPACE: LazyLock<Regex> = LazyLock::new(|| re(r"[\s\u{FEFF}]+"));
    static SENTENCE_END: LazyLock<Regex> =
        LazyLock::new(|| re(r#"(?:(?<=[.!?…])|(?<=[.!?…]["')\]]))\s+(?=["'(\[]?[A-Z0-9])"#));
    static NOT_AN_END: LazyLock<Regex> = LazyLock::new(|| {
        re(
            r"(?i)(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|inc|ltd|co|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$",
        )
    });

    let collapsed = crate::german::re::sub(&SPACE, text, " ");
    let trimmed = collapsed.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let mut pieces = Vec::new();
    let mut start = 0usize;
    for m in SENTENCE_END.find_iter(trimmed).filter_map(Result::ok) {
        pieces.push(&trimmed[start..m.start()]);
        start = m.end();
    }
    pieces.push(&trimmed[start..]);

    let mut parts = Vec::new();
    let mut current = String::new();
    for piece in pieces {
        if current.is_empty() {
            current.push_str(piece);
        } else {
            current.push(' ');
            current.push_str(piece);
        }
        if !is_match(&NOT_AN_END, &current) {
            parts.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        parts.push(current);
    }
    parts
        .into_iter()
        .filter(|part| part.chars().any(char::is_alphanumeric))
        .collect()
}

/// Cuts a long sentence at clause punctuation, or in half by words (matching `tiny_voca.infer.shorter`).
pub fn shorter(text: &str) -> Vec<String> {
    static CLAUSE_END: LazyLock<Regex> = LazyLock::new(|| re(r"(?<=[,;:—])\s+"));
    let pieces = crate::split_keep(&CLAUSE_END, text);
    if pieces.len() > 1 {
        return pieces;
    }
    let words: Vec<&str> = text.split(' ').collect();
    if words.len() < 2 {
        return Vec::new();
    }
    let half = words.len().div_ceil(2);
    vec![words[..half].join(" "), words[half..].join(" ")]
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use serde::Deserialize;

    use super::*;

    #[derive(Deserialize)]
    struct GoldenCase {
        text: String,
        phonemes: Option<String>,
        ids: Vec<i64>,
        stress: Vec<i64>,
    }

    #[test]
    fn sentence_helpers_match_reference() {
        assert_eq!(finished("Hello world"), "Hello world.");
        assert_eq!(finished("Hello world!"), "Hello world!");
        assert_eq!(finished("See you :)"), "See you :).");
        assert_eq!(finished("She said \"go!\""), "She said \"go!\"");
        assert_eq!(
            sentences("Dr. Smith met Mr. Jones. They left at 8 p.m. The sun set."),
            vec![
                "Dr. Smith met Mr. Jones.",
                "They left at 8 p.m. The sun set."
            ]
        );
        assert_eq!(shorter("one, two; three"), vec!["one,", "two;", "three"]);
        assert_eq!(shorter("a b c d e"), vec!["a b c", "d e"]);
    }

    #[test]
    fn embedded_tables_and_rules_work_without_model_files() {
        assert!(!tables::function_words().is_empty());
        assert!(!tables::phrases().is_empty());
        assert!(!tables::exceptions().is_empty());
        assert_eq!(
            normalize::cardinal(1234),
            "one thousand two hundred thirty four"
        );
        assert_eq!(normalize::ordinal(22), "twenty second");
        assert_eq!(normalize::year(2005), "two thousand five");
        assert_eq!(normalize::year(1984), "nineteen eighty four");
        let n = normalize::Normalizer::new();
        let toks = n.tokens("It costs $42.50 on March 3rd, 2024.", &|_| true);
        let words: Vec<&str> = toks
            .iter()
            .filter_map(|t| match t {
                normalize::Token::Word(w) => Some(w.text.as_str()),
                normalize::Token::Punct(_) => None,
            })
            .collect();
        assert_eq!(
            words,
            [
                "it", "costs", "forty", "two", "dollars", "and", "fifty", "cents", "on", "march",
                "third", "twenty", "twenty", "four"
            ]
        );
    }

    fn check_cases(phonemizer: &Phonemizer, cases: &[GoldenCase]) {
        let ids = default_symbol_ids();
        let mut mismatches = Vec::new();
        for case in cases {
            let got = phonemize(phonemizer, &ids, &case.text);
            match (&case.phonemes, got) {
                (None, None) => {}
                (Some(expected), Some(tokens)) => {
                    let got_str = format_tokens(&tokens);
                    if got_str != *expected
                        || tokens.ids != case.ids
                        || tokens.stress != case.stress
                    {
                        mismatches.push(format!(
                            "{}\n  got:  {got_str}\n  want: {expected}",
                            case.text
                        ));
                    }
                }
                (want, got) => {
                    mismatches.push(format!(
                        "{}\n  got:  {:?}\n  want: {:?}",
                        case.text,
                        got.as_ref().map(format_tokens),
                        want
                    ));
                }
            }
        }
        assert!(
            mismatches.is_empty(),
            "{}/{} mismatches:\n{}",
            mismatches.len(),
            cases.len(),
            mismatches.join("\n")
        );
    }

    /// Runs against the 25 committed golden sentences (`testdata/golden-en.json`).
    /// Requires `ENIF_ONNX_TEST_MODELS_EN` pointing to a `n4ze3m/tiny-voca` directory (or `phonemizer/`).
    #[test]
    fn tokens_match_the_reference() {
        let Ok(dir) = std::env::var("ENIF_ONNX_TEST_MODELS_EN") else {
            eprintln!("ENIF_ONNX_TEST_MODELS_EN not set; skipped");
            return;
        };
        let root = PathBuf::from(dir);
        let phonemizer_dir = if root.join("lexicon.tsv").is_file() {
            root
        } else {
            root.join("phonemizer")
        };
        let phonemizer = Phonemizer::load(&phonemizer_dir).unwrap();
        let cases: Vec<GoldenCase> =
            serde_json::from_str(include_str!("../../testdata/golden-en.json")).unwrap();
        check_cases(&phonemizer, &cases);

        if let Ok(extra) = std::env::var("ENIF_ONNX_TEST_TRICKY_EN") {
            let extra_cases: Vec<GoldenCase> =
                serde_json::from_str(&std::fs::read_to_string(extra).unwrap()).unwrap();
            check_cases(&phonemizer, &extra_cases);
        }
    }
}
