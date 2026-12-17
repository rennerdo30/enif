//! Phones to model tokens (port of `tokenize` in apptor's `text.py`, Apache-2.0).
//!
//! A token is one phone of the German inventory; stress (0 none, 1 primary, 2 secondary) is a parallel
//! feature. Punctuation, word boundaries (`<sp>`) and the utterance edges are tokens of their own.

use std::collections::HashMap;

use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::canonical_combining_class;

const BOS: &str = "<bos>";
const EOS: &str = "<eos>";
const SP: &str = "<sp>";
const UNK: &str = "<unk>";
const LONG: char = 'ː';

const CONSONANTS: [&str; 26] = [
    "p", "b", "t", "d", "k", "ɡ", "f", "v", "s", "z", "ʃ", "ʒ", "ç", "x", "h", "m", "n", "ŋ", "l",
    "ɾ", "r", "j", "ts", "pf", "tʃ", "dʒ",
];
const VOWELS: [&str; 24] = [
    "ə", "ɐ", "ɜ", "ɪ", "i", "iː", "ɛ", "ɛː", "eː", "a", "ɑ", "ɑː", "ɔ", "oː", "ʊ", "uː", "y",
    "yː", "œ", "øː", "aɪ", "aʊ", "ɔø", "ʊɐ",
];
/// eSpeak-style phones outside the inventory (loan words, rare allophones) and what they become.
const FALLBACK: [(&str, &[&str]); 45] = [
    ("??", &["ʊɐ"]),
    ("ɹ", &["ɾ"]),
    ("ʁ", &["ɾ"]),
    ("w", &["v"]),
    ("ð", &["d"]),
    ("θ", &["s"]),
    ("ʔ", &[]),
    ("e", &["eː"]),
    ("o", &["oː"]),
    ("u", &["uː"]),
    ("ø", &["øː"]),
    ("ɒ", &["ɔ"]),
    ("ʌ", &["a"]),
    ("æ", &["ɛ"]),
    ("ɜː", &["øː"]),
    ("ɔː", &["oː"]),
    ("ɪː", &["iː"]),
    ("aː", &["ɑː"]),
    ("eɪ", &["eː"]),
    ("ɛɪ", &["eː"]),
    ("əʊ", &["oː"]),
    ("oʊ", &["oː"]),
    ("eə", &["ɛː"]),
    ("ɪə", &["iː", "ɐ"]),
    ("ʊə", &["uː", "ɐ"]),
    ("aɪə", &["aɪ", "ɐ"]),
    ("ɔɪ", &["ɔø"]),
    ("ɔʏ", &["ɔø"]),
    ("əl", &["ə", "l"]),
    ("l̩", &["ə", "l"]),
    ("n̩", &["ə", "n"]),
    ("m̩", &["ə", "m"]),
    ("ɑ̃", &["ɑ", "ŋ"]),
    ("ɔ̃", &["ɔ", "ŋ"]),
    ("ɛ̃", &["ɛ", "ŋ"]),
    ("œ̃", &["œ", "ŋ"]),
    ("ʏ", &["y"]),
    ("ɚ", &["ɐ"]),
    ("ɲ", &["n", "j"]),
    ("ɬ", &["l"]),
    ("ɫ", &["l"]),
    ("dz", &["d", "z"]),
    ("β", &["v"]),
    ("ɣ", &["ɡ"]),
    ("ʎ", &["l", "j"]),
];

/// One phone with its stress level.
pub type Phone = (String, u8);

fn is_phone(s: &str) -> bool {
    CONSONANTS.contains(&s) || VOWELS.contains(&s)
}

fn is_vowel(s: &str) -> bool {
    VOWELS.contains(&s)
}

fn fallback(s: &str) -> Option<&'static [&'static str]> {
    FALLBACK.iter().find(|(k, _)| *k == s).map(|(_, v)| *v)
}

/// Inventory phones for one letter-to-sound phone, `None` when it has no mapping.
pub fn canonical(phone: &str) -> Option<Vec<String>> {
    if is_phone(phone) {
        return Some(vec![phone.to_string()]);
    }
    if let Some(mapped) = fallback(phone) {
        return Some(mapped.iter().map(|s| (*s).to_string()).collect());
    }
    let stripped: String = phone
        .nfd()
        .filter(|c| canonical_combining_class(*c) == 0)
        .collect();
    let candidates = [
        stripped.clone(),
        stripped.replace(LONG, ""),
        format!("{stripped}{LONG}"),
    ];
    for candidate in candidates {
        if candidate == phone {
            continue;
        }
        if is_phone(&candidate) {
            return Some(vec![candidate]);
        }
        if let Some(mapped) = fallback(&candidate) {
            return Some(mapped.iter().map(|s| (*s).to_string()).collect());
        }
    }
    None
}

/// Tokens of one utterance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tokens {
    pub symbols: Vec<String>,
    pub ids: Vec<i64>,
    pub stress: Vec<i64>,
}

impl Tokens {
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// A piece of an utterance: phones of its words, or one punctuation mark.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    Words(Vec<Vec<Phone>>),
    Punctuation(char),
}

/// The token sequence of `pieces`; `None` when nothing in it is pronounced.
pub fn tokenize(pieces: &[Piece], ids: &HashMap<String, i64>) -> Option<Tokens> {
    let mut symbols: Vec<String> = vec![BOS.into()];
    let mut stress: Vec<i64> = vec![0];
    for piece in pieces {
        match piece {
            Piece::Punctuation(p) => {
                let p = p.to_string();
                // collapse repeats such as "!!"
                if symbols.last() != Some(&p) {
                    symbols.push(p);
                    stress.push(0);
                }
            }
            Piece::Words(words) => {
                for word in words {
                    if symbols.last().is_some_and(|s| is_phone(s) || s == UNK) {
                        symbols.push(SP.into());
                        stress.push(0);
                    }
                    for (phone, level) in word {
                        let mapped = canonical(phone).unwrap_or_else(|| vec![UNK.to_string()]);
                        // A fallback may expand to several phones: stress goes to its first vowel.
                        let carrier = mapped.iter().position(|p| is_vowel(p)).unwrap_or(0);
                        for (i, item) in mapped.into_iter().enumerate() {
                            symbols.push(item);
                            stress.push(if i == carrier { i64::from(*level) } else { 0 });
                        }
                    }
                }
            }
        }
    }
    symbols.push(EOS.into());
    stress.push(0);
    if !symbols.iter().any(|s| is_phone(s) || s == UNK) {
        return None;
    }
    let unk = ids.get(UNK).copied().unwrap_or_default();
    let token_ids = symbols
        .iter()
        .map(|s| ids.get(s).copied().unwrap_or(unk))
        .collect();
    Some(Tokens {
        symbols,
        ids: token_ids,
        stress,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_foreign_phones_onto_the_inventory() {
        assert_eq!(canonical("ç"), Some(vec!["ç".to_string()]));
        assert_eq!(
            canonical("ɪə"),
            Some(vec!["iː".to_string(), "ɐ".to_string()])
        );
        assert_eq!(canonical("ʔ"), Some(vec![]));
        // accent stripped: "ã" is not a phone, "a" is
        assert_eq!(canonical("ã"), Some(vec!["a".to_string()]));
        assert_eq!(canonical("aː"), Some(vec!["ɑː".to_string()]));
        assert_eq!(canonical("q"), None);
    }
}
