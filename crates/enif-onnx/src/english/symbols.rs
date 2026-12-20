//! The English phone inventory and token sequence (port of `dizione/symbols.py`, Apache-2.0).
//!
//! 59 phones of American English, 12 punctuation marks and 5 special tokens (76 symbols total).
//! Lexical stress is a parallel feature (0 none, 1 primary, 2 secondary), not a symbol.

use std::collections::HashMap;

use crate::german::tokens::Tokens;

pub const PAD: &str = "<pad>";
pub const BOS: &str = "<bos>";
pub const EOS: &str = "<eos>";
pub const SP: &str = "<sp>";
pub const UNK: &str = "<unk>";

pub const SPECIALS: [&str; 5] = [PAD, BOS, EOS, SP, UNK];
pub const PUNCTUATION: [char; 12] = [',', '.', '?', '!', ';', ':', '"', '\'', '(', ')', '—', '…'];
pub const CONSONANTS: [&str; 26] = [
    "p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h", "m", "n", "ŋ", "l",
    "ɹ", "j", "w", "tʃ", "dʒ", "ɾ", "ʔ",
];
pub const VOWELS: [&str; 33] = [
    "ə", "ɐ", "ɚ", "ᵻ", "ɪ", "i", "iː", "ɛ", "æ", "ʌ", "ɑː", "ɔ", "ɔː", "ʊ", "uː", "ɜː", "eɪ",
    "aɪ", "ɔɪ", "oʊ", "aʊ", "iə", "oː", "ɑːɹ", "ɔːɹ", "oːɹ", "ɪɹ", "ɛɹ", "ʊɹ", "aɪɚ", "aɪə", "əl",
    "n̩",
];

/// One phone with its stress level (0 none, 1 primary, 2 secondary).
pub type Phone = (String, u8);

/// A piece of an utterance: spoken words (each a sequence of phones), or one punctuation mark.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    Words(Vec<Vec<Phone>>),
    Punctuation(char),
}

pub fn is_consonant(s: &str) -> bool {
    CONSONANTS.contains(&s)
}

pub fn is_vowel(s: &str) -> bool {
    VOWELS.contains(&s)
}

pub fn is_phone(s: &str) -> bool {
    is_consonant(s) || is_vowel(s)
}

pub fn is_punctuation(c: char) -> bool {
    PUNCTUATION.contains(&c)
}

/// Default symbol-to-ID map matching `dizione`'s append-only 76-symbol inventory.
pub fn default_symbol_ids() -> HashMap<String, i64> {
    let mut map = HashMap::with_capacity(76);
    let mut idx = 0_i64;
    for s in SPECIALS {
        map.insert(s.to_string(), idx);
        idx += 1;
    }
    for c in PUNCTUATION {
        map.insert(c.to_string(), idx);
        idx += 1;
    }
    for s in CONSONANTS {
        map.insert(s.to_string(), idx);
        idx += 1;
    }
    for s in VOWELS {
        map.insert(s.to_string(), idx);
        idx += 1;
    }
    map
}

/// Builds the token sequence from utterance pieces. Returns `None` when nothing in it is pronounced.
pub fn tokenize(pieces: &[Piece], ids: &HashMap<String, i64>) -> Option<Tokens> {
    let mut symbols: Vec<String> = vec![BOS.into()];
    let mut stress: Vec<i64> = vec![0];
    for piece in pieces {
        match piece {
            Piece::Punctuation(p) => {
                let p = p.to_string();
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
                        if is_phone(phone) {
                            symbols.push(phone.clone());
                            stress.push(i64::from(*level));
                        } else {
                            symbols.push(UNK.into());
                            stress.push(0);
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
    let unk = ids.get(UNK).copied().unwrap_or(4);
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

/// Formats a token sequence like `dizione`'s `Phonemized.__str__`.
pub fn format_tokens(tokens: &Tokens) -> String {
    tokens
        .symbols
        .iter()
        .zip(&tokens.stress)
        .map(|(sym, &st)| match st {
            1 => format!("ˈ{sym}"),
            2 => format!("ˌ{sym}"),
            _ => sym.clone(),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_vocab_has_76_symbols_in_exact_order() {
        let ids = default_symbol_ids();
        assert_eq!(ids.len(), 76);
        assert_eq!(ids["<pad>"], 0);
        assert_eq!(ids["<bos>"], 1);
        assert_eq!(ids["<eos>"], 2);
        assert_eq!(ids["<sp>"], 3);
        assert_eq!(ids["<unk>"], 4);
        assert_eq!(ids[","], 5);
        assert_eq!(ids["…"], 16);
        assert_eq!(ids["p"], 17);
        assert_eq!(ids["ʔ"], 42);
        assert_eq!(ids["ə"], 43);
        assert_eq!(ids["n̩"], 75);
    }
}
