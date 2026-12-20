//! Pure-Rust English (`dizione` narrow IPA / ARPABET) -> Kokoro/Misaki US English IPA converter.
//!
//! Kokoro-82M v1.0 was trained on Misaki's 45-symbol American English phoneme alphabet (plus
//! punctuation and spaces from `tokenizer.json`). Every emitted character is guaranteed to exist
//! in `onnx-community/Kokoro-82M-v1.0-ONNX`'s `tokenizer.json` vocabulary so zero phonemes are
//! dropped during tokenization.

use std::collections::HashMap;

use super::symbols::{Phone, Piece};

/// Punctuation marks accepted directly by Kokoro's `tokenizer.json`.
const KOKORO_CLOSING_PUNCT: [char; 10] = [',', '.', '?', '!', ';', ':', ')', '”', '…', '—'];
const KOKORO_OPENING_PUNCT: [char; 2] = ['(', '“'];

/// Converts a single `dizione` narrow-IPA phone (with optional lookbehind/lookahead phone)
/// into Misaki American English IPA characters.
fn dizione_phone_to_misaki(
    phone: &str,
    prev: Option<&str>,
    next: Option<&str>,
) -> Option<&'static str> {
    Some(match phone {
        // Consonants (26 in dizione::symbols::CONSONANTS)
        "p" => "p",
        "b" => "b",
        "t" => "t",
        "d" => "d",
        "k" => "k",
        "ɡ" => "ɡ",
        "f" => "f",
        "v" => "v",
        "θ" => "θ",
        "ð" => "ð",
        "s" => "s",
        "z" => "z",
        "ʃ" => "ʃ",
        "ʒ" => "ʒ",
        "h" => "h",
        "m" => "m",
        "n" => "n",
        "ŋ" => "ŋ",
        "l" => "l",
        "ɹ" => "ɹ",
        "j" => "j",
        "w" => "w",
        "tʃ" => "ʧ",
        "dʒ" => "ʤ",
        "ɾ" => "ɾ",
        "ʔ" => "ʔ",

        // Vowels (33 in dizione::symbols::VOWELS)
        "ə" | "ɐ" => "ə",
        "ɚ" => {
            if next == Some("ɹ") {
                "ə"
            } else {
                "əɹ"
            }
        }
        "ᵻ" => "ᵻ",
        "ɪ" => "ɪ",
        "i" | "iː" => "i",
        "ɛ" => "ɛ",
        "æ" => "æ",
        "ʌ" => "ʌ",
        "ɑː" => "ɑ",
        "ɔ" | "ɔː" | "oː" => "ɔ",
        "ʊ" => "ʊ",
        "uː" => "u",
        "ɜː" => {
            if next == Some("ɹ") {
                "ɜ"
            } else {
                "ɜɹ"
            }
        }
        "eɪ" => "A",
        "aɪ" => "I",
        "ɔɪ" => "Y",
        "oʊ" => "O",
        "aʊ" => "W",
        "iə" => "iə",
        "ɑːɹ" => "ɑɹ",
        "ɔːɹ" | "oːɹ" => "ɔɹ",
        "ɪɹ" => "ɪɹ",
        "ɛɹ" => "ɛɹ",
        "ʊɹ" => "ʊɹ",
        "aɪɚ" => "Iəɹ",
        "aɪə" => "Iə",
        "əl" => "ᵊl",
        "n̩" => {
            if prev == Some("ʔ") {
                "n"
            } else {
                "ᵊn"
            }
        }
        _ => return None,
    })
}

/// Converts a single spoken word's `dizione` phones `(phone, stress)` into a Misaki US IPA string.
pub fn word_to_kokoro_ipa(word: &[Phone]) -> String {
    let mut out = String::with_capacity(word.len() * 2);
    for (idx, (phone, stress)) in word.iter().enumerate() {
        let prev = idx.checked_sub(1).map(|i| word[i].0.as_str());
        let next = word.get(idx + 1).map(|(p, _)| p.as_str());
        let Some(mapped) = dizione_phone_to_misaki(phone, prev, next) else {
            continue;
        };
        match *stress {
            1 => out.push('ˈ'),
            2 => out.push('ˌ'),
            _ => {}
        }
        out.push_str(mapped);
    }
    out
}

/// Converts `dizione` utterance pieces (normalized words + punctuation) into a Kokoro/Misaki
/// American English IPA string ready for Kokoro's `tokenizer.json`.
pub fn pieces_to_kokoro_ipa(pieces: &[Piece]) -> String {
    let mut out = String::new();
    let mut need_space = false;
    let mut quote_open = false;

    for piece in pieces {
        match piece {
            Piece::Punctuation(mark) => {
                let mark = *mark;
                // Apostrophe is not in Kokoro's tokenizer vocabulary.
                if mark == '\'' {
                    continue;
                }
                if mark == '"' {
                    if !quote_open {
                        if need_space && !out.is_empty() {
                            out.push(' ');
                        }
                        out.push('"');
                        need_space = false;
                        quote_open = true;
                    } else {
                        out.push('"');
                        need_space = true;
                        quote_open = false;
                    }
                    continue;
                }
                if KOKORO_OPENING_PUNCT.contains(&mark) {
                    if need_space && !out.is_empty() {
                        out.push(' ');
                    }
                    out.push(mark);
                    need_space = false;
                    continue;
                }
                if mark == '—' {
                    if !out.is_empty() && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    out.push('—');
                    need_space = true;
                    continue;
                }
                if KOKORO_CLOSING_PUNCT.contains(&mark) {
                    if !out.ends_with(mark) {
                        out.push(mark);
                    }
                    need_space = true;
                }
            }
            Piece::Words(words) => {
                for word in words {
                    let ipa = word_to_kokoro_ipa(word);
                    if ipa.is_empty() {
                        continue;
                    }
                    if need_space && !out.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(&ipa);
                    need_space = true;
                }
            }
        }
    }

    out.trim().to_string()
}

/// Converts a sequence of CMUdict/ARPABET tokens with optional trailing stress digits (`0`/`1`/`2`)
/// directly into Kokoro/Misaki American English IPA.
pub fn arpabet_to_kokoro_ipa(arpabet: &[&str]) -> String {
    let mut out = String::with_capacity(arpabet.len() * 2);
    for (idx, raw) in arpabet.iter().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (base, stress) = match trimmed.as_bytes().last() {
            Some(b'0') => (&trimmed[..trimmed.len() - 1], 0u8),
            Some(b'1') => (&trimmed[..trimmed.len() - 1], 1u8),
            Some(b'2') => (&trimmed[..trimmed.len() - 1], 2u8),
            _ => (trimmed, 0u8),
        };
        let next_base = arpabet.get(idx + 1).map(|s| {
            let s = s.trim();
            s.strip_suffix(['0', '1', '2']).unwrap_or(s)
        });
        let mapped = match base {
            // Consonants
            "B" => "b",
            "CH" => "ʧ",
            "D" => "d",
            "DH" => "ð",
            "F" => "f",
            "G" => "ɡ",
            "HH" => "h",
            "JH" => "ʤ",
            "K" => "k",
            "L" => "l",
            "M" => "m",
            "N" => "n",
            "NG" => "ŋ",
            "P" => "p",
            "R" => "ɹ",
            "S" => "s",
            "SH" => "ʃ",
            "T" => "t",
            "TH" => "θ",
            "V" => "v",
            "W" => "w",
            "Y" => "j",
            "Z" => "z",
            "ZH" => "ʒ",
            // Vowels
            "AA" => "ɑ",
            "AE" => "æ",
            "AH" => {
                if stress == 0 {
                    "ə"
                } else {
                    "ʌ"
                }
            }
            "AO" => "ɔ",
            "AW" => "W",
            "AY" => "I",
            "EH" => "ɛ",
            "ER" => {
                if next_base == Some("R") {
                    if stress == 0 { "ə" } else { "ɜ" }
                } else if stress == 0 {
                    "əɹ"
                } else {
                    "ɜɹ"
                }
            }
            "EY" => "A",
            "IH" => "ɪ",
            "IY" => "i",
            "OW" => "O",
            "OY" => "Y",
            "UH" => "ʊ",
            "UW" => "u",
            _ => continue,
        };
        match stress {
            1 => out.push('ˈ'),
            2 => out.push('ˌ'),
            _ => {}
        }
        out.push_str(mapped);
    }
    out
}

/// Tokenizes a Kokoro IPA string into token IDs using `vocab`, returning `(token_ids, dropped_chars)`.
pub fn tokenize_kokoro_ipa(ipa: &str, vocab: &HashMap<char, i64>) -> (Vec<i64>, Vec<char>) {
    let mut ids = Vec::with_capacity(ipa.chars().count());
    let mut dropped = Vec::new();
    for ch in ipa.chars() {
        if let Some(&id) = vocab.get(&ch) {
            ids.push(id);
        } else {
            dropped.push(ch);
        }
    }
    (ids, dropped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::english::symbols::{CONSONANTS, PUNCTUATION, VOWELS};

    /// Exact character vocabulary from `onnx-community/Kokoro-82M-v1.0-ONNX/tokenizer.json`.
    fn kokoro_v1_vocab() -> HashMap<char, i64> {
        let entries: &[(char, i64)] = &[
            ('$', 0),
            (';', 1),
            (':', 2),
            (',', 3),
            ('.', 4),
            ('!', 5),
            ('?', 6),
            ('—', 9),
            ('…', 10),
            ('"', 11),
            ('(', 12),
            (')', 13),
            ('“', 14),
            ('”', 15),
            (' ', 16),
            ('\u{0303}', 17),
            ('ʣ', 18),
            ('ʥ', 19),
            ('ʦ', 20),
            ('ʨ', 21),
            ('ᵝ', 22),
            ('ꭧ', 23),
            ('A', 24),
            ('I', 25),
            ('O', 31),
            ('Q', 33),
            ('S', 35),
            ('T', 36),
            ('W', 39),
            ('Y', 41),
            ('ᵊ', 42),
            ('a', 43),
            ('b', 44),
            ('c', 45),
            ('d', 46),
            ('e', 47),
            ('f', 48),
            ('h', 50),
            ('i', 51),
            ('j', 52),
            ('k', 53),
            ('l', 54),
            ('m', 55),
            ('n', 56),
            ('o', 57),
            ('p', 58),
            ('q', 59),
            ('r', 60),
            ('s', 61),
            ('t', 62),
            ('u', 63),
            ('v', 64),
            ('w', 65),
            ('x', 66),
            ('y', 67),
            ('z', 68),
            ('ɑ', 69),
            ('ɐ', 70),
            ('ɒ', 71),
            ('æ', 72),
            ('β', 75),
            ('ɔ', 76),
            ('ɕ', 77),
            ('ç', 78),
            ('ɖ', 80),
            ('ð', 81),
            ('ʤ', 82),
            ('ə', 83),
            ('ɚ', 85),
            ('ɛ', 86),
            ('ɜ', 87),
            ('ɟ', 90),
            ('ɡ', 92),
            ('ɥ', 99),
            ('ɨ', 101),
            ('ɪ', 102),
            ('ʝ', 103),
            ('ɯ', 110),
            ('ɰ', 111),
            ('ŋ', 112),
            ('ɳ', 113),
            ('ɲ', 114),
            ('ɴ', 115),
            ('ø', 116),
            ('ɸ', 118),
            ('θ', 119),
            ('œ', 120),
            ('ɹ', 123),
            ('ɾ', 125),
            ('ɻ', 126),
            ('ʁ', 128),
            ('ɽ', 129),
            ('ʂ', 130),
            ('ʃ', 131),
            ('ʈ', 132),
            ('ʧ', 133),
            ('ʊ', 135),
            ('ʋ', 136),
            ('ʌ', 138),
            ('ɣ', 139),
            ('ɤ', 140),
            ('χ', 142),
            ('ʎ', 143),
            ('ʒ', 147),
            ('ʔ', 148),
            ('ˈ', 156),
            ('ˌ', 157),
            ('ː', 158),
            ('ʰ', 162),
            ('ʲ', 164),
            ('↓', 169),
            ('→', 171),
            ('↗', 172),
            ('↘', 173),
            ('ᵻ', 177),
        ];
        entries.iter().copied().collect()
    }

    #[test]
    fn every_dizione_phone_and_punctuation_maps_into_kokoro_vocab_with_zero_drops() {
        let vocab = kokoro_v1_vocab();
        for &c in &CONSONANTS {
            let mapped = dizione_phone_to_misaki(c, None, None)
                .unwrap_or_else(|| panic!("unmapped dizione consonant {c:?}"));
            assert!(!mapped.is_empty());
            for ch in mapped.chars() {
                assert!(
                    vocab.contains_key(&ch),
                    "consonant {c:?} emitted char {ch:?} missing from Kokoro vocab"
                );
            }
        }
        for &v in &VOWELS {
            for stress in [0u8, 1, 2] {
                let ipa = word_to_kokoro_ipa(&[(v.to_string(), stress)]);
                assert!(!ipa.is_empty(), "empty mapping for vowel {v:?}");
                let (ids, dropped) = tokenize_kokoro_ipa(&ipa, &vocab);
                assert!(
                    dropped.is_empty(),
                    "vowel {v:?} (stress {stress}) dropped {dropped:?} from {ipa:?}"
                );
                assert!(!ids.is_empty());
            }
        }
        for &p in &PUNCTUATION {
            let pieces = vec![
                Piece::Words(vec![vec![("h".into(), 0), ("eɪ".into(), 1)]]),
                Piece::Punctuation(p),
                Piece::Words(vec![vec![("b".into(), 0), ("aɪ".into(), 1)]]),
            ];
            let ipa = pieces_to_kokoro_ipa(&pieces);
            let (ids, dropped) = tokenize_kokoro_ipa(&ipa, &vocab);
            assert!(
                dropped.is_empty(),
                "punctuation {p:?} dropped {dropped:?} in {ipa:?}"
            );
            assert!(!ids.is_empty());
        }
    }

    #[test]
    fn converts_representative_words_matching_misaki_conventions() {
        let vocab = kokoro_v1_vocab();
        // hello: h ə l ˈoʊ -> həlˈO
        assert_eq!(
            word_to_kokoro_ipa(&[
                ("h".into(), 0),
                ("ə".into(), 0),
                ("l".into(), 0),
                ("oʊ".into(), 1),
            ]),
            "həlˈO"
        );
        // butter: b ˈʌ ɾ ɚ -> bˈʌɾəɹ
        assert_eq!(
            word_to_kokoro_ipa(&[
                ("b".into(), 0),
                ("ʌ".into(), 1),
                ("ɾ".into(), 0),
                ("ɚ".into(), 0),
            ]),
            "bˈʌɾəɹ"
        );
        // button: b ˈʌ ʔ n̩ -> bˈʌʔn
        assert_eq!(
            word_to_kokoro_ipa(&[
                ("b".into(), 0),
                ("ʌ".into(), 1),
                ("ʔ".into(), 0),
                ("n̩".into(), 0),
            ]),
            "bˈʌʔn"
        );
        // pixel: p ˈɪ k s əl -> pˈɪksᵊl
        assert_eq!(
            word_to_kokoro_ipa(&[
                ("p".into(), 0),
                ("ɪ".into(), 1),
                ("k".into(), 0),
                ("s".into(), 0),
                ("əl".into(), 0),
            ]),
            "pˈɪksᵊl"
        );
        // furry: f ˈɜː ɹ i -> fˈɜɹi (no doubled ɹ)
        assert_eq!(
            word_to_kokoro_ipa(&[
                ("f".into(), 0),
                ("ɜː".into(), 1),
                ("ɹ".into(), 0),
                ("i".into(), 0),
            ]),
            "fˈɜɹi"
        );
        // church: tʃ ˈɜː tʃ -> ʧˈɜɹʧ
        assert_eq!(
            word_to_kokoro_ipa(&[("tʃ".into(), 0), ("ɜː".into(), 1), ("tʃ".into(), 0)]),
            "ʧˈɜɹʧ"
        );

        let sentence = pieces_to_kokoro_ipa(&[
            Piece::Words(vec![
                vec![
                    ("h".into(), 0),
                    ("ə".into(), 0),
                    ("l".into(), 0),
                    ("oʊ".into(), 1),
                ],
                vec![
                    ("w".into(), 0),
                    ("ɜː".into(), 1),
                    ("l".into(), 0),
                    ("d".into(), 0),
                ],
            ]),
            Piece::Punctuation('!'),
        ]);
        assert_eq!(sentence, "həlˈO wˈɜɹld!");
        let (ids, dropped) = tokenize_kokoro_ipa(&sentence, &vocab);
        assert!(dropped.is_empty());
        assert_eq!(ids.len(), sentence.chars().count());
    }

    #[test]
    fn converts_arpabet_directly_with_zero_vocab_drops() {
        let vocab = kokoro_v1_vocab();
        assert_eq!(arpabet_to_kokoro_ipa(&["HH", "AH0", "L", "OW1"]), "həlˈO");
        assert_eq!(arpabet_to_kokoro_ipa(&["JH", "AH1", "M", "P"]), "ʤˈʌmp");
        assert_eq!(arpabet_to_kokoro_ipa(&["CH", "ER1", "CH"]), "ʧˈɜɹʧ");
        assert_eq!(arpabet_to_kokoro_ipa(&["B", "EY1", "B", "IY0"]), "bˈAbi");
        assert_eq!(arpabet_to_kokoro_ipa(&["TH", "AO1", "T"]), "θˈɔt");
        assert_eq!(arpabet_to_kokoro_ipa(&["S", "OY1"]), "sˈY");
        assert_eq!(arpabet_to_kokoro_ipa(&["HH", "AW2"]), "hˌW");
        assert_eq!(arpabet_to_kokoro_ipa(&["HH", "AY1"]), "hˈI");

        let all_arpa = [
            "AA1", "AE1", "AH0", "AH1", "AH2", "AO1", "AW1", "AY1", "B", "CH", "D", "DH", "EH1",
            "ER0", "ER1", "EY1", "F", "G", "HH", "IH1", "IY1", "JH", "K", "L", "M", "N", "NG",
            "OW1", "OY1", "P", "R", "S", "SH", "T", "TH", "UH1", "UW1", "V", "W", "Y", "Z", "ZH",
        ];
        let ipa = arpabet_to_kokoro_ipa(&all_arpa);
        let (ids, dropped) = tokenize_kokoro_ipa(&ipa, &vocab);
        assert!(dropped.is_empty(), "dropped {dropped:?} from {ipa:?}");
        assert!(!ids.is_empty());
    }

    #[test]
    fn converts_diverse_sentences_with_loaded_phonemizer_if_available() {
        let dir = std::env::var("ENIF_KOKORO_TEST_DIR")
            .ok()
            .or_else(|| std::env::var("ENIF_ONNX_TEST_MODELS_EN").ok());
        let Some(dir) = dir else {
            return;
        };
        let root = std::path::PathBuf::from(dir);
        let phonemizer_dir = if root.join("lexicon.tsv").is_file() {
            root
        } else {
            root.join("phonemizer")
        };
        let phonemizer = crate::english::Phonemizer::load(&phonemizer_dir).unwrap();
        let vocab = kokoro_v1_vocab();
        let sentences = [
            "Hello world! How are you doing today?",
            "It costs $42.50 on March 3rd, 2024.",
            "I read that book yesterday, and I will read another one tomorrow.",
            "Dr. Smith met Mr. Jones at 8:30 p.m. near the pixel button factory.",
            "Wait — did she really say \"absolutely not\" (or maybe)?",
            "Kokoro synthesizes crisp, natural speech with zero eSpeak dependencies.",
        ];
        for s in sentences {
            let ipa = phonemizer.to_kokoro_ipa(s);
            assert!(!ipa.is_empty(), "empty IPA for {s:?}");
            let (ids, dropped) = tokenize_kokoro_ipa(&ipa, &vocab);
            assert!(
                dropped.is_empty(),
                "sentence {s:?} -> {ipa:?} dropped chars {dropped:?}"
            );
            assert!(!ids.is_empty());
        }
    }
}
