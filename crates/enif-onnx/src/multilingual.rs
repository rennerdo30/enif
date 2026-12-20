//! Pure-Rust rule-based multilingual phonemizers for Kokoro-82M (`onnx-community/Kokoro-82M-v1.0-ONNX`).
//!
//! Zero GPL, zero eSpeak, zero external dependencies. Every emitted character is guaranteed to
//! exist in Kokoro's `tokenizer.json` IPA symbol table.
//!
//! Supported voice prefixes (matching Kokoro-82M v1.0 voice naming `<lang><gender>_<name>`):
//! - `a` -> American English (`en-US`, via `dizione` in [`crate::english`])
//! - `b` -> British English (`en-GB`, `dizione` US IPA adapted to RP/British rules)
//! - `e` -> Spanish (`es`)
//! - `f` -> French (`fr`)
//! - `i` -> Italian (`it`)
//! - `p` -> Brazilian Portuguese (`pt-BR`)

use std::collections::HashSet;

use unicode_normalization::UnicodeNormalization;

/// Languages supported by Enif's pure-Rust Kokoro phonemizer front end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KokoroLanguage {
    EnglishUs,
    EnglishGb,
    Spanish,
    French,
    Italian,
    PortugueseBr,
}

impl KokoroLanguage {
    /// Determines the language from a Kokoro voice stem prefix (`af_heart` -> `en-US`,
    /// `bf_emma` -> `en-GB`, `ef_dora` -> `es`, `ff_siwis` -> `fr`, `if_sara` -> `it`,
    /// `pf_dora` -> `pt-BR`). Defaults to [`Self::EnglishUs`] for unknown prefixes.
    pub fn from_voice(voice: &str) -> Self {
        match voice.trim().chars().next().map(|c| c.to_ascii_lowercase()) {
            Some('a') => Self::EnglishUs,
            Some('b') => Self::EnglishGb,
            Some('e') => Self::Spanish,
            Some('f') => Self::French,
            Some('i') => Self::Italian,
            Some('p') => Self::PortugueseBr,
            Some(prefix) => {
                tracing::warn!(
                    voice = %voice,
                    prefix = %prefix,
                    "Kokoro voice prefix is not yet supported by the pure-Rust phonemizer; falling back to en-US"
                );
                Self::EnglishUs
            }
            None => Self::EnglishUs,
        }
    }

    /// BCP-47 language tag reported in `/props`.
    pub fn tag(self) -> &'static str {
        match self {
            Self::EnglishUs => "en-US",
            Self::EnglishGb => "en-GB",
            Self::Spanish => "es",
            Self::French => "fr",
            Self::Italian => "it",
            Self::PortugueseBr => "pt-BR",
        }
    }

    /// Languages supported by the given list of voice stems, preserving a stable order.
    pub fn list_for_voices(voices: &[String]) -> Vec<&'static str> {
        let mut present = HashSet::new();
        for v in voices {
            if let Some(first) = v.trim().chars().next() {
                match first.to_ascii_lowercase() {
                    'a' => {
                        present.insert(Self::EnglishUs);
                    }
                    'b' => {
                        present.insert(Self::EnglishGb);
                    }
                    'e' => {
                        present.insert(Self::Spanish);
                    }
                    'f' => {
                        present.insert(Self::French);
                    }
                    'i' => {
                        present.insert(Self::Italian);
                    }
                    'p' => {
                        present.insert(Self::PortugueseBr);
                    }
                    _ => {}
                }
            }
        }
        let ordered = [
            Self::EnglishUs,
            Self::EnglishGb,
            Self::Spanish,
            Self::French,
            Self::Italian,
            Self::PortugueseBr,
        ];
        let mut out: Vec<&'static str> = ordered
            .into_iter()
            .filter(|lang| present.contains(lang))
            .map(Self::tag)
            .collect();
        if out.is_empty() {
            out.push(Self::EnglishUs.tag());
        }
        out
    }
}

/// Splits multilingual text into sentences while respecting Unicode uppercase letters and
/// opening inverted punctuation (`¿`, `¡`).
pub fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        current.push(ch);
        if matches!(ch, '.' | '!' | '?' | '…') {
            let mut j = i + 1;
            while j < chars.len() && matches!(chars[j], '"' | '\'' | '”' | '’' | ')' | ']') {
                current.push(chars[j]);
                j += 1;
            }
            if j < chars.len() && chars[j].is_whitespace() {
                let mut k = j;
                while k < chars.len() && chars[k].is_whitespace() {
                    k += 1;
                }
                let next_starts_sentence = k < chars.len()
                    && (chars[k].is_uppercase()
                        || chars[k].is_numeric()
                        || matches!(chars[k], '¿' | '¡' | '"' | '“' | '(' | '«'));
                if next_starts_sentence {
                    let trimmed = current.trim().to_string();
                    if trimmed.chars().any(char::is_alphanumeric) {
                        out.push(trimmed);
                    }
                    current.clear();
                    i = k;
                    continue;
                }
            }
            i = j;
            continue;
        }
        i += 1;
    }
    let trimmed = current.trim().to_string();
    if trimmed.chars().any(char::is_alphanumeric) {
        out.push(trimmed);
    }
    out
}

/// Maps punctuation into Kokoro's accepted punctuation set (skipping unsupported marks like
/// `¿`, `¡`, `'`, `«`, `»`).
fn map_kokoro_punct(ch: char) -> Option<char> {
    match ch {
        ',' | '.' | '?' | '!' | ';' | ':' | '(' | ')' | '“' | '”' | '…' | '—' | '"' => {
            Some(ch)
        }
        '–' | '-' => Some('—'),
        '«' => Some('“'),
        '»' => Some('”'),
        _ => None,
    }
}

/// Generic tokenizer/loop that passes each alphabetic word to `phonemize_word` and maps
/// punctuation cleanly into Kokoro's vocabulary.
fn phonemize_text(text: &str, phonemize_word: impl Fn(&str) -> String) -> String {
    let nfc: String = text.nfc().collect();
    let mut out = String::new();
    let mut word = String::new();
    let mut need_space = false;

    let flush_word = |word: &mut String, out: &mut String, need_space: &mut bool| {
        if word.is_empty() {
            return;
        }
        let ipa = phonemize_word(word);
        word.clear();
        if ipa.is_empty() {
            return;
        }
        if *need_space && !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&ipa);
        *need_space = true;
    };

    for ch in nfc.chars() {
        if ch.is_alphabetic() {
            word.push(ch);
        } else if ch == '\'' || ch == '’' {
            // Keep apostrophes out of word buffers for clean elision/splitting:
            // flush current token in French/Italian/Portuguese (e.g. "l'eau" -> "l" + "eau" or "lo"...)
            flush_word(&mut word, &mut out, &mut need_space);
            need_space = false;
        } else if ch.is_whitespace() {
            flush_word(&mut word, &mut out, &mut need_space);
            if !out.is_empty() && !out.ends_with(' ') && !out.ends_with('(') && !out.ends_with('“')
            {
                need_space = true;
            }
        } else if let Some(punct) = map_kokoro_punct(ch) {
            flush_word(&mut word, &mut out, &mut need_space);
            if matches!(punct, '(' | '“') {
                if need_space && !out.is_empty() {
                    out.push(' ');
                }
                out.push(punct);
                need_space = false;
            } else if punct == '—' {
                if !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
                out.push('—');
                need_space = true;
            } else {
                if !out.ends_with(punct) {
                    out.push(punct);
                }
                need_space = true;
            }
        } else {
            flush_word(&mut word, &mut out, &mut need_space);
        }
    }
    flush_word(&mut word, &mut out, &mut need_space);
    out.trim().to_string()
}

// ---------------------------------------------------------------------------
// British English (`en-GB`) — adapts `dizione` US IPA to Kokoro British IPA
// ---------------------------------------------------------------------------

const BATH_WORDS: &[&str] = &[
    "ask", "asked", "asking", "asks", "after", "answer", "bath", "baths", "branch", "calf",
    "can't", "cant", "castle", "chance", "class", "classes", "craft", "dance", "dancing", "draft",
    "fast", "faster", "fastest", "glass", "grass", "half", "last", "laugh", "laughed", "laughing",
    "mask", "pass", "passed", "passing", "past", "path", "paths", "plant", "plants", "shaft",
    "shan't", "shant", "staff", "task", "tasks",
];

fn is_ipa_vowel(ch: char) -> bool {
    matches!(
        ch,
        'a' | 'e'
            | 'i'
            | 'o'
            | 'u'
            | 'ɑ'
            | 'ɐ'
            | 'ɒ'
            | 'æ'
            | 'ɔ'
            | 'ə'
            | 'ɚ'
            | 'ɛ'
            | 'ɜ'
            | 'ɪ'
            | 'ʊ'
            | 'ʌ'
            | 'ᵻ'
            | 'A'
            | 'I'
            | 'O'
            | 'Q'
            | 'W'
            | 'Y'
    )
}

/// Adapts a Misaki US English IPA utterance (from `dizione`) into British English (RP) IPA
/// strictly inside Kokoro's vocabulary:
/// - Un-flaps intervocalic `ɾ` -> `t`
/// - Converts `O` (oʊ) -> `Q` (Misaki British GOAT vowel /əʊ/)
/// - Applies non-rhotic coda rules (preserving `ɹ` before vowels)
/// - Applies classic BATH vowel lengthening (`æ` -> `ɑː`) for common words when `source_text`
///   supplies matching word boundaries.
pub fn adapt_us_to_british_ipa(us_ipa: &str, source_text: &str) -> String {
    let bath_flags: Vec<bool> = source_text
        .split_whitespace()
        .map(|w| {
            let clean = w
                .trim_matches(|c: char| !c.is_alphabetic() && c != '\'')
                .to_ascii_lowercase();
            BATH_WORDS.contains(&clean.as_str())
        })
        .collect();

    let mut out_words = Vec::new();
    let ipa_words: Vec<&str> = us_ipa.split(' ').collect();
    for (word_idx, raw_word) in ipa_words.iter().enumerate() {
        let is_bath = bath_flags.get(word_idx).copied().unwrap_or(false);
        let chars: Vec<char> = raw_word.chars().collect();
        let mut out = String::with_capacity(raw_word.len() + 2);
        let mut i = 0usize;
        while i < chars.len() {
            let ch = chars[i];
            let next = chars.get(i + 1).copied();
            let after_next = chars.get(i + 2).copied();

            // Un-flap US tapped /ɾ/ -> British /t/.
            if ch == 'ɾ' {
                out.push('t');
                i += 1;
                continue;
            }
            // British GOAT diphthong in Misaki uses 'Q' (id 33).
            if ch == 'O' {
                out.push('Q');
                i += 1;
                continue;
            }
            // Classic BATH lengthening (æ -> ɑː).
            if ch == 'æ' && is_bath {
                out.push('ɑ');
                out.push('ː');
                i += 1;
                continue;
            }
            // Non-rhotic post-vocalic /ɹ/: look ahead past optional stress/length marks.
            if ch == 'ɹ' && i > 0 {
                let prev = chars[i - 1];
                let prev_is_vowel = is_ipa_vowel(prev)
                    || (matches!(prev, 'ː' | 'ˈ' | 'ˌ') && i >= 2 && is_ipa_vowel(chars[i - 2]));
                let next_is_vowel = next.is_some_and(is_ipa_vowel)
                    || (next.is_some_and(|c| matches!(c, 'ˈ' | 'ˌ'))
                        && after_next.is_some_and(is_ipa_vowel));
                if prev_is_vowel && !next_is_vowel {
                    match prev {
                        'ɜ' => out.push('ː'),
                        'ɑ' => out.push('ː'),
                        'ɔ' => out.push('ː'),
                        'ɪ' => out.push('ə'),
                        'ɛ' => out.push('ə'),
                        'ʊ' => out.push('ə'),
                        // 'əɹ' simply becomes 'ə'.
                        _ => {}
                    }
                    i += 1;
                    continue;
                }
            }
            out.push(ch);
            i += 1;
        }
        out_words.push(out);
    }
    out_words.join(" ")
}

// ---------------------------------------------------------------------------
// Spanish (`es`) — deterministic orthography -> Kokoro IPA
// ---------------------------------------------------------------------------

fn is_es_vowel(ch: char) -> bool {
    matches!(
        ch,
        'a' | 'e' | 'i' | 'o' | 'u' | 'á' | 'é' | 'í' | 'ó' | 'ú' | 'ü'
    )
}

fn is_es_strong_vowel(ch: char) -> bool {
    matches!(ch, 'a' | 'e' | 'o' | 'á' | 'é' | 'ó')
}

fn strip_es_accent(ch: char) -> char {
    match ch {
        'á' => 'a',
        'é' => 'e',
        'í' => 'i',
        'ó' => 'o',
        'ú' | 'ü' => 'u',
        other => other,
    }
}

/// Converts Spanish text into Kokoro IPA (zero eSpeak, zero dropped symbols).
pub fn spanish_to_kokoro_ipa(text: &str) -> String {
    let expanded = expand_numbers(text, KokoroLanguage::Spanish);
    phonemize_text(&expanded, spanish_word_to_ipa)
}

fn spanish_word_to_ipa(raw: &str) -> String {
    let chars: Vec<char> = raw.to_lowercase().chars().collect();
    if chars.is_empty() {
        return String::new();
    }

    // Determine vowel positions and syllable starts (approximate Spanish syllabification).
    let mut syllables: Vec<(usize, bool)> = Vec::new(); // (char index of vowel, has_explicit_accent)
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        // Skip silent 'u' in qu / gu before e, i.
        if ch == 'u'
            && i > 0
            && matches!(chars[i - 1], 'q' | 'g')
            && chars
                .get(i + 1)
                .is_some_and(|n| matches!(n, 'e' | 'i' | 'é' | 'í'))
        {
            i += 1;
            continue;
        }
        if is_es_vowel(ch) {
            let accented = matches!(ch, 'á' | 'é' | 'í' | 'ó' | 'ú');
            if let Some(last) = syllables.last_mut() {
                let prev_ch = chars[last.0];
                let contiguous = i == last.0 + 1;
                let diphthong = contiguous
                    && !accented
                    && !last.1
                    && !(is_es_strong_vowel(prev_ch) && is_es_strong_vowel(ch));
                if diphthong {
                    i += 1;
                    continue;
                }
            }
            syllables.push((i, accented));
        }
        i += 1;
    }

    let stressed_vowel_idx = if let Some((idx, _)) = syllables.iter().find(|(_, acc)| *acc) {
        Some(*idx)
    } else if syllables.len() == 1 {
        None
    } else if syllables.len() > 1 {
        let last = chars[chars.len() - 1];
        if is_es_vowel(last) || matches!(last, 'n' | 's') {
            Some(syllables[syllables.len() - 2].0)
        } else {
            Some(syllables[syllables.len() - 1].0)
        }
    } else {
        None
    };

    let mut out = String::with_capacity(chars.len() * 2);
    let mut i = 0usize;
    let mut stress_placed = false;
    let stress_pending = stressed_vowel_idx.is_some();
    while i < chars.len() {
        let ch = chars[i];
        let prev = i.checked_sub(1).map(|k| chars[k]);
        let next = chars.get(i + 1).copied();
        let next2 = chars.get(i + 2).copied();

        if stress_pending
            && !stress_placed
            && let Some(sv) = stressed_vowel_idx
            && i == sv
        {
            // Move stress mark before the syllable onset (preceding single consonant if any).
            if let Some(last_ch) = out.chars().last()
                && !is_es_vowel(last_ch)
                && matches!(
                    last_ch,
                    'p' | 'b'
                        | 't'
                        | 'd'
                        | 'k'
                        | 'ɡ'
                        | 'f'
                        | 's'
                        | 'z'
                        | 'θ'
                        | 'x'
                        | 'm'
                        | 'n'
                        | 'ɲ'
                        | 'l'
                        | 'ʎ'
                        | 'ʝ'
                        | 'r'
                        | 'ɾ'
                        | 'ʧ'
                        | 'β'
                        | 'ð'
                        | 'ɣ'
                )
            {
                let cut = out.len() - last_ch.len_utf8();
                out.insert(cut, 'ˈ');
            } else {
                out.push('ˈ');
            }
            stress_placed = true;
        }

        if is_es_vowel(ch) {
            out.push(strip_es_accent(ch));
            i += 1;
            continue;
        }

        match ch {
            'h' => {
                // Silent in Spanish.
            }
            'ñ' => out.push('ɲ'),
            'c' => {
                if next == Some('h') {
                    out.push('ʧ');
                    i += 1;
                } else if matches!(next, Some('e' | 'i' | 'é' | 'í')) {
                    out.push('θ');
                } else {
                    out.push('k');
                }
            }
            'q' => {
                out.push('k');
                if next == Some('u') && matches!(next2, Some('e' | 'i' | 'é' | 'í')) {
                    i += 1;
                }
            }
            'g' => {
                if matches!(next, Some('e' | 'i' | 'é' | 'í')) {
                    out.push('x');
                } else if next == Some('u') && matches!(next2, Some('e' | 'i' | 'é' | 'í')) {
                    out.push(if prev.is_some_and(is_es_vowel) {
                        'ɣ'
                    } else {
                        'ɡ'
                    });
                    i += 1;
                } else {
                    out.push(if prev.is_some_and(is_es_vowel) {
                        'ɣ'
                    } else {
                        'ɡ'
                    });
                }
            }
            'j' => out.push('x'),
            'z' => out.push('θ'),
            'l' => {
                if next == Some('l') {
                    out.push('ʝ');
                    i += 1;
                } else {
                    out.push('l');
                }
            }
            'r' => {
                if next == Some('r') {
                    out.push('r');
                    i += 1;
                } else if prev.is_none() || matches!(prev, Some('l' | 'n' | 's')) {
                    out.push('r');
                } else {
                    out.push('ɾ');
                }
            }
            'b' | 'v' => {
                if prev.is_some_and(is_es_vowel) && next.is_some_and(is_es_vowel) {
                    out.push('β');
                } else {
                    out.push('b');
                }
            }
            'd' => {
                if prev.is_some_and(is_es_vowel) {
                    out.push('ð');
                } else {
                    out.push('d');
                }
            }
            'x' => out.push_str("ks"),
            'y' => {
                if next.is_none() && prev.is_some_and(is_es_vowel)
                    || (prev.is_none() && next.is_none())
                {
                    out.push('i');
                } else {
                    out.push('ʝ');
                }
            }
            'w' => out.push('w'),
            'p' | 't' | 'k' | 'f' | 's' | 'm' | 'n' => out.push(ch),
            _ => {}
        }
        i += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// Italian (`it`) — deterministic orthography -> Kokoro IPA
// ---------------------------------------------------------------------------

fn is_it_vowel(ch: char) -> bool {
    matches!(
        ch,
        'a' | 'e' | 'i' | 'o' | 'u' | 'à' | 'è' | 'é' | 'ì' | 'ò' | 'ó' | 'ù'
    )
}

/// Converts Italian text into Kokoro IPA (zero eSpeak, zero dropped symbols).
pub fn italian_to_kokoro_ipa(text: &str) -> String {
    let expanded = expand_numbers(text, KokoroLanguage::Italian);
    phonemize_text(&expanded, italian_word_to_ipa)
}

fn italian_word_to_ipa(raw: &str) -> String {
    let chars: Vec<char> = raw.to_lowercase().chars().collect();
    if chars.is_empty() {
        return String::new();
    }

    // Locate vowel nucleus positions (approximate stress placement).
    let mut vowels: Vec<(usize, bool)> = Vec::new();
    for (idx, &ch) in chars.iter().enumerate() {
        if is_it_vowel(ch) {
            let accented = matches!(ch, 'à' | 'è' | 'é' | 'ì' | 'ò' | 'ó' | 'ù');
            // Skip orthographic 'i' in cia/gio/scia/gli when followed by another vowel.
            let silent_i = ch == 'i'
                && idx > 0
                && matches!(chars[idx - 1], 'c' | 'g')
                && chars.get(idx + 1).is_some_and(|n| is_it_vowel(*n));
            if !silent_i {
                vowels.push((idx, accented));
            }
        }
    }
    let stressed_idx = if let Some((idx, _)) = vowels.iter().find(|(_, acc)| *acc) {
        Some(*idx)
    } else if vowels.len() >= 2 {
        Some(vowels[vowels.len() - 2].0)
    } else {
        None
    };

    let mut out = String::with_capacity(chars.len() * 2);
    let mut i = 0usize;
    let mut stress_placed = false;
    while i < chars.len() {
        let ch = chars[i];
        let prev = i.checked_sub(1).map(|k| chars[k]);
        let next = chars.get(i + 1).copied();
        let next2 = chars.get(i + 2).copied();

        if !stress_placed && stressed_idx == Some(i) {
            if let Some(last_ch) = out.chars().last()
                && !matches!(last_ch, 'a' | 'e' | 'ɛ' | 'i' | 'o' | 'ɔ' | 'u')
            {
                let cut = out.len() - last_ch.len_utf8();
                out.insert(cut, 'ˈ');
            } else {
                out.push('ˈ');
            }
            stress_placed = true;
        }

        match ch {
            'a' | 'à' => out.push('a'),
            'è' => out.push('ɛ'),
            'é' | 'e' => out.push('e'),
            'i' | 'ì' => out.push('i'),
            'ò' => out.push('ɔ'),
            'ó' | 'o' => out.push('o'),
            'u' | 'ù' => out.push('u'),
            'h' => {}
            'c' => {
                if next == Some('h') {
                    out.push('k');
                    i += 1;
                } else if matches!(next, Some('e' | 'i' | 'è' | 'é' | 'ì')) {
                    out.push('ʧ');
                    if next == Some('i') && next2.is_some_and(is_it_vowel) {
                        i += 1;
                    }
                } else {
                    out.push('k');
                }
            }
            'g' => {
                if next == Some('h') {
                    out.push('ɡ');
                    i += 1;
                } else if next == Some('n') {
                    out.push('ɲ');
                    i += 1;
                } else if next == Some('l') && next2 == Some('i') {
                    out.push('ʎ');
                    i += 2;
                } else if matches!(next, Some('e' | 'i' | 'è' | 'é' | 'ì')) {
                    out.push('ʤ');
                    if next == Some('i') && next2.is_some_and(is_it_vowel) {
                        i += 1;
                    }
                } else {
                    out.push('ɡ');
                }
            }
            's' => {
                if next == Some('c') && matches!(next2, Some('e' | 'i' | 'è' | 'é' | 'ì')) {
                    out.push('ʃ');
                    i += 1;
                    if next2 == Some('i') && chars.get(i + 2).is_some_and(|n| is_it_vowel(*n)) {
                        i += 1;
                    }
                } else if prev.is_some_and(is_it_vowel) && next.is_some_and(is_it_vowel) {
                    out.push('z');
                } else {
                    out.push('s');
                }
            }
            'q' => {
                out.push('k');
                if next == Some('u') {
                    out.push('w');
                    i += 1;
                }
            }
            'z' => {
                if prev.is_none() || (prev == Some('z')) {
                    out.push('ʦ');
                } else {
                    out.push('ʣ');
                }
            }
            'p' | 'b' | 't' | 'd' | 'k' | 'f' | 'v' | 'm' | 'n' | 'l' | 'r' | 'w' => {
                out.push(ch);
            }
            'x' => out.push_str("ks"),
            'y' => out.push('i'),
            'j' => out.push('j'),
            _ => {}
        }
        i += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// Brazilian Portuguese (`pt-BR`) — rule-based orthography -> Kokoro IPA
// ---------------------------------------------------------------------------

fn is_pt_vowel(ch: char) -> bool {
    matches!(
        ch,
        'a' | 'e'
            | 'i'
            | 'o'
            | 'u'
            | 'á'
            | 'à'
            | 'â'
            | 'ã'
            | 'é'
            | 'ê'
            | 'í'
            | 'ó'
            | 'ô'
            | 'õ'
            | 'ú'
    )
}

/// Converts Brazilian Portuguese text into Kokoro IPA (zero eSpeak, zero dropped symbols).
pub fn portuguese_to_kokoro_ipa(text: &str) -> String {
    let expanded = expand_numbers(text, KokoroLanguage::PortugueseBr);
    phonemize_text(&expanded, portuguese_word_to_ipa)
}

fn portuguese_word_to_ipa(raw: &str) -> String {
    let chars: Vec<char> = raw.to_lowercase().chars().collect();
    if chars.is_empty() {
        return String::new();
    }

    let mut vowels: Vec<(usize, bool)> = Vec::new();
    for (idx, &ch) in chars.iter().enumerate() {
        if is_pt_vowel(ch) {
            let skip_silent_u = ch == 'u'
                && idx > 0
                && matches!(chars[idx - 1], 'q' | 'g')
                && chars
                    .get(idx + 1)
                    .is_some_and(|n| matches!(n, 'e' | 'i' | 'é' | 'ê' | 'í'));
            if !skip_silent_u {
                let accented = matches!(
                    ch,
                    'á' | 'à' | 'â' | 'ã' | 'é' | 'ê' | 'í' | 'ó' | 'ô' | 'õ' | 'ú'
                );
                vowels.push((idx, accented));
            }
        }
    }
    let stressed_idx = if let Some((idx, _)) = vowels.iter().find(|(_, acc)| *acc) {
        Some(*idx)
    } else if vowels.len() >= 2 {
        let end = chars[chars.len() - 1];
        if matches!(end, 'a' | 'e' | 'o' | 's' | 'm') {
            Some(vowels[vowels.len() - 2].0)
        } else {
            Some(vowels[vowels.len() - 1].0)
        }
    } else {
        None
    };

    let mut out = String::with_capacity(chars.len() * 2);
    let mut i = 0usize;
    let mut stress_placed = false;
    while i < chars.len() {
        let ch = chars[i];
        let prev = i.checked_sub(1).map(|k| chars[k]);
        let next = chars.get(i + 1).copied();
        let next2 = chars.get(i + 2).copied();

        if !stress_placed && stressed_idx == Some(i) {
            if let Some(last_ch) = out.chars().last()
                && !is_ipa_vowel(last_ch)
            {
                let cut = out.len() - last_ch.len_utf8();
                out.insert(cut, 'ˈ');
            } else {
                out.push('ˈ');
            }
            stress_placed = true;
        }

        if is_pt_vowel(ch) {
            // Nasal coda n/m before consonant or word-end.
            let nasal_coda = matches!(next, Some('m' | 'n'))
                && !next2.is_some_and(is_pt_vowel)
                && next2 != Some('h');
            let is_final = next.is_none();
            let is_unstressed = stressed_idx != Some(i);
            match ch {
                'ã' => {
                    out.push('ɐ');
                    out.push('\u{0303}');
                }
                'õ' => {
                    out.push('o');
                    out.push('\u{0303}');
                }
                'â' => out.push('ɐ'),
                'á' | 'à' | 'a' => {
                    if nasal_coda {
                        out.push('ɐ');
                        out.push('\u{0303}');
                        i += 1;
                    } else {
                        out.push('a');
                    }
                }
                'é' => out.push('ɛ'),
                'ê' => out.push('e'),
                'e' => {
                    if nasal_coda {
                        out.push('e');
                        out.push('\u{0303}');
                        i += 1;
                    } else if is_final && is_unstressed && vowels.len() > 1 {
                        out.push('i');
                    } else {
                        out.push('e');
                    }
                }
                'í' | 'i' => {
                    if nasal_coda {
                        out.push('i');
                        out.push('\u{0303}');
                        i += 1;
                    } else {
                        out.push('i');
                    }
                }
                'ó' => out.push('ɔ'),
                'ô' => out.push('o'),
                'o' => {
                    if nasal_coda {
                        out.push('o');
                        out.push('\u{0303}');
                        i += 1;
                    } else if is_final && is_unstressed && vowels.len() > 1 {
                        out.push('u');
                    } else {
                        out.push('o');
                    }
                }
                'ú' | 'u' => {
                    if nasal_coda {
                        out.push('u');
                        out.push('\u{0303}');
                        i += 1;
                    } else {
                        out.push('u');
                    }
                }
                _ => {}
            }
            i += 1;
            continue;
        }

        match ch {
            'h' => {}
            'ç' => out.push('s'),
            'c' => {
                if next == Some('h') {
                    out.push('ʃ');
                    i += 1;
                } else if matches!(next, Some('e' | 'i' | 'é' | 'ê' | 'í')) {
                    out.push('s');
                } else {
                    out.push('k');
                }
            }
            'q' => {
                out.push('k');
                if next == Some('u') && matches!(next2, Some('e' | 'i' | 'é' | 'ê' | 'í')) {
                    i += 1;
                }
            }
            'g' => {
                if matches!(next, Some('e' | 'i' | 'é' | 'ê' | 'í')) {
                    out.push('ʒ');
                } else if next == Some('u') && matches!(next2, Some('e' | 'i' | 'é' | 'ê' | 'í'))
                {
                    out.push('ɡ');
                    i += 1;
                } else {
                    out.push('ɡ');
                }
            }
            'j' => out.push('ʒ'),
            'n' => {
                if next == Some('h') {
                    out.push('ɲ');
                    i += 1;
                } else {
                    out.push('n');
                }
            }
            'l' => {
                if next == Some('h') {
                    out.push('ʎ');
                    i += 1;
                } else if next.is_none() || !next.is_some_and(is_pt_vowel) {
                    // Brazilian Portuguese vocalizes coda /l/ -> /w/.
                    out.push('w');
                } else {
                    out.push('l');
                }
            }
            'r' => {
                if next == Some('r') {
                    out.push('h');
                    i += 1;
                } else if prev.is_none() {
                    out.push('h');
                } else {
                    out.push('ɾ');
                }
            }
            't' => {
                if matches!(next, Some('i' | 'í'))
                    || (next == Some('e') && next2.is_none() && stressed_idx != Some(i + 1))
                {
                    out.push('ʧ');
                } else {
                    out.push('t');
                }
            }
            'd' => {
                if matches!(next, Some('i' | 'í'))
                    || (next == Some('e') && next2.is_none() && stressed_idx != Some(i + 1))
                {
                    out.push('ʤ');
                } else {
                    out.push('d');
                }
            }
            's' => {
                if next == Some('s') {
                    out.push('s');
                    i += 1;
                } else if prev.is_some_and(is_pt_vowel) && next.is_some_and(is_pt_vowel) {
                    out.push('z');
                } else {
                    out.push('s');
                }
            }
            'x' => out.push('ʃ'),
            'p' | 'b' | 'k' | 'f' | 'v' | 'm' | 'z' | 'w' => out.push(ch),
            _ => {}
        }
        i += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// French (`fr`) — rule-based orthography -> Kokoro IPA
// ---------------------------------------------------------------------------

fn is_fr_vowel(ch: char) -> bool {
    matches!(
        ch,
        'a' | 'e'
            | 'i'
            | 'o'
            | 'u'
            | 'y'
            | 'à'
            | 'â'
            | 'é'
            | 'è'
            | 'ê'
            | 'ë'
            | 'î'
            | 'ï'
            | 'ô'
            | 'ù'
            | 'û'
            | 'ü'
            | 'œ'
            | 'æ'
    )
}

/// Converts French text into Kokoro IPA (zero eSpeak, zero dropped symbols).
pub fn french_to_kokoro_ipa(text: &str) -> String {
    let expanded = expand_numbers(text, KokoroLanguage::French);
    phonemize_text(&expanded, french_word_to_ipa)
}

fn french_word_to_ipa(raw: &str) -> String {
    let chars: Vec<char> = raw.to_lowercase().chars().collect();
    if chars.is_empty() {
        return String::new();
    }

    // Common short closed-class words and high-frequency exceptions.
    let lower: String = chars.iter().collect();
    match lower.as_str() {
        "et" => return "e".into(),
        "est" => return "ɛ".into(),
        "es" => return "ɛ".into(),
        "les" => return "le".into(),
        "des" => return "de".into(),
        "mes" => return "me".into(),
        "tes" => return "te".into(),
        "ses" => return "se".into(),
        "ces" => return "se".into(),
        "dans" => return "dɑ\u{0303}".into(),
        "un" => return "œ\u{0303}".into(),
        "une" => return "yn".into(),
        "vous" => return "vu".into(),
        "nous" => return "nu".into(),
        "tout" => return "tu".into(),
        "estce" => return "ɛs".into(),
        "bonjour" => return "bɔ\u{0303}ʒuʁ".into(),
        "merci" => return "mɛʁsi".into(),
        "oui" => return "wi".into(),
        "non" => return "nɔ\u{0303}".into(),
        _ => {}
    }

    let mut out = String::with_capacity(chars.len() * 2);
    let mut i = 0usize;
    let len = chars.len();
    while i < len {
        let ch = chars[i];
        let prev = i.checked_sub(1).map(|k| chars[k]);
        let next = chars.get(i + 1).copied();
        let next2 = chars.get(i + 2).copied();
        let next3 = chars.get(i + 3).copied();

        // Word-final `-er` (first-group verbs/common nouns) -> /e/.
        if ch == 'e' && next == Some('r') && i + 2 == len && len > 3 {
            out.push('e');
            break;
        }
        // Word-final silent 'e' (keep if single-syllable word like "le", "de", "je", "ne", "me", "te", "se", "ce").
        if ch == 'e' && i + 1 == len && len > 2 {
            break;
        }
        // Word-final silent consonants (except c, r, f, l).
        if i + 1 == len
            && !is_fr_vowel(ch)
            && matches!(ch, 'd' | 'g' | 'h' | 'p' | 's' | 't' | 'x' | 'z')
        {
            break;
        }

        // Trigraphs
        if ch == 'e' && next == Some('a') && next2 == Some('u') {
            out.push('o');
            i += 3;
            continue;
        }
        if matches!(ch, 'a' | 'e')
            && next == Some('i')
            && matches!(next2, Some('n' | 'm'))
            && !next3.is_some_and(is_fr_vowel)
            && next3 != next2
        {
            out.push('ɛ');
            out.push('\u{0303}');
            i += 3;
            continue;
        }
        if ch == 'o' && next == Some('e') && next2 == Some('u') {
            out.push('ø');
            i += 3;
            continue;
        }
        if ch == 'i' && next == Some('l') && next2 == Some('l') && prev.is_some_and(is_fr_vowel) {
            out.push('j');
            i += 3;
            continue;
        }

        // Digraphs (vowels & nasals)
        if ch == 'o' && next == Some('u') {
            out.push('u');
            i += 2;
            continue;
        }
        if ch == 'o' && next == Some('i') {
            out.push_str("wa");
            i += 2;
            continue;
        }
        if ch == 'a' && next == Some('u') {
            out.push('o');
            i += 2;
            continue;
        }
        if matches!(ch, 'a' | 'e') && next == Some('i') {
            out.push('ɛ');
            i += 2;
            continue;
        }
        if ch == 'e' && next == Some('u') {
            out.push('ø');
            i += 2;
            continue;
        }
        if matches!(ch, 'a' | 'e')
            && matches!(next, Some('n' | 'm'))
            && !next2.is_some_and(is_fr_vowel)
            && next2 != next
        {
            out.push('ɑ');
            out.push('\u{0303}');
            i += 2;
            continue;
        }
        if matches!(ch, 'i' | 'y')
            && matches!(next, Some('n' | 'm'))
            && !next2.is_some_and(is_fr_vowel)
            && next2 != next
        {
            out.push('ɛ');
            out.push('\u{0303}');
            i += 2;
            continue;
        }
        if ch == 'o'
            && matches!(next, Some('n' | 'm'))
            && !next2.is_some_and(is_fr_vowel)
            && next2 != next
        {
            out.push('ɔ');
            out.push('\u{0303}');
            i += 2;
            continue;
        }
        if ch == 'u'
            && matches!(next, Some('n' | 'm'))
            && !next2.is_some_and(is_fr_vowel)
            && next2 != next
        {
            out.push('œ');
            out.push('\u{0303}');
            i += 2;
            continue;
        }

        // Single vowels
        if is_fr_vowel(ch) {
            match ch {
                'a' | 'à' | 'â' => out.push('a'),
                'é' => out.push('e'),
                'è' | 'ê' | 'ë' => out.push('ɛ'),
                'e' => out.push('ə'),
                'i' | 'î' | 'ï' | 'y' => out.push('i'),
                'o' | 'ô' => out.push('o'),
                'u' | 'ù' | 'û' | 'ü' => out.push('y'),
                'œ' => out.push('œ'),
                'æ' => out.push('e'),
                _ => {}
            }
            i += 1;
            continue;
        }

        // Consonants
        match ch {
            'h' => {}
            'ç' => out.push('s'),
            'c' => {
                if next == Some('h') {
                    out.push('ʃ');
                    i += 1;
                } else if matches!(
                    next,
                    Some('e' | 'i' | 'y' | 'é' | 'è' | 'ê' | 'ë' | 'î' | 'ï')
                ) {
                    out.push('s');
                } else {
                    out.push('k');
                }
            }
            'p' => {
                if next == Some('h') {
                    out.push('f');
                    i += 1;
                } else {
                    out.push('p');
                }
            }
            'q' => {
                out.push('k');
                if next == Some('u') {
                    i += 1;
                }
            }
            'g' => {
                if next == Some('n') {
                    out.push('ɲ');
                    i += 1;
                } else if matches!(
                    next,
                    Some('e' | 'i' | 'y' | 'é' | 'è' | 'ê' | 'ë' | 'î' | 'ï')
                ) {
                    out.push('ʒ');
                } else {
                    out.push('ɡ');
                }
            }
            'j' => out.push('ʒ'),
            'r' => {
                out.push('ʁ');
                if next == Some('r') {
                    i += 1;
                }
            }
            's' => {
                if next == Some('s') {
                    out.push('s');
                    i += 1;
                } else if prev.is_some_and(is_fr_vowel) && next.is_some_and(is_fr_vowel) {
                    out.push('z');
                } else {
                    out.push('s');
                }
            }
            'x' => out.push_str("ks"),
            'b' | 'd' | 'f' | 'k' | 'l' | 'm' | 'n' | 't' | 'v' | 'w' | 'z' => {
                out.push(ch);
                // Collapse doubled consonants.
                if next == Some(ch) {
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// Multilingual number verbalization (integers, decimals, percentages)
// ---------------------------------------------------------------------------

/// Replaces integers, decimals (`1.5` / `1,5`), and percentages (`50%` / `12,5 %`) with
/// spoken words for `es`, `fr`, `it`, and `pt-BR`.
pub fn expand_numbers(text: &str, lang: KokoroLanguage) -> String {
    if matches!(lang, KokoroLanguage::EnglishUs | KokoroLanguage::EnglishGb)
        || !text.chars().any(|c| c.is_ascii_digit())
    {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 32);
    let mut i = 0usize;

    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            let int_start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            let int_str: String = chars[int_start..i].iter().collect();

            // Check optional decimal fraction separated by '.' or ',' followed directly by digits.
            let frac_str = if i + 1 < chars.len()
                && matches!(chars[i], '.' | ',')
                && chars[i + 1].is_ascii_digit()
            {
                let sep_idx = i;
                let mut j = sep_idx + 1;
                while j < chars.len() && chars[j].is_ascii_digit() {
                    j += 1;
                }
                let frac: String = chars[sep_idx + 1..j].iter().collect();
                i = j;
                Some(frac)
            } else {
                None
            };

            // Check optional trailing '%' (allowing spaces between number and '%').
            let mut k = i;
            while k < chars.len() && chars[k] == ' ' {
                k += 1;
            }
            let is_percent = if k < chars.len() && chars[k] == '%' {
                i = k + 1;
                true
            } else {
                false
            };

            if !out.is_empty() && out.chars().last().is_some_and(|c| c.is_alphanumeric()) {
                out.push(' ');
            }
            out.push_str(&spell_number(
                &int_str,
                frac_str.as_deref(),
                is_percent,
                lang,
            ));
            if i < chars.len() && chars[i].is_alphanumeric() {
                out.push(' ');
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn spell_number(
    int_str: &str,
    frac_str: Option<&str>,
    is_percent: bool,
    lang: KokoroLanguage,
) -> String {
    let mut parts = Vec::new();
    let trimmed_int = int_str.trim_start_matches('0');
    let int_val = if trimmed_int.is_empty() {
        Some(0u64)
    } else if trimmed_int.len() <= 12 {
        trimmed_int.parse::<u64>().ok()
    } else {
        None
    };

    match int_val {
        Some(n) => parts.push(spell_cardinal(n, lang)),
        None => parts.push(spell_digits(int_str, lang)),
    }

    if let Some(frac) = frac_str {
        let dec_word = match lang {
            KokoroLanguage::Spanish => "coma",
            KokoroLanguage::French => "virgule",
            KokoroLanguage::Italian => "virgola",
            KokoroLanguage::PortugueseBr => "vírgula",
            _ => "point",
        };
        parts.push(dec_word.to_string());
        if frac.len() <= 2
            && !frac.starts_with('0')
            && let Ok(n) = frac.parse::<u64>()
        {
            parts.push(spell_cardinal(n, lang));
        } else {
            parts.push(spell_digits(frac, lang));
        }
    }

    if is_percent {
        let pct = match lang {
            KokoroLanguage::Spanish => "por ciento",
            KokoroLanguage::French => "pour cent",
            KokoroLanguage::Italian => "per cento",
            KokoroLanguage::PortugueseBr => "por cento",
            _ => "percent",
        };
        parts.push(pct.to_string());
    }

    parts.join(" ")
}

fn spell_digits(digits: &str, lang: KokoroLanguage) -> String {
    digits
        .chars()
        .filter_map(|c| c.to_digit(10))
        .map(|d| spell_cardinal(u64::from(d), lang))
        .collect::<Vec<_>>()
        .join(" ")
}

fn spell_cardinal(n: u64, lang: KokoroLanguage) -> String {
    match lang {
        KokoroLanguage::Spanish => spell_es(n),
        KokoroLanguage::French => spell_fr(n),
        KokoroLanguage::Italian => spell_it(n),
        KokoroLanguage::PortugueseBr => spell_pt(n),
        _ => n.to_string(),
    }
}

fn spell_es(n: u64) -> String {
    const ONES: &[&str] = &[
        "cero",
        "uno",
        "dos",
        "tres",
        "cuatro",
        "cinco",
        "seis",
        "siete",
        "ocho",
        "nueve",
        "diez",
        "once",
        "doce",
        "trece",
        "catorce",
        "quince",
        "dieciséis",
        "diecisiete",
        "dieciocho",
        "diecinueve",
        "veinte",
        "veintiuno",
        "veintidós",
        "veintitrés",
        "veinticuatro",
        "veinticinco",
        "veintiséis",
        "veintisiete",
        "veintiocho",
        "veintinueve",
    ];
    const TENS: &[&str] = &[
        "",
        "",
        "",
        "treinta",
        "cuarenta",
        "cincuenta",
        "sesenta",
        "setenta",
        "ochenta",
        "noventa",
    ];
    const HUNDREDS: &[&str] = &[
        "",
        "ciento",
        "doscientos",
        "trescientos",
        "cuatrocientos",
        "quinientos",
        "seiscientos",
        "setecientos",
        "ochocientos",
        "novecientos",
    ];
    if n < 30 {
        return ONES[n as usize].to_string();
    }
    if n < 100 {
        let t = (n / 10) as usize;
        let r = n % 10;
        return if r == 0 {
            TENS[t].to_string()
        } else {
            format!("{} y {}", TENS[t], ONES[r as usize])
        };
    }
    if n == 100 {
        return "cien".to_string();
    }
    if n < 1_000 {
        let h = (n / 100) as usize;
        let r = n % 100;
        return if r == 0 {
            HUNDREDS[h].to_string()
        } else {
            format!("{} {}", HUNDREDS[h], spell_es(r))
        };
    }
    if n < 1_000_000 {
        let th = n / 1_000;
        let r = n % 1_000;
        let prefix = if th == 1 {
            "mil".to_string()
        } else {
            format!("{} mil", spell_es(th))
        };
        return if r == 0 {
            prefix
        } else {
            format!("{prefix} {}", spell_es(r))
        };
    }
    let m = n / 1_000_000;
    let r = n % 1_000_000;
    let prefix = if m == 1 {
        "un millón".to_string()
    } else {
        format!("{} millones", spell_es(m))
    };
    if r == 0 {
        prefix
    } else {
        format!("{prefix} {}", spell_es(r))
    }
}

fn spell_fr(n: u64) -> String {
    const ONES: &[&str] = &[
        "zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix",
        "onze", "douze", "treize", "quatorze", "quinze", "seize",
    ];
    const TENS: &[&str] = &[
        "",
        "",
        "vingt",
        "trente",
        "quarante",
        "cinquante",
        "soixante",
    ];
    if n < 17 {
        return ONES[n as usize].to_string();
    }
    if n < 20 {
        return format!("dix-{}", ONES[(n - 10) as usize]);
    }
    if n < 70 {
        let t = (n / 10) as usize;
        let r = n % 10;
        return match r {
            0 => TENS[t].to_string(),
            1 => format!("{} et un", TENS[t]),
            _ => format!("{}-{}", TENS[t], ONES[r as usize]),
        };
    }
    if n < 80 {
        let r = n - 60;
        return match r {
            11 => "soixante et onze".to_string(),
            _ => format!("soixante-{}", spell_fr(r)),
        };
    }
    if n == 80 {
        return "quatre-vingts".to_string();
    }
    if n < 100 {
        return format!("quatre-vingt-{}", spell_fr(n - 80));
    }
    if n < 1_000 {
        let h = n / 100;
        let r = n % 100;
        let prefix = if h == 1 {
            "cent".to_string()
        } else if r == 0 {
            format!("{} cents", ONES[h as usize])
        } else {
            format!("{} cent", ONES[h as usize])
        };
        return if r == 0 {
            prefix
        } else {
            format!("{prefix} {}", spell_fr(r))
        };
    }
    if n < 1_000_000 {
        let th = n / 1_000;
        let r = n % 1_000;
        let prefix = if th == 1 {
            "mille".to_string()
        } else {
            format!("{} mille", spell_fr(th))
        };
        return if r == 0 {
            prefix
        } else {
            format!("{prefix} {}", spell_fr(r))
        };
    }
    if n < 1_000_000_000 {
        let m = n / 1_000_000;
        let r = n % 1_000_000;
        let prefix = if m == 1 {
            "un million".to_string()
        } else {
            format!("{} millions", spell_fr(m))
        };
        return if r == 0 {
            prefix
        } else {
            format!("{prefix} {}", spell_fr(r))
        };
    }
    let b = n / 1_000_000_000;
    let r = n % 1_000_000_000;
    let prefix = if b == 1 {
        "un milliard".to_string()
    } else {
        format!("{} milliards", spell_fr(b))
    };
    if r == 0 {
        prefix
    } else {
        format!("{prefix} {}", spell_fr(r))
    }
}

fn spell_it(n: u64) -> String {
    const ONES: &[&str] = &[
        "zero",
        "uno",
        "due",
        "tre",
        "quattro",
        "cinque",
        "sei",
        "sette",
        "otto",
        "nove",
        "dieci",
        "undici",
        "dodici",
        "tredici",
        "quattordici",
        "quindici",
        "sedici",
        "diciassette",
        "diciotto",
        "diciannove",
    ];
    const TENS: &[&str] = &[
        "",
        "",
        "venti",
        "trenta",
        "quaranta",
        "cinquanta",
        "sessanta",
        "settanta",
        "ottanta",
        "novanta",
    ];
    if n < 20 {
        return ONES[n as usize].to_string();
    }
    if n < 100 {
        let t = (n / 10) as usize;
        let r = n % 10;
        if r == 0 {
            return TENS[t].to_string();
        }
        let stem = if matches!(r, 1 | 8) {
            &TENS[t][..TENS[t].len() - 1]
        } else {
            TENS[t]
        };
        return format!("{stem}{}", ONES[r as usize]);
    }
    if n < 1_000 {
        let h = n / 100;
        let r = n % 100;
        let prefix = if h == 1 {
            "cento".to_string()
        } else {
            format!("{}cento", ONES[h as usize])
        };
        return if r == 0 {
            prefix
        } else {
            format!("{prefix}{}", spell_it(r))
        };
    }
    if n < 1_000_000 {
        let th = n / 1_000;
        let r = n % 1_000;
        let prefix = if th == 1 {
            "mille".to_string()
        } else {
            format!("{}mila", spell_it(th))
        };
        return if r == 0 {
            prefix
        } else {
            format!("{prefix}{}", spell_it(r))
        };
    }
    if n < 1_000_000_000 {
        let m = n / 1_000_000;
        let r = n % 1_000_000;
        let prefix = if m == 1 {
            "un milione".to_string()
        } else {
            format!("{} milioni", spell_it(m))
        };
        return if r == 0 {
            prefix
        } else {
            format!("{prefix} {}", spell_it(r))
        };
    }
    let b = n / 1_000_000_000;
    let r = n % 1_000_000_000;
    let prefix = if b == 1 {
        "un miliardo".to_string()
    } else {
        format!("{} miliardi", spell_it(b))
    };
    if r == 0 {
        prefix
    } else {
        format!("{prefix} {}", spell_it(r))
    }
}

fn spell_pt(n: u64) -> String {
    const ONES: &[&str] = &[
        "zero",
        "um",
        "dois",
        "três",
        "quatro",
        "cinco",
        "seis",
        "sete",
        "oito",
        "nove",
        "dez",
        "onze",
        "doze",
        "treze",
        "quatorze",
        "quinze",
        "dezesseis",
        "dezessete",
        "dezoito",
        "dezenove",
    ];
    const TENS: &[&str] = &[
        "",
        "",
        "vinte",
        "trinta",
        "quarenta",
        "cinquenta",
        "sessenta",
        "setenta",
        "oitenta",
        "noventa",
    ];
    const HUNDREDS: &[&str] = &[
        "",
        "cento",
        "duzentos",
        "trezentos",
        "quatrocentos",
        "quinhentos",
        "seiscentos",
        "setecentos",
        "oitocentos",
        "novecentos",
    ];
    if n < 20 {
        return ONES[n as usize].to_string();
    }
    if n < 100 {
        let t = (n / 10) as usize;
        let r = n % 10;
        return if r == 0 {
            TENS[t].to_string()
        } else {
            format!("{} e {}", TENS[t], ONES[r as usize])
        };
    }
    if n == 100 {
        return "cem".to_string();
    }
    if n < 1_000 {
        let h = (n / 100) as usize;
        let r = n % 100;
        return if r == 0 {
            HUNDREDS[h].to_string()
        } else {
            format!("{} e {}", HUNDREDS[h], spell_pt(r))
        };
    }
    if n < 1_000_000 {
        let th = n / 1_000;
        let r = n % 1_000;
        let prefix = if th == 1 {
            "mil".to_string()
        } else {
            format!("{} mil", spell_pt(th))
        };
        return if r == 0 {
            prefix
        } else if r < 100 || r.is_multiple_of(100) {
            format!("{prefix} e {}", spell_pt(r))
        } else {
            format!("{prefix} {}", spell_pt(r))
        };
    }
    if n < 1_000_000_000 {
        let m = n / 1_000_000;
        let r = n % 1_000_000;
        let prefix = if m == 1 {
            "um milhão".to_string()
        } else {
            format!("{} milhões", spell_pt(m))
        };
        return if r == 0 {
            prefix
        } else {
            format!("{prefix} {}", spell_pt(r))
        };
    }
    let b = n / 1_000_000_000;
    let r = n % 1_000_000_000;
    let prefix = if b == 1 {
        "um bilhão".to_string()
    } else {
        format!("{} bilhões", spell_pt(b))
    };
    if r == 0 {
        prefix
    } else {
        format!("{prefix} {}", spell_pt(r))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::english::ipa::tokenize_kokoro_ipa;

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

    fn assert_zero_drops(ipa: &str, vocab: &HashMap<char, i64>) {
        assert!(!ipa.is_empty(), "empty IPA");
        let (ids, dropped) = tokenize_kokoro_ipa(ipa, vocab);
        assert!(
            dropped.is_empty(),
            "dropped {dropped:?} from Kokoro IPA {ipa:?}"
        );
        assert!(!ids.is_empty());
    }

    #[test]
    fn voice_prefix_routing_and_language_listing() {
        assert_eq!(
            KokoroLanguage::from_voice("af_heart"),
            KokoroLanguage::EnglishUs
        );
        assert_eq!(
            KokoroLanguage::from_voice("bm_george"),
            KokoroLanguage::EnglishGb
        );
        assert_eq!(
            KokoroLanguage::from_voice("ef_dora"),
            KokoroLanguage::Spanish
        );
        assert_eq!(
            KokoroLanguage::from_voice("ff_siwis"),
            KokoroLanguage::French
        );
        assert_eq!(
            KokoroLanguage::from_voice("if_sara"),
            KokoroLanguage::Italian
        );
        assert_eq!(
            KokoroLanguage::from_voice("pf_dora"),
            KokoroLanguage::PortugueseBr
        );

        let voices = vec![
            "af_heart".into(),
            "bf_emma".into(),
            "ef_dora".into(),
            "ff_siwis".into(),
            "if_sara".into(),
            "pf_dora".into(),
        ];
        assert_eq!(
            KokoroLanguage::list_for_voices(&voices),
            vec!["en-US", "en-GB", "es", "fr", "it", "pt-BR"]
        );
    }

    #[test]
    fn british_english_adapts_rhoticity_flap_goat_and_bath() {
        let vocab = kokoro_v1_vocab();
        let gb = adapt_us_to_british_ipa(
            "bˈʌɾəɹ həlˈO kˈɑɹ bˈæθ wˈɜɹld",
            "butter hello car bath world",
        );
        assert_eq!(gb, "bˈʌtə həlˈQ kˈɑː bˈɑːθ wˈɜːld");
        assert_zero_drops(&gb, &vocab);

        // Linking /r/ before a vowel is preserved.
        assert_eq!(adapt_us_to_british_ipa("vˈɛɹi", "very"), "vˈɛɹi");
    }

    #[test]
    fn spanish_phonemizer_covers_rules_with_zero_vocab_drops() {
        let vocab = kokoro_v1_vocab();
        let samples = [
            "¡Hola, mundo! ¿Cómo estás?",
            "El niño corre rápido por la calle.",
            "Quiero agua fría y café con leche.",
            "Gracias por visitar España.",
        ];
        for s in samples {
            let ipa = spanish_to_kokoro_ipa(s);
            assert_zero_drops(&ipa, &vocab);
        }
        assert!(spanish_to_kokoro_ipa("niño").contains('ɲ'));
        assert!(
            spanish_to_kokoro_ipa("hola").starts_with('ˈ')
                || spanish_to_kokoro_ipa("hola").starts_with('o')
        );
        assert!(spanish_to_kokoro_ipa("chico").contains('ʧ'));
        assert!(spanish_to_kokoro_ipa("perro").contains('r'));
        assert!(spanish_to_kokoro_ipa("calle").contains('ʝ'));
    }

    #[test]
    fn italian_phonemizer_covers_rules_with_zero_vocab_drops() {
        let vocab = kokoro_v1_vocab();
        let samples = [
            "Ciao, come stai oggi?",
            "Buongiorno! Vorrei un caffè espresso, grazie.",
            "La famiglia mangia spaghetti con gli amici.",
            "Questa città è bellissima.",
        ];
        for s in samples {
            let ipa = italian_to_kokoro_ipa(s);
            assert_zero_drops(&ipa, &vocab);
        }
        assert!(italian_to_kokoro_ipa("ciao").contains('ʧ'));
        assert!(italian_to_kokoro_ipa("famiglia").contains('ʎ'));
        assert!(italian_to_kokoro_ipa("gnocchi").contains('ɲ'));
        assert!(italian_to_kokoro_ipa("scena").contains('ʃ'));
        assert!(italian_to_kokoro_ipa("gioco").contains('ʤ'));
    }

    #[test]
    fn portuguese_phonemizer_covers_rules_with_zero_vocab_drops() {
        let vocab = kokoro_v1_vocab();
        let samples = [
            "Olá! Tudo bem com você?",
            "O Brasil é um país lindo e grande.",
            "Bom dia, quero pão de queijo e café.",
            "A noite está muito tranquila em São Paulo.",
        ];
        for s in samples {
            let ipa = portuguese_to_kokoro_ipa(s);
            assert_zero_drops(&ipa, &vocab);
        }
        assert!(portuguese_to_kokoro_ipa("dia").contains('ʤ'));
        assert!(portuguese_to_kokoro_ipa("noite").contains('ʧ'));
        assert!(portuguese_to_kokoro_ipa("Brasil").ends_with('w'));
        assert!(portuguese_to_kokoro_ipa("banho").contains('ɲ'));
        assert!(portuguese_to_kokoro_ipa("filho").contains('ʎ'));
        assert!(portuguese_to_kokoro_ipa("pão").contains('\u{0303}'));
    }

    #[test]
    fn french_phonemizer_covers_rules_with_zero_vocab_drops() {
        let vocab = kokoro_v1_vocab();
        let samples = [
            "Bonjour! Comment allez-vous aujourd'hui?",
            "Merci beaucoup, c'est très gentil.",
            "Un croissant et un café s'il vous plaît.",
            "La maison est grande et lumineuse.",
        ];
        for s in samples {
            let ipa = french_to_kokoro_ipa(s);
            assert_zero_drops(&ipa, &vocab);
        }
        assert_eq!(french_to_kokoro_ipa("bonjour"), "bɔ\u{0303}ʒuʁ");
        assert!(french_to_kokoro_ipa("chat").starts_with('ʃ'));
        assert!(french_to_kokoro_ipa("eau").contains('o'));
        assert!(french_to_kokoro_ipa("maison").contains('z'));
        assert!(french_to_kokoro_ipa("montagne").contains('ɲ'));
    }

    #[test]
    fn multilingual_sentence_splitter_handles_inverted_punct_and_accents() {
        let s = sentences("¡Hola mundo! ¿Cómo estás hoy? Éste es un día bueno.");
        assert_eq!(
            s,
            vec!["¡Hola mundo!", "¿Cómo estás hoy?", "Éste es un día bueno."]
        );
    }

    #[test]
    fn expands_numbers_decimals_and_percentages_for_es_fr_it_pt() {
        let vocab = kokoro_v1_vocab();

        // Spanish
        assert_eq!(expand_numbers("0", KokoroLanguage::Spanish), "cero");
        assert_eq!(
            expand_numbers("42", KokoroLanguage::Spanish),
            "cuarenta y dos"
        );
        assert_eq!(expand_numbers("100", KokoroLanguage::Spanish), "cien");
        assert_eq!(
            expand_numbers("2025", KokoroLanguage::Spanish),
            "dos mil veinticinco"
        );
        assert_eq!(
            expand_numbers("3,14", KokoroLanguage::Spanish),
            "tres coma catorce"
        );
        assert_eq!(
            expand_numbers("3.05", KokoroLanguage::Spanish),
            "tres coma cero cinco"
        );
        assert_eq!(
            expand_numbers("50%", KokoroLanguage::Spanish),
            "cincuenta por ciento"
        );
        assert_zero_drops(&spanish_to_kokoro_ipa("Son 12,5% y 42 euros."), &vocab);

        // French
        assert_eq!(
            expand_numbers("71", KokoroLanguage::French),
            "soixante et onze"
        );
        assert_eq!(
            expand_numbers("80", KokoroLanguage::French),
            "quatre-vingts"
        );
        assert_eq!(
            expand_numbers("95", KokoroLanguage::French),
            "quatre-vingt-quinze"
        );
        assert_eq!(expand_numbers("200", KokoroLanguage::French), "deux cents");
        assert_eq!(
            expand_numbers("3,5%", KokoroLanguage::French),
            "trois virgule cinq pour cent"
        );
        assert_zero_drops(&french_to_kokoro_ipa("Il fait 21°C et 80%."), &vocab);

        // Italian
        assert_eq!(expand_numbers("21", KokoroLanguage::Italian), "ventuno");
        assert_eq!(expand_numbers("28", KokoroLanguage::Italian), "ventotto");
        assert_eq!(expand_numbers("1000", KokoroLanguage::Italian), "mille");
        assert_eq!(
            expand_numbers("12,5%", KokoroLanguage::Italian),
            "dodici virgola cinque per cento"
        );
        assert_zero_drops(&italian_to_kokoro_ipa("Costa 28 euro, sconto 15%."), &vocab);

        // Brazilian Portuguese
        assert_eq!(expand_numbers("100", KokoroLanguage::PortugueseBr), "cem");
        assert_eq!(
            expand_numbers("105", KokoroLanguage::PortugueseBr),
            "cento e cinco"
        );
        assert_eq!(
            expand_numbers("2025", KokoroLanguage::PortugueseBr),
            "dois mil e vinte e cinco"
        );
        assert_eq!(
            expand_numbers("9,5%", KokoroLanguage::PortugueseBr),
            "nove vírgula cinco por cento"
        );
        assert_zero_drops(
            &portuguese_to_kokoro_ipa("Temos 105 itens, 9,5% a mais."),
            &vocab,
        );

        // Unsupported voice prefix still falls back cleanly to EnglishUs.
        assert_eq!(
            KokoroLanguage::from_voice("jf_alpha"),
            KokoroLanguage::EnglishUs
        );
        assert_eq!(
            KokoroLanguage::from_voice("zf_xiaobei"),
            KokoroLanguage::EnglishUs
        );
        assert_eq!(
            KokoroLanguage::from_voice("hf_alpha"),
            KokoroLanguage::EnglishUs
        );
    }
}
