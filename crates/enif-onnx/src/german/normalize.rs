//! German text normalization (port of apptor's `normalize_de.py` and the text helpers of `text.py`,
//! Apache-2.0): abbreviations, clock times, money, ordinals before months, years and numbers in words,
//! unified quotes and dashes, and the split into words and punctuation.

use std::sync::LazyLock;

use fancy_regex::{Captures, Regex};
use unicode_normalization::UnicodeNormalization;

use super::math::speak_math;
use super::numbers::{cardinal, cardinal_str, ordinal, parse, year};
use super::re::{group, opt, re, sub};

const MONTHS: [&str; 12] = [
    "Januar",
    "Februar",
    "März",
    "April",
    "Mai",
    "Juni",
    "Juli",
    "August",
    "September",
    "Oktober",
    "November",
    "Dezember",
];
/// Replaced as written, in this order (`z.B.` before `z. B.`).
const ABBREVIATIONS: [(&str, &str); 25] = [
    ("z.B.", "zum Beispiel"),
    ("z. B.", "zum Beispiel"),
    ("d.h.", "das heißt"),
    ("d. h.", "das heißt"),
    ("u.a.", "unter anderem"),
    ("usw.", "und so weiter"),
    ("bzw.", "beziehungsweise"),
    ("ca.", "circa"),
    ("vgl.", "vergleiche"),
    ("evtl.", "eventuell"),
    ("ggf.", "gegebenenfalls"),
    ("inkl.", "inklusive"),
    ("Nr.", "Nummer"),
    ("Dr.", "Doktor"),
    ("Prof.", "Professor"),
    ("Str.", "Straße"),
    ("Hr.", "Herr"),
    ("Fr.", "Frau"),
    ("St.", "Sankt"),
    ("etc.", "et cetera"),
    ("Mio.", "Millionen"),
    ("Mrd.", "Milliarden"),
    ("km/h", "Kilometer pro Stunde"),
    ("€", " Euro"),
    ("%", " Prozent"),
];
/// After these words a day ordinal takes the dative ending (`am dritten Mai`).
const DATIVE: [&str; 9] = [
    "am", "vom", "zum", "im", "ab dem", "bis zum", "seit dem", "dem", "den",
];
/// Words before a `.` that do not end a sentence (`Dr.`, `z.`, `B.`).
const CHUNK_ABBREVIATIONS: [&str; 22] = [
    "dr", "prof", "nr", "str", "bzw", "ca", "usw", "vgl", "evtl", "ggf", "inkl", "hr", "fr", "st",
    "z", "b", "d", "h", "u", "a", "s", "o",
];
/// Punctuation the speech models have tokens for.
pub const PUNCTUATION: [char; 12] = [',', '.', '?', '!', ';', ':', '"', '\'', '(', ')', '—', '…'];
const QUOTES: [(char, char); 18] = [
    ('‘', '\''),
    ('’', '\''),
    ('‚', '\''),
    ('‛', '\''),
    ('`', '\''),
    ('´', '\''),
    ('“', '"'),
    ('”', '"'),
    ('„', '"'),
    ('‟', '"'),
    ('«', '"'),
    ('»', '"'),
    ('–', '—'),
    ('―', '—'),
    ('[', '('),
    ('{', '('),
    (']', ')'),
    ('}', ')'),
];

fn replace_abbreviations(text: &str) -> String {
    ABBREVIATIONS
        .iter()
        .fold(text.to_string(), |t, (short, long)| t.replace(short, long))
}

/// First of all, on the raw text: abbreviations, then formulas, LaTeX and symbols to words.
pub fn prepare(text: &str) -> String {
    speak_math(&replace_abbreviations(text))
}

fn time(hours: &str, minutes: &str) -> String {
    let (h, m) = (
        parse(hours).unwrap_or_default(),
        parse(minutes).unwrap_or_default(),
    );
    let mut text = if h == 1 {
        "ein Uhr".to_string()
    } else {
        format!("{} Uhr", cardinal(h))
    };
    if m > 0 {
        text.push(' ');
        text.push_str(&cardinal(m));
    }
    text
}

/// Numbers, dates, times and money in words.
pub fn normalize(text: &str) -> String {
    static CLOCK_UHR: LazyLock<Regex> = LazyLock::new(|| re(r"\b(\d{1,2}):(\d{2})\s*Uhr\b"));
    static CLOCK: LazyLock<Regex> = LazyLock::new(|| re(r"\b(\d{1,2}):(\d{2})\b"));
    static MONEY: LazyLock<Regex> = LazyLock::new(|| re(r"\b(\d+),(\d{2})\s*Euro\b"));
    static DATE: LazyLock<Regex> = LazyLock::new(|| {
        re(&format!(
            r"\b((?:[Aa]m|[Vv]om|[Zz]um|[Bb]is zum|[Ss]eit dem|[Aa]b dem) )?(\d{{1,2}})\. ({})\b",
            MONTHS.join("|")
        ))
    });
    static YEAR: LazyLock<Regex> = LazyLock::new(|| re(r"\b(1[1-9]\d\d)\b"));
    static DECIMAL: LazyLock<Regex> = LazyLock::new(|| re(r"(\d+),(\d+)"));
    static NEGATIVE: LazyLock<Regex> = LazyLock::new(|| re(r"(?<![\w-])-(\d+)"));
    static NUMBER: LazyLock<Regex> = LazyLock::new(|| re(r"\d+"));
    static LEADING_ONE: LazyLock<Regex> = LazyLock::new(|| re(r"\bein(hundert|tausend)"));
    static SPACES: LazyLock<Regex> = LazyLock::new(|| re(r"\s+"));

    let mut t = replace_abbreviations(text);
    t = sub(&CLOCK_UHR, &t, |c: &Captures<str>| {
        time(group(c, 1), group(c, 2))
    });
    t = sub(&CLOCK, &t, |c: &Captures<str>| {
        time(group(c, 1), group(c, 2))
    });
    t = sub(&MONEY, &t, |c: &Captures<str>| {
        let cents = parse(group(c, 2)).unwrap_or_default();
        let mut s = format!("{} Euro", cardinal_str(group(c, 1)));
        if cents > 0 {
            s.push(' ');
            s.push_str(&cardinal(cents));
        }
        s
    });
    t = sub(&DATE, &t, |c: &Captures<str>| {
        let prefix = opt(c, 1).unwrap_or_default();
        let mut word = ordinal(parse(group(c, 2)).unwrap_or_default());
        if DATIVE.contains(&prefix.trim().to_lowercase().as_str()) {
            word.push('n');
        }
        format!("{prefix}{word} {}", group(c, 3))
    });
    t = sub(&YEAR, &t, |c: &Captures<str>| {
        year(parse(group(c, 1)).unwrap_or_default())
    });
    t = sub(&DECIMAL, &t, |c: &Captures<str>| {
        let digits: Vec<String> = group(c, 2)
            .chars()
            .map(|d| cardinal_str(&d.to_string()))
            .collect();
        format!("{} Komma {}", cardinal_str(group(c, 1)), digits.join(" "))
    });
    t = sub(&NEGATIVE, &t, |c: &Captures<str>| {
        format!("minus {}", group(c, 1))
    });
    t = sub(&NUMBER, &t, |c: &Captures<str>| cardinal_str(group(c, 0)));
    t = t.replace("einstausend", "eintausend");
    t = sub(&LEADING_ONE, &t, "$1");
    sub(&SPACES, &t, " ").trim().to_string()
}

/// NFKC, unified quotes and brackets, `...` as `…`, dashes as `—`, single spaces.
pub fn normalize_text(text: &str) -> String {
    static ELLIPSIS: LazyLock<Regex> = LazyLock::new(|| re(r"\.{3,}"));
    static DASH: LazyLock<Regex> = LazyLock::new(|| re(r"-{2,}|\s-\s"));
    static SPACES: LazyLock<Regex> = LazyLock::new(|| re(r"\s+"));
    let t: String = text
        .nfkc()
        .map(|c| {
            QUOTES
                .iter()
                .find(|(from, _)| *from == c)
                .map_or(c, |(_, to)| *to)
        })
        .collect();
    let t = sub(&ELLIPSIS, &t, "…");
    let t = sub(&DASH, &t, "—");
    sub(&SPACES, &t, " ").trim().to_string()
}

/// A piece of normalized text: words to pronounce, or one punctuation mark.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Chunk {
    Words(String),
    Punctuation(char),
}

/// Splits normalized text into words and punctuation. Decimals, clock times, contractions, title
/// abbreviations and initialisms keep their marks inside the words.
pub fn chunks(text: &str) -> Vec<Chunk> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut start = 0;
    let push_words = |out: &mut Vec<Chunk>, piece: &[char]| {
        let s: String = piece.iter().collect();
        let s = s.trim();
        if !s.is_empty() {
            out.push(Chunk::Words(s.to_string()));
        }
    };
    for (i, &c) in chars.iter().enumerate() {
        if !PUNCTUATION.contains(&c) {
            continue;
        }
        let prev = i.checked_sub(1).map(|j| chars[j]);
        let next = chars.get(i + 1).copied();
        let alnum = |x: Option<char>| x.is_some_and(char::is_alphanumeric);
        let digit = |x: Option<char>| x.is_some_and(char::is_numeric);
        let alpha = |x: Option<char>| x.is_some_and(char::is_alphabetic);
        if c == '\'' && alnum(prev) && alnum(next) {
            continue;
        }
        if ".,:".contains(c) && digit(prev) && digit(next) {
            continue;
        }
        if c == '.' && digit(prev) && next == Some(' ') && alnum(chars.get(i + 2).copied()) {
            continue;
        }
        if c == '.' {
            let word: String = chars[..i]
                .iter()
                .rev()
                .take_while(|ch| ch.is_ascii_alphabetic())
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            if !word.is_empty() && CHUNK_ABBREVIATIONS.contains(&word.to_lowercase().as_str()) {
                continue;
            }
            if alpha(prev) && alpha(next) {
                continue;
            }
        }
        push_words(&mut out, &chars[start..i]);
        out.push(Chunk::Punctuation(c));
        start = i + 1;
    }
    push_words(&mut out, &chars[start..]);
    out
}

/// The whole text pipeline before letter-to-sound: prepare, normalize, then split.
pub fn text_chunks(text: &str) -> Vec<Chunk> {
    chunks(&normalize_text(&normalize(&normalize_text(&prepare(text)))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spells_out_times_money_dates_and_numbers() {
        let n = |s: &str| normalize_text(&normalize(&normalize_text(&prepare(s))));
        assert_eq!(
            n("Am 3. Mai um 18:30 Uhr kostet das Ticket 12,50 Euro."),
            "Am dritten Mai um achtzehn Uhr dreißig kostet das Ticket zwölf Euro fünfzig."
        );
        assert_eq!(
            n("Das sind 101000 Menschen und 1000000 Bäume, ca. 21 % mehr."),
            "Das sind hunderteintausend Menschen und eine Million Bäume, circa einundzwanzig Prozent mehr."
        );
        assert_eq!(
            n("Am 1. Januar um 1:05 Uhr."),
            "Am ersten Januar um ein Uhr fünf."
        );
    }

    #[test]
    fn keeps_marks_inside_words_where_they_belong() {
        assert_eq!(
            chunks("Wie geht's? Dr. Müller, 3,5 m."),
            vec![
                Chunk::Words("Wie geht's".into()),
                Chunk::Punctuation('?'),
                Chunk::Words("Dr. Müller".into()),
                Chunk::Punctuation(','),
                Chunk::Words("3,5 m".into()),
                Chunk::Punctuation('.'),
            ]
        );
    }
}
