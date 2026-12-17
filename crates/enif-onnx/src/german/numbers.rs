//! German numbers in words, as `num2words(lang="de")` writes them (the readings the speech models learned).

const ONES: [&str; 20] = [
    "null",
    "eins",
    "zwei",
    "drei",
    "vier",
    "fünf",
    "sechs",
    "sieben",
    "acht",
    "neun",
    "zehn",
    "elf",
    "zwölf",
    "dreizehn",
    "vierzehn",
    "fünfzehn",
    "sechzehn",
    "siebzehn",
    "achtzehn",
    "neunzehn",
];
const TENS: [&str; 10] = [
    "", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig",
];
const THOUSAND: u128 = 1_000;
const MILLION: u128 = 1_000_000;
/// Large units, biggest first: (value, singular, plural). German long scale.
const LARGE: [(u128, &str, &str); 3] = [
    (1_000_000_000_000, "Billion", "Billionen"),
    (1_000_000_000, "Milliarde", "Milliarden"),
    (MILLION, "Million", "Millionen"),
];
/// Ordinal endings that change the word (`eins` -> `erste`), checked before the regular `-te`.
const IRREGULAR_ORDINALS: [(&str, &str); 4] = [
    ("eins", "erste"),
    ("drei", "dritte"),
    ("sieben", "siebte"),
    ("acht", "achte"),
];
/// From 20 on (and for round hundreds) the ordinal ending is `-ste`.
const STE_FROM: u128 = 20;

fn below_100(n: u128, last: bool) -> String {
    if n < 20 {
        return if n == 1 && !last {
            "ein".into()
        } else {
            ONES[n as usize].into()
        };
    }
    let (tens, units) = (n / 10, n % 10);
    let mut s = String::new();
    if units > 0 {
        s.push_str(if units == 1 {
            "ein"
        } else {
            ONES[units as usize]
        });
        s.push_str("und");
    }
    s.push_str(TENS[tens as usize]);
    s
}

fn below_1000(n: u128, last: bool) -> String {
    let (hundreds, rest) = (n / 100, n % 100);
    let mut s = String::new();
    if hundreds > 0 {
        s.push_str(if hundreds == 1 {
            "ein"
        } else {
            ONES[hundreds as usize]
        });
        s.push_str("hundert");
    }
    if rest > 0 {
        s.push_str(&below_100(rest, last));
    }
    s
}

fn below_million(n: u128) -> String {
    let (thousands, rest) = (n / THOUSAND, n % THOUSAND);
    let mut s = String::new();
    if thousands > 0 {
        s.push_str(&below_1000(thousands, false));
        s.push_str("tausend");
    }
    if rest > 0 {
        s.push_str(&below_1000(rest, true));
    }
    s
}

/// `21` -> `einundzwanzig`, `1000000` -> `eine Million`.
pub fn cardinal(n: u128) -> String {
    if n == 0 {
        return ONES[0].into();
    }
    let mut parts = Vec::new();
    let mut rest = n;
    for (unit, one, many) in LARGE {
        if rest >= unit {
            let count = rest / unit;
            rest %= unit;
            parts.push(if count == 1 {
                format!("eine {one}")
            } else {
                format!("{} {many}", cardinal(count))
            });
        }
    }
    if rest > 0 {
        parts.push(below_million(rest));
    }
    parts.join(" ")
}

/// Digits of `s` as a number; `None` for non-ASCII digits or numbers too large to read.
pub fn parse(s: &str) -> Option<u128> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

/// A run of digits in words; numbers too large to read are spelled digit by digit.
pub fn cardinal_str(s: &str) -> String {
    match parse(s) {
        Some(n) => cardinal(n),
        None => s
            .chars()
            .map(|c| {
                c.to_digit(10)
                    .map_or_else(|| c.to_string(), |d| cardinal(u128::from(d)))
            })
            .collect::<Vec<_>>()
            .join(" "),
    }
}

/// `3` -> `dritte`, `21` -> `einundzwanzigste`.
pub fn ordinal(n: u128) -> String {
    let word = cardinal(n);
    let last_two = n % 100;
    if last_two == 0 || last_two >= STE_FROM {
        return word + "ste";
    }
    for (end, replacement) in IRREGULAR_ORDINALS {
        if word.ends_with(end) && !word.ends_with("zehn") {
            return format!("{}{replacement}", &word[..word.len() - end.len()]);
        }
    }
    word + "te"
}

/// Years 1100-1999 read as hundreds: `1989` -> `neunzehnhundertneunundachtzig`.
pub fn year(n: u128) -> String {
    let (hundreds, rest) = (n / 100, n % 100);
    let mut s = below_100(hundreds, true) + "hundert";
    if rest > 0 {
        s.push_str(&below_100(rest, true));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cardinals_follow_num2words() {
        let cases = [
            (0, "null"),
            (1, "eins"),
            (17, "siebzehn"),
            (21, "einundzwanzig"),
            (30, "dreißig"),
            (101, "einhunderteins"),
            (1000, "eintausend"),
            (2024, "zweitausendvierundzwanzig"),
            (101_000, "einhunderteintausend"),
            (1_000_000, "eine Million"),
            (2_500_001, "zwei Millionen fünfhunderttausendeins"),
            (3_000_000_000, "drei Milliarden"),
        ];
        for (n, words) in cases {
            assert_eq!(cardinal(n), words, "{n}");
        }
    }

    #[test]
    fn ordinals_and_years() {
        assert_eq!(ordinal(1), "erste");
        assert_eq!(ordinal(3), "dritte");
        assert_eq!(ordinal(7), "siebte");
        assert_eq!(ordinal(8), "achte");
        assert_eq!(ordinal(13), "dreizehnte");
        assert_eq!(ordinal(19), "neunzehnte");
        assert_eq!(ordinal(20), "zwanzigste");
        assert_eq!(ordinal(21), "einundzwanzigste");
        assert_eq!(ordinal(100), "einhundertste");
        assert_eq!(year(1989), "neunzehnhundertneunundachtzig");
        assert_eq!(year(1100), "elfhundert");
        assert_eq!(year(1901), "neunzehnhunderteins");
    }

    #[test]
    fn oversized_numbers_are_spelled_digit_by_digit() {
        let huge = "9".repeat(50);
        assert_eq!(cardinal_str(&huge).split(' ').count(), 50);
        assert_eq!(cardinal_str("42"), "zweiundvierzig");
    }
}
