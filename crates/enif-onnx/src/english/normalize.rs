//! English text normalization: numbers, dates, times, money, units, abbreviations, codes, URLs,
//! chat forms, math comparisons, and inline pronunciations (port of `dizione/normalize.py`, Apache-2.0).

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use fancy_regex::{Captures, Regex};
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::canonical_combining_class;

use super::convert::{convert, from_text, is_arpabet};
use super::symbols::{Phone, is_punctuation};
use super::tables::{ABBREVIATIONS_TXT, CHAT_TXT, ENDINGS_TXT, UNITS_TXT, mapping, rows};
use crate::german::re::{is_match, opt, re};

const SPELL: char = '\u{E000}';
const END: char = '\u{E001}';
const INLINE: char = '\u{E003}';
const INLINE_BASE: u32 = 0xE100;
const FORMULA_SIGN: char = '\u{E004}';
const ANGLE_MARK: char = '\u{E005}';
const IS_MARK: char = '\u{E006}';

const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 8] = [
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
const SCALES: [&str; 6] = [
    "thousand",
    "million",
    "billion",
    "trillion",
    "quadrillion",
    "quintillion",
];
const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const MONTH_PATTERN: &str = "January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec";
const DAY_PATTERN: &str = "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|Thurs|Thur|Tues|Mon|Tue|Wed|Thu|Fri|Sat|Sun";
const CURRENCY_CODES: &str = "USD|EUR|GBP|JPY|INR|CHF|CAD|AUD|CNY";
const ZONES: &str =
    "ET|CT|MT|PT|EST|EDT|CST|CDT|MST|MDT|PST|PDT|GMT|UTC|BST|CET|CEST|IST|AEST|AEDT|JST";
const SIZES: &str = "XXXL|XXL|XXS|XL|XS|S|M|L";
const LENGTHS: &str = "mm|cm|km|m|ft|in|inch|inches|feet|foot|metres?|meters?|yards?|yd|px|pixels?";
const VERSIONED: &str = "version|ver|release|firmware|patch|kernel|build|python|node|nodejs|ios|ipados|macos|watchos|tvos|android|\
chrome|firefox|safari|java|php|ruby|rust|swift|kotlin|golang|django|rails|react|angular|vue|docker|\
kubernetes|ubuntu|debian|fedora|windows|linux|postgres|postgresql|mysql|redis|numpy|pytorch|tensorflow|cuda|\
xcode|gcc|clang|unity|minecraft|typescript|bluetooth|usb|hdmi|opengl|vulkan|directx|\
upgrade[ds]?|update[ds]?|downgrade[ds]?";

const HALF_DAY: &str = r"(?:\s?([AaPp])\.[Mm]\.?|\s?([AaPp])[Mm]\b)";
const AMOUNT: &str = r"(?P<whole>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<fraction>\d+))?";
const SIGN_AFTER: &str =
    r"[$£€¥₹](?![\w$£€¥₹])|(?:USD|EUR|GBP|JPY|INR|CHF|CAD|AUD|CNY)(?![A-Za-z])";

const INITIALISMS: [&str; 17] = [
    "US", "IT", "AI", "ID", "UN", "EU", "UK", "LA", "AD", "BC", "AM", "PM", "OS", "PE", "PA", "MA",
    "LED",
];
const INITIALISMS_EXTRA: [&str; 3] = ["SAT", "RIP", "ER"];

const SOUNDS: [&str; 13] = [
    "sh", "shh", "ss", "zz", "hm", "hmm", "mm", "tsk", "psst", "pfft", "hmph", "psh", "pssh",
];

const CLAUSE_OPENERS: [&str; 45] = [
    "if",
    "elif",
    "while",
    "when",
    "whenever",
    "where",
    "whether",
    "that",
    "because",
    "since",
    "as",
    "and",
    "or",
    "but",
    "so",
    "then",
    "think",
    "thinks",
    "thought",
    "know",
    "knows",
    "say",
    "says",
    "said",
    "suppose",
    "assume",
    "means",
    "implies",
    "hence",
    "thus",
    "therefore",
    "although",
    "though",
    "unless",
    "until",
    "once",
    "else",
    "also",
    "clearly",
    "obviously",
    "indeed",
    "here",
    "now",
    "again",
    "first",
];
const CLAUSE_OPENERS_EXTRA: [&str; 6] = [
    "next",
    "finally",
    "similarly",
    "otherwise",
    "however",
    "moreover",
];

const SENTENCE_STARTERS: [&str; 29] = [
    "the", "he", "she", "it", "i", "we", "they", "this", "that", "there", "but", "and", "in", "on",
    "at", "a", "an", "if", "when", "what", "why", "how", "who", "my", "our", "you", "then", "so",
    "now",
];
const SENTENCE_STARTERS_EXTRA: [&str; 3] = ["after", "before", "however"];

const YEAR_CONTEXT: [&str; 20] = [
    "in", "since", "by", "from", "until", "till", "before", "after", "during", "around", "circa",
    "of", "year", "early", "late", "mid", "summer", "winter", "spring", "fall",
];
const YEAR_CONTEXT_EXTRA: [&str; 2] = ["autumn", "class"];

const CARDINAL_AFTER: [&str; 15] = [
    "war", "chapter", "part", "book", "volume", "act", "scene", "section", "phase", "type",
    "class", "level", "stage", "title", "article",
];
const CARDINAL_AFTER_EXTRA: [&str; 2] = ["appendix", "world"];

const LABELLED: [&str; 15] = [
    "plan", "vitamin", "grade", "type", "option", "class", "section", "part", "team", "group",
    "exhibit", "appendix", "point", "model", "series",
];
const LABELLED_EXTRA: [&str; 2] = ["hepatitis", "level"];

const LEADING_APOSTROPHE: [&str; 8] = [
    "'em", "'tis", "'twas", "'til", "'cause", "'bout", "'round", "'n",
];

const PHONE_WORDS: [&str; 12] = [
    "call",
    "dial",
    "ring",
    "phone",
    "telephone",
    "tel",
    "mobile",
    "cell",
    "fax",
    "hotline",
    "text",
    "sms",
];
const PHONE_WORDS_EXTRA: &str = "whatsapp";
const PHONE_LINKS: [&str; 10] = [
    "to", "on", "at", "or", "us", "me", "him", "her", "them", "back",
];
const PIN_WORDS: [&str; 11] = [
    "code",
    "pin",
    "extension",
    "ext",
    "passcode",
    "password",
    "zip",
    "postcode",
    "cvv",
    "cvc",
    "otp",
];
const STRONG_WORDS: [&str; 9] = [
    "number",
    "id",
    "reference",
    "ref",
    "serial",
    "account",
    "tracking",
    "booking",
    "confirmation",
];
const WEAK_WORDS: [&str; 19] = [
    "order",
    "ticket",
    "invoice",
    "case",
    "claim",
    "policy",
    "receipt",
    "transaction",
    "parcel",
    "shipment",
    "container",
    "payment",
    "reservation",
    "membership",
    "customer",
    "batch",
    "lot",
    "item",
    "job",
];
const WEAK_WORDS_EXTRA: [&str; 3] = ["issue", "bug", "request"];
const LINK_WORDS: [&str; 11] = [
    "is", "was", "are", "were", "ends", "ending", "in", "with", "starts", "starting", "begins",
];
const LINK_WORDS_EXTRA: &str = "beginning";

const NOT_COUNTED: [&str; 28] = [
    "is", "was", "has", "does", "goes", "ships", "arrives", "departs", "leaves", "shows", "needs",
    "blocks", "remains", "includes", "contains", "says", "reads", "starts", "ends", "closes",
    "opens", "runs", "takes", "comes", "this", "his", "its", "us",
];
const NOT_COUNTED_EXTRA: [&str; 5] = ["as", "yes", "plus", "minus", "less"];

const NUMBERED: [&str; 22] = [
    "ref",
    "reference",
    "serial",
    "account",
    "order",
    "invoice",
    "tracking",
    "part",
    "model",
    "phone",
    "tel",
    "fax",
    "id",
    "room",
    "flight",
    "case",
    "ticket",
    "policy",
    "licence",
    "license",
    "booking",
    "customer",
];
const NUMBERED_EXTRA: [&str; 4] = ["vat", "tax", "reg", "registration"];

const DATE_BEFORE: [&str; 37] = [
    "on",
    "dated",
    "due",
    "until",
    "till",
    "by",
    "since",
    "from",
    "before",
    "after",
    "for",
    "shipped",
    "delivered",
    "arriving",
    "arrives",
    "arrive",
    "arrived",
    "expires",
    "expired",
    "ends",
    "ending",
    "starts",
    "starting",
    "begins",
    "beginning",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "mon",
    "tue",
    "tues",
    "wed",
    "thu",
];
const DATE_BEFORE_EXTRA: [&str; 5] = ["thur", "thurs", "fri", "sat", "sun"];

const CLASSIC_FRACTIONS: [u32; 12] = [2, 3, 4, 5, 6, 8, 10, 16, 32, 64, 100, 0];
const RATIO_WORDS: [&str; 7] = ["ratio", "ratios", "scale", "odds", "aspect", "mix", "split"];
const RATIO_WORDS_EXTRA: &str = "proportion";
const DURATION_WORDS: [&str; 11] = [
    "lasted",
    "took",
    "duration",
    "runtime",
    "recording",
    "video",
    "clip",
    "track",
    "lap",
    "pace",
    "length",
];
const DURATION_WORDS_EXTRA: &str = "long";
const CLOCK_WORDS: [&str; 14] = [
    "window",
    "slot",
    "open",
    "opens",
    "opening",
    "hours",
    "shift",
    "session",
    "served",
    "service",
    "available",
    "booked",
    "appointment",
    "delivery",
];
const CLOCK_WORDS_EXTRA: [&str; 3] = ["arrive", "arrives", "arriving"];

const CAPITAL_WORDS: [&str; 26] = [
    "IN", "ON", "AT", "TO", "OF", "BY", "OR", "IS", "AS", "IF", "NO", "SO", "WE", "HE", "MY", "ME",
    "DO", "GO", "UP", "AN", "AM", "PM", "BE", "IT", "US", "THE",
];
const CAPITAL_WORDS_EXTRA: [&str; 5] = ["AND", "FOR", "BUT", "NOT", "ALL"];

const SHORT_WORDS: [&str; 24] = [
    "my", "to", "in", "on", "of", "go", "up", "no", "do", "me", "we", "us", "it", "is", "at", "by",
    "be", "so", "or", "an", "as", "if", "he", "hi",
];
const SHORT_WORDS_EXTRA: &str = "ok";

#[derive(Debug, Clone)]
pub struct Word {
    pub text: String,
    pub attach: bool,
    pub raw: String,
    pub spell: bool,
    pub phones: Option<Vec<Phone>>,
}

impl Word {
    fn plain(text: String, raw: String) -> Self {
        Self {
            text,
            attach: false,
            raw,
            spell: false,
            phones: None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Token {
    Word(Word),
    Punct(char),
}

// ---- helpers ---------------------------------------------------------------

fn sub_with<F>(pattern: &Regex, text: &str, mut f: F) -> String
where
    F: FnMut(&Captures<'_, str>, &str) -> String,
{
    let mut out = String::with_capacity(text.len());
    let mut last = 0usize;
    let mut matched = false;
    for caps in pattern.captures_iter(text).filter_map(Result::ok) {
        let Some(m) = caps.get(0) else {
            continue;
        };
        matched = true;
        out.push_str(&text[last..m.start()]);
        out.push_str(&f(&caps, text));
        last = m.end();
    }
    if !matched {
        return text.to_string();
    }
    out.push_str(&text[last..]);
    out
}

fn is_upper_str(s: &str) -> bool {
    s.chars().any(char::is_uppercase) && !s.chars().any(char::is_lowercase)
}

fn is_lower_str(s: &str) -> bool {
    s.chars().any(char::is_lowercase) && !s.chars().any(char::is_uppercase)
}

fn is_alpha_str(s: &str) -> bool {
    !s.is_empty() && s.chars().all(char::is_alphabetic)
}

fn is_digit_str(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

fn month_number(name: &str) -> Option<usize> {
    let lower = name.to_lowercase();
    let prefix: String = lower.chars().take(3).collect();
    MONTHS
        .iter()
        .position(|m| m.to_lowercase().starts_with(&prefix))
        .map(|i| i + 1)
}

fn day_name(abbr: &str) -> Option<&'static str> {
    Some(match abbr {
        "mon" => "Monday",
        "tue" => "Tuesday",
        "wed" => "Wednesday",
        "thu" => "Thursday",
        "fri" => "Friday",
        "sat" => "Saturday",
        "sun" => "Sunday",
        _ => return None,
    })
}

fn currency_info(sym: &str) -> Option<(&'static str, &'static str, &'static str, &'static str)> {
    Some(match sym {
        "$" | "USD" => ("dollar", "dollars", "cent", "cents"),
        "£" | "GBP" => ("pound", "pounds", "penny", "pence"),
        "€" | "EUR" => ("euro", "euros", "cent", "cents"),
        "¥" | "JPY" => ("yen", "yen", "", ""),
        "₹" | "INR" => ("rupee", "rupees", "paisa", "paise"),
        "CHF" => ("Swiss franc", "Swiss francs", "centime", "centimes"),
        "CAD" => ("Canadian dollar", "Canadian dollars", "cent", "cents"),
        "AUD" => ("Australian dollar", "Australian dollars", "cent", "cents"),
        "CNY" => ("yuan", "yuan", "", ""),
        _ => return None,
    })
}

fn roman_value(s: &str) -> Option<u128> {
    Some(match s {
        "II" => 2,
        "III" => 3,
        "IV" => 4,
        "VI" => 6,
        "VII" => 7,
        "VIII" => 8,
        "IX" => 9,
        "XI" => 11,
        "XII" => 12,
        "XIII" => 13,
        "XIV" => 14,
        "XV" => 15,
        "XVI" => 16,
        "XVIII" => 18,
        "XX" => 20,
        _ => return None,
    })
}

fn accent_decides(lower: &str) -> Option<&'static str> {
    Some(match lower {
        "résumé" | "resumé" => "R EH1 Z AH0 M EY2",
        "exposé" => "EH2 K S P OW0 Z EY1",
        "rosé" => "R OW0 Z EY1",
        "pâté" => "P AA0 T EY1",
        "maté" => "M AA1 T EY2",
        "saké" => "S AA1 K EY2",
        "lamé" => "L AA0 M EY1",
        _ => return None,
    })
}

fn plain_letter(c: char) -> String {
    if c.is_ascii() || !c.is_alphabetic() {
        return c.to_string();
    }
    let mapped = match c {
        'ß' => Some("ss"),
        'æ' => Some("ae"),
        'Æ' => Some("Ae"),
        'œ' => Some("oe"),
        'Œ' => Some("Oe"),
        'ø' => Some("o"),
        'Ø' => Some("O"),
        'đ' => Some("d"),
        'ł' => Some("l"),
        'Ł' => Some("L"),
        _ => None,
    };
    if let Some(m) = mapped {
        return m.to_string();
    }
    let base: String = c
        .nfd()
        .filter(|ch| canonical_combining_class(*ch) == 0)
        .collect();
    if !base.is_empty() && base.is_ascii() && base.chars().all(|ch| ch.is_ascii_alphabetic()) {
        base
    } else {
        c.to_string()
    }
}

fn symbol_word(c: char) -> Option<&'static str> {
    Some(match c {
        '&' => "and",
        '@' => "at",
        '+' => "plus",
        '=' => "equals",
        '%' => "percent",
        '×' => "times",
        '÷' => "divided by",
        '±' => "plus or minus",
        '©' => "copyright",
        '§' => "section",
        '°' => "degrees",
        '≥' => "greater than or equal to",
        '≤' => "less than or equal to",
        '≠' => "not equal to",
        '≈' => "approximately",
        '∞' => "infinity",
        '√' => "square root of",
        'π' => "pi",
        _ => return None,
    })
}

fn separator_word(c: char) -> &'static str {
    match c {
        '.' => "dot",
        '/' => "slash",
        '@' => "at",
        '-' => "dash",
        '_' => "underscore",
        ':' => "colon",
        '=' => "equals",
        '&' => "and",
        '+' => "plus",
        _ => "",
    }
}

fn is_initialism(s: &str) -> bool {
    INITIALISMS.contains(&s) || INITIALISMS_EXTRA.contains(&s)
}

fn is_clause_opener(s: &str) -> bool {
    CLAUSE_OPENERS.contains(&s) || CLAUSE_OPENERS_EXTRA.contains(&s)
}

fn is_sentence_starter(s: &str) -> bool {
    SENTENCE_STARTERS.contains(&s) || SENTENCE_STARTERS_EXTRA.contains(&s)
}

fn is_year_context(s: &str) -> bool {
    YEAR_CONTEXT.contains(&s) || YEAR_CONTEXT_EXTRA.contains(&s)
}

fn is_cardinal_after(s: &str) -> bool {
    CARDINAL_AFTER.contains(&s) || CARDINAL_AFTER_EXTRA.contains(&s)
}

fn is_labelled(s: &str) -> bool {
    LABELLED.contains(&s) || LABELLED_EXTRA.contains(&s)
}

fn is_phone_word(s: &str) -> bool {
    PHONE_WORDS.contains(&s) || s == PHONE_WORDS_EXTRA
}

fn is_weak_word(s: &str) -> bool {
    WEAK_WORDS.contains(&s) || WEAK_WORDS_EXTRA.contains(&s)
}

fn is_link_word(s: &str) -> bool {
    LINK_WORDS.contains(&s) || s == LINK_WORDS_EXTRA
}

fn is_not_counted(s: &str) -> bool {
    NOT_COUNTED.contains(&s) || NOT_COUNTED_EXTRA.contains(&s)
}

fn is_numbered(s: &str) -> bool {
    NUMBERED.contains(&s) || NUMBERED_EXTRA.contains(&s)
}

fn is_date_before(s: &str) -> bool {
    DATE_BEFORE.contains(&s) || DATE_BEFORE_EXTRA.contains(&s)
}

fn is_ratio_word(s: &str) -> bool {
    RATIO_WORDS.contains(&s) || s == RATIO_WORDS_EXTRA
}

fn is_duration_word(s: &str) -> bool {
    DURATION_WORDS.contains(&s) || s == DURATION_WORDS_EXTRA
}

fn is_clock_word(s: &str) -> bool {
    CLOCK_WORDS.contains(&s) || CLOCK_WORDS_EXTRA.contains(&s)
}

fn is_capital_word(s: &str) -> bool {
    CAPITAL_WORDS.contains(&s) || CAPITAL_WORDS_EXTRA.contains(&s)
}

fn is_short_word(s: &str) -> bool {
    SHORT_WORDS.contains(&s) || s == SHORT_WORDS_EXTRA
}

fn escape_regex(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if matches!(
            c,
            '\\' | '.'
                | '+'
                | '*'
                | '?'
                | '('
                | ')'
                | '|'
                | '['
                | ']'
                | '{'
                | '}'
                | '^'
                | '$'
                | '-'
        ) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

fn char_index_of_byte(s: &str, byte_idx: usize) -> usize {
    s[..byte_idx].chars().count()
}

fn byte_index_of_char(s: &str, char_idx: usize) -> usize {
    s.char_indices().nth(char_idx).map_or(s.len(), |(b, _)| b)
}

fn without_angles(text: &str) -> String {
    static ANGLES: LazyLock<Regex> = LazyLock::new(|| {
        re(&format!(
            r"(?<![\w){END}{IS_MARK}])<[A-Za-z0-9/!?][^<>(){{}}+*;|\n]*>|(?<=[\w{END}{IS_MARK}])<[^<>(){{}}+*;|\n]{{1,80}}>(?![\w$])|</?[A-Za-z][\w-]+/?>"
        ))
    });
    let mut cur = text.to_string();
    while cur.contains('<') && cur.contains('>') {
        let marked = sub_with(&ANGLES, &cur, |caps, _| {
            let s = caps.get(0).unwrap().as_str();
            let inner = &s[1..s.len() - 1];
            format!("{ANGLE_MARK}{inner}{ANGLE_MARK}")
        });
        if marked == cur {
            break;
        }
        cur = marked;
    }
    cur
}

// ---- numbers as words ------------------------------------------------------

pub fn cardinal(mut number: u128) -> String {
    if number < 20 {
        return ONES[number as usize].to_string();
    }
    if number < 100 {
        let tens = (number / 10) as usize;
        let ones = (number % 10) as usize;
        return if ones > 0 {
            format!("{} {}", TENS[tens - 2], ONES[ones])
        } else {
            TENS[tens - 2].to_string()
        };
    }
    if number < 1000 {
        let hundreds = (number / 100) as usize;
        let rest = number % 100;
        return if rest > 0 {
            format!("{} hundred {}", ONES[hundreds], cardinal(rest))
        } else {
            format!("{} hundred", ONES[hundreds])
        };
    }
    if number >= 1000_u128.pow((SCALES.len() + 1) as u32) {
        return digits(&number.to_string(), "zero");
    }
    let mut parts = Vec::new();
    for power in (1..=SCALES.len()).rev() {
        let unit = 1000_u128.pow(power as u32);
        let count = number / unit;
        number %= unit;
        if count > 0 {
            parts.push(format!("{} {}", cardinal(count), SCALES[power - 1]));
        }
    }
    if number > 0 {
        parts.push(cardinal(number));
    }
    parts.join(" ")
}

pub fn ordinal(number: u128) -> String {
    let mut words: Vec<String> = cardinal(number)
        .split_whitespace()
        .map(ToOwned::to_owned)
        .collect();
    if let Some(last) = words.last_mut() {
        let mapped = match last.as_str() {
            "one" => Some("first".to_string()),
            "two" => Some("second".to_string()),
            "three" => Some("third".to_string()),
            "five" => Some("fifth".to_string()),
            "eight" => Some("eighth".to_string()),
            "nine" => Some("ninth".to_string()),
            "twelve" => Some("twelfth".to_string()),
            _ => None,
        };
        *last = mapped.unwrap_or_else(|| {
            if let Some(stem) = last.strip_suffix('y') {
                format!("{stem}ieth")
            } else {
                format!("{last}th")
            }
        });
    }
    words.join(" ")
}

pub fn digits(text: &str, zero: &str) -> String {
    text.chars()
        .filter(|c| c.is_ascii_digit())
        .map(|c| {
            if c == '0' {
                zero
            } else {
                ONES[(c as u8 - b'0') as usize]
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn year(number: u128) -> String {
    if !(1000..=2999).contains(&number) {
        return cardinal(number);
    }
    let high = number / 100;
    let low = number % 100;
    if low == 0 {
        return if high.is_multiple_of(10) {
            cardinal(number)
        } else {
            format!("{} hundred", cardinal(high))
        };
    }
    if high == 20 && low < 10 {
        return format!("two thousand {}", ONES[low as usize]);
    }
    if low < 10 {
        format!("{} oh {}", cardinal(high), ONES[low as usize])
    } else {
        format!("{} {}", cardinal(high), cardinal(low))
    }
}

pub fn pairs(number: u128) -> String {
    let high = number / 100;
    let low = number % 100;
    if !(100..=9999).contains(&number) || (low == 0 && (high < 10 || high.is_multiple_of(10))) {
        return cardinal(number);
    }
    if low == 0 {
        return format!("{} hundred", cardinal(high));
    }
    if low < 10 {
        format!("{} oh {}", cardinal(high), ONES[low as usize])
    } else {
        format!("{} {}", cardinal(high), cardinal(low))
    }
}

pub fn number_words(text: &str) -> String {
    let clean = text.replace(',', "");
    let (whole, fraction) = match clean.split_once('.') {
        Some((w, f)) => (w, Some(f)),
        None => (clean.as_str(), None),
    };
    if let Some(frac) = fraction
        && !frac.is_empty()
    {
        let head = if whole.is_empty() {
            String::new()
        } else if whole.len() > 18 {
            digits(whole, "zero")
        } else {
            cardinal(whole.parse::<u128>().unwrap_or(0))
        };
        return format!("{head} point {}", digits(frac, "zero"));
    }
    if (whole.len() > 1 && whole.starts_with('0')) || whole.len() > 18 {
        return digits(whole, "zero");
    }
    cardinal(whole.parse::<u128>().unwrap_or(0))
}

pub fn duration(hours: u128, minutes: u128, seconds: u128) -> String {
    let mut parts = Vec::new();
    for (count, name) in [(hours, "hour"), (minutes, "minute"), (seconds, "second")] {
        if count > 0 {
            let unit = if count == 1 {
                name.to_string()
            } else {
                format!("{name}s")
            };
            parts.push(format!("{} {unit}", cardinal(count)));
        }
    }
    if parts.is_empty() {
        return "zero seconds".to_string();
    }
    if parts.len() == 1 {
        return parts.remove(0);
    }
    let last = parts.pop().unwrap();
    format!("{} and {last}", parts.join(", "))
}

fn plural_of(words: &str) -> String {
    let (head, last) = match words.rsplit_once(' ') {
        Some((h, l)) => (Some(h), l),
        None => (None, words),
    };
    let plural = if let Some(stem) = last.strip_suffix('y') {
        format!("{stem}ies")
    } else {
        format!("{last}s")
    };
    match head {
        Some(h) => format!("{h} {plural}"),
        None => plural,
    }
}

fn fraction_words(top: u128, bottom: u128, article: bool) -> String {
    let (one, many) = match bottom {
        2 => ("half".to_string(), "halves".to_string()),
        4 => ("quarter".to_string(), "quarters".to_string()),
        _ => {
            let ord = ordinal(bottom);
            let plur = format!("{ord}s");
            (ord, plur)
        }
    };
    if top != 1 {
        return format!("{} {many}", cardinal(top));
    }
    let prefix = if article {
        if one.starts_with(['a', 'e', 'i', 'o', 'u']) {
            "an "
        } else {
            "a "
        }
    } else {
        "one "
    };
    format!("{prefix}{one}")
}

fn version_part(part: &str) -> String {
    if part.len() > 2 {
        digits(part, "zero")
    } else {
        number_words(part)
    }
}

fn minor_part(part: &str) -> String {
    if part.starts_with('0') {
        digits(part, "oh")
    } else {
        cardinal(part.parse::<u128>().unwrap_or(0))
    }
}

fn short_number(text: &str) -> bool {
    if text.starts_with('0') {
        return false;
    }
    text.len() <= 2 || text.bytes().skip(1).all(|b| b == b'0')
}

fn spelled(letters: &str) -> String {
    format!("{SPELL}{letters}{END}")
}

fn before_words(text: &str, byte_pos: usize, count: usize) -> Vec<String> {
    static CLAUSE_SPLIT: LazyLock<Regex> = LazyLock::new(|| re(r#"[.!?;…]\s|[()"]"#));
    static WORD_RE: LazyLock<Regex> = LazyLock::new(|| re(r"[A-Za-z]+"));
    let prefix = &text[..byte_pos];
    let char_count = prefix.chars().count();
    let window_start = if char_count > 80 {
        byte_index_of_char(prefix, char_count - 80)
    } else {
        0
    };
    let window = &prefix[window_start..];
    let mut last_split_end = 0usize;
    for m in CLAUSE_SPLIT.find_iter(window).filter_map(Result::ok) {
        last_split_end = m.end();
    }
    let clause = &window[last_split_end..];
    let mut words: Vec<String> = WORD_RE
        .find_iter(clause)
        .filter_map(Result::ok)
        .map(|m| m.as_str().to_lowercase())
        .collect();
    if words.len() > count {
        words.drain(..words.len() - count);
    }
    words
}

fn identifier_kind(text: &str, byte_pos: usize) -> Option<&'static str> {
    let words = before_words(text, byte_pos, 4);
    let last = words.last()?.as_str();
    if is_phone_word(last)
        || (PHONE_LINKS.contains(&last)
            && words.len() >= 2
            && words[words.len().saturating_sub(3)..words.len() - 1]
                .iter()
                .any(|w| is_phone_word(w)))
    {
        return Some("phone");
    }
    let mut index = words.len() - 1;
    while index > 0 && is_link_word(&words[index]) {
        index -= 1;
    }
    let w = words[index].as_str();
    if is_phone_word(w) {
        return Some("phone");
    }
    if PIN_WORDS.contains(&w) {
        return Some("pin");
    }
    if STRONG_WORDS.contains(&w) {
        return Some("strong");
    }
    if is_weak_word(w) {
        return Some("weak");
    }
    if last == "enter" {
        return Some("enter");
    }
    None
}

fn decimal_comma(text: &str) -> String {
    static DEC_COMMA: LazyLock<Regex> = LazyLock::new(|| re(r"\A\d+,\d{1,2}\z"));
    if is_match(&DEC_COMMA, text) {
        text.replace(',', ".")
    } else {
        text.to_string()
    }
}

fn address_digits(text: &str) -> String {
    if text.len() <= 2 && !(text.len() == 2 && text.starts_with('0')) {
        return cardinal(text.parse::<u128>().unwrap_or(0));
    }
    if text.len() == 4
        && let Ok(n) = text.parse::<u128>()
        && (1900..=2099).contains(&n)
    {
        return year(n);
    }
    digits(text, "zero")
}

// ---- Normalizer ------------------------------------------------------------

pub struct Normalizer {
    abbreviations: HashMap<String, (String, String)>,
    units: HashMap<String, (String, String)>,
    exact_units: HashMap<String, (String, String)>,
    chat: HashMap<String, String>,
    replies: HashSet<String>,
    endings: HashMap<String, String>,
    unit_re: Regex,
    after_unit_re: Regex,
    unit_after_re: Regex,
    area_re: Regex,
    area_plain_re: Regex,
}

struct RunState {
    inline: Vec<(String, Vec<Phone>)>,
    day_first: bool,
    dated: bool,
}

impl Normalizer {
    pub fn new() -> Self {
        let abbreviations = rows(ABBREVIATIONS_TXT)
            .into_iter()
            .filter(|(_, c)| c.len() >= 3)
            .map(|(_, c)| (c[0].clone(), (c[1].clone(), c[2].clone())))
            .collect();

        let mut units = HashMap::new();
        let mut exact_units = HashMap::new();
        for (_, cols) in rows(UNITS_TXT) {
            if cols.len() < 3 {
                continue;
            }
            if cols.get(3).is_some_and(|s| s == "exact") {
                exact_units.insert(cols[0].clone(), (cols[1].clone(), cols[2].clone()));
            } else {
                units.insert(cols[0].to_lowercase(), (cols[1].clone(), cols[2].clone()));
            }
        }

        let mut chat = HashMap::new();
        let mut replies = HashSet::new();
        for (_, cols) in rows(CHAT_TXT) {
            if cols.is_empty() {
                continue;
            }
            chat.insert(
                cols[0].clone(),
                cols.get(1).cloned().unwrap_or_else(|| "-".into()),
            );
            if cols.get(2).is_some_and(|s| s == "alone") {
                replies.insert(cols[0].clone());
            }
        }

        let endings = mapping(ENDINGS_TXT);

        let mut name_set: HashSet<String> = HashSet::new();
        for u in units.keys().chain(exact_units.keys()) {
            name_set.insert(escape_regex(u));
        }
        let mut names: Vec<String> = name_set.into_iter().collect();
        names.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        let unit_names = names.join("|");

        let unit_re = re(&format!(
            r"(?i)(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?:[-–](\d[\d,]*(?:\.\d+)?))?\s?({unit_names})(?![A-Za-z])(\.(?=\s+(?-i:[a-z])))?"
        ));
        let after_unit_re = re(&format!(
            r"\A(?i)\s?(?:%|percent|million|billion|{unit_names})(?![A-Za-z])"
        ));
        let unit_after_re = re(&format!(r"\A(?i)\s?(?:{unit_names})(?![A-Za-z])"));
        let area_re = re(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?(km|cm|mm|m|ft|mi|yd|in)([²³])");
        let area_plain_re = re(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?(km|cm|mm|m|ft)([23])(?![\w])");

        Self {
            abbreviations,
            units,
            exact_units,
            chat,
            replies,
            endings,
            unit_re,
            after_unit_re,
            unit_after_re,
            area_re,
            area_plain_re,
        }
    }

    fn amount(
        &self,
        symbol: &str,
        whole: &str,
        fraction: Option<&str>,
        scale: Option<&str>,
    ) -> String {
        let Some((one, many, cent, cents)) = currency_info(symbol) else {
            return whole.to_string();
        };
        if let Some(sc) = scale {
            let sc_low = sc.to_lowercase();
            let sc_word = match sc_low.as_str() {
                "k" => "thousand",
                "m" => "million",
                "b" | "bn" => "billion",
                "t" => "trillion",
                other => other,
            };
            let num = match fraction {
                Some(f) => format!("{whole}.{f}"),
                None => whole.to_string(),
            };
            return format!("{} {sc_word} {many}", number_words(&num));
        }
        if let Some(frac) = fraction
            && (frac.len() > 2 || cent.is_empty())
        {
            return format!("{} {many}", number_words(&format!("{whole}.{frac}")));
        }
        let amount = whole.parse::<u128>().unwrap_or(0);
        let frac_padded = match fraction {
            Some(f) if f.len() == 1 => format!("{f}0"),
            Some(f) => f.to_string(),
            None => "00".to_string(),
        };
        let change = frac_padded.parse::<u128>().unwrap_or(0);
        let mut parts = Vec::new();
        if amount > 0 || change == 0 {
            parts.push(format!(
                "{} {}",
                cardinal(amount),
                if amount == 1 { one } else { many }
            ));
        }
        if change > 0 && !cent.is_empty() {
            parts.push(format!(
                "{} {}",
                cardinal(change),
                if change == 1 { cent } else { cents }
            ));
        }
        parts.join(" and ")
    }

    fn half_day(
        caps: &Captures<'_, str>,
        full: &str,
        dotted: Option<&str>,
        plain: Option<&str>,
    ) -> String {
        static FIRST_WORD: LazyLock<Regex> = LazyLock::new(|| re(r"\A[A-Za-z']+"));
        let Some(letter) = dotted.or(plain) else {
            return String::new();
        };
        let m = caps.get(0).unwrap();
        let following = full[m.end()..].trim_start();
        let first = FIRST_WORD
            .find(following)
            .ok()
            .flatten()
            .map(|fm| fm.as_str());
        let closes = dotted.is_some()
            && m.as_str().ends_with('.')
            && (following.is_empty()
                || (following.chars().next().is_some_and(char::is_uppercase)
                    && first.is_some_and(|w| is_sentence_starter(&w.to_lowercase()))));
        format!(
            "{SPELL}{}M{END}{} ",
            letter.to_ascii_uppercase(),
            if closes { " ." } else { "" }
        )
    }

    fn time_cb(&self, caps: &Captures<'_, str>, full: &str) -> String {
        static AFTER_WORD: LazyLock<Regex> = LazyLock::new(|| re(r"\A\s*([A-Za-z]+)"));
        let m = caps.get(0).unwrap();
        let hour = opt(caps, 1).unwrap().parse::<u128>().unwrap_or(0);
        let minute = opt(caps, 2).unwrap().parse::<u128>().unwrap_or(0);
        let second = opt(caps, 3);
        let dotted = opt(caps, 4);
        let plain = opt(caps, 5);
        let half = dotted.or(plain);
        let before = before_words(full, m.start(), 3);
        if let Some(sec) = second
            && half.is_none()
            && before.last().map(String::as_str) != Some("at")
        {
            return format!(
                " {} ",
                duration(hour, minute, sec.parse::<u128>().unwrap_or(0))
            );
        }
        if hour > 24 && second.is_none() && half.is_none() {
            let after = AFTER_WORD
                .captures(&full[m.end()..])
                .ok()
                .flatten()
                .and_then(|c| opt(&c, 1))
                .map(str::to_lowercase);
            if before.iter().any(|w| is_duration_word(w))
                || after.as_deref().is_some_and(is_duration_word)
            {
                return format!(" {} ", duration(0, hour, minute));
            }
            return format!(
                " {} {}{} ",
                cardinal(hour),
                if minute < 10 { "oh " } else { "" },
                cardinal(minute)
            );
        }
        if hour > 24 {
            return m.as_str().to_string();
        }
        let mut words = cardinal(hour);
        if minute == 0 {
            if half.is_some() {
                // keep hour alone
            } else if hour == 0 {
                words = "midnight".to_string();
            } else if hour > 12 {
                words.push_str(" hundred");
            } else {
                words.push_str(" o'clock");
            }
        } else {
            words.push_str(if minute < 10 { " oh " } else { " " });
            words.push_str(&cardinal(minute));
        }
        if let Some(sec) = second {
            let s_val = sec.parse::<u128>().unwrap_or(0);
            words.push_str(" and ");
            words.push_str(&cardinal(s_val));
            words.push_str(if s_val == 1 { " second" } else { " seconds" });
        }
        format!(" {words} {}", Self::half_day(caps, full, dotted, plain))
    }

    fn dot_times_cb(&self, caps: &Captures<'_, str>, full: &str) -> String {
        let m = caps.get(0).unwrap();
        let h1 = opt(caps, 1).unwrap().parse::<u32>().unwrap_or(99);
        let h2 = opt(caps, 4).unwrap().parse::<u32>().unwrap_or(99);
        let following = &full[m.end()..];
        if h1 > 23
            || h2 > 23
            || !before_words(full, m.start(), 4)
                .iter()
                .any(|w| is_clock_word(w))
            || is_match(&self.after_unit_re, following)
        {
            return m.as_str().to_string();
        }
        format!(
            "{}:{}{}{}:{}",
            opt(caps, 1).unwrap(),
            opt(caps, 2).unwrap(),
            opt(caps, 3).unwrap(),
            opt(caps, 4).unwrap(),
            opt(caps, 5).unwrap(),
        )
    }

    fn ratio_cb(caps: &Captures<'_, str>, full: &str) -> String {
        static AFTER_WORD: LazyLock<Regex> = LazyLock::new(|| re(r"\A\s*([A-Za-z]+)"));
        let m = caps.get(0).unwrap();
        let first = opt(caps, 1).unwrap();
        let second = opt(caps, 2).unwrap();
        if first.len() <= 2 && second.len() == 2 && matches!(second.as_bytes()[0], b'0'..=b'5') {
            let before = before_words(full, m.start(), 3);
            let after = AFTER_WORD
                .captures(&full[m.end()..])
                .ok()
                .flatten()
                .and_then(|c| opt(&c, 1))
                .map(str::to_lowercase);
            if !before.iter().any(|w| is_ratio_word(w))
                && !after.as_deref().is_some_and(is_ratio_word)
            {
                return m.as_str().to_string();
            }
        }
        format!(" {} to {} ", number_words(first), number_words(second))
    }

    fn date_words(month: usize, day: usize, year_text: Option<&str>, the: bool) -> Option<String> {
        if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
            return None;
        }
        let mut words = if the {
            format!("the {} of {}", ordinal(day as u128), MONTHS[month - 1])
        } else {
            format!("{} {}", MONTHS[month - 1], ordinal(day as u128))
        };
        if let Some(yt) = year_text {
            let y_val = yt.parse::<u128>().unwrap_or(0);
            words.push(' ');
            if yt.len() == 4 {
                words.push_str(&year(y_val));
            } else {
                if y_val < 10 {
                    words.push_str("oh ");
                }
                words.push_str(&cardinal(y_val));
            }
        }
        Some(format!(" {words} "))
    }

    fn slash_date_cb(&self, state: &RunState, caps: &Captures<'_, str>) -> String {
        let mut first = opt(caps, 1).unwrap().parse::<usize>().unwrap_or(0);
        let mut second = opt(caps, 2).unwrap().parse::<usize>().unwrap_or(0);
        if (first > 12 && second <= 12) || (state.day_first && second <= 12) {
            std::mem::swap(&mut first, &mut second);
        }
        Self::date_words(first, second, opt(caps, 3), false)
            .unwrap_or_else(|| caps.get(0).unwrap().as_str().to_string())
    }

    fn dot_date_cb(caps: &Captures<'_, str>) -> String {
        let mut day = opt(caps, 1).unwrap().parse::<usize>().unwrap_or(0);
        let mut month = opt(caps, 2).unwrap().parse::<usize>().unwrap_or(0);
        if month > 12 && day <= 12 {
            std::mem::swap(&mut day, &mut month);
        }
        Self::date_words(month, day, opt(caps, 3), false)
            .unwrap_or_else(|| caps.get(0).unwrap().as_str().to_string())
    }

    fn day_month_cb(caps: &Captures<'_, str>) -> String {
        let day = opt(caps, 1).unwrap().parse::<usize>().unwrap_or(0);
        let month = opt(caps, 2).unwrap();
        let dot = opt(caps, 3);
        let yr = opt(caps, 4);
        let Some(m_num) = month_number(month) else {
            return caps.get(0).unwrap().as_str().to_string();
        };
        let Some(spoken) = Self::date_words(m_num, day, yr, true) else {
            return caps.get(0).unwrap().as_str().to_string();
        };
        if dot.is_some() && MONTHS.contains(&month) {
            format!("{spoken}. ")
        } else {
            spoken
        }
    }

    fn days_of_month_cb(caps: &Captures<'_, str>) -> String {
        let g1 = opt(caps, 1).unwrap();
        let g2 = opt(caps, 2).unwrap();
        let g3 = opt(caps, 3).unwrap();
        let month_first = g1.chars().next().is_some_and(char::is_alphabetic);
        let (month, first_s, second_s) = if month_first {
            (g1, g2, g3)
        } else {
            (g3, g1, g2)
        };
        let first = first_s.parse::<usize>().unwrap_or(0);
        let second = second_s.parse::<usize>().unwrap_or(0);
        if !(1..=31).contains(&first) || !(1..=31).contains(&second) {
            return caps.get(0).unwrap().as_str().to_string();
        }
        let Some(m_num) = month_number(month) else {
            return caps.get(0).unwrap().as_str().to_string();
        };
        let name = MONTHS[m_num - 1];
        let words = if month_first {
            format!(
                "{name} {} to {}",
                ordinal(first as u128),
                ordinal(second as u128)
            )
        } else {
            format!(
                "the {} to the {} of {name}",
                ordinal(first as u128),
                ordinal(second as u128)
            )
        };
        let yr = opt(caps, 4)
            .map(|y| format!(" {}", year(y.parse::<u128>().unwrap_or(0))))
            .unwrap_or_default();
        format!(" {words}{yr} ")
    }

    fn day_range_cb(&self, caps: &Captures<'_, str>, full: &str) -> String {
        static FIRST_WORD: LazyLock<Regex> = LazyLock::new(|| re(r"\A[A-Za-z']+"));
        let resolve = |name: &str| -> String {
            let key = name.to_lowercase();
            if let Some((_, words)) = self.abbreviations.get(&key) {
                return words.clone();
            }
            if let Some(d) = day_name(&key) {
                return d.to_string();
            }
            name.to_string()
        };
        let n1 = resolve(opt(caps, 1).unwrap());
        let n2 = resolve(opt(caps, 3).unwrap());
        let m = caps.get(0).unwrap();
        let following = full[m.end()..].trim_start();
        let first = FIRST_WORD
            .find(following)
            .ok()
            .flatten()
            .map(|fm| fm.as_str());
        let has_dot = opt(caps, 4).is_some_and(|s| !s.is_empty());
        let ends = has_dot
            && (following.is_empty()
                || (following.chars().next().is_some_and(char::is_uppercase)
                    && first.is_some_and(|w| is_sentence_starter(&w.to_lowercase()))));
        format!("{n1} to {n2}{}", if ends { " ." } else { "" })
    }

    fn short_date(&self, state: &RunState, caps: &Captures<'_, str>, full: &str) -> Option<String> {
        let first_text = opt(caps, 1)?;
        let second_text = opt(caps, 2)?;
        if first_text.len() > 2 || second_text.len() > 2 {
            return None;
        }
        let mut first = first_text.parse::<usize>().ok()?;
        let mut second = second_text.parse::<usize>().ok()?;
        let before = before_words(full, caps.get(0)?.start(), 4);
        if (1..=12).contains(&first)
            && (20..=49).contains(&second)
            && before.iter().any(|w| w == "card")
        {
            return Some(format!(
                " {} {} ",
                MONTHS[first - 1],
                year(2000 + second as u128)
            ));
        }
        let last = before.last().map(String::as_str).unwrap_or("");
        let classic = first < second && CLASSIC_FRACTIONS.contains(&(second as u32));
        let zero = (first_text.len() == 2 && first_text.starts_with('0'))
            || (second_text.len() == 2 && second_text.starts_with('0'));
        if !(zero
            || (first > 12 && first <= 31 && second <= 12 && (first, second) != (24, 7))
            || (is_date_before(last) && (!classic || last == "on"))
            || (state.dated && !classic && first != second))
        {
            return None;
        }
        if first > 12 || (state.day_first && second <= 12) {
            std::mem::swap(&mut first, &mut second);
        }
        Self::date_words(first, second, None, false)
    }

    fn fraction_cb(&self, state: &RunState, caps: &Captures<'_, str>, full: &str) -> String {
        if let Some(spoken) = self.short_date(state, caps, full) {
            return spoken;
        }
        let top = opt(caps, 1).unwrap().parse::<u128>().unwrap_or(0);
        let bottom = opt(caps, 2).unwrap().parse::<u128>().unwrap_or(0);
        if (top, bottom) == (24, 7) || top == bottom {
            return format!(" {} {} ", cardinal(top), cardinal(bottom));
        }
        if !(1..100).contains(&top) || !(2..=100).contains(&bottom) {
            return format!(" {} over {} ", cardinal(top), cardinal(bottom));
        }
        format!(" {} ", fraction_words(top, bottom, false))
    }

    fn mixed_fraction_cb(caps: &Captures<'_, str>) -> String {
        let top = opt(caps, 2).unwrap().parse::<u128>().unwrap_or(0);
        let bottom = opt(caps, 3).unwrap().parse::<u128>().unwrap_or(0);
        if !(top > 0 && top < bottom) {
            return caps.get(0).unwrap().as_str().to_string();
        }
        format!(
            " {} and {} ",
            number_words(opt(caps, 1).unwrap()),
            fraction_words(top, bottom, true)
        )
    }

    fn vulgar_cb(caps: &Captures<'_, str>) -> String {
        let nfkc: String = opt(caps, 2).unwrap().nfkc().collect();
        let Some((t_str, b_str)) = nfkc.split_once('⁄') else {
            return caps.get(0).unwrap().as_str().to_string();
        };
        let top = t_str.parse::<u128>().unwrap_or(0);
        let bottom = b_str.parse::<u128>().unwrap_or(1);
        match opt(caps, 1) {
            None => format!(" {top}/{bottom} "),
            Some(w) => format!(
                " {} and {} ",
                cardinal(w.parse::<u128>().unwrap_or(0)),
                fraction_words(top, bottom, true)
            ),
        }
    }

    fn phone_cb(caps: &Captures<'_, str>) -> String {
        let mut groups = Vec::new();
        for i in 1..caps.len() {
            if let Some(g) = opt(caps, i)
                && !g.is_empty()
            {
                if g == "800" {
                    groups.push("eight hundred".to_string());
                } else {
                    groups.push(digits(g, "oh"));
                }
            }
        }
        format!(" {} ", groups.join(", "))
    }

    fn measure_cb(&self, caps: &Captures<'_, str>, full: &str) -> String {
        let unit = opt(caps, 3).unwrap();
        let unit_m = caps.get(3).unwrap();
        let names = self
            .exact_units
            .get(unit)
            .or_else(|| self.units.get(&unit.to_lowercase()));
        let next_ch = full[unit_m.end()..].chars().next();
        if names.is_none()
            || (unit.chars().count() == 1 && matches!(next_ch, Some('-' | '\'' | '/')))
        {
            return caps.get(0).unwrap().as_str().to_string();
        }
        let (one, many) = names.unwrap();
        let value = decimal_comma(opt(caps, 1).unwrap());
        if let Some(upper_raw) = opt(caps, 2) {
            let upper = decimal_comma(upper_raw);
            return format!(
                " {} to {} {many} ",
                number_words(&value),
                number_words(&upper)
            );
        }
        let label = if value == "1" || value == "1.0" {
            one
        } else {
            many
        };
        format!(" {} {label} ", number_words(&value))
    }

    fn square_cb(&self, caps: &Captures<'_, str>) -> String {
        let unit = opt(caps, 2).unwrap();
        let (one, many): (&str, &str) = if unit == "in" {
            ("inch", "inches")
        } else if let Some((o, m)) = self.exact_units.get(unit) {
            (o, m)
        } else if let Some((o, m)) = self.units.get(unit) {
            (o, m)
        } else {
            return caps.get(0).unwrap().as_str().to_string();
        };
        let exp = opt(caps, 3).unwrap();
        let kind = if exp == "²" || exp == "2" {
            "square"
        } else {
            "cubic"
        };
        let value = decimal_comma(opt(caps, 1).unwrap());
        let label = if value == "1" || value == "1.0" {
            one
        } else {
            many
        };
        format!(" {} {kind} {label} ", number_words(&value))
    }

    fn counted<F: Fn(&str) -> bool>(&self, text: &str, byte_end: usize, is_word: &F) -> bool {
        static AFTER_WORD: LazyLock<Regex> = LazyLock::new(|| re(r"\A\s*([A-Za-z]+)"));
        let Some(word) = AFTER_WORD
            .captures(&text[byte_end..])
            .ok()
            .flatten()
            .and_then(|c| opt(&c, 1))
            .map(str::to_lowercase)
        else {
            return false;
        };
        if matches!(
            word.as_str(),
            "people" | "men" | "women" | "children" | "feet" | "miles"
        ) {
            return true;
        }
        word.len() > 3
            && word.ends_with('s')
            && !word.ends_with("ss")
            && !is_not_counted(&word)
            && is_word(&word[..word.len() - 1])
    }

    fn number_cb<F: Fn(&str) -> bool>(
        &self,
        caps: &Captures<'_, str>,
        text: &str,
        is_word: &F,
    ) -> String {
        static WORD_RE: LazyLock<Regex> = LazyLock::new(|| re(r"[A-Za-z]+"));
        static AFTER_WORD: LazyLock<Regex> = LazyLock::new(|| re(r"\A\s*([A-Za-z]+)"));
        static COUNTED_RE: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?:[^s]s|people|men|women|children|feet|miles)$"));
        static MODEL_RE: LazyLock<Regex> = LazyLock::new(|| re(r"(?<![A-Za-z])([A-Z]{2,5}) $"));

        let m = caps.get(0).unwrap();
        let value = m.as_str();
        let plain = value.replace(',', "");
        if !plain.contains('.')
            && !value.contains(',')
            && !plain.starts_with('0')
            && plain.len() > 2
        {
            let kind = identifier_kind(text, m.start());
            let limit = match kind {
                Some("phone" | "pin") => 3,
                Some("strong" | "enter") => 4,
                Some("weak") => 5,
                _ => 7,
            };
            let is_year_enter = kind == Some("enter")
                && plain.len() == 4
                && plain
                    .parse::<u32>()
                    .is_ok_and(|n| (1900..=2099).contains(&n));
            if plain.len() >= limit
                && !(kind.is_none() && plain.ends_with("000"))
                && !is_year_enter
                && !(matches!(kind, None | Some("phone") | Some("weak"))
                    && self.counted(text, m.end(), is_word))
            {
                let zero = if kind == Some("phone") { "oh" } else { "zero" };
                return format!(" {} ", digits(&plain, zero));
            }
        }
        if !plain.contains('.')
            && !value.contains(',')
            && plain.len() == 4
            && !plain.starts_with('0')
        {
            let number = plain.parse::<u128>().unwrap_or(0);
            let before_slice = &text[..m.start()];
            let before_chars = before_slice.chars().count();
            let tail_start = if before_chars > 24 {
                byte_index_of_char(before_slice, before_chars - 24)
            } else {
                0
            };
            let before_tail = &before_slice[tail_start..];
            let last_word = WORD_RE
                .find_iter(before_tail)
                .filter_map(Result::ok)
                .last()
                .map(|w| w.as_str().to_lowercase());
            let after_word = AFTER_WORD
                .captures(&text[m.end()..])
                .ok()
                .flatten()
                .and_then(|c| opt(&c, 1))
                .map(str::to_lowercase);
            let counted = after_word
                .as_deref()
                .is_some_and(|w| is_match(&COUNTED_RE, w));
            let dated = last_word
                .as_deref()
                .is_some_and(|w| is_year_context(w) || month_number(w).is_some());
            let model = MODEL_RE
                .captures(before_slice)
                .ok()
                .flatten()
                .and_then(|c| opt(&c, 1));
            if let Some(mod_str) = model
                && !is_capital_word(mod_str)
                && !counted
            {
                return format!(" {} ", pairs(number));
            }
            if (1100..=1999).contains(&number)
                || ((2000..=2099).contains(&number) && (dated || !counted))
            {
                return format!(" {} ", year(number));
            }
        }
        format!(" {} ", number_words(value))
    }

    fn reads_as_word<F: Fn(&str) -> bool>(&self, letters: &str, is_word: &F) -> bool {
        let lower = letters.to_lowercase();
        if lower.len() < 3 || !is_word(&lower) {
            return false;
        }
        lower.len() > 3
            || ["s", "es", "ed", "ing"]
                .iter()
                .any(|e| is_word(&format!("{lower}{e}")))
    }

    fn alnum(group: &str, zero: &str) -> String {
        static RUNS: LazyLock<Regex> = LazyLock::new(|| re(r"[A-Za-z]+|\d+"));
        RUNS.find_iter(group)
            .filter_map(Result::ok)
            .map(|m| {
                let s = m.as_str();
                if is_digit_str(s) {
                    digits(s, zero)
                } else {
                    spelled(s)
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn digit_groups(groups: &[&str], zero: &str) -> String {
        if groups.iter().all(|g| short_number(g) && g.len() <= 2) {
            groups
                .iter()
                .map(|g| cardinal(g.parse::<u128>().unwrap_or(0)))
                .collect::<Vec<_>>()
                .join(" , ")
        } else {
            groups
                .iter()
                .map(|g| digits(g, zero))
                .collect::<Vec<_>>()
                .join(" , ")
        }
    }

    fn code_words<F: Fn(&str) -> bool>(
        &self,
        groups: &[&str],
        caps: &Captures<'_, str>,
        full: &str,
        is_word: &F,
    ) -> Option<String> {
        static NUM_ALPHA: LazyLock<Regex> = LazyLock::new(|| re(r"\A\d+[A-Za-z]+\z"));
        static NUM_ORD: LazyLock<Regex> = LazyLock::new(|| re(r"\A\d+(?:s|st|nd|rd|th)\z"));
        let token = groups.join("-");
        if !token.chars().any(|c| c.is_ascii_digit()) {
            return None;
        }
        let kinds: Vec<char> = groups
            .iter()
            .map(|g| {
                if is_digit_str(g) {
                    'd'
                } else if g.chars().any(|c| c.is_ascii_digit()) {
                    'm'
                } else if is_upper_str(g) {
                    'u'
                } else {
                    'l'
                }
            })
            .collect();
        if kinds.iter().all(|&k| k == 'd') {
            if groups.len() == 2 {
                let years = groups.iter().all(|g| {
                    g.len() == 4 && g.parse::<u32>().is_ok_and(|n| (1000..=2100).contains(&n))
                });
                let start = caps.get(0).unwrap().start();
                let id_kind = identifier_kind(full, start);
                if !(opt(caps, 1).is_some()
                    || groups.iter().any(|g| g.len() > 1 && g.starts_with('0'))
                    || (groups.iter().map(|g| g.len()).min().unwrap_or(0) >= 4 && !years)
                    || matches!(id_kind, Some("strong") | Some("pin")))
                {
                    return None;
                }
            }
            return Some(Self::digit_groups(groups, "zero"));
        }
        if groups.len() == 2 && kinds[1] == 'd' && matches!(kinds[0], 'u' | 'l') {
            let (letters, number) = (groups[0], groups[1]);
            if (kinds[0] == 'l' && letters.len() > 1) || self.reads_as_word(letters, is_word) {
                return None;
            }
            if short_number(number) {
                return Some(format!(
                    "{} {}",
                    spelled(letters),
                    cardinal(number.parse::<u128>().unwrap_or(0))
                ));
            }
            return Some(format!("{} , {}", spelled(letters), digits(number, "zero")));
        }
        if groups.len() == 2
            && kinds[0] == 'd'
            && (kinds[1] == 'l' || groups[1].len() == 1 || is_match(&NUM_ALPHA, groups[1]))
        {
            return None;
        }
        if kinds
            .iter()
            .zip(groups.iter())
            .any(|(&k, g)| (k == 'l' && g.len() > 2) || (k == 'm' && is_match(&NUM_ORD, g)))
        {
            return None;
        }
        if !token.chars().any(char::is_uppercase) && (kinds.contains(&'l') || kinds.contains(&'m'))
        {
            return None;
        }
        let mut parts = Vec::new();
        for (&kind, &group) in kinds.iter().zip(groups.iter()) {
            if kind == 'd' {
                parts.push(digits(group, "zero"));
            } else if kind == 'm' {
                parts.push(Self::alnum(group, "zero"));
            } else if group.len() > 3 && is_word(&group.to_lowercase()) {
                parts.push(group.to_string());
            } else if group.len() <= 5 {
                parts.push(spelled(group));
            } else {
                parts.push(group.to_string());
            }
        }
        Some(parts.join(" , "))
    }

    fn code_cb<F: Fn(&str) -> bool>(
        &self,
        caps: &Captures<'_, str>,
        full: &str,
        is_word: &F,
    ) -> String {
        let groups: Vec<&str> = opt(caps, 2).unwrap().split('-').collect();
        let Some(words) = self.code_words(&groups, caps, full, is_word) else {
            return caps.get(0).unwrap().as_str().to_string();
        };
        if opt(caps, 1).is_some() {
            format!(" number {words} ")
        } else {
            format!(" {words} ")
        }
    }

    fn grouped_cb<F: Fn(&str) -> bool>(
        &self,
        caps: &Captures<'_, str>,
        text: &str,
        is_word: &F,
    ) -> String {
        let m = caps.get(0).unwrap();
        let plus = opt(caps, 1);
        let mut lead = opt(caps, 2);
        let core_str = opt(caps, 3).or_else(|| opt(caps, 5)).unwrap();
        let mut trail = opt(caps, 4);
        let core: Vec<&str> = core_str.split(' ').collect();
        let mut head = String::new();
        let mut tail = String::new();
        if let Some(l) = lead
            && is_capital_word(l)
        {
            head = format!("{l} ");
            if let Some(t) = trail {
                tail = format!(" {t}");
            }
            lead = None;
            trail = None;
        }
        let kind = identifier_kind(text, m.start());
        let pure = core.iter().all(|p| is_digit_str(p));
        if pure && plus.is_none() && lead.is_none() {
            let following = &text[m.end()..];
            let amount =
                self.counted(text, m.end(), is_word) || is_match(&self.unit_after_re, following);
            if kind.is_none()
                && !core[0].starts_with('0')
                && core[0].len() <= 3
                && core[1..].iter().all(|p| p.len() == 3)
                && (*core.last().unwrap() == "000" || (amount && core.len() > 2))
            {
                return format!("{head}{}{tail}", core.join(","));
            }
            if !(kind.is_some()
                || (core[0].len() > 1 && core[0].starts_with('0'))
                || (core.len() > 2 && core.iter().any(|p| p.len() > 2)))
            {
                return m.as_str().to_string();
            }
        } else if !pure && lead.is_none() && plus.is_none() && kind.is_none() {
            return m.as_str().to_string();
        }
        let total_len: usize = core.iter().map(|p| p.len()).sum();
        let zero = if plus.is_some()
            || kind == Some("phone")
            || (pure && core[0].starts_with('0') && total_len >= 10)
        {
            "oh"
        } else {
            "zero"
        };
        let mut spoken = if pure {
            Self::digit_groups(&core, zero)
        } else {
            core.iter()
                .map(|p| {
                    if is_digit_str(p) {
                        digits(p, zero)
                    } else {
                        Self::alnum(p, zero)
                    }
                })
                .collect::<Vec<_>>()
                .join(" , ")
        };
        if let Some(l) = lead {
            spoken = format!("{} , {spoken}", spelled(l));
        }
        if let Some(t) = trail {
            spoken = format!("{spoken} , {}", spelled(t));
        }
        format!(
            "{head}{}{spoken} {tail}",
            if plus.is_some() { " plus " } else { " " }
        )
    }

    fn glued_cb<F: Fn(&str) -> bool>(&self, caps: &Captures<'_, str>, is_word: &F) -> String {
        static RUNS: LazyLock<Regex> = LazyLock::new(|| re(r"[A-Za-z]+|\d+"));
        let mut out = Vec::new();
        for m in RUNS
            .find_iter(caps.get(0).unwrap().as_str())
            .filter_map(Result::ok)
        {
            let run = m.as_str();
            if is_digit_str(run) {
                out.push(if short_number(run) {
                    cardinal(run.parse::<u128>().unwrap_or(0))
                } else {
                    digits(run, "zero")
                });
            } else if run.len() == 1
                || ((is_upper_str(run) || run.len() <= 3) && !self.reads_as_word(run, is_word))
            {
                out.push(spelled(run));
            } else {
                out.push(run.to_string());
            }
        }
        format!(" {} ", out.join(" "))
    }

    fn address_part<F: Fn(&str) -> bool>(&self, part: &str, is_word: &F) -> String {
        let lower = part.to_lowercase();
        if part.len() > 1 && is_word(&lower) && (part.len() > 2 || is_short_word(&lower)) {
            return part.to_string();
        }
        if part.len() <= 3 {
            spelled(part)
        } else {
            part.to_string()
        }
    }

    fn spoken_address<F: Fn(&str) -> bool>(&self, core: &str, is_word: &F) -> String {
        static PIECE_RE: LazyLock<Regex> = LazyLock::new(|| re(r"[A-Za-z]+|\d+|."));
        static CAMEL_RE: LazyLock<Regex> = LazyLock::new(|| re(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])"));
        let pieces: Vec<&str> = PIECE_RE
            .find_iter(core)
            .filter_map(Result::ok)
            .map(|m| m.as_str())
            .collect();
        let mail = core.contains('@');
        let mut host = false;
        let mut out = Vec::new();
        for (index, &piece) in pieces.iter().enumerate() {
            let following = pieces.get(index + 1).copied().unwrap_or("");
            if piece == "@" {
                host = true;
            }
            if is_digit_str(piece) {
                out.push(address_digits(piece));
            } else if !is_alpha_str(piece) {
                let sep = piece.chars().next().map(separator_word).unwrap_or_default();
                if !sep.is_empty() {
                    out.push(sep.to_string());
                }
            } else if index > 0
                && pieces[index - 1] == "."
                && (host || !mail)
                && (matches!(following, "" | "/" | ":" | "?" | "#")
                    || (piece.len() <= 3
                        && (self.endings.contains_key(&piece.to_lowercase())
                            || !is_word(&piece.to_lowercase()))))
            {
                let low = piece.to_lowercase();
                if self.endings.get(&low).map(String::as_str) == Some("word") {
                    out.push(low);
                } else {
                    out.push(spelled(piece));
                }
            } else {
                let mut letters = String::new();
                for pm in CAMEL_RE.find_iter(piece).filter_map(Result::ok) {
                    let part = pm.as_str();
                    let spoken = self.address_part(part, is_word);
                    if spoken.starts_with(SPELL) {
                        letters.push_str(part);
                        continue;
                    }
                    if !letters.is_empty() {
                        out.push(spelled(&letters));
                        letters.clear();
                    }
                    out.push(spoken);
                }
                if !letters.is_empty() {
                    out.push(spelled(&letters));
                }
            }
        }
        out.into_iter()
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn address_cb<F: Fn(&str) -> bool>(&self, caps: &Captures<'_, str>, is_word: &F) -> String {
        static SCHEME_RE: LazyLock<Regex> = LazyLock::new(|| re(r"\A(?:https?://)?(?:www\.)?"));
        let whole = caps.get(0).unwrap().as_str();
        let text = whole.trim_end_matches(['.', ',', ';', ':', '!', '?', ')']);
        let tail = &whole[text.len()..];
        if caps.name("file").is_some() {
            let ending = caps.name("ending").map_or("", |m| m.as_str());
            let known = self.endings.contains_key(&ending.to_lowercase());
            let stem = caps.name("stem").map_or("", |m| m.as_str());
            let marked =
                caps.name("folder").is_some() || caps.name("path").is_some() || stem.contains('_');
            if !(known
                || (marked
                    && ending.len() <= 5
                    && (is_lower_str(ending) || is_upper_str(ending))
                    && !is_word(&ending.to_lowercase())))
            {
                return whole.to_string();
            }
        }
        let stripped = sub_with(&SCHEME_RE, text, |_, _| String::new());
        let core = stripped.trim_end_matches('/');
        format!(" {} {tail}", self.spoken_address(core, is_word))
    }

    fn chat_form_cb(&self, caps: &Captures<'_, str>) -> String {
        let raw = caps.get(0).unwrap().as_str();
        let Some(said) = self.chat.get(&raw.to_lowercase()) else {
            return raw.to_string();
        };
        if said == "-" {
            return " ".to_string();
        }
        let parts: Vec<String> = said
            .split_whitespace()
            .map(|part| {
                if let Some(rest) = part.strip_prefix('*') {
                    format!("{SPELL}{rest}{END}")
                } else {
                    part.to_string()
                }
            })
            .collect();
        format!(" {} ", parts.join(" "))
    }

    fn inline_cb(state: &mut RunState, caps: &Captures<'_, str>) -> String {
        let raw = caps.get(0).unwrap().as_str();
        let content = opt(caps, 2).unwrap_or("");
        let symbols: Vec<&str> = content.split_whitespace().collect();
        if symbols.is_empty() || symbols.iter().all(|s| s.len() == 1 && s.is_ascii()) {
            return raw.to_string();
        }
        let phones = if is_arpabet(&symbols) {
            convert("", &symbols, None)
        } else {
            match from_text(&symbols.join(" ")) {
                Ok(p) => p,
                Err(_) => return raw.to_string(),
            }
        };
        let idx = state.inline.len();
        state
            .inline
            .push((opt(caps, 1).unwrap_or("").to_string(), phones));
        let ch = char::from_u32(INLINE_BASE + idx as u32).unwrap_or(INLINE);
        format!(" {INLINE}{ch}{INLINE} ")
    }

    fn dotted_cb(caps: &Captures<'_, str>, text: &str) -> String {
        static FIRST_WORD: LazyLock<Regex> = LazyLock::new(|| re(r"\A[A-Za-z']+"));
        let m = caps.get(0).unwrap();
        let letters = m.as_str().replace('.', "");
        let key = letters.to_lowercase();
        let following = text[m.end()..].trim_start();
        let words = match key.as_str() {
            "eg" => "for example".to_string(),
            "ie" => "that is".to_string(),
            _ => format!("{SPELL}{}{END}", letters.to_ascii_uppercase()),
        };
        let first = FIRST_WORD
            .find(following)
            .ok()
            .flatten()
            .map(|fm| fm.as_str());
        let ends_sentence = following.is_empty()
            || (following.chars().next().is_some_and(char::is_uppercase)
                && first.is_some_and(|w| is_sentence_starter(&w.to_lowercase())));
        format!(
            " {words}{} ",
            if ends_sentence && m.as_str().ends_with('.') {
                " ."
            } else {
                ""
            }
        )
    }

    fn abbreviation_cb(&self, caps: &Captures<'_, str>, text: &str) -> String {
        static NEXT_WORD: LazyLock<Regex> = LazyLock::new(|| re(r"\A\s*([A-Za-z]+|\d)"));
        static CAP_BEFORE: LazyLock<Regex> = LazyLock::new(|| re(r"[A-Z][a-z]+\s+$"));
        static PREV_WORD: LazyLock<Regex> = LazyLock::new(|| re(r"([A-Za-z]+)\.?\s+$"));

        let m = caps.get(0).unwrap();
        let token = opt(caps, 1).unwrap();
        let stop = opt(caps, 2).is_some_and(|s| !s.is_empty());
        let key = token.to_lowercase();
        let following = &text[m.end()..];
        let next_word = NEXT_WORD
            .captures(following)
            .ok()
            .flatten()
            .and_then(|c| opt(&c, 1));
        let capital_next =
            next_word.is_some_and(|w| w.chars().next().is_some_and(char::is_uppercase));
        let capital_before = is_match(&CAP_BEFORE, &text[..m.start()]);
        let token_cap = token.chars().next().is_some_and(char::is_uppercase);

        if matches!(key.as_str(), "st" | "dr") && token_cap {
            if capital_next && (stop || key == "dr") {
                return if key == "st" { " saint " } else { " doctor " }.to_string();
            }
            if capital_before && stop {
                let word = if key == "st" { " street" } else { " drive" };
                return format!(
                    "{word}{}",
                    if following.trim().is_empty() {
                        " ."
                    } else {
                        " "
                    }
                );
            }
            return m.as_str().to_string();
        }
        let Some((when, base_words)) = self.abbreviations.get(&key) else {
            return m.as_str().to_string();
        };
        let number_next = next_word.is_some_and(is_digit_str);
        if when == "title" {
            if !(token_cap && (capital_next || stop)) {
                return m.as_str().to_string();
            }
        } else if when == "number" {
            let previous = PREV_WORD
                .captures(&text[..m.start()])
                .ok()
                .flatten()
                .and_then(|c| opt(&c, 1));
            if !(stop
                && (number_next
                    || (key == "no" && previous.is_some_and(|p| is_numbered(&p.to_lowercase())))))
            {
                return m.as_str().to_string();
            }
        } else if !stop
            || (when == "small" && is_upper_str(token))
            || (matches!(
                key.as_str(),
                "mar" | "sun" | "sat" | "jan" | "dec" | "max" | "min" | "est" | "no"
            ) && !token_cap
                && !number_next
                && !(matches!(key.as_str(), "max" | "min" | "est")
                    && next_word.is_some_and(|w| w.chars().next().is_some_and(char::is_lowercase))))
        {
            return m.as_str().to_string();
        }
        let words = if key == "est" && !number_next {
            "estimated"
        } else {
            base_words.as_str()
        };
        let ends_sentence = when != "title"
            && (following.trim().is_empty()
                || (capital_next
                    && next_word.is_some_and(|w| is_sentence_starter(&w.to_lowercase()))));
        format!(" {words}{} ", if ends_sentence { " ." } else { "" })
    }

    fn named_letters(text: &str) -> String {
        static LETTER_PLACES: LazyLock<Vec<Regex>> = LazyLock::new(|| {
            let sign = r"[<>+*/^≤≥≠≈×÷±]";
            let spaced_sign = r" [<>+*≤≥≠≈×÷±] ";
            let no_phrase = r"(?![\w'’-]|\s+(?!(?:and|or|then|if|when|where|while|for|is|are|was|but|so|in|to)\b)[A-Za-z])";
            vec![
                re(&format!(
                    r"(?<![\w'’.-])(?P<letter>[Aakur])(?={IS_MARK}?\s?[<>!=]?=)"
                )),
                re(&format!(r"[<>!=]?=\s?(?P<letter>[Aakur]){no_phrase}")),
                re(&format!(
                    r"(?<![\w'’.-])(?P<letter>[Aakur])(?={IS_MARK}?{sign}(?:[\w($]|\.\d))"
                )),
                re(&format!(
                    r"(?<=[\w){IS_MARK}]{sign})(?<![Ww]/)(?P<letter>[Aakur])(?![\w'’-])"
                )),
                re(&format!(
                    r"(?<![\w'’.-])(?P<letter>[Aakur])(?={IS_MARK}?{spaced_sign}(?:[A-Za-z]|\d[\d.,]*)(?![\w'’]))"
                )),
                re(&format!(
                    r"(?<![\w'’.])(?:[A-Za-z]|\d[\d.,]*){IS_MARK}?{spaced_sign}(?P<letter>[Aakur]){no_phrase}"
                )),
                re(r"(?<=\()(?P<letter>[Aakur])(?=\)|, )"),
                re(r"(?<=, )(?P<letter>[Aakur])(?=\))"),
                re(r"(?:(?<=\s)|^)(?P<letter>[akur])(?=\)\s)"),
            ]
        });
        if !text.chars().any(|c| "=<>+*/^()≤≥≠≈×÷±".contains(c)) {
            return text.to_string();
        }
        let plain = without_angles(text);
        let mut places: HashSet<usize> = HashSet::new();
        for pat in LETTER_PLACES.iter() {
            for caps in pat.captures_iter(&plain).filter_map(Result::ok) {
                if let Some(m) = caps.name("letter") {
                    places.insert(char_index_of_byte(&plain, m.start()));
                }
            }
        }
        if places.is_empty() {
            return text.to_string();
        }
        let mut out = String::with_capacity(text.len() + places.len() * 6);
        for (idx, c) in text.chars().enumerate() {
            if places.contains(&idx) {
                out.push(SPELL);
                for uc in c.to_uppercase() {
                    out.push(uc);
                }
                out.push(END);
            } else {
                out.push(c);
            }
        }
        out
    }

    fn mark_comparisons(text: &str) -> String {
        static COMPARED: LazyLock<Regex> =
            LazyLock::new(|| re(r"([ \t]?)(?P<sign>>=|<=|!=|[<>≥≤≠])\1"));
        static VALUE_BEFORE: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?:(?<![\w.,])\d[\d.,]*%?|(?<![\w'’.-])[A-Za-z]|[)\]])$"));
        static VALUE_AFTER: LazyLock<Regex> = LazyLock::new(|| {
            re(r"\A(?:[-+]?[$£€¥₹]?\d[\d.,]*%?(?!\w)|\.\d|[A-Za-z](?![\w'’])|[(\[])")
        });
        static LAST_WORD: LazyLock<Regex> = LazyLock::new(|| re(r"[A-Za-z']+$"));

        let plain = without_angles(text);
        let plain_chars: Vec<char> = plain.chars().collect();
        sub_with(&COMPARED, text, |caps, full| {
            let m = caps.get(0).unwrap();
            let sign_m = caps.name("sign").unwrap();
            let start_ci = char_index_of_byte(full, m.start());
            let end_ci = char_index_of_byte(full, m.end());
            let sign_ci = char_index_of_byte(full, sign_m.start());
            let plain_start = byte_index_of_char(&plain, start_ci);
            let plain_end = byte_index_of_char(&plain, end_ci);
            let before = &plain[..plain_start];
            let after = &plain[plain_end..];
            let sign_first = sign_m.as_str().chars().next();
            let Some(val_m) = VALUE_BEFORE.find(before).ok().flatten() else {
                return m.as_str().to_string();
            };
            if plain_chars.get(sign_ci).copied() != sign_first || !is_match(&VALUE_AFTER, after) {
                return m.as_str().to_string();
            }
            let mut start_ci_val = char_index_of_byte(before, val_m.start());
            let before_chars: Vec<char> = before.chars().collect();
            if matches!(val_m.as_str(), ")" | "]") {
                let mut depth = 0i32;
                loop {
                    let c = before_chars[start_ci_val];
                    if matches!(c, ')' | ']') {
                        depth += 1;
                    } else if matches!(c, '(' | '[') {
                        depth -= 1;
                    }
                    if depth == 0 {
                        break;
                    }
                    if start_ci_val == 0 {
                        break;
                    }
                    start_ci_val -= 1;
                }
                while start_ci_val > 0
                    && (before_chars[start_ci_val - 1].is_alphanumeric()
                        || matches!(before_chars[start_ci_val - 1], '_' | '.'))
                {
                    start_ci_val -= 1;
                }
            }
            let prefix_byte = byte_index_of_char(before, start_ci_val);
            let prefix = before[..prefix_byte].trim_end();
            if let Some(word_m) = LAST_WORD.find(prefix).ok().flatten()
                && !is_clause_opener(&word_m.as_str().to_lowercase())
            {
                return m.as_str().to_string();
            }
            format!("{IS_MARK}{}", m.as_str())
        })
    }

    fn compared(caps: &Captures<'_, str>, full: &str, words: &str) -> String {
        let m = caps.get(0).unwrap();
        let marked = m.as_str().starts_with(IS_MARK)
            || full[..m.start()].trim_end_matches(' ').ends_with(IS_MARK);
        format!(" {}{words} ", if marked { "is " } else { "" })
    }

    fn joined_comparisons(text: &str) -> String {
        static JOINED_CMP: LazyLock<Regex> = LazyLock::new(|| {
            re(&format!(
                r"(?<=[\w){END}{IS_MARK}])[<>](?=[\w({SPELL}]|\.\d| minus \d)"
            ))
        });
        static FIG_BEFORE: LazyLock<Regex> = LazyLock::new(|| re(r"(?<![\w.,])\d[\d.,]*%?$"));
        static FIG_AFTER: LazyLock<Regex> =
            LazyLock::new(|| re(r"\A(?:\d[\d.,]*%?(?!\w)|\.\d| minus \d)"));
        static LET_BEFORE: LazyLock<Regex> =
            LazyLock::new(|| re(&format!(r"(?:(?<![\w'’.])[A-Za-z]|[){END}])$")));
        static LET_AFTER: LazyLock<Regex> =
            LazyLock::new(|| re(&format!(r"\A(?:[A-Za-z](?![\w'’])|[({SPELL}])")));

        let plain = without_angles(text);
        let plain_chars: Vec<char> = plain.chars().collect();
        sub_with(&JOINED_CMP, text, |caps, full| {
            let m = caps.get(0).unwrap();
            let before = full[..m.start()].trim_end_matches(IS_MARK);
            let after = &full[m.end()..];
            let ci = char_index_of_byte(full, m.start());
            if plain_chars.get(ci).copied() != m.as_str().chars().next() {
                return m.as_str().to_string();
            }
            if !(is_match(&FIG_BEFORE, before)
                || is_match(&FIG_AFTER, after)
                || (is_match(&LET_BEFORE, before) && is_match(&LET_AFTER, after)))
            {
                return m.as_str().to_string();
            }
            let words = if m.as_str() == "<" {
                "less than"
            } else {
                "greater than"
            };
            Self::compared(caps, full, words)
        })
    }

    fn rewrite<F: Fn(&str) -> bool>(
        &self,
        input: &str,
        state: &mut RunState,
        is_word: &F,
    ) -> String {
        static VULGAR: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\d.,/])(?:(\d+)\s?)?([½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅐⅛⅜⅝⅞⅑⅒])"));
        static ACCENTED: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?i)\b(résumé|resumé|exposé|rosé|pâté|maté|saké|lamé)(s?)\b"));
        static EN_DASH_NUM: LazyLock<Regex> = LazyLock::new(|| re(r"(?<=\d)–(?=\d)"));
        static DAY_RANGE: LazyLock<Regex> = LazyLock::new(|| {
            re(&format!(
                r"\b({DAY_PATTERN}|{MONTH_PATTERN})\b(\.?)\s?[-–]\s?({DAY_PATTERN}|{MONTH_PATTERN})\b(\.?)"
            ))
        });
        static INLINE_RE: LazyLock<Regex> = LazyLock::new(|| re(r"([A-Za-z']+)?\{([^{}]*)\}"));
        static ADDRESS: LazyLock<Regex> = LazyLock::new(|| {
            re(concat!(
                r#"(?P<url>(?:https?://|www\.)[^\s<>"']+)"#,
                r"|(?P<mail>[\w.+-]+@[\w-]+(?:\.[\w-]+)+)",
                r#"|(?P<file>(?<![\w@./-])(?P<folder>/?(?:[\w~-]+/)+)?(?P<stem>[\w-]+(?:\.[\w-]+)*)\.(?P<ending>[A-Za-z][A-Za-z0-9]{0,9})(?![\w-])(?P<path>/[^\s<>"']*)?)"#
            ))
        });
        static EMOJI: LazyLock<Regex> = LazyLock::new(|| {
            re(
                "[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{1F1E6}-\u{1F1FF}\u{2190}-\u{21FF}\u{2B00}-\u{2BFF}\u{FE0F}\u{200D}\u{20E3}]+",
            )
        });
        static EMOTICON: LazyLock<Regex> = LazyLock::new(|| {
            re(concat!(
                r"(?<![A-Za-z0-9])(?:[:;=]['^-]?[DPpOo3|/\\*\]\[}{><]+|[)(\]\[][-^']?[:;=]|<3+|</3|\^_?\^|-_-|[oO]_[oO]|>_<|T_T|\\o/|:'[()])(?![A-Za-z0-9])",
                r"|[:;]['^-]?[)(]+",
                r"|(?<![A-Za-z0-9)])=['^-]?[)(]+|=['^-]?[)(]+(?![A-Za-z0-9(.$-])",
                r"|(?<=[A-Za-z]{2})<3+(?![.,]?\d)"
            ))
        });
        static ELLIPSIS: LazyLock<Regex> = LazyLock::new(|| re(r"\.{3,}"));
        static SUB_EQ_SP: LazyLock<Regex> = LazyLock::new(|| re(r"(?<=\d)\s-\s(?=\d[\d.,]*\s?=)"));
        static SUB_EQ: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\d.,/-])(\d[\d.,]*)-(?=\d[\d.,]*=)"));
        static DASHES: LazyLock<Regex> = LazyLock::new(|| re(r"-{2,}|\s-\s"));
        static WO: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)\bw/o\b"));
        static W_SLASH: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)\bw/(?=\s|$)"));
        static NA: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)\bn/a\b"));
        static HAS_CMP: LazyLock<Regex> = LazyLock::new(|| re(r"[<>≥≤≠]|!="));
        static HAS_DIGIT: LazyLock<Regex> = LazyLock::new(|| re(r"\d"));

        let mut text = sub_with(&VULGAR, input, |c, _| Self::vulgar_cb(c));
        text = sub_with(&self.area_re, &text, |c, _| self.square_cb(c));
        text = text.replace('²', " squared ").replace('³', " cubed ");
        text = text
            .nfkc()
            .collect::<String>()
            .replace('⁄', "/")
            .replace('−', " minus ");
        if !text.is_ascii() {
            text = sub_with(&ACCENTED, &text, |c, _| {
                let word = opt(c, 1).unwrap().to_lowercase();
                let arpa = accent_decides(&word).unwrap();
                let plur = if opt(c, 2).is_some_and(|s| !s.is_empty()) {
                    " Z"
                } else {
                    ""
                };
                format!("{{{arpa}{plur}}}")
            });
            text = text.chars().map(plain_letter).collect();
        }
        text = sub_with(&EN_DASH_NUM, &text, |_, _| "-".into());
        text = sub_with(&DAY_RANGE, &text, |c, f| self.day_range_cb(c, f));
        for (old, new) in [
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
            (']', ')'),
        ] {
            if text.contains(old) {
                text = text.replace(old, &new.to_string());
            }
        }
        state.inline.clear();
        text = sub_with(&INLINE_RE, &text, |c, _| Self::inline_cb(state, c));
        text = text.replace('{', "(").replace('}', ")");
        text = sub_with(&ADDRESS, &text, |c, _| self.address_cb(c, is_word));
        text = text.replace('→', " to ");
        text = sub_with(&EMOJI, &text, |_, _| " ".into());
        text = sub_with(&EMOTICON, &text, |_, _| " ".into());
        text = sub_with(&ELLIPSIS, &text, |_, _| "…".into());
        text = sub_with(&SUB_EQ_SP, &text, |_, _| " minus ".into());
        text = sub_with(&SUB_EQ, &text, |c, _| {
            format!("{} minus ", opt(c, 1).unwrap())
        });
        text = sub_with(&DASHES, &text, |_, _| "—".into());
        text = sub_with(&WO, &text, |_, _| " without ".into());
        text = sub_with(&W_SLASH, &text, |_, _| " with ".into());
        text = sub_with(&NA, &text, |_, _| " not applicable ".into());
        text = text.replace("'n'", " 'n ");
        if is_match(&HAS_CMP, &text) {
            text = Self::mark_comparisons(&text);
        }
        if is_match(&HAS_DIGIT, &text) {
            text = self.figures(&text, state, is_word);
        }
        self.signs(&text, is_word)
    }

    fn figures<F: Fn(&str) -> bool>(
        &self,
        input: &str,
        state: &mut RunState,
        is_word: &F,
    ) -> String {
        static FORMULA_END: LazyLock<Regex> = LazyLock::new(|| {
            re(concat!(
                r"(?<![\w$])(?<!\d\s)\$(?:(?=[^\s\d$.,;:!?)])[^$\n]{0,80}",
                r"|(?=\d)[^$\n]{0,80}[=^_\\{}+*/<>][^$\n]{0,80}",
                r"|(?=\s)[^$\n]{0,80}[=^_\\{}+*<>][^$\n]{0,80})\d\s?\$(?![\w$])"
            ))
        });
        static CONTINENTAL: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\w.,])([1-9]\d{0,2}(?:\.\d{3})+),(\d{1,2})(?!\d|[.,]\d)"));
        static COMMA_AFTER_SIGN: LazyLock<Regex> = LazyLock::new(|| {
            re(&format!(
                r"((?:[$£€¥₹]|(?<![A-Za-z])(?:{CURRENCY_CODES}))\s?-?\d+),(\d{{1,2}})(?!\d|[.,]\d)"
            ))
        });
        static COMMA_BEFORE_SIGN: LazyLock<Regex> = LazyLock::new(|| {
            re(&format!(
                r"(?<![\w.,])(\d+),(\d{{1,2}})(?=\s?(?:%|{SIGN_AFTER}))"
            ))
        });
        static MONEY: LazyLock<Regex> = LazyLock::new(|| {
            re(&format!(
                r"(?:(?<![\w.])(?P<minus>-)\s?)?(?P<symbol>[$£€¥₹]|(?<![A-Za-z])(?:{CURRENCY_CODES})(?![A-Za-z]))\s?(?P<inner>-)?{AMOUNT}(?:\s?(?P<scale>thousand|million|billion|trillion|bn|[kKmMbB])(?![A-Za-z]))?"
            ))
        });
        static RANGE_BEFORE_SIGN: LazyLock<Regex> = LazyLock::new(|| {
            re(&format!(
                r"(?<![\w.,-])(\d[\d,]*(?:\.\d+)?)-(?=\d[\d,]*(?:\.\d+)?\s?(?:{SIGN_AFTER}))"
            ))
        });
        static MONEY_AFTER: LazyLock<Regex> = LazyLock::new(|| {
            re(&format!(
                r"(?:(?<![\w.])(?P<minus>-)\s?)?(?<![\w.,^])(?P<whole>\d{{1,3}}(?:,\d{{3}})+|[1-9]\d{{0,2}}(?: \d{{3}})+|\d+)(?:\.(?P<fraction>\d+))?\s?(?P<symbol>{SIGN_AFTER})"
            ))
        });
        static CENTS: LazyLock<Regex> = LazyLock::new(|| re(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s?¢"));
        static CLOCK_ZONE: LazyLock<Regex> = LazyLock::new(|| {
            let clock = r"\d{1,2}:[0-5]\d(?:\s?[AaPp]\.?[Mm]\.?)?|\b\d{1,2}\s?[AaPp]\.?[Mm]\.?";
            re(&format!(r"({clock})\s({ZONES})\b"))
        });
        static DOT_PM: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\d.,:])(\d{1,2})\.([0-5]\d)(?=\s?[AaPp]\.?[Mm]\b)"));
        static DOT_TIMES: LazyLock<Regex> = LazyLock::new(|| {
            re(
                r"(?<![\d.,:])(\d{1,2})\.(00|15|30|45)(\s?(?:to|until|till|and|[-—])\s?)(\d{1,2})\.(00|15|30|45)(?!\d|\.\d)",
            )
        });
        static CLOCK_RANGE: LazyLock<Regex> = LazyLock::new(|| {
            let clock = r"\d{1,2}:[0-5]\d(?:\s?[AaPp]\.?[Mm]\.?)?|\b\d{1,2}\s?[AaPp]\.?[Mm]\.?";
            re(&format!(
                r"({clock})\s?[-—]\s?(?=\d{{1,2}}(?::[0-5]\d|\s?[AaPp]\.?[Mm]\b))"
            ))
        });
        static RATIO: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\d:.,])(\d{1,3}):(\d{1,3}(?:,\d{3})+|\d+)(?![\d:]|[.,]\d)"));
        static TIME: LazyLock<Regex> = LazyLock::new(|| {
            re(&format!(
                r"(?<![\d:])(\d{{1,2}}):([0-5]\d)(?::([0-5]\d))?{HALF_DAY}?(?![\d:])"
            ))
        });
        static HOUR_HALF: LazyLock<Regex> =
            LazyLock::new(|| re(&format!(r"(?<![\d.:,])(\d{{1,2}}){HALF_DAY}(?![A-Za-z])")));
        static SLASH_SEEN: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\d/.])(\d{1,2})/(\d{1,2})(?:/(?:\d{4}|\d{2}))?(?![\d/])"));
        static HAS_FULL_SLASH_DATE: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\d/])\d{1,2}/\d{1,2}/(?:\d{4}|\d{2})(?![\d/])"));
        static ISO_DASH: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\d-])(\d{4})-(\d{1,2})-(\d{1,2})(?![\d-])"));
        static ISO_SLASH: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\d/])(\d{4})/(\d{1,2})/(\d{1,2})(?![\d/])"));
        static DOT_DATE: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\d.])(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\d|\.\d)"));
        static SLASH_DATE: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\d/])(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})(?![\d/])"));
        static MONTH_DAYS: LazyLock<Regex> = LazyLock::new(|| {
            re(&format!(
                r"\b({MONTH_PATTERN})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\s?[-—]\s?(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?(?![\d:])"
            ))
        });
        static DAYS_MONTH: LazyLock<Regex> = LazyLock::new(|| {
            re(&format!(
                r"(?<![\d.,/:-])(\d{{1,2}})(?:st|nd|rd|th)?\s?[-—]\s?(\d{{1,2}})(?:st|nd|rd|th)?\s+({MONTH_PATTERN})\b(?:,?\s+(\d{{4}}))?"
            ))
        });
        static MONTH_DAY: LazyLock<Regex> = LazyLock::new(|| {
            re(&format!(
                r"\b({MONTH_PATTERN})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?(?![\d:])"
            ))
        });
        static DAY_MONTH: LazyLock<Regex> = LazyLock::new(|| {
            re(&format!(
                r"(?<![\d.,/:-])(\d{{1,2}})(?:st|nd|rd|th)?\s+({MONTH_PATTERN})\b(\.(?=\s+[a-z\d]))?(?:,?\s+(\d{{4}}))?"
            ))
        });
        static PHONE10: LazyLock<Regex> = LazyLock::new(|| {
            re(r"(?<![\d-])(?:\+?(1)[-.\s])?\(?(\d{3})\)?[-.\s](\d{3})[-.\s](\d{4})(?![\d-])")
        });
        static PHONE7: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\w.,-])(\d{3})-(\d{4})(?![\w-])"));
        static VER_MULTI: LazyLock<Regex> = LazyLock::new(|| {
            re(r"(?<![\w.])([vV])?(\d+(?:\.\d+){2,})(?:-(\d+)(?![\w-]|\.\d))?(?![\w])")
        });
        static VER_V: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\w.])([vV])(\d+)\.(\d{2,3})(?!\d|\.\d|\w)"));
        static VER_NAMED: LazyLock<Regex> = LazyLock::new(|| {
            re(&format!(
                r"(?i)\b({VERSIONED})(\.?\s(?:(?:from|to)\s)?)(\d+)\.(\d{{2,3}})(?:(\s(?:to|or|and)\s)(\d+)\.(\d{{2,3}}))?(?!\d|\.\d|\s?%|\s(?:percent|million|billion)\b)"
            ))
        });
        static CODE: LazyLock<Regex> = LazyLock::new(|| {
            re(r"(?<![\w.,/-])(#)?([A-Za-z0-9]+(?:-[A-Za-z0-9]+)+)(?![\w-]|[.,]\d)")
        });
        static SLASHED: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\w.,/-])(\d+(?:/\d+){2,})(?![\w/]|[.,]\d)"));
        // Rewritten without Python's conditional `(?(lead)...)` group:
        static GROUPED: LazyLock<Regex> = LazyLock::new(|| {
            re(concat!(
                r"(?<![\w.,:/#+-])(\+)?",
                r"(?:([A-Z]{2}) ([A-Z0-9]*\d[A-Z0-9]*(?: [A-Z0-9]*\d[A-Z0-9]*)+)(?: ([A-Z]{2})(?!\w))?",
                r"|([A-Z0-9]*\d[A-Z0-9]*(?: [A-Z0-9]*\d[A-Z0-9]*)+))",
                r"(?![\w]|[.,:/-]\d|\s?[%°])"
            ))
        });
        static MINUS_NUM: LazyLock<Regex> = LazyLock::new(|| re(r"(?<![\w.])-(?=\d)"));
        static BY_LEN: LazyLock<Regex> = LazyLock::new(|| {
            re(&format!(
                r"(?:(?<=\d)\s?[xX×]|×)\s?(?=\d[\d.,]*\s?(?:{LENGTHS})\b)"
            ))
        });
        static TIMES_NUM: LazyLock<Regex> = LazyLock::new(|| re(r"(?<=\d)\s[xX×]\s(?=\d)"));
        static CHAT_DIGIT: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\w/'])[A-Za-z0-9/]*[0-9/][A-Za-z0-9/]*(?![\w/'])"));
        static DECADE: LazyLock<Regex> = LazyLock::new(|| re(r"(?<![\w.])'?(\d{2}|\d{4})'?s\b"));
        static ORDINAL_RE: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\w.])(\d+)(?:st|nd|rd|th)\b"));
        static RESOLUTION: LazyLock<Regex> = LazyLock::new(|| {
            re(r"(?<![\w.])(144|240|360|480|540|576|720|900|1080|1440|2160|4320)([pi])\b")
        });
        static PERCENT: LazyLock<Regex> = LazyLock::new(|| re(r"(\d[\d,]*(?:\.\d+)?)\s?%"));
        static MIXED_FRAC: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\d/.,-])(\d+) (\d)/(2|3|4|5|6|8|10|16)(?![\d/]|\.\d)"));
        static FRAC: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\d/.])(\d+)/(\d+)(?![\d/]|\.\d)"));
        static YEAR_RANGE: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\w.,-])(\d{4})[-–](\d{4})(?![\w.,-])"));
        static NUM_RANGE: LazyLock<Regex> =
            LazyLock::new(|| re(r"(?<![\w.,-])(\d+)[-–](\d+)(?![\w-]|[.,]\d)"));
        static MULT_X: LazyLock<Regex> = LazyLock::new(|| re(r"(?<![\w.])(\d+)x\b"));
        static POW: LazyLock<Regex> = LazyLock::new(|| re(r"(?<=\d)\^(?=\d)"));

        let mut text = sub_with(&FORMULA_END, input, |c, _| {
            let s = c.get(0).unwrap().as_str();
            format!("{}{FORMULA_SIGN}", &s[..s.len() - 1])
        });
        text = sub_with(&CONTINENTAL, &text, |c, _| {
            let g1 = opt(c, 1).unwrap();
            let groups: Vec<&str> = g1.split('.').collect();
            if groups.len() == 4
                && groups
                    .iter()
                    .all(|g| g.parse::<u32>().is_ok_and(|n| n <= 255))
            {
                return c.get(0).unwrap().as_str().to_string();
            }
            format!("{}.{}", groups.join(","), opt(c, 2).unwrap())
        });
        text = sub_with(&COMMA_AFTER_SIGN, &text, |c, _| {
            format!("{}.{}", opt(c, 1).unwrap(), opt(c, 2).unwrap())
        });
        text = sub_with(&COMMA_BEFORE_SIGN, &text, |c, _| {
            format!("{}.{}", opt(c, 1).unwrap(), opt(c, 2).unwrap())
        });
        let money_cb = |c: &Captures<'_, str>| {
            let whole = c.name("whole").unwrap().as_str().replace([',', ' '], "");
            let sym = c.name("symbol").unwrap().as_str();
            let frac = c.name("fraction").map(|m| m.as_str());
            let scale = c.name("scale").map(|m| m.as_str());
            let words = self.amount(sym, &whole, frac, scale);
            let neg = c.name("minus").is_some() || c.name("inner").is_some();
            format!("{}{words} ", if neg { " minus " } else { " " })
        };
        text = sub_with(&MONEY, &text, |c, _| money_cb(c));
        text = sub_with(&RANGE_BEFORE_SIGN, &text, |c, _| {
            format!("{} to ", opt(c, 1).unwrap())
        });
        text = sub_with(&MONEY_AFTER, &text, |c, _| money_cb(c));
        text = sub_with(&CENTS, &text, |c, _| {
            let val = opt(c, 1).unwrap();
            format!(
                " {} {} ",
                number_words(val),
                if val == "1" { "cent" } else { "cents" }
            )
        });

        // times of day, lengths of time, ratios
        text = sub_with(&CLOCK_ZONE, &text, |c, _| {
            format!("{} {}", opt(c, 1).unwrap(), spelled(opt(c, 2).unwrap()))
        });
        text = sub_with(&DOT_PM, &text, |c, _| {
            format!("{}:{}", opt(c, 1).unwrap(), opt(c, 2).unwrap())
        });
        text = sub_with(&DOT_TIMES, &text, |c, f| self.dot_times_cb(c, f));
        text = sub_with(&CLOCK_RANGE, &text, |c, _| {
            format!("{} to ", opt(c, 1).unwrap())
        });
        text = sub_with(&RATIO, &text, Self::ratio_cb);
        text = sub_with(&TIME, &text, |c, f| self.time_cb(c, f));
        text = sub_with(&HOUR_HALF, &text, |c, f| {
            format!(
                " {} {}",
                cardinal(opt(c, 1).unwrap().parse::<u128>().unwrap_or(0)),
                Self::half_day(c, f, opt(c, 2), opt(c, 3))
            )
        });

        // dates
        let seen: Vec<(usize, usize)> = SLASH_SEEN
            .captures_iter(text.as_str())
            .filter_map(Result::ok)
            .filter_map(|c| {
                let a = opt(&c, 1)?.parse::<usize>().ok()?;
                let b = opt(&c, 2)?.parse::<usize>().ok()?;
                ((a, b) != (24, 7)).then_some((a, b))
            })
            .collect();
        state.day_first = seen.iter().any(|&(a, b)| a > 12 && b <= 12)
            && !seen.iter().any(|&(a, b)| b > 12 && a <= 12);
        state.dated = is_match(&HAS_FULL_SLASH_DATE, &text);
        text = sub_with(&ISO_DASH, &text, |c, _| {
            Self::date_words(
                opt(c, 2).unwrap().parse().unwrap_or(0),
                opt(c, 3).unwrap().parse().unwrap_or(0),
                opt(c, 1),
                false,
            )
            .unwrap_or_else(|| c.get(0).unwrap().as_str().to_string())
        });
        text = sub_with(&ISO_SLASH, &text, |c, _| {
            Self::date_words(
                opt(c, 2).unwrap().parse().unwrap_or(0),
                opt(c, 3).unwrap().parse().unwrap_or(0),
                opt(c, 1),
                false,
            )
            .unwrap_or_else(|| c.get(0).unwrap().as_str().to_string())
        });
        text = sub_with(&DOT_DATE, &text, |c, _| Self::dot_date_cb(c));
        text = sub_with(&SLASH_DATE, &text, |c, _| self.slash_date_cb(state, c));
        text = sub_with(&MONTH_DAYS, &text, |c, _| Self::days_of_month_cb(c));
        text = sub_with(&DAYS_MONTH, &text, |c, _| Self::days_of_month_cb(c));
        text = sub_with(&MONTH_DAY, &text, |c, _| {
            let m = month_number(opt(c, 1).unwrap()).unwrap_or(0);
            let d = opt(c, 2).unwrap().parse().unwrap_or(0);
            Self::date_words(m, d, opt(c, 3), false)
                .unwrap_or_else(|| c.get(0).unwrap().as_str().to_string())
        });
        text = sub_with(&DAY_MONTH, &text, |c, _| Self::day_month_cb(c));

        // telephone numbers, versions, codes
        text = sub_with(&PHONE10, &text, |c, _| Self::phone_cb(c));
        text = sub_with(&PHONE7, &text, |c, _| Self::phone_cb(c));
        text = sub_with(&VER_MULTI, &text, |c, _| {
            let v = opt(c, 1)
                .map(|s| format!("{} ", spelled(s)))
                .unwrap_or_default();
            let parts = opt(c, 2)
                .unwrap()
                .split('.')
                .map(version_part)
                .collect::<Vec<_>>()
                .join(" point ");
            let dash = opt(c, 3)
                .map(|s| format!(" dash {}", number_words(s)))
                .unwrap_or_default();
            format!(" {v}{parts}{dash} ")
        });
        text = sub_with(&VER_V, &text, |c, _| {
            format!(
                " {} {} point {} ",
                spelled(opt(c, 1).unwrap()),
                cardinal(opt(c, 2).unwrap().parse().unwrap_or(0)),
                minor_part(opt(c, 3).unwrap())
            )
        });
        text = sub_with(&VER_NAMED, &text, |c, _| {
            let tail = match opt(c, 5) {
                Some(g5) => format!(
                    "{g5}{} point {}",
                    cardinal(opt(c, 6).unwrap().parse().unwrap_or(0)),
                    minor_part(opt(c, 7).unwrap())
                ),
                None => String::new(),
            };
            format!(
                "{}{}{} point {}{tail} ",
                opt(c, 1).unwrap(),
                opt(c, 2).unwrap(),
                cardinal(opt(c, 3).unwrap().parse().unwrap_or(0)),
                minor_part(opt(c, 4).unwrap())
            )
        });
        text = sub_with(&CODE, &text, |c, f| self.code_cb(c, f, is_word));
        text = sub_with(&SLASHED, &text, |c, _| {
            let parts: Vec<&str> = opt(c, 1).unwrap().split('/').collect();
            format!(" {} ", Self::digit_groups(&parts, "zero"))
        });
        text = sub_with(&GROUPED, &text, |c, f| self.grouped_cb(c, f, is_word));

        text = sub_with(&MINUS_NUM, &text, |_, _| " minus ".into());
        text = sub_with(&BY_LEN, &text, |_, _| " by ".into());
        text = sub_with(&TIMES_NUM, &text, |_, _| " times ".into());
        text = sub_with(&CHAT_DIGIT, &text, |c, _| self.chat_form_cb(c));
        text = sub_with(&DECADE, &text, |c, _| {
            let num = opt(c, 1).unwrap();
            let val = num.parse::<u128>().unwrap_or(0);
            let spoken = if num.len() == 4 {
                year(val)
            } else {
                cardinal(val)
            };
            format!(" {} ", plural_of(&spoken))
        });
        text = sub_with(&ORDINAL_RE, &text, |c, _| {
            format!(" {} ", ordinal(opt(c, 1).unwrap().parse().unwrap_or(0)))
        });
        text = sub_with(&RESOLUTION, &text, |c, _| {
            format!(
                " {} {} ",
                pairs(opt(c, 1).unwrap().parse().unwrap_or(0)),
                spelled(opt(c, 2).unwrap())
            )
        });
        text = sub_with(&PERCENT, &text, |c, _| {
            format!(" {} percent ", number_words(opt(c, 1).unwrap()))
        });
        text = sub_with(&self.area_plain_re, &text, |c, _| self.square_cb(c));
        text = sub_with(&self.unit_re, &text, |c, f| self.measure_cb(c, f));
        text = sub_with(&MIXED_FRAC, &text, |c, _| Self::mixed_fraction_cb(c));
        text = sub_with(&FRAC, &text, |c, f| self.fraction_cb(state, c, f));
        text = sub_with(&YEAR_RANGE, &text, |c, _| {
            format!(
                " {} to {} ",
                year(opt(c, 1).unwrap().parse().unwrap_or(0)),
                year(opt(c, 2).unwrap().parse().unwrap_or(0))
            )
        });
        text = sub_with(&NUM_RANGE, &text, |c, _| {
            format!(
                " {} to {} ",
                number_words(opt(c, 1).unwrap()),
                number_words(opt(c, 2).unwrap())
            )
        });
        text = sub_with(&MULT_X, &text, |c, _| {
            format!(" {} times ", number_words(opt(c, 1).unwrap()))
        });
        text = sub_with(&POW, &text, |_, _| " to the power of ".into());
        text
    }

    fn signs<F: Fn(&str) -> bool>(&self, input: &str, is_word: &F) -> String {
        static SIZE_RANGE: LazyLock<Regex> =
            LazyLock::new(|| re(&format!(r"(?<![\w-])({SIZES})-({SIZES})(?![\w-])")));
        static HASH_NUM: LazyLock<Regex> = LazyLock::new(|| re(r"#(?=\d)"));
        static HASH_CODE: LazyLock<Regex> = LazyLock::new(|| re(r"#(?=[A-Z]{1,4}-?\d)"));
        static HASH_WORD: LazyLock<Regex> = LazyLock::new(|| re(r"#(?=[A-Za-z])"));
        static TILDE_NUM: LazyLock<Regex> = LazyLock::new(|| re(r"~(?=\s?\d)"));
        static TWO_CMP: LazyLock<Regex> = LazyLock::new(|| {
            re(&format!(
                r"(?<=[\w\s{END}{IS_MARK}])(>=|<=|!=)(?=[\w\s{SPELL}])"
            ))
        });
        static TI_SUFFIX: LazyLock<Regex> = LazyLock::new(|| re(r"(?<=\d) Ti\b"));
        static REF_NO: LazyLock<Regex> = LazyLock::new(|| re(r"\b([Rr])ef\.\s?[Nn]o\.(?=\s)"));
        static DOTTED: LazyLock<Regex> = LazyLock::new(|| re(r"\b((?:[A-Za-z]\.){2,})"));
        static ABBR: LazyLock<Regex> =
            LazyLock::new(|| re(r"\b([A-Za-z]{1,6})\b(\.?)(?![A-Za-z'’])"));
        static HAS_DIGIT: LazyLock<Regex> = LazyLock::new(|| re(r"\d"));
        static GLUED: LazyLock<Regex> = LazyLock::new(|| {
            re(r"(?<![\w'.])(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*\d)[A-Za-z0-9]+(?![\w']|\.\d)")
        });
        static ANY_NUM: LazyLock<Regex> = LazyLock::new(|| {
            re(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|(?<![\w.])\.\d+")
        });
        static ALPHA_SLASH: LazyLock<Regex> = LazyLock::new(|| re(r"(?<=[A-Za-z])/(?=[A-Za-z])"));
        static ANGLE_CMP: LazyLock<Regex> = LazyLock::new(|| {
            re(&format!(
                r"(?<=\d){IS_MARK}?\s?[<>]\s?(?=\d)|(?<=\s)[<>](?=\s)"
            ))
        });
        static SYMBOLS_RE: LazyLock<Regex> = LazyLock::new(|| re(r"[&@+=%×÷±©§°≥≤≠≈∞√π]"));

        let mut text = Self::named_letters(input);
        if text.contains('<') || text.contains('>') {
            text = Self::joined_comparisons(&text);
        }
        text = sub_with(&SIZE_RANGE, &text, |c, _| {
            format!(
                " {} to {} ",
                spelled(opt(c, 1).unwrap()),
                spelled(opt(c, 2).unwrap())
            )
        });
        text = sub_with(&HASH_NUM, &text, |_, _| " number ".into());
        text = sub_with(&HASH_CODE, &text, |_, _| " number ".into());
        text = sub_with(&HASH_WORD, &text, |_, _| " hashtag ".into());
        text = sub_with(&TILDE_NUM, &text, |_, _| " about ".into());
        text = sub_with(&TWO_CMP, &text, |c, f| {
            let words = match opt(c, 1).unwrap() {
                ">=" => "greater than or equal to",
                "<=" => "less than or equal to",
                _ => "not equal to",
            };
            Self::compared(c, f, words)
        });
        text = sub_with(&TI_SUFFIX, &text, |_, _| format!(" {}", spelled("TI")));
        text = sub_with(&REF_NO, &text, |c, _| {
            format!("{}eference number", opt(c, 1).unwrap())
        });
        if text.contains('.') {
            text = sub_with(&DOTTED, &text, Self::dotted_cb);
        }
        text = sub_with(&ABBR, &text, |c, f| self.abbreviation_cb(c, f));
        if is_match(&HAS_DIGIT, &text) {
            text = sub_with(&GLUED, &text, |c, _| self.glued_cb(c, is_word));
            text = sub_with(&ANY_NUM, &text, |c, f| self.number_cb(c, f, is_word));
        }
        text = sub_with(&ALPHA_SLASH, &text, |_, _| " ".into());
        text = sub_with(&ANGLE_CMP, &text, |c, f| {
            let words = if c.get(0).unwrap().as_str().contains('<') {
                "less than"
            } else {
                "greater than"
            };
            Self::compared(c, f, words)
        });
        text = sub_with(&SYMBOLS_RE, &text, |c, f| {
            let ch = c.get(0).unwrap().as_str().chars().next().unwrap();
            let word = symbol_word(ch).unwrap();
            if matches!(ch, '≥' | '≤' | '≠') {
                Self::compared(c, f, word)
            } else {
                format!(" {word} ")
            }
        });
        text.replace(IS_MARK, "")
    }

    fn unstretched(word: &str) -> Vec<String> {
        static TRIPLE: LazyLock<Regex> = LazyLock::new(|| re(r"(.)\1\1"));
        static RUN3: LazyLock<Regex> = LazyLock::new(|| re(r"(.)\1{2,}"));
        static LIKED_END: LazyLock<Regex> = LazyLock::new(|| re(r"([lfsz])\1\1+$"));
        static END_RUN3: LazyLock<Regex> = LazyLock::new(|| re(r"(.)\1{2,}$"));
        if !is_match(&TRIPLE, word) {
            return Vec::new();
        }
        let cut = |double_inside: bool, double_final: bool| -> String {
            sub_with(&RUN3, word, |c, full| {
                let m = c.get(0).unwrap();
                let is_final = m.end() == full.len();
                let ch = opt(c, 1).unwrap();
                let count = if if is_final {
                    double_final
                } else {
                    double_inside
                } {
                    2
                } else {
                    1
                };
                ch.repeat(count)
            })
        };
        let all_m = !word.is_empty() && word.chars().all(|c| c == 'm');
        let trimmed_end = sub_with(&END_RUN3, word, |c, _| opt(c, 1).unwrap().to_string());
        let liked = is_match(&LIKED_END, word) || all_m || trimmed_end == "to";
        let ordered = [
            cut(true, liked),
            cut(true, !liked),
            cut(false, liked),
            cut(false, !liked),
        ];
        let mut seen = Vec::new();
        for cand in ordered {
            if !seen.contains(&cand) {
                seen.push(cand);
            }
        }
        seen
    }

    fn chat_words(chat: &str, raw: &str) -> Vec<Word> {
        if chat == "-" {
            return Vec::new();
        }
        chat.split_whitespace()
            .map(|part| {
                if let Some(rest) = part.strip_prefix('*') {
                    Word {
                        text: rest.to_lowercase(),
                        attach: false,
                        raw: raw.to_string(),
                        spell: true,
                        phones: None,
                    }
                } else {
                    Word::plain(part.to_lowercase(), part.to_string())
                }
            })
            .collect()
    }

    fn is_reply(out: &[Token], place: usize) -> bool {
        let mut marks = Vec::with_capacity(2);
        for step in [-1isize, 1isize] {
            let mut index = place as isize + step;
            while index >= 0
                && (index as usize) < out.len()
                && matches!(out[index as usize], Token::Punct(m) if "\"'()".contains(m))
            {
                index += step;
            }
            if index < 0 || (index as usize) >= out.len() {
                marks.push(None);
            } else {
                match &out[index as usize] {
                    Token::Word(_) => return false,
                    Token::Punct(mark) => {
                        marks.push(Some(*mark));
                        let beyond_idx = index + step;
                        if *mark == ','
                            && beyond_idx >= 0
                            && (beyond_idx as usize) < out.len()
                            && let Token::Word(w) = &out[beyond_idx as usize]
                            && w.text.chars().count() == 1
                            && w.text != "i"
                        {
                            return false;
                        }
                    }
                }
            }
        }
        marks != [Some(','), Some(',')]
    }

    fn word_tokens<F: Fn(&str) -> bool>(
        &self,
        raw: &str,
        all_caps: bool,
        previous: &str,
        following: bool,
        fresh: bool,
        is_word: &F,
    ) -> Vec<Word> {
        static CAPITALS_RE: LazyLock<Regex> =
            LazyLock::new(|| re(r"\A[a-z]+(?:[A-Z][a-z]+)*[A-Z]{2,}(?:'s)?\z"));
        static CAMEL_PARTS: LazyLock<Regex> =
            LazyLock::new(|| re(r"[A-Z]?[a-z']+|[A-Z]+(?![a-z])"));

        let lower = raw.to_lowercase();
        if let Some(chat) = self.chat.get(&lower)
            && (raw.len() > 1 || is_lower_str(raw))
            && !self.replies.contains(&lower)
        {
            return Self::chat_words(chat, raw);
        }
        if let Some(num) = roman_value(raw)
            && !previous.is_empty()
            && previous.chars().next().is_some_and(char::is_uppercase)
        {
            let words = if is_cardinal_after(&previous.to_lowercase()) {
                cardinal(num)
            } else {
                format!("the {}", ordinal(num))
            };
            return words
                .split_whitespace()
                .map(|w| Word::plain(w.to_string(), raw.to_string()))
                .collect();
        }
        let letters = raw.replace('\'', "");
        let possessive = lower.ends_with("'s");
        let stem = if possessive {
            &raw[..raw.len() - 2]
        } else {
            raw
        };
        if stem.chars().count() == 1 && is_alpha_str(stem) {
            let label = stem == "A"
                && !previous.is_empty()
                && (!following || (!fresh && is_labelled(&previous.to_lowercase())));
            if matches!(stem, "a" | "A" | "I" | "i") && !possessive && !label {
                return vec![Word::plain(stem.to_lowercase(), raw.to_string())];
            }
            return vec![Word {
                text: lower,
                attach: false,
                raw: raw.to_string(),
                spell: true,
                phones: None,
            }];
        }
        if stem.len() > 2
            && stem.starts_with(['S', 's', 'Z', 'z'])
            && lower.chars().collect::<HashSet<_>>().len() == 1
            && (all_caps || !is_upper_str(stem))
        {
            let ch = lower.chars().next().unwrap().to_string();
            return vec![Word {
                text: lower,
                attach: false,
                raw: raw.to_string(),
                spell: false,
                phones: Some(vec![(ch, 0)]),
            }];
        }
        if is_upper_str(stem)
            && is_alpha_str(stem)
            && (2..=5).contains(&stem.len())
            && (!all_caps || !is_word(&stem.to_lowercase()))
            && (is_initialism(stem) || !is_word(&stem.to_lowercase()))
        {
            return vec![Word {
                text: lower,
                attach: false,
                raw: raw.to_string(),
                spell: true,
                phones: None,
            }];
        }
        if !is_alpha_str(&letters) {
            return Vec::new();
        }
        let capitals = is_match(&CAPITALS_RE, raw);
        if capitals || !is_word(&lower) {
            if !capitals {
                for cand in Self::unstretched(&lower) {
                    if is_word(&cand) {
                        return vec![Word::plain(cand, raw.to_string())];
                    }
                }
            }
            let parts: Vec<&str> = CAMEL_PARTS
                .find_iter(raw)
                .filter_map(Result::ok)
                .map(|m| m.as_str())
                .collect();
            if parts.len() > 1 && parts.concat() == raw {
                let mut out: Vec<Word> = Vec::new();
                for part in parts {
                    let named = capitals && is_upper_str(part) && is_initialism(part);
                    let is_spelled = part.len() == 1
                        || named
                        || (is_upper_str(part) && !is_word(&part.to_lowercase()));
                    if capitals
                        && let Some(prev) = out.last_mut()
                        && prev.spell
                        && (is_spelled || part == "'s")
                    {
                        prev.text.push_str(&part.to_lowercase());
                        prev.raw.push_str(part);
                    } else {
                        let attach = !out.is_empty();
                        out.push(Word {
                            text: part.to_lowercase(),
                            attach,
                            raw: part.to_string(),
                            spell: is_spelled,
                            phones: None,
                        });
                    }
                }
                return out;
            }
        }
        vec![Word::plain(lower, raw.to_string())]
    }

    pub fn tokens<F: Fn(&str) -> bool>(&self, input: &str, is_word: &F) -> Vec<Token> {
        static RUNS_RE: LazyLock<Regex> = LazyLock::new(|| re(r"[A-Za-z]{2,}"));
        static TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| {
            re(&format!(
                r"{SPELL}([A-Za-z ]+){END}|{INLINE}(.){INLINE}|('?[A-Za-z]+(?:'[A-Za-z]+)*)|(\d+)|(-)|(\S)"
            ))
        });
        static FOLLOWS_ALPHA: LazyLock<Regex> = LazyLock::new(|| re(r"\A\s*[A-Za-z]"));
        static SHORT_END: LazyLock<Regex> = LazyLock::new(|| re(r#"\A[.!?…,;:—"')]*?(?:\s|$)"#));
        static SHORT_END_GREEDY: LazyLock<Regex> =
            LazyLock::new(|| re(r#"\A[.!?…,;:—"')]*(?:\s|$)"#));
        static REPLY_END: LazyLock<Regex> =
            LazyLock::new(|| re(r#"\A(?:[.?…,;—]*["']?(?:\s|$)|!+["']?\s*$)"#));
        let _ = &*SHORT_END;

        let mut state = RunState {
            inline: Vec::new(),
            day_first: false,
            dated: false,
        };
        let text = self.rewrite(input, &mut state, is_word);
        let runs: Vec<&str> = RUNS_RE
            .find_iter(&text)
            .filter_map(Result::ok)
            .map(|m| m.as_str())
            .collect();
        let upper_runs = runs.iter().filter(|r| is_upper_str(r)).count();
        let all_caps = runs.len() >= 3 && (upper_runs as f64) >= 0.6 * (runs.len() as f64);

        let mut out: Vec<Token> = Vec::new();
        let mut attach = false;
        let mut previous = String::new();
        let mut fresh = true;
        let mut short_places: Vec<usize> = Vec::new();
        let mut reply_places: Vec<usize> = Vec::new();

        for caps in TOKEN_RE.captures_iter(text.as_str()).filter_map(Result::ok) {
            let m = caps.get(0).unwrap();
            let before = text[..m.start()].chars().next_back().unwrap_or(' ');
            let after_slice = &text[m.end()..];

            if opt(&caps, 5).is_some() {
                // hyphen
                attach = matches!(out.last(), Some(Token::Word(_)))
                    && !before.is_whitespace()
                    && after_slice
                        .chars()
                        .next()
                        .is_some_and(char::is_alphanumeric);
                continue;
            }

            let mut new_words: Vec<Word> = Vec::new();
            if let Some(sp) = opt(&caps, 1) {
                new_words.push(Word {
                    text: sp.replace(' ', "").to_lowercase(),
                    attach: false,
                    raw: sp.to_string(),
                    spell: true,
                    phones: None,
                });
            } else if let Some(inl) = opt(&caps, 2) {
                let code = inl.chars().next().map_or(0, |c| c as u32);
                if let Some((written, phones)) = code
                    .checked_sub(INLINE_BASE)
                    .and_then(|idx| state.inline.get(idx as usize))
                {
                    new_words.push(Word {
                        text: written.to_lowercase(),
                        attach: false,
                        raw: written.clone(),
                        spell: false,
                        phones: Some(phones.clone()),
                    });
                }
            } else if let Some(mut word) = opt(&caps, 3) {
                let low = word.to_lowercase();
                if word.starts_with('\'') && !LEADING_APOSTROPHE.contains(&low.as_str()) {
                    out.push(Token::Punct('\''));
                    word = &word[1..];
                } else if word.starts_with('\'') && !is_word(&low) {
                    word = &word[1..];
                }
                let following = is_match(&FOLLOWS_ALPHA, after_slice);
                new_words = self.word_tokens(word, all_caps, &previous, following, fresh, is_word);
                previous = word.to_string();
                if matches!(word, "Ss" | "ss" | "Zz" | "zz")
                    && new_words.len() == 1
                    && (before.is_whitespace() || "\"'(".contains(before))
                    && is_match(&SHORT_END_GREEDY, after_slice)
                {
                    short_places.push(out.len());
                }
                let w_low = word.to_lowercase();
                if self.replies.contains(&w_low)
                    && (word.len() > 1 || is_lower_str(word))
                    && new_words.len() == 1
                    && (before.is_whitespace() || "\"'".contains(before))
                    && is_match(&REPLY_END, after_slice)
                {
                    reply_places.push(out.len());
                }
            } else if let Some(num) = opt(&caps, 4) {
                for part in number_words(num).split_whitespace() {
                    new_words.push(Word::plain(part.to_string(), num.to_string()));
                }
            } else if let Some(other) = opt(&caps, 6) {
                let ch = other.chars().next().unwrap();
                if is_punctuation(ch) {
                    let mid_apostrophe = ch == '\''
                        && before.is_alphanumeric()
                        && after_slice
                            .chars()
                            .next()
                            .is_some_and(char::is_alphanumeric);
                    if !mid_apostrophe {
                        out.push(Token::Punct(ch));
                    }
                    if ".!?;…".contains(ch) {
                        fresh = true;
                    }
                    attach = false;
                    continue;
                }
            }

            if let Some(first) = new_words.first_mut()
                && attach
            {
                first.attach = true;
            }
            let added = !new_words.is_empty();
            for w in new_words {
                out.push(Token::Word(w));
            }
            attach = false;
            fresh = fresh && !added;
        }

        for place in short_places {
            let mut first = place;
            let mut last = place + 1;
            while first > 0 {
                match &out[first - 1] {
                    Token::Word(_) => first -= 1,
                    Token::Punct(m) if "\"'()".contains(*m) => first -= 1,
                    _ => break,
                }
            }
            while last < out.len() {
                match &out[last] {
                    Token::Word(_) => last += 1,
                    Token::Punct(m) if "\"'()".contains(*m) => last += 1,
                    _ => break,
                }
            }
            let all_sounds = out[first..last].iter().all(|tok| match tok {
                Token::Punct(_) => true,
                Token::Word(w) => {
                    SOUNDS.contains(&w.text.as_str())
                        || (w.phones.is_some() && w.text.chars().collect::<HashSet<_>>().len() == 1)
                }
            });
            if all_sounds && let Token::Word(w) = &mut out[place] {
                let ch = w.text.chars().next().unwrap().to_string();
                w.phones = Some(vec![(ch, 0)]);
            }
        }

        for place in reply_places.into_iter().rev() {
            if Self::is_reply(&out, place)
                && let Token::Word(w) = &out[place]
            {
                let raw = w.raw.clone();
                let key = raw.to_lowercase();
                if let Some(chat) = self.chat.get(&key) {
                    let replacement: Vec<Token> = Self::chat_words(chat, &raw)
                        .into_iter()
                        .map(Token::Word)
                        .collect();
                    out.splice(place..=place, replacement);
                }
            }
        }

        out
    }
}

impl Default for Normalizer {
    fn default() -> Self {
        Self::new()
    }
}
