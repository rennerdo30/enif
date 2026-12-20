//! CMUdict ARPABET pronunciation -> narrow English TTS phones (port of `dizione/convert.py`, Apache-2.0).

use super::align::base;
use super::symbols::{Phone, is_phone, is_vowel};

const FORCE_SPELLINGS: [&str; 10] = [
    "forc", "ford", "sword", "worn", "torn", "sworn", "borne", "shorn", "pork", "divorc",
];
const PREFIXES: [&str; 8] = ["dis", "mis", "un", "in", "re", "non", "over", "pre"];
const WEAK_PREFIXES: [&str; 4] = ["be", "de", "re", "pre"];
const IRE_ENDINGS: [&str; 8] = ["ing", "ings", "ingly", "able", "y", "er", "ers", "est"];

fn is_arpa_vowel(name: &str) -> bool {
    matches!(
        name,
        "AA" | "AE"
            | "AH"
            | "AO"
            | "AW"
            | "AY"
            | "EH"
            | "ER"
            | "EY"
            | "IH"
            | "IY"
            | "OW"
            | "OY"
            | "UH"
            | "UW"
    )
}

fn consonant_ipa(name: &str) -> Option<&'static str> {
    Some(match name {
        "B" => "b",
        "CH" => "tʃ",
        "D" => "d",
        "DH" => "ð",
        "F" => "f",
        "G" => "ɡ",
        "HH" => "h",
        "JH" => "dʒ",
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
        _ => return None,
    })
}

fn full_vowel_ipa(name: &str) -> Option<&'static str> {
    Some(match name {
        "AA" => "ɑː",
        "AE" => "æ",
        "AH" => "ʌ",
        "AO" => "ɔː",
        "AW" => "aʊ",
        "AY" => "aɪ",
        "EH" => "ɛ",
        "ER" => "ɜː",
        "EY" => "eɪ",
        "IH" => "ɪ",
        "IY" => "iː",
        "OW" => "oʊ",
        "OY" => "ɔɪ",
        "UH" => "ʊ",
        "UW" => "uː",
        _ => return None,
    })
}

fn is_sibilant(name: &str) -> bool {
    matches!(name, "S" | "Z" | "SH" | "ZH" | "CH" | "JH")
}

fn is_vowel_letter(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')
}

pub fn is_arpabet_symbol(s: &str) -> bool {
    if consonant_ipa(s).is_some() {
        return true;
    }
    if let Some(last) = s.bytes().last()
        && matches!(last, b'0' | b'1' | b'2')
    {
        return is_arpa_vowel(&s[..s.len() - 1]);
    }
    false
}

pub fn is_arpabet(symbols: &[&str]) -> bool {
    !symbols.is_empty() && symbols.iter().all(|s| is_arpabet_symbol(s))
}

fn vowel_letters(run: &str) -> String {
    run.chars().filter(|c| is_vowel_letter(*c)).collect()
}

pub fn to_text(phones: &[Phone]) -> String {
    phones
        .iter()
        .map(|(p, s)| match *s {
            1 => format!("ˈ{p}"),
            2 => format!("ˌ{p}"),
            _ => p.clone(),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Parses `"h ə l ˈoʊ"` into `Vec<(phone, stress)>`. Returns an error on invalid symbols.
pub fn from_text(text: &str) -> Result<Vec<Phone>, String> {
    let mut phones = Vec::new();
    for unit in text.split_whitespace() {
        let mut chars = unit.chars();
        let first = chars.next().unwrap_or_default();
        let (stress, phone) = match first {
            'ˈ' => (1u8, chars.as_str()),
            'ˌ' => (2u8, chars.as_str()),
            _ => (0u8, unit),
        };
        if !is_phone(phone) {
            return Err(format!("{phone:?} is not a phone of the inventory"));
        }
        if stress != 0 && !is_vowel(phone) {
            return Err(format!("stress mark on the consonant {phone:?}"));
        }
        phones.push((phone.to_string(), stress));
    }
    Ok(phones)
}

struct WordView<'a> {
    word: &'a str,
    bases: Vec<&'a str>,
    stress: Vec<Option<u8>>,
    aligned: bool,
    runs: Vec<String>,
    starts: Vec<usize>,
}

impl<'a> WordView<'a> {
    fn new(word: &'a str, arpabet: &[&'a str], runs: Option<&[String]>) -> Self {
        let bases: Vec<&'a str> = arpabet.iter().map(|s| base(s)).collect();
        let stress: Vec<Option<u8>> = arpabet
            .iter()
            .map(|s| match s.as_bytes().last() {
                Some(b'0') => Some(0),
                Some(b'1') => Some(1),
                Some(b'2') => Some(2),
                _ => None,
            })
            .collect();
        let aligned = runs.is_some();
        let runs_vec = match runs {
            Some(r) => r.to_vec(),
            None => vec![String::new(); arpabet.len()],
        };
        let mut starts = Vec::with_capacity(runs_vec.len());
        let mut pos = 0usize;
        for run in &runs_vec {
            starts.push(pos);
            pos += run.len();
        }
        Self {
            word,
            bases,
            stress,
            aligned,
            runs: runs_vec,
            starts,
        }
    }

    fn count(&self) -> usize {
        self.bases.len()
    }

    fn base(&self, i: isize) -> Option<&'a str> {
        if i >= 0 && (i as usize) < self.bases.len() {
            Some(self.bases[i as usize])
        } else {
            None
        }
    }

    fn vowel(&self, i: isize) -> bool {
        self.base(i).is_some_and(is_arpa_vowel)
    }

    fn unstressed(&self, i: isize) -> bool {
        self.vowel(i) && self.stress[i as usize].unwrap_or(0) == 0
    }

    fn letters(&self, i: usize) -> String {
        vowel_letters(&self.runs[i])
    }

    fn before(&self, i: usize) -> &str {
        if self.aligned {
            self.word.get(..self.starts[i]).unwrap_or("")
        } else {
            ""
        }
    }

    fn after(&self, i: usize) -> &str {
        if self.aligned {
            self.word
                .get(self.starts[i] + self.runs[i].len()..)
                .unwrap_or("")
        } else {
            ""
        }
    }

    fn ends_with(&self, i: usize, symbols: &[&str]) -> bool {
        self.bases.get(i + 1..) == Some(symbols)
    }

    fn first_vowel(&self, i: usize) -> bool {
        !self.bases[..i].iter().any(|b| is_arpa_vowel(b))
    }

    fn next_vowel_stress(&self, i: usize) -> Option<u8> {
        for j in (i + 1)..self.count() {
            if is_arpa_vowel(self.bases[j]) {
                return self.stress[j];
            }
        }
        None
    }

    fn weak_prefix(&self, i: usize) -> bool {
        self.aligned
            && self.first_vowel(i)
            && self.letters(i) == "e"
            && WEAK_PREFIXES.iter().any(|p| self.word.starts_with(p))
            && matches!(self.before(i), "b" | "d" | "r" | "pr")
    }
}

fn north_or_force(w: &WordView<'_>, i: usize, before_vowel: bool) -> &'static str {
    if !w.aligned {
        return "ɔː";
    }
    let spelled = w.letters(i);
    if matches!(spelled.as_str(), "oa" | "oo" | "ou") {
        return "oː";
    }
    if spelled != "o" {
        return "ɔː";
    }
    let run = &w.runs[i];
    let o_pos = run.find('o').map_or(0, |p| p + 1);
    let tail = format!("{}{}", &run[o_pos..], w.after(i));
    let rest = match tail.chars().next() {
        Some(c) => &tail[c.len_utf8()..],
        None => "",
    };
    if !before_vowel {
        if rest.starts_with('e') {
            return "oː";
        }
        if w.before(i).ends_with('p') && rest.starts_with('t') {
            return "oː";
        }
        return if FORCE_SPELLINGS.iter().any(|s| w.word.contains(s)) {
            "oː"
        } else {
            "ɔː"
        };
    }
    if rest.starts_with('r') {
        return "ɔː";
    }
    if matches!(rest, "y" | "ies" | "ied" | "a" | "as" | "ah" | "er" | "ers")
        || ["ia", "io", "iu", "ing", "age"]
            .iter()
            .any(|p| rest.starts_with(p))
    {
        return "oː";
    }
    "ɔː"
}

fn weak_i(w: &WordView<'_>, i: usize) -> &'static str {
    let ii = i as isize;
    let nxt = w.base(ii + 1);
    let nxt2 = w.base(ii + 2);
    if nxt == Some("F") && nxt2 == Some("AH") && w.base(ii + 3) == Some("L") {
        return "i";
    }
    if (nxt == Some("T") && nxt2 == Some("IY"))
        || (nxt == Some("B") && matches!(nxt2, Some("AH") | Some("L")))
        || (nxt == Some("F") && nxt2 == Some("AY"))
    {
        return "ᵻ";
    }
    if nxt == Some("T")
        && w.ends_with(i, &["T"])
        && matches!(w.base(ii - 1), Some("R") | Some("ER"))
        && w.word.ends_with("ite")
    {
        return "ᵻ";
    }
    "ɪ"
}

fn weak_e(w: &WordView<'_>, i: usize) -> &'static str {
    let ii = i as isize;
    let nxt = w.base(ii + 1);
    let prev = w.base(ii - 1);
    if nxt == Some("T") && (w.ends_with(i, &["T"]) || w.ends_with(i, &["T", "S"])) {
        return if prev == Some("L") {
            "ə"
        } else if prev == Some("R") {
            "ᵻ"
        } else {
            "ɪ"
        };
    }
    if nxt == Some("S") && (w.ends_with(i, &["S", "T"]) || w.ends_with(i, &["S", "T", "L", "IY"])) {
        return "ɪ";
    }
    if nxt == Some("JH") {
        return "ɪ";
    }
    if nxt == Some("K") && w.base(ii + 2) == Some("T") {
        return "ɛ";
    }
    if nxt == Some("D") && w.ends_with(i, &["D"]) {
        return "ɪ";
    }
    "ə"
}

fn is_inflection(w: &WordView<'_>, i: usize) -> bool {
    if i + 1 >= w.count() || (w.aligned && !w.runs[i].contains('e') && !w.runs[i + 1].contains('e'))
    {
        return false;
    }
    let ii = i as isize;
    let nxt = w.base(ii + 1);
    let prev = w.base(ii - 1);
    if nxt == Some("D")
        && matches!(prev, Some("T") | Some("D"))
        && (w.ends_with(i, &["D"]) || w.ends_with(i, &["D", "L", "IY"]))
    {
        return true;
    }
    nxt == Some("Z") && prev.is_some_and(is_sibilant) && w.ends_with(i, &["Z"])
}

fn first_syllable(w: &WordView<'_>, i: usize) -> Option<&'static str> {
    if !w.aligned || !w.first_vowel(i) || w.next_vowel_stress(i).unwrap_or(0) == 0 {
        return None;
    }
    let word = w.word;
    let chars: Vec<char> = word.chars().collect();
    if i == 0 && word.starts_with('e') {
        if word.starts_with("ex") {
            return Some("ɛ");
        }
        if let (Some(&c1), Some(&c2)) = (chars.get(1), chars.get(2))
            && matches!(c1, 'n' | 'm' | 's')
            && !is_vowel_letter(c2)
            && c2 != c1
        {
            return Some("ɛ");
        }
        return Some("ɪ");
    }
    if w.weak_prefix(i) {
        if word.starts_with("pre")
            || (word.starts_with("be") && matches!(chars.get(2), Some('c' | 'g')))
        {
            return Some("ɪ");
        }
        return Some("ᵻ");
    }
    if w.letters(i) == "i"
        && word.starts_with("di")
        && chars.len() > 3
        && !is_vowel_letter(chars[2])
        && chars[2] != 's'
        && is_vowel_letter(chars[3])
    {
        return Some("ᵻ");
    }
    None
}

fn reduced(w: &WordView<'_>, i: usize) -> &'static str {
    let ii = i as isize;
    let name = w.bases[i];
    let spelled = w.letters(i);
    let nxt = w.base(ii + 1);
    let prev = w.base(ii - 1);
    if name == "IH" && nxt == Some("NG") {
        return "ɪ";
    }
    if is_inflection(w, i) {
        return "ᵻ";
    }
    if name == "AH" {
        if prev == Some("Y") && i > 0 && (w.runs[i - 1].contains('u') || w.runs[i].contains('u')) {
            return "ʊ";
        }
        if i == 0 && w.word.starts_with('a') {
            return "ɐ";
        }
        if i == 0 && nxt == Some("N") && w.word.starts_with("un") {
            return "ʌ";
        }
        if spelled == "a" && PREFIXES.contains(&w.before(i)) && w.runs[i].starts_with('a') {
            return "ɐ";
        }
    }
    if let Some(prefix) = first_syllable(w, i) {
        return prefix;
    }
    if spelled == "e"
        && matches!(nxt, Some("K") | Some("G"))
        && i + 1 < w.count()
        && w.runs[i + 1].starts_with('x')
        && w.next_vowel_stress(i).unwrap_or(0) != 0
    {
        return "ɛ";
    }
    if matches!(spelled.as_str(), "i" | "ai" | "ui" | "y") {
        return weak_i(w, i);
    }
    if spelled == "e" {
        return weak_e(w, i);
    }
    if spelled == "a" {
        if nxt == Some("JH") || (nxt == Some("N") && w.base(ii + 2) == Some("JH")) {
            return "ɪ";
        }
        if nxt == Some("S") && w.ends_with(i, &["S"]) && w.word.ends_with("ace") {
            return "ɪ";
        }
        if name == "IH" && !(nxt == Some("T") && w.ends_with(i, &["T"])) {
            return "ɪ";
        }
        return "ə";
    }
    if name == "AH" && nxt == Some("M") && w.ends_with(i, &["M"]) && w.word.ends_with("ome") {
        return "ʌ";
    }
    if name == "IH" && !matches!(spelled.as_str(), "o" | "u" | "ou") {
        "ɪ"
    } else {
        "ə"
    }
}

fn unstressed_iy(w: &WordView<'_>, i: usize) -> (&'static str, u8) {
    let ii = i as isize;
    let nxt = w.base(ii + 1);
    if nxt.is_none() || w.ends_with(i, &["Z"]) || w.ends_with(i, &["D"]) {
        return ("i", 0);
    }
    if w.vowel(ii + 1) {
        return (
            if nxt == Some("IH") && w.base(ii + 2) == Some("NG") {
                "i"
            } else {
                "ɪ"
            },
            0,
        );
    }
    if w.weak_prefix(i) {
        return if w.next_vowel_stress(i) == Some(1) {
            ("ᵻ", 0)
        } else {
            ("iː", 2)
        };
    }
    ("ɪ", 0)
}

/// Citation form of `word` as `Vec<(phone, stress)>`.
pub fn convert(word: &str, arpabet: &[&str], runs: Option<&[String]>) -> Vec<Phone> {
    let w = WordView::new(word, arpabet, runs);
    let mut out: Vec<Phone> = Vec::with_capacity(w.count() + 2);
    let mut i = 0usize;
    while i < w.count() {
        let ii = i as isize;
        let name = w.bases[i];
        let stress = w.stress[i].unwrap_or(0);
        let nxt = w.base(ii + 1);

        if !is_arpa_vowel(name) {
            if name == "Y"
                && nxt == Some("AH")
                && w.unstressed(ii + 1)
                && matches!(w.base(ii - 1), Some("N") | Some("L"))
                && w.base(ii + 2) != Some("L")
                && (!w.aligned || w.runs[i].contains('i') || w.runs[i + 1].contains('i'))
            {
                out.push(("iə".into(), 0));
                i += 2;
                continue;
            }
            if let Some(c) = consonant_ipa(name) {
                out.push((c.into(), 0));
            }
            i += 1;
            continue;
        }

        let before_vowel = w.vowel(ii + 2);
        if name == "ER" {
            out.push((if stress != 0 { "ɜː" } else { "ɚ" }.into(), stress));
            if nxt == Some("R") {
                i += 1;
            }
            if w.vowel(i as isize + 1) {
                out.push(("ɹ".into(), 0));
            }
        } else if nxt == Some("R") && name == "AW" {
            out.push(("aʊ".into(), stress));
            out.push(("ɚ".into(), 0));
            if before_vowel {
                out.push(("ɹ".into(), 0));
            }
            i += 1;
        } else if nxt == Some("R")
            && matches!(name, "AA" | "AO" | "IH" | "IY" | "EH" | "UH" | "UW" | "AY")
        {
            let (quality, single): (&str, String) = match name {
                "AA" => ("ɑː", "ɑːɹ".into()),
                "AO" => {
                    let q = north_or_force(&w, i, before_vowel);
                    (q, format!("{q}ɹ"))
                }
                "IH" | "IY" => {
                    let q = if stress != 0 && matches!(w.letters(i).as_str(), "e" | "eo") {
                        "iə"
                    } else {
                        "ɪ"
                    };
                    (q, "ɪɹ".into())
                }
                "EH" => {
                    let next_plus_after = format!("{}{}", w.runs[i + 1], w.after(i + 1));
                    let doubled = next_plus_after.starts_with("rr")
                        || (w.runs[i].ends_with('r') && w.runs[i + 1].starts_with('r'));
                    let q = if w.letters(i) == "a" && doubled {
                        "æ"
                    } else {
                        "ɛ"
                    };
                    (q, "ɛɹ".into())
                }
                "UH" | "UW" => ("ʊɹ", "ʊɹ".into()),
                _ => {
                    let q = if !w.aligned || IRE_ENDINGS.contains(&w.after(i + 1)) {
                        "aɪɚ"
                    } else {
                        "aɪ"
                    };
                    (q, "aɪɚ".into())
                }
            };
            if before_vowel {
                out.push((quality.into(), stress));
                out.push(("ɹ".into(), 0));
            } else {
                out.push((single, stress));
            }
            i += 1;
        } else if name == "AY"
            && nxt == Some("ER")
            && w.unstressed(ii + 1)
            && w.runs[i + 1] == "er"
            && w.runs[i] != "i"
        {
            out.push(("aɪ".into(), stress));
        } else if name == "AY" && nxt == Some("ER") && w.unstressed(ii + 1) {
            out.push(("aɪɚ".into(), stress));
            i += 1;
            if w.vowel(i as isize + 1) {
                out.push(("ɹ".into(), 0));
            }
        } else if name == "AY" && nxt == Some("AH") && w.unstressed(ii + 1) {
            out.push(("aɪə".into(), stress));
            i += 1;
        } else if name == "IY" && nxt == Some("AH") && w.unstressed(ii + 1) && !w.weak_prefix(i) {
            let after = w.base(ii + 2);
            if stress != 1
                && (matches!(after, Some("L") | Some("D") | Some("T"))
                    || (after == Some("N") && w.base(ii + 3) == Some("S")))
            {
                out.push(("ɪ".into(), 0));
            } else {
                out.push(("iə".into(), stress));
                i += 1;
            }
        } else if stress == 0
            && name == "AH"
            && nxt == Some("N")
            && w.base(ii - 1) == Some("T")
            && w.base(ii + 2) != Some("T")
            && out.len() >= 2
            && out[out.len() - 1].0 == "t"
            && is_vowel(&out[out.len() - 2].0)
            && out[out.len() - 2].1 != 0
        {
            let last = out.len() - 1;
            out[last].0 = "ʔ".into();
            out.push(("n̩".into(), 0));
            i += 1;
        } else if stress == 0
            && name == "AH"
            && nxt == Some("W")
            && w.base(ii + 2) == Some("AH")
            && w.unstressed(ii + 2)
            && (w.runs[i].contains('u') || w.runs[i + 1].contains('u'))
        {
            out.push(("uː".into(), 0));
            i += 1;
        } else if stress == 0
            && name == "AH"
            && nxt == Some("L")
            && i > 0
            && !(w.vowel(ii + 2) && w.stress[i + 2].unwrap_or(0) != 0)
        {
            if w.letters(i) == "i" && w.vowel(ii + 2) {
                out.push(("ɪ".into(), 0));
            } else if w.base(ii - 1) == Some("Y")
                && (w.runs[i - 1].contains('u') || w.runs[i].contains('u'))
            {
                out.push(("ʊ".into(), 0));
            } else {
                out.push(("əl".into(), 0));
                i += 1;
            }
        } else if stress == 0 && matches!(name, "AH" | "IH") {
            out.push((reduced(&w, i).into(), 0));
        } else if name == "IY" && (stress == 0 || (stress == 2 && nxt.is_none())) {
            let (p, s) = unstressed_iy(&w, i);
            out.push((p.into(), s));
        } else if stress == 0
            && name == "AE"
            && i == 0
            && (w.word.starts_with("ad") || w.word.starts_with("acc"))
            && matches!(nxt, Some("D") | Some("K"))
        {
            out.push(("ɐ".into(), 0));
        } else if stress == 0 && name == "ER" {
            out.push(("ɚ".into(), 0));
        } else if (matches!(name, "AA" | "AO")
            && w.letters(i) == "a"
            && (w.before(i).ends_with('w') || w.before(i).ends_with("qu"))
            && nxt == Some("N"))
            || (name == "AO" && w.letters(i) == "o")
        {
            out.push(("ɔ".into(), stress));
        } else if let Some(v) = full_vowel_ipa(name) {
            out.push((v.into(), stress));
        }
        i += 1;
    }

    flap(&mut out);
    for k in 0..out.len().saturating_sub(1) {
        if out[k].0 == "n" && matches!(out[k + 1].0.as_str(), "k" | "ɡ") {
            out[k].0 = "ŋ".into();
        }
    }
    settle_stress_in_place(&mut out);
    out
}

fn flap(out: &mut [Phone]) {
    if out.len() < 3 {
        return;
    }
    for k in 1..(out.len() - 1) {
        if out[k].0 != "t" {
            continue;
        }
        let before = out[k - 1].0.as_str();
        let after = out[k + 1].0.as_str();
        let stress = out[k + 1].1;
        if (!is_vowel(before) && before != "ɹ")
            || matches!(before, "n̩" | "əl")
            || !is_vowel(after)
            || after == "n̩"
        {
            continue;
        }
        let final_o =
            after == "oʊ" && (k + 2 == out.len() || (k + 3 == out.len() && out[k + 2].0 == "z"));
        if stress != 0 && !final_o {
            continue;
        }
        if matches!(after, "ə" | "ɚ") && k + 2 < out.len() && out[k + 2].0 == "n" {
            continue;
        }
        out[k].0 = "ɾ".into();
    }
}

pub fn settle_stress(mut phones: Vec<Phone>) -> Vec<Phone> {
    settle_stress_in_place(&mut phones);
    phones
}

fn settle_stress_in_place(out: &mut [Phone]) {
    let vowels: Vec<usize> = out
        .iter()
        .enumerate()
        .filter(|(_, (p, _))| is_vowel(p))
        .map(|(k, _)| k)
        .collect();
    let primaries: Vec<usize> = vowels.iter().copied().filter(|&k| out[k].1 == 1).collect();
    if primaries.len() > 1 {
        for &k in &primaries[..primaries.len() - 1] {
            out[k].1 = 2;
        }
    }
    for (pos, &k) in vowels.iter().enumerate() {
        if out[k].1 != 2 {
            continue;
        }
        let prev_primary = pos > 0 && out[vowels[pos - 1]].1 == 1;
        let next_primary = pos + 1 < vowels.len() && out[vowels[pos + 1]].1 == 1;
        if prev_primary || next_primary {
            out[k].1 = 0;
        }
    }
}
