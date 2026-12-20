//! English derivational and inflectional morphology (port of `dizione/morphology.py`, Apache-2.0).

use std::sync::LazyLock;

use fancy_regex::Regex;

use super::symbols::{Phone, is_vowel};
use crate::german::re::{is_match, re};

fn is_sibilant(p: &str) -> bool {
    matches!(p, "s" | "z" | "ʃ" | "ʒ" | "tʃ" | "dʒ")
}

fn is_voiceless(p: &str) -> bool {
    matches!(p, "p" | "t" | "k" | "f" | "θ" | "ʔ")
}

fn split_rhotic(p: &str) -> Option<&'static str> {
    Some(match p {
        "ɑːɹ" => "ɑː",
        "ɔːɹ" => "ɔː",
        "oːɹ" => "oː",
        "ɪɹ" => "ɪ",
        "ɛɹ" => "ɛ",
        _ => return None,
    })
}

fn is_rhotic(p: &str) -> bool {
    matches!(p, "ɚ" | "ɜː" | "aɪɚ" | "ʊɹ")
}

fn is_consonant_letter(c: char) -> bool {
    matches!(
        c,
        'b' | 'c'
            | 'd'
            | 'f'
            | 'g'
            | 'h'
            | 'j'
            | 'k'
            | 'l'
            | 'm'
            | 'n'
            | 'p'
            | 'q'
            | 'r'
            | 's'
            | 't'
            | 'v'
            | 'w'
            | 'x'
            | 'z'
    )
}

fn p0(phones: &[&str]) -> Vec<Phone> {
    phones.iter().map(|&p| (p.to_string(), 0)).collect()
}

fn phones_from(items: &[(&str, u8)]) -> Vec<Phone> {
    items.iter().map(|&(p, s)| (p.to_string(), s)).collect()
}

const ENDINGS: [(&str, &[(&str, u8)]); 22] = [
    ("fully", &[("f", 0), ("əl", 0), ("i", 0)]),
    (
        "lessly",
        &[("l", 0), ("ə", 0), ("s", 0), ("l", 0), ("i", 0)],
    ),
    ("ness", &[("n", 0), ("ə", 0), ("s", 0)]),
    ("less", &[("l", 0), ("ə", 0), ("s", 0)]),
    ("ments", &[("m", 0), ("ə", 0), ("n", 0), ("t", 0), ("s", 0)]),
    ("ment", &[("m", 0), ("ə", 0), ("n", 0), ("t", 0)]),
    ("ful", &[("f", 0), ("əl", 0)]),
    ("ship", &[("ʃ", 0), ("ɪ", 2), ("p", 0)]),
    ("hood", &[("h", 0), ("ʊ", 2), ("d", 0)]),
    ("like", &[("l", 0), ("aɪ", 2), ("k", 0)]),
    ("dom", &[("d", 0), ("ə", 0), ("m", 0)]),
    ("ish", &[("ɪ", 0), ("ʃ", 0)]),
    ("able", &[("ə", 0), ("b", 0), ("əl", 0)]),
    ("ism", &[("ɪ", 0), ("z", 0), ("ə", 0), ("m", 0)]),
    ("ist", &[("ɪ", 0), ("s", 0), ("t", 0)]),
    ("wards", &[("w", 0), ("ɚ", 0), ("d", 0), ("z", 0)]),
    ("ward", &[("w", 0), ("ɚ", 0), ("d", 0)]),
    ("age", &[("ɪ", 0), ("dʒ", 0)]),
    ("ers", &[("ɚ", 0), ("z", 0)]),
    ("er", &[("ɚ", 0)]),
    ("est", &[("ɪ", 0), ("s", 0), ("t", 0)]),
    ("y", &[("i", 0)]),
];

#[allow(clippy::type_complexity)]
const PREFIXES: [(&str, &[(&str, u8)], &[(&str, u8)]); 12] = [
    (
        "under",
        &[("ʌ", 2), ("n", 0), ("d", 0), ("ɚ", 0)],
        &[("ʌ", 2), ("n", 0), ("d", 0), ("ɚ", 0)],
    ),
    (
        "over",
        &[("oʊ", 2), ("v", 0), ("ɚ", 0)],
        &[("oʊ", 2), ("v", 0), ("ɚ", 0)],
    ),
    (
        "anti",
        &[("æ", 2), ("n", 0), ("t", 0), ("i", 0)],
        &[("æ", 2), ("n", 0), ("t", 0), ("i", 0)],
    ),
    (
        "semi",
        &[("s", 0), ("ɛ", 2), ("m", 0), ("i", 0)],
        &[("s", 0), ("ɛ", 2), ("m", 0), ("i", 0)],
    ),
    (
        "non",
        &[("n", 0), ("ɑː", 2), ("n", 0)],
        &[("n", 0), ("ɑː", 2), ("n", 0)],
    ),
    ("out", &[("aʊ", 2), ("t", 0)], &[("aʊ", 2), ("t", 0)]),
    (
        "dis",
        &[("d", 0), ("ɪ", 0), ("s", 0)],
        &[("d", 0), ("ɪ", 2), ("s", 0)],
    ),
    (
        "mis",
        &[("m", 0), ("ɪ", 0), ("s", 0)],
        &[("m", 0), ("ɪ", 2), ("s", 0)],
    ),
    ("un", &[("ʌ", 0), ("n", 0)], &[("ʌ", 2), ("n", 0)]),
    ("in", &[("ɪ", 0), ("n", 0)], &[("ɪ", 2), ("n", 0)]),
    ("re", &[("ɹ", 0), ("ᵻ", 0)], &[("ɹ", 0), ("iː", 2)]),
    (
        "pre",
        &[("p", 0), ("ɹ", 0), ("iː", 2)],
        &[("p", 0), ("ɹ", 0), ("iː", 2)],
    ),
];

const BRITISH: [(&str, &str); 22] = [
    ("isation", "ization"),
    ("ising", "izing"),
    ("ised", "ized"),
    ("ises", "izes"),
    ("ise", "ize"),
    ("yse", "yze"),
    ("our", "or"),
    ("ourable", "orable"),
    ("ours", "ors"),
    ("oured", "ored"),
    ("ouring", "oring"),
    ("tre", "ter"),
    ("tres", "ters"),
    ("bre", "ber"),
    ("ence", "ense"),
    ("ogue", "og"),
    ("mme", "m"),
    ("lled", "led"),
    ("lling", "ling"),
    ("ller", "ler"),
    ("oul", "ol"),
    ("ae", "e"),
];

const BRITISH_EXTRA: (&str, &str) = ("enqui", "inqui");

/// Stem + ending, adjusted at the seam.
pub fn join(stem: &[Phone], ending: &[Phone]) -> Vec<Phone> {
    let mut out = stem.to_vec();
    if out.is_empty() || ending.is_empty() {
        out.extend_from_slice(ending);
        return out;
    }
    let last_idx = out.len() - 1;
    let (last, stress) = (out[last_idx].0.clone(), out[last_idx].1);
    let (first, first_stress) = (ending[0].0.as_str(), ending[0].1);

    if is_vowel(first) {
        if let Some(split) = split_rhotic(&last) {
            out[last_idx] = (split.into(), stress);
            out.push(("ɹ".into(), 0));
        } else if is_rhotic(&last) {
            out.push(("ɹ".into(), 0));
        } else if last == "t"
            && out.len() > 1
            && (is_vowel(&out[out.len() - 2].0) || out[out.len() - 2].0 == "ɹ")
            && first_stress == 0
            && !(first == "ə" && ending.len() > 1 && ending[1].0 == "n")
        {
            out[last_idx] = ("ɾ".into(), 0);
        } else if last == "i" {
            out[last_idx] = (if first != "ɪ" { "ɪ" } else { "i" }.into(), stress);
        }
    } else if last == "i" && matches!(first, "n" | "l" | "f" | "m") {
        out[last_idx] = ("ɪ".into(), stress);
    } else if last == "n" && matches!(first, "k" | "ɡ") {
        out[last_idx] = ("ŋ".into(), 0);
    }
    out.extend_from_slice(ending);
    out
}

pub fn plural(stem: &[Phone]) -> Vec<Phone> {
    let Some((last, _)) = stem.last() else {
        return Vec::new();
    };
    let ending = if is_sibilant(last) {
        p0(&["ᵻ", "z"])
    } else if is_voiceless(last) {
        p0(&["s"])
    } else {
        p0(&["z"])
    };
    join(stem, &ending)
}

pub fn past(stem: &[Phone]) -> Vec<Phone> {
    let Some((last, _)) = stem.last() else {
        return Vec::new();
    };
    let ending = if matches!(last.as_str(), "t" | "d" | "ɾ") {
        p0(&["ᵻ", "d"])
    } else if is_voiceless(last) || matches!(last.as_str(), "s" | "ʃ" | "tʃ") {
        p0(&["t"])
    } else {
        p0(&["d"])
    };
    join(stem, &ending)
}

pub fn adverb(stem: &[Phone]) -> Vec<Phone> {
    let Some((last, _)) = stem.last() else {
        return Vec::new();
    };
    let ending = if matches!(last.as_str(), "əl" | "l") {
        p0(&["i"])
    } else {
        p0(&["l", "i"])
    };
    join(stem, &ending)
}

fn stems(body: &str) -> Vec<String> {
    static SHORT_STEM: LazyLock<Regex> =
        LazyLock::new(|| re(r"(?:^|[^aeiou])[aeiou](?:[bcdfgklmnprstvz]|th)$"));
    let mut out = vec![body.to_string()];
    let chars: Vec<char> = body.chars().collect();
    if chars.len() > 2
        && chars[chars.len() - 1] == chars[chars.len() - 2]
        && is_consonant_letter(chars[chars.len() - 1])
    {
        out.push(chars[..chars.len() - 1].iter().collect());
    }
    if let Some(&last) = chars.last()
        && (is_consonant_letter(last) || last == 'u')
    {
        let single = is_match(&SHORT_STEM, body);
        let with_e = format!("{body}e");
        if single {
            out.insert(0, with_e);
        } else {
            out.push(with_e);
        }
    }
    if body.ends_with('i') && chars.len() > 2 {
        let mut s: String = chars[..chars.len() - 1].iter().collect();
        s.push('y');
        out.push(s);
    }
    out
}

fn secondary(phones: &[Phone]) -> Vec<Phone> {
    phones
        .iter()
        .map(|(p, s)| (p.clone(), if *s == 1 { 2 } else { *s }))
        .collect()
}

pub fn compound(first: &[Phone], second: &[Phone]) -> Vec<Phone> {
    join(first, &secondary(second))
}

/// Derives pronunciation of `word` from shorter dictionary words via inflections, affixes,
/// British spellings, or compounds.
pub fn derive<L, P>(word: &str, lookup: &L, part: &P, depth: usize) -> Option<Vec<Phone>>
where
    L: Fn(&str) -> Option<Vec<Phone>>,
    P: Fn(&str) -> Option<Vec<Phone>>,
{
    let stem = |spelling: &str| -> Option<Vec<Phone>> {
        if spelling.chars().count() < 2 {
            return None;
        }
        lookup(spelling).or_else(|| {
            if depth < 2 {
                derive(spelling, lookup, part, depth + 1)
            } else {
                None
            }
        })
    };

    let first = |candidates: &[String], build: &dyn Fn(&[Phone]) -> Option<Vec<Phone>>| {
        for cand in candidates {
            if let Some(found) = stem(cand)
                && let Some(built) = build(&found)
            {
                return Some(built);
            }
        }
        None
    };

    let len = word.chars().count();

    if let Some(base) = word.strip_suffix("'s") {
        return first(&[base.to_string()], &|f| Some(plural(f)));
    }
    if let Some(base) = word.strip_suffix("s'") {
        return first(&[format!("{base}s")], &|f| Some(f.to_vec()));
    }
    if let Some(base) = word.strip_suffix("ies")
        && len > 4
        && let Some(found) = first(&[format!("{base}y")], &|f| Some(plural(f)))
    {
        return Some(found);
    }
    if let Some(base) = word.strip_suffix("ves")
        && len > 4
    {
        let found = first(&[format!("{base}f"), format!("{base}fe")], &|f| {
            if f.last().is_some_and(|(p, _)| p == "f") {
                let mut v = f[..f.len() - 1].to_vec();
                v.push(("v".into(), 0));
                Some(join(&v, &p0(&["z"])))
            } else {
                None
            }
        });
        if found.is_some() {
            return found;
        }
    }
    if let Some(base) = word.strip_suffix("es")
        && len > 3
    {
        let cands = if base.ends_with(['s', 'x', 'z', 'h']) {
            vec![base.to_string()]
        } else {
            Vec::new()
        };
        if let Some(found) = first(&cands, &|f| Some(plural(f))) {
            return Some(found);
        }
    }
    if let Some(base) = word.strip_suffix('s')
        && !word.ends_with("ss")
        && !word.ends_with("us")
        && !word.ends_with("is")
        && len > 3
        && let Some(found) = first(&[base.to_string()], &|f| Some(plural(f)))
    {
        return Some(found);
    }
    if let Some(base) = word.strip_suffix("ied")
        && len > 4
        && let Some(found) = first(&[format!("{base}y")], &|f| Some(past(f)))
    {
        return Some(found);
    }
    if let Some(base) = word.strip_suffix("ed")
        && len > 3
        && let Some(found) = first(&stems(base), &|f| Some(past(f)))
    {
        return Some(found);
    }
    if let Some(base) = word.strip_suffix("ing")
        && len > 4
        && let Some(found) = first(&stems(base), &|f| Some(join(f, &p0(&["ɪ", "ŋ"]))))
    {
        return Some(found);
    }
    if let Some(base) = word.strip_suffix("ily")
        && len > 4
        && let Some(found) = first(&[format!("{base}y")], &|f| Some(adverb(f)))
    {
        return Some(found);
    }
    if let Some(base) = word.strip_suffix("ly")
        && len > 3
    {
        let cands = if word.ends_with("bly") || word.ends_with("ply") {
            vec![
                base.to_string(),
                format!("{base}le"),
                format!("{}e", &word[..word.len() - 1]),
            ]
        } else {
            vec![base.to_string()]
        };
        if let Some(found) = first(&cands, &|f| Some(adverb(f))) {
            return Some(found);
        }
    }

    for (spelling, phones_spec) in ENDINGS {
        if let Some(body) = word.strip_suffix(spelling)
            && body.chars().count() > 2
        {
            if spelling == "y" && !body.chars().last().is_some_and(is_consonant_letter) {
                continue;
            }
            let phones = phones_from(phones_spec);
            let vowel_first = is_vowel(&phones[0].0);
            let cands = if vowel_first {
                stems(body)
            } else if let Some(b) = body.strip_suffix('i') {
                vec![format!("{b}y"), body.to_string()]
            } else {
                vec![body.to_string()]
            };
            if let Some(found) = first(&cands, &|f| Some(join(f, &phones))) {
                return Some(found);
            }
        }
    }

    for (spelling, plain_spec, stressed_spec) in PREFIXES {
        if let Some(rest) = word.strip_prefix(spelling)
            && rest.chars().count() > 2
            && let Some(found) = stem(rest)
        {
            let first_vowel_stress = found
                .iter()
                .find(|(p, _)| is_vowel(p))
                .map(|(_, s)| *s)
                .unwrap_or(0);
            let head = phones_from(if first_vowel_stress == 1 {
                plain_spec
            } else {
                stressed_spec
            });
            return Some(join(&head, &found));
        }
    }

    for (old, new) in BRITISH
        .iter()
        .copied()
        .chain(std::iter::once(BRITISH_EXTRA))
    {
        if word.contains(old)
            && let Some(found) = stem(&word.replacen(old, new, 1))
        {
            return Some(found);
        }
    }

    if depth == 0 {
        let chars: Vec<char> = word.chars().collect();
        if chars.len() >= 8 {
            let mut best: Option<(usize, Vec<Phone>, Vec<Phone>)> = None;
            let mut offsets: Vec<usize> = word.char_indices().map(|(i, _)| i).collect();
            offsets.push(word.len());
            for cut in 4..=(chars.len() - 4) {
                let left_s = &word[..offsets[cut]];
                let right_s = &word[offsets[cut]..];
                if let (Some(left), Some(right)) = (part(left_s), part(right_s)) {
                    let score = cut.min(chars.len() - cut);
                    if best.as_ref().is_none_or(|b| score > b.0) {
                        best = Some((score, left, right));
                    }
                }
            }
            if let Some((_, left, right)) = best {
                return Some(compound(&left, &right));
            }
        }
    }

    None
}
