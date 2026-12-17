//! German letters to phones (port of apptor's `g2p_de.py`, Apache-2.0).
//!
//! A small ONNX model (convolutions + bidirectional GRU, CTC) reads each written word in the phone inventory
//! of eSpeak NG "de", which the speech models were trained on. Hand-written lists win over the model: first
//! names and loan words, English words common in German text, and Austrian readings for the accent.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex};

use fancy_regex::Regex;
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;

use super::re::re;
use super::tokens::Phone;
use crate::EngineError;

const EXCEPTIONS: &str = include_str!("../../data/exceptions-de.json");
const ENGLISH: &str = include_str!("../../data/english-de.json");
const AUSTRIAN: &str = include_str!("../../data/austrian-de.json");
/// Compounds ending in these words: the first part as the model reads it, then this. A phone with `ˈ`
/// means the main stress moves to this part (Hypothese, Synthese).
const SUFFIXES: [(&str, &str); 6] = [
    ("saucen", "z oːˌ s ə n"),
    ("sauce", "z oːˌ s ə"),
    ("datums", "d ɑːˌ t ʊ m s"),
    ("datum", "d ɑːˌ t ʊ m"),
    ("thesen", "t eːˈ z ə n"),
    ("these", "t eːˈ z ə"),
];
const PRIMARY: char = 'ˈ';
const SECONDARY: char = 'ˌ';
/// Words remembered per process (the model is only asked once per word).
const CACHE_LIMIT: usize = 100_000;
/// Character id the model uses for letters it does not know.
const UNKNOWN_CHAR: i64 = 1;

/// Description of the letter-to-sound model (`apptor-g2p-de.json`).
#[derive(Debug, Deserialize)]
struct G2pMeta {
    chars: Vec<String>,
    units: Vec<String>,
    max_len: usize,
}

struct Lexicon {
    exceptions_any_case: HashMap<String, String>,
    english_lower: HashMap<String, String>,
    austrian: HashMap<String, String>,
}

fn pairs(json: &str) -> Vec<(String, String)> {
    serde_json::from_str(json).expect("embedded German word list is valid JSON")
}

static LEXICON: LazyLock<Lexicon> = LazyLock::new(|| {
    let exceptions = pairs(EXCEPTIONS);
    // As written, lower case, upper case and capitalised; earlier entries win, the exact spelling wins.
    let mut exceptions_any_case = HashMap::new();
    for (word, phones) in exceptions.iter().rev() {
        let mut capitalised: String = word.chars().take(1).flat_map(char::to_uppercase).collect();
        capitalised.extend(word.chars().skip(1));
        for variant in [word.to_lowercase(), word.to_uppercase(), capitalised] {
            exceptions_any_case.insert(variant, phones.clone());
        }
    }
    exceptions_any_case.extend(exceptions);
    Lexicon {
        exceptions_any_case,
        english_lower: pairs(ENGLISH)
            .into_iter()
            .map(|(w, p)| (w.to_lowercase(), p))
            .collect(),
        austrian: pairs(AUSTRIAN).into_iter().collect(),
    }
});

/// Phones with stress marks (`"k a f eːˈ"`) to `(phone, stress)` pairs.
pub fn units(text: &str) -> Vec<Phone> {
    text.split_whitespace()
        .filter_map(|unit| {
            let stress = if unit.contains(PRIMARY) {
                1
            } else if unit.contains(SECONDARY) {
                2
            } else {
                0
            };
            let phone: String = unit
                .chars()
                .filter(|c| *c != PRIMARY && *c != SECONDARY)
                .collect();
            (!phone.is_empty()).then_some((phone, stress))
        })
        .collect()
}

/// Shared between the engine's workers: the model's description and the words already read.
pub struct G2pShared {
    meta: G2pMeta,
    char_ids: HashMap<char, i64>,
    cache: Mutex<HashMap<String, Vec<Phone>>>,
}

impl G2pShared {
    pub fn load(onnx: &Path) -> Result<Arc<Self>, EngineError> {
        let json = onnx.with_extension("json");
        let meta: G2pMeta = serde_json::from_slice(
            &std::fs::read(&json)
                .map_err(|e| EngineError::Model(format!("reading {}: {e}", json.display())))?,
        )
        .map_err(|e| EngineError::Model(format!("{}: {e}", json.display())))?;
        let char_ids = meta
            .chars
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let mut it = c.chars();
                match (it.next(), it.next()) {
                    (Some(ch), None) => Some((ch, i64::try_from(i).ok()?)),
                    _ => None,
                }
            })
            .collect();
        Ok(Arc::new(Self {
            meta,
            char_ids,
            cache: Mutex::new(HashMap::new()),
        }))
    }
}

/// One worker's letter-to-sound reader (its own ONNX session; the cache is shared).
pub struct G2p {
    shared: Arc<G2pShared>,
    session: Session,
}

impl G2p {
    pub fn new(shared: Arc<G2pShared>, session: Session) -> Self {
        Self { shared, session }
    }

    /// The words of a text piece (normalized, no punctuation) as phones.
    pub fn words(&mut self, piece: &str, austrian: bool) -> Result<Vec<Vec<Phone>>, EngineError> {
        let mut out = Vec::new();
        for w in piece.split_whitespace() {
            let phones = self.word(w, austrian)?;
            if !phones.is_empty() {
                out.push(phones);
            }
        }
        Ok(out)
    }

    /// One written word as phones.
    pub fn word(&mut self, w: &str, austrian: bool) -> Result<Vec<Phone>, EngineError> {
        let read = self.read(w, austrian)?;
        let phones = prim(w, kaffee(w, read));
        Ok(if austrian {
            austrian_rules(w, phones)
        } else {
            phones
        })
    }

    fn read(&mut self, w: &str, austrian: bool) -> Result<Vec<Phone>, EngineError> {
        let lexicon = &*LEXICON;
        if austrian && let Some(p) = lexicon.austrian.get(w) {
            return Ok(units(p));
        }
        if let Some(p) = lexicon.exceptions_any_case.get(w) {
            return Ok(units(p));
        }
        let lower = w.to_lowercase();
        if let Some(p) = lexicon.english_lower.get(&lower) {
            return Ok(units(p));
        }
        for (suffix, phones) in SUFFIXES {
            let suffix_chars = suffix.chars().count();
            if lower.ends_with(suffix) && w.chars().count() > suffix_chars + 1 {
                let head: String = w.chars().take(w.chars().count() - suffix_chars).collect();
                let mut first = self.read(&head, austrian)?;
                if phones.contains(PRIMARY) {
                    // the main stress is on the last part: the first part keeps no stress
                    for (_, s) in &mut first {
                        *s = 0;
                    }
                }
                first.extend(units(phones));
                return Ok(first);
            }
        }
        if let Some(hit) = self.cached(w) {
            return Ok(hit);
        }
        let letters: Vec<char> = w.chars().collect();
        let result = if letters.len() > self.shared.meta.max_len {
            // very long compound: read it in halves (as standard German, like the reference)
            let half = letters.len() / 2;
            let first: String = letters[..half].iter().collect();
            let second: String = letters[half..].iter().collect();
            let mut phones = self.word(&first, false)?;
            phones.extend(self.word(&second, false)?);
            phones
        } else {
            self.run_model(&letters)?
        };
        self.remember(w, &result);
        Ok(result)
    }

    fn cached(&self, w: &str) -> Option<Vec<Phone>> {
        self.shared
            .cache
            .lock()
            .ok()
            .and_then(|c| c.get(w).cloned())
    }

    fn remember(&self, w: &str, phones: &[Phone]) {
        if let Ok(mut cache) = self.shared.cache.lock()
            && cache.len() < CACHE_LIMIT
        {
            cache.insert(w.to_string(), phones.to_vec());
        }
    }

    fn run_model(&mut self, letters: &[char]) -> Result<Vec<Phone>, EngineError> {
        if letters.is_empty() {
            return Ok(Vec::new());
        }
        let ids: Vec<i64> = letters
            .iter()
            .map(|c| self.shared.char_ids.get(c).copied().unwrap_or(UNKNOWN_CHAR))
            .collect();
        let shape = [1_i64, i64::try_from(ids.len()).unwrap_or(i64::MAX)];
        let input = Tensor::from_array((shape, ids))?;
        let outputs = self.session.run(ort::inputs!["chars" => input])?;
        let (shape, logp) = outputs[0].try_extract_tensor::<f32>()?;
        let (steps, classes) = match shape.as_ref() {
            [_, steps, classes] => (
                usize::try_from(*steps).unwrap_or_default(),
                usize::try_from(*classes).unwrap_or_default(),
            ),
            _ => {
                return Err(EngineError::Model(
                    "unexpected letter-to-sound output".into(),
                ));
            }
        };
        let unit_names = &self.shared.meta.units;
        let blank = unit_names.len();
        let mut decoded = Vec::new();
        let mut previous = None;
        for step in logp.chunks_exact(classes.max(1)).take(steps) {
            let best = step
                .iter()
                .enumerate()
                .fold((0, f32::NEG_INFINITY), |(bi, bv), (i, v)| {
                    if *v > bv { (i, *v) } else { (bi, bv) }
                })
                .0;
            if Some(best) != previous
                && best != blank
                && let Some(unit) = unit_names.get(best)
            {
                decoded.push(unit.as_str());
            }
            previous = Some(best);
        }
        Ok(units(&decoded.join(" ")))
    }
}

/// "Kaffee" always with a long, stressed "ee", also in compounds (Kaffeetasse, Eiskaffee).
fn kaffee(w: &str, phones: Vec<Phone>) -> Vec<Phone> {
    if !w.to_lowercase().contains("kaffee") {
        return phones;
    }
    let names: Vec<&str> = phones.iter().map(|(p, _)| p.as_str()).collect();
    let Some(i) = names.windows(4).position(|w| w == ["k", "a", "f", "eː"]) else {
        return phones;
    };
    let lead = w.to_lowercase().starts_with("kaffee");
    let mut out: Vec<Phone> = phones
        .iter()
        .map(|(p, s)| (p.clone(), if lead && *s == 1 { 2 } else { *s }))
        .collect();
    out[i + 1] = ("a".into(), 0);
    let ee_stress = if lead {
        1
    } else if phones[i + 3].1 != 0 {
        phones[i + 3].1
    } else {
        2
    };
    out[i + 3] = ("eː".into(), ee_stress);
    out
}

/// Primzahl, Primfaktor (and compounds) with a long i.
fn prim(w: &str, mut phones: Vec<Phone>) -> Vec<Phone> {
    let lower = w.to_lowercase();
    let starts = phones.len() > 2 && phones[0].0 == "p" && phones[1].0 == "ɾ" && phones[2].0 == "ɪ";
    if (lower.starts_with("primzahl") || lower.starts_with("primfaktor")) && starts {
        phones[2].0 = "iː".into();
    }
    phones
}

/// Austrian standard pronunciation, systematic: final -ig as [ik], voiceless s, Chem-/Chin-/Chir- with k.
fn austrian_rules(w: &str, phones: Vec<Phone>) -> Vec<Phone> {
    static IG_ICH: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)ig(?=$|[^aeiouäöüy])|ich"));
    let mut phones: Vec<Phone> = phones
        .into_iter()
        .map(|(p, s)| (if p == "z" { "s".into() } else { p }, s))
        .collect();
    let spelled: Vec<String> = IG_ICH
        .find_iter(w)
        .filter_map(Result::ok)
        .map(|m| m.as_str().to_lowercase())
        .collect();
    if spelled.iter().any(|s| s == "ig") {
        let pairs: Vec<usize> = (0..phones.len().saturating_sub(1))
            .filter(|&i| phones[i].0 == "ɪ" && phones[i + 1].0 == "ç")
            .collect();
        // one [ɪç] for each spelled -ig/-ich: change the -ig ones
        if pairs.len() == spelled.len() {
            for (i, sp) in pairs.iter().zip(&spelled) {
                if sp == "ig" {
                    phones[i + 1].0 = "k".into();
                }
            }
        }
    }
    let lower = w.to_lowercase();
    if ["chem", "chin", "chir"]
        .iter()
        .any(|p| lower.starts_with(p))
        && phones
            .first()
            .is_some_and(|(p, _)| ["ç", "ʃ", "x"].contains(&p.as_str()))
    {
        phones[0].0 = "k".into();
    }
    phones
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ph(s: &str) -> Vec<Phone> {
        units(s)
    }

    #[test]
    fn reads_stress_marks() {
        assert_eq!(
            units("k a f eːˈ h aʊˌ s"),
            vec![
                ("k".into(), 0),
                ("a".into(), 0),
                ("f".into(), 0),
                ("eː".into(), 1),
                ("h".into(), 0),
                ("aʊ".into(), 2),
                ("s".into(), 0)
            ]
        );
    }

    #[test]
    fn exception_lists_cover_case_variants() {
        let l = &*LEXICON;
        assert_eq!(l.exceptions_any_case["DIANA"], "d i aˈ n ɑː");
        assert_eq!(l.exceptions_any_case["sauce"], "z oːˈ s ə");
        assert_eq!(l.english_lower["github"], "ɡ ɪˈ t h a p");
        assert_eq!(l.austrian["Mathematik"], "m a t eː m ɑːˈ t ɪ k");
    }

    #[test]
    fn austrian_rules_and_word_fixes() {
        // König: -ig as [ik]; Rose: voiceless s
        let koenig = austrian_rules("König", ph("k øːˈ n ɪ ç"));
        assert_eq!(koenig.last().unwrap().0, "k");
        assert_eq!(austrian_rules("Rose", ph("r oːˈ z ə"))[2].0, "s");
        // "Richtig": -ich keeps ç, -ig becomes k
        let richtig = austrian_rules("richtig", ph("r ɪˈ ç t ɪ ç"));
        assert_eq!(richtig[2].0, "ç");
        assert_eq!(richtig[5].0, "k");
        assert_eq!(prim("Primzahl", ph("p ɾ ɪˈ m t s ɑː l"))[2].0, "iː");
        let eis = kaffee("Eiskaffee", ph("aɪˈ s k a f eː"));
        assert_eq!(eis[5], ("eː".into(), 2));
    }
}
