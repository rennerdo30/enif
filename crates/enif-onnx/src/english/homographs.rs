//! Homograph disambiguator: hand rules + linear classifier (port of `dizione/homographs.py`, Apache-2.0).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::LazyLock;

use serde::Deserialize;
use serde_json::Value;

use super::tables::{HOMOGRAPH_RULES_TXT, rows};
use crate::EngineError;

const WINDOW: usize = 6;

const CLASSES: [(&str, &str); 13] = [
    ("TO", "to"),
    (
        "DET",
        "the a an this that these those every each no some any another such what which whose",
    ),
    ("POSS", "my your his her its our their"),
    ("SUBJ", "i you he she it we they who"),
    ("OBJ", "me him us them"),
    (
        "MODAL",
        "will would shall should can could may might must 'll 'd won't can't cannot couldn't shouldn't wouldn't let's please",
    ),
    ("DO", "do does did don't doesn't didn't"),
    (
        "BE",
        "am is are was were be been being isn't aren't wasn't weren't i'm you're we're they're he's she's it's that's there's",
    ),
    (
        "HAVE",
        "have has had having haven't hasn't hadn't i've you've we've they've",
    ),
    ("NEG", "not never"),
    (
        "PREP",
        "of in on at by for from with into onto over under about after before between through during without within against among around across behind beside near upon toward towards as than like",
    ),
    (
        "CONJ",
        "and or but nor so yet if because although though while when where unless until since whether",
    ),
    (
        "ADV",
        "very too quite rather more most less least also just only even still always often sometimes usually again now then here there soon already almost",
    ),
];

static TAG_MAP: LazyLock<HashMap<&'static str, &'static str>> = LazyLock::new(|| {
    let mut map = HashMap::new();
    for (name, words) in CLASSES {
        for word in words.split_whitespace() {
            map.insert(word, name);
        }
    }
    map
});

fn is_sentence_end(token: &str) -> bool {
    matches!(token, "." | "?" | "!")
}

fn is_skip_before(tag: &str) -> bool {
    matches!(tag, "ADV" | "NEG" | "LY")
}

fn is_skip_aux(tag: &str) -> bool {
    is_skip_before(tag) || matches!(tag, "SUBJ" | "OBJ" | "DET" | "POSS")
}

/// Coarse grammatical class of a neighbouring token.
pub fn tag(token: &str) -> &'static str {
    if token == "<s>" {
        return "<s>";
    }
    if token == "</s>" {
        return "</s>";
    }
    let Some(first) = token.chars().next() else {
        return "PUNCT";
    };
    if !first.is_alphabetic() {
        return if first.is_numeric() { "NUM" } else { "PUNCT" };
    }
    let lower = token.to_lowercase();
    if let Some(&cls) = TAG_MAP.get(lower.as_str()) {
        return cls;
    }
    let char_len = lower.chars().count();
    for (ending, name) in [("'s", "POS"), ("ly", "LY"), ("ing", "ING"), ("ed", "ED")] {
        if lower.ends_with(ending) && char_len > ending.len() + 1 {
            return name;
        }
    }
    if lower.ends_with('s') && !lower.ends_with("ss") && char_len > 3 {
        return "S";
    }
    if first.is_uppercase() { "CAP" } else { "W" }
}

fn features(tokens: &[String], index: usize) -> Vec<String> {
    let at = |offset: isize| -> &str {
        let pos = index as isize + offset;
        if pos >= 0 && (pos as usize) < tokens.len() {
            tokens[pos as usize].as_str()
        } else if offset < 0 {
            "<s>"
        } else {
            "</s>"
        }
    };
    let (p2, p1, n1, n2) = (at(-2), at(-1), at(1), at(2));
    let (tp2, tp1, tn1, tn2) = (tag(p2), tag(p1), tag(n1), tag(n2));
    let mut out = vec![
        format!("tp1={tp1}"),
        format!("tp2={tp2}"),
        format!("tn1={tn1}"),
        format!("tn2={tn2}"),
        format!("tp2p1={tp2}+{tp1}"),
        format!("tp1n1={tp1}+{tn1}"),
        format!("tn1n2={tn1}+{tn2}"),
    ];
    if index == 0 {
        out.push("first".into());
    } else if tokens[index].chars().next().is_some_and(char::is_uppercase) {
        out.push("cap".into());
    }
    out.push(format!("p1={}", p1.to_lowercase()));
    out.push(format!("p2={}", p2.to_lowercase()));
    out.push(format!("n1={}", n1.to_lowercase()));
    out.push(format!("n2={}", n2.to_lowercase()));

    let target = tokens[index].to_lowercase();
    let lo = index.saturating_sub(WINDOW);
    let hi = (index + WINDOW + 1).min(tokens.len());
    let mut nearby = BTreeSet::new();
    for t in &tokens[lo..hi] {
        if t.chars().next().is_some_and(char::is_alphabetic) {
            let low = t.to_lowercase();
            if low != target {
                nearby.insert(low);
            }
        }
    }
    for word in nearby {
        out.push(format!("w={word}"));
    }
    out
}

fn is_shared_feature(name: &str) -> bool {
    name.starts_with('t') || name == "first" || name == "cap"
}

fn sentence_of(tokens: &[String], index: usize) -> (&[String], usize) {
    let mut start = index;
    while start > 0 && !is_sentence_end(&tokens[start - 1]) {
        start -= 1;
    }
    let mut end = index;
    while end < tokens.len() && !is_sentence_end(&tokens[end]) {
        end += 1;
    }
    let slice_end = (end + 1).min(tokens.len());
    (&tokens[start..slice_end], index - start)
}

fn left_token(tokens: &[String], index: usize, skip_aux: bool) -> String {
    let lo = index.saturating_sub(5);
    for pos in (lo..index).rev() {
        let token = &tokens[pos];
        let t = tag(token);
        if if skip_aux {
            is_skip_aux(t)
        } else {
            is_skip_before(t)
        } {
            continue;
        }
        let lower = token.to_lowercase();
        if lower.ends_with("'ll") {
            return "will".into();
        }
        if lower.ends_with("'ve") {
            return "have".into();
        }
        return lower;
    }
    "<s>".into()
}

#[derive(Debug, Clone)]
enum Condition {
    First,
    Joined(HashSet<String>),
    Aux(HashSet<String>),
    Before(HashSet<String>),
    Next(HashSet<String>),
    Near(HashSet<String>),
}

impl Condition {
    fn holds(&self, tokens: &[String], index: usize, joined: bool) -> bool {
        match self {
            Self::First => index == 0,
            Self::Joined(words) => {
                joined && index > 0 && words.contains(&tokens[index - 1].to_lowercase())
            }
            Self::Aux(words) => words.contains(&left_token(tokens, index, true)),
            Self::Before(words) => words.contains(&left_token(tokens, index, false)),
            Self::Next(words) => {
                let nxt = if index + 1 < tokens.len() {
                    tokens[index + 1].to_lowercase()
                } else {
                    "</s>".into()
                };
                words.contains(&nxt)
            }
            Self::Near(words) => {
                let lo = index.saturating_sub(WINDOW);
                let hi = (index + WINDOW + 1).min(tokens.len());
                tokens[lo..hi]
                    .iter()
                    .any(|t| words.contains(&t.to_lowercase()))
            }
        }
    }
}

fn read_rules() -> HashMap<String, Vec<(String, Vec<Condition>)>> {
    let mut rules: HashMap<String, Vec<(String, Vec<Condition>)>> = HashMap::new();
    for (_, cols) in rows(HOMOGRAPH_RULES_TXT) {
        if cols.len() != 3 {
            continue;
        }
        let mut conds = Vec::new();
        for part in cols[2].split(';') {
            let trimmed = part.trim();
            let (name, words_str) = match trimmed.split_once(':') {
                Some((n, w)) => (n.trim(), w.trim()),
                None => (trimmed, ""),
            };
            let words: HashSet<String> = words_str
                .split_whitespace()
                .map(ToOwned::to_owned)
                .collect();
            let cond = match name {
                "first" => Condition::First,
                "joined" => Condition::Joined(words),
                "aux" => Condition::Aux(words),
                "before" => Condition::Before(words),
                "next" => Condition::Next(words),
                "near" => Condition::Near(words),
                _ => continue,
            };
            conds.push(cond);
        }
        rules
            .entry(cols[0].clone())
            .or_default()
            .push((cols[1].clone(), conds));
    }
    rules
}

#[derive(Debug, Deserialize)]
struct RawHomographs {
    words: HashMap<String, RawEntry>,
    pooled: PooledWeights,
    #[serde(default)]
    plural_bases: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct PooledWeights {
    bias: f64,
    weights: HashMap<String, f64>,
}

#[derive(Debug, Deserialize)]
struct RawEntry {
    senses: Vec<Sense>,
    model: RawModel,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Sense {
    pub id: String,
    pub role: String,
    pub phones: String,
}

#[derive(Debug, Deserialize)]
struct RawModel {
    kind: String,
    bias: Value,
    weights: Value,
}

enum WordModel {
    NounVerb {
        bias: f64,
        weights: HashMap<String, f64>,
    },
    Multi {
        bias: Vec<f64>,
        weights: Vec<HashMap<String, f64>>,
    },
}

struct WordEntry {
    senses: Vec<Sense>,
    model: WordModel,
}

pub struct Homographs {
    words: HashMap<String, WordEntry>,
    pooled: PooledWeights,
    plural_bases: HashSet<String>,
    rules: HashMap<String, Vec<(String, Vec<Condition>)>>,
}

impl Homographs {
    pub fn load(path: &Path) -> Result<Self, EngineError> {
        let bytes = std::fs::read(path)
            .map_err(|e| EngineError::Model(format!("reading {}: {e}", path.display())))?;
        let raw: RawHomographs = serde_json::from_slice(&bytes)
            .map_err(|e| EngineError::Model(format!("{}: {e}", path.display())))?;
        let mut words = HashMap::with_capacity(raw.words.len());
        for (word, entry) in raw.words {
            if entry.senses.is_empty() {
                return Err(EngineError::Model(format!(
                    "homograph {word:?} has no senses"
                )));
            }
            let model = if entry.model.kind == "noun-verb" {
                let bias: f64 = serde_json::from_value(entry.model.bias)
                    .map_err(|e| EngineError::Model(format!("homograph {word} bias: {e}")))?;
                let weights: HashMap<String, f64> = serde_json::from_value(entry.model.weights)
                    .map_err(|e| EngineError::Model(format!("homograph {word} weights: {e}")))?;
                WordModel::NounVerb { bias, weights }
            } else {
                let bias: Vec<f64> = serde_json::from_value(entry.model.bias)
                    .map_err(|e| EngineError::Model(format!("homograph {word} bias: {e}")))?;
                let weights: Vec<HashMap<String, f64>> =
                    serde_json::from_value(entry.model.weights).map_err(|e| {
                        EngineError::Model(format!("homograph {word} weights: {e}"))
                    })?;
                if bias.len() != weights.len() || bias.len() > entry.senses.len() {
                    return Err(EngineError::Model(format!(
                        "homograph {word:?} model dimensions ({}, {}) do not fit {} senses",
                        bias.len(),
                        weights.len(),
                        entry.senses.len()
                    )));
                }
                WordModel::Multi { bias, weights }
            };
            words.insert(
                word,
                WordEntry {
                    senses: entry.senses,
                    model,
                },
            );
        }
        let mut plural_bases = HashSet::with_capacity(raw.plural_bases.len());
        for base in raw.plural_bases {
            if !words.contains_key(&base) {
                return Err(EngineError::Model(format!(
                    "homographs plural_bases references unknown word {base:?}"
                )));
            }
            plural_bases.insert(base);
        }
        Ok(Self {
            words,
            pooled: raw.pooled,
            plural_bases,
            rules: read_rules(),
        })
    }

    pub fn covers(&self, word: &str) -> bool {
        self.words.contains_key(word)
            || word
                .strip_suffix('s')
                .is_some_and(|base| self.plural_bases.contains(base))
    }

    /// Returns `(phones_text, needs_plural_ending)` for `tokens[index]`.
    pub fn pronounce(
        &self,
        word: &str,
        tokens: &[String],
        index: usize,
        joined: bool,
    ) -> (&str, bool) {
        if self.words.contains_key(word) {
            return (&self.choose(word, tokens, index, joined).phones, false);
        }
        let base = &word[..word.len() - 1];
        let entry = &self.words[base];
        let adj = entry.senses.iter().find(|s| s.role == "n");
        if adj.is_some_and(|s| s.id == "adj")
            && let Some(verb) = entry.senses.iter().find(|s| s.role == "v")
        {
            return (&verb.phones, true);
        }
        (&self.choose(base, tokens, index, joined).phones, true)
    }

    fn scores(&self, word: &str, tokens: &[String], index: usize) -> Vec<f64> {
        let entry = &self.words[word];
        let (sent, pos) = sentence_of(tokens, index);
        let names = features(sent, pos);
        match &entry.model {
            WordModel::NounVerb { bias, weights } => {
                let mut verb = self.pooled.bias;
                for name in names.iter().filter(|n| is_shared_feature(n)) {
                    if let Some(&w) = self.pooled.weights.get(name.as_str()) {
                        verb += w;
                    }
                }
                verb += *bias;
                for name in &names {
                    if let Some(&w) = weights.get(name.as_str()) {
                        verb += w;
                    }
                }
                entry
                    .senses
                    .iter()
                    .map(|s| if s.role == "v" { verb } else { -verb })
                    .collect()
            }
            WordModel::Multi { bias, weights } => bias
                .iter()
                .zip(weights.iter())
                .map(|(&b, wmap)| {
                    let mut sum = b;
                    for name in &names {
                        if let Some(&w) = wmap.get(name.as_str()) {
                            sum += w;
                        }
                    }
                    sum
                })
                .collect(),
        }
    }

    fn choose(&self, word: &str, tokens: &[String], index: usize, joined: bool) -> &Sense {
        let entry = &self.words[word];
        let (sent, pos) = sentence_of(tokens, index);
        if let Some(word_rules) = self.rules.get(word) {
            for (sense_id, conds) in word_rules {
                if conds.iter().all(|c| c.holds(sent, pos, joined))
                    && let Some(sense) = entry.senses.iter().find(|s| s.id == *sense_id)
                {
                    return sense;
                }
            }
        }
        let scores = self.scores(word, tokens, index);
        let mut best_idx = 0;
        let mut best_val = f64::NEG_INFINITY;
        for (i, &score) in scores.iter().enumerate().take(entry.senses.len()) {
            if score > best_val {
                best_val = score;
                best_idx = i;
            }
        }
        &entry.senses[best_idx]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_rejects_malformed_homograph_entries() {
        let dir = std::env::temp_dir().join("enif-homograph-test");
        let _ = std::fs::create_dir_all(&dir);
        let empty_senses = dir.join("empty.json");
        std::fs::write(
            &empty_senses,
            r#"{"words":{"lead":{"senses":[],"model":{"type":"multi","bias":[],"weights":[]}}},"pooled":{"bias":0.0,"weights":{}},"plural_bases":[]}"#,
        )
        .unwrap();
        assert!(Homographs::load(&empty_senses).is_err());

        let bad_plural = dir.join("bad_plural.json");
        std::fs::write(
            &bad_plural,
            r#"{"words":{},"pooled":{"bias":0.0,"weights":{}},"plural_bases":["missing"]}"#,
        )
        .unwrap();
        assert!(Homographs::load(&bad_plural).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
