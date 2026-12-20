//! Core English phonemizer combining lexicon, morphology, homographs, neural G2P, and sentence rules
//! (port of `dizione/engine.py`, Apache-2.0).

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{LazyLock, Mutex};

use fancy_regex::Regex;

use super::align::Aligner;
use super::convert::{convert, from_text, settle_stress};
use super::g2p::G2pModel;
use super::homographs::Homographs;
use super::morphology;
use super::normalize::{Normalizer, Token, Word};
use super::sentence::{self, Unit};
use super::symbols::{Phone, Piece};
use super::tables::{
    self, FunctionWordEntry, LETTERS_TXT, PhraseEntry, PronunciationEntry, mapping,
};
use crate::EngineError;
use crate::german::re::re;

const CACHE_LIMIT: usize = 100_000;

static LETTER_NAMES: LazyLock<HashMap<char, Vec<Phone>>> = LazyLock::new(|| {
    mapping(LETTERS_TXT)
        .into_iter()
        .filter_map(|(k, v)| {
            let ch = k.chars().next()?;
            let phones = from_text(&v).ok()?;
            Some((ch, phones))
        })
        .collect()
});

pub struct Phonemizer {
    lexicon: HashMap<String, String>,
    aligner: Aligner,
    model: Option<G2pModel>,
    homographs: Option<Homographs>,
    functions: HashMap<String, FunctionWordEntry>,
    phrases: HashMap<Vec<String>, PhraseEntry>,
    phrase_length: usize,
    exceptions: HashMap<String, PronunciationEntry>,
    names: HashMap<Vec<String>, Vec<PronunciationEntry>>,
    name_starts: HashSet<String>,
    name_length: usize,
    normalizer: Normalizer,
    cache: Mutex<HashMap<String, Vec<Phone>>>,
}

impl Phonemizer {
    pub fn load(dir: &Path) -> Result<Self, EngineError> {
        let lexicon_path = dir.join("lexicon.tsv");
        let lex_text = std::fs::read_to_string(&lexicon_path)
            .map_err(|e| EngineError::Model(format!("reading {}: {e}", lexicon_path.display())))?;
        let mut lexicon = HashMap::with_capacity(130_000);
        for line in lex_text.lines() {
            if let Some((word, phones)) = line.split_once('\t')
                && !word.is_empty()
            {
                lexicon.insert(word.to_string(), phones.to_string());
            }
        }
        let aligner = Aligner::load(&dir.join("align.json"))?;
        let model = if dir.join("g2p.npz").is_file() && dir.join("g2p.json").is_file() {
            Some(G2pModel::load(dir)?)
        } else {
            None
        };
        let homographs = if dir.join("homographs.json").is_file() {
            Some(Homographs::load(&dir.join("homographs.json"))?)
        } else {
            None
        };

        let functions = tables::function_words();
        let phrases = tables::phrases();
        let phrase_length = phrases.keys().map(Vec::len).max().unwrap_or(1);
        let exceptions = tables::exceptions();
        let names = tables::names();
        let name_starts: HashSet<String> = names.keys().map(|k| k[0].clone()).collect();
        let name_length = names.keys().map(Vec::len).max().unwrap_or(1);

        Ok(Self {
            lexicon,
            aligner,
            model,
            homographs,
            functions,
            phrases,
            phrase_length,
            exceptions,
            names,
            name_starts,
            name_length,
            normalizer: Normalizer::new(),
            cache: Mutex::new(HashMap::new()),
        })
    }

    fn entry_phones(&self, word: &str, entry: &PronunciationEntry) -> Vec<Phone> {
        match entry {
            PronunciationEntry::Phones(p) => p.clone(),
            PronunciationEntry::Arpabet(syms) => {
                let refs: Vec<&str> = syms.iter().map(String::as_str).collect();
                let runs = self.aligner.align(word, &refs);
                convert(word, &refs, runs.as_deref())
            }
        }
    }

    fn known(&self, word: &str) -> Option<Vec<Phone>> {
        if let Some(entry) = self.exceptions.get(word) {
            return Some(self.entry_phones(word, entry));
        }
        self.lexicon.get(word).and_then(|t| from_text(t).ok())
    }

    fn ordinary(&self, word: &str) -> Option<Vec<Phone>> {
        if word.chars().count() < 3
            || !["s", "es", "ed", "ing"]
                .iter()
                .any(|e| self.lexicon.contains_key(&format!("{word}{e}")))
        {
            return None;
        }
        self.known(word)
    }

    pub fn is_word(&self, word: &str) -> bool {
        self.lexicon.contains_key(word)
            || self.functions.contains_key(word)
            || self.exceptions.contains_key(word)
    }

    fn spell(&self, letters: &str) -> Vec<Phone> {
        let lower = letters.to_lowercase();
        let possessive = lower.ends_with("'s");
        let base = if possessive {
            &lower[..lower.len() - 2]
        } else {
            lower.as_str()
        };
        let names: Vec<&Vec<Phone>> = base.chars().filter_map(|c| LETTER_NAMES.get(&c)).collect();
        let mut out = Vec::new();
        let last = names.len().saturating_sub(1);
        for (idx, name) in names.iter().enumerate() {
            for (phone, stress) in *name {
                let s = if *stress != 0 && idx < last {
                    2
                } else {
                    *stress
                };
                out.push((phone.clone(), s));
            }
        }
        if possessive && !out.is_empty() {
            morphology::plural(&out)
        } else {
            out
        }
    }

    fn guess(&self, word: &str) -> Vec<Phone> {
        let Some(model) = &self.model else {
            return self.spell(word);
        };
        let spelling = model.spellable(word);
        let mut symbols = model.predict(&spelling);
        let has_stress = |s: &str| s.ends_with(['0', '1', '2']);
        for k in 0..symbols.len() {
            if symbols[k] == "R" {
                let prev_vowel = k > 0 && has_stress(&symbols[k - 1]);
                let next_vowel = k + 1 < symbols.len() && has_stress(&symbols[k + 1]);
                if !prev_vowel && !next_vowel {
                    symbols[k] = "ER0".to_string();
                }
            }
        }
        if !symbols.iter().any(|s| has_stress(s)) {
            return self.spell(word);
        }
        let refs: Vec<&str> = symbols.iter().map(String::as_str).collect();
        let runs = self.aligner.align(&spelling, &refs);
        sentence::promote(&convert(&spelling, &refs, runs.as_deref()))
    }

    fn word_from_parts(&self, word: &str) -> Option<Vec<Phone>> {
        static LEIGH: LazyLock<Regex> = LazyLock::new(|| re(r"(?<=[a-z]{2})leigh(?=s?$)"));
        if let Some(stem) = word.strip_suffix("'s")
            && word.len() > 3
        {
            return self.word_from_parts(stem).map(|p| morphology::plural(&p));
        }
        if let Ok(Some(m)) = LEIGH.find(word) {
            let mut replaced = String::with_capacity(word.len());
            replaced.push_str(&word[..m.start()]);
            replaced.push_str("ley");
            replaced.push_str(&word[m.end()..]);
            return Some(self.word(&replaced));
        }
        for tail in ["viruses", "virus"] {
            if let Some(head) = word.strip_suffix(tail)
                && head.len() > 2
                && let Some(second) = self.known(tail)
            {
                let first = self.word(head);
                return Some(sentence::promote(&settle_stress(morphology::compound(
                    &first, &second,
                ))));
            }
        }
        None
    }

    fn word(&self, word: &str) -> Vec<Phone> {
        if let Ok(cache) = self.cache.lock()
            && let Some(hit) = cache.get(word)
        {
            return hit.clone();
        }
        let phones = self
            .known(word)
            .or_else(|| {
                morphology::derive(word, &|w| self.known(w), &|w| self.ordinary(w), 0)
                    .map(settle_stress)
            })
            .or_else(|| self.word_from_parts(word))
            .or_else(|| {
                word.strip_suffix("'s")
                    .filter(|_| word.len() > 3)
                    .map(|stem| morphology::plural(&self.guess(stem)))
            })
            .unwrap_or_else(|| self.guess(word));

        if let Ok(mut cache) = self.cache.lock()
            && cache.len() < CACHE_LIMIT
        {
            cache.insert(word.to_string(), phones.clone());
        }
        phones
    }

    fn match_name(&self, words: &[Word], index: usize) -> usize {
        let max_size = self.name_length.min(words.len() - index);
        for size in (2..=max_size).rev() {
            let span = &words[index..index + size];
            if span.iter().any(|w| w.phones.is_some() || w.spell)
                || span[1..].iter().any(|w| w.attach)
            {
                continue;
            }
            let key: Vec<String> = span.iter().map(|w| w.text.clone()).collect();
            if self.names.contains_key(&key) {
                return size;
            }
        }
        0
    }

    fn match_phrase(&self, words: &[Word], index: usize) -> usize {
        let max_size = self.phrase_length.min(words.len() - index);
        for size in (2..=max_size).rev() {
            let span = &words[index..index + size];
            if span[0].phones.is_some()
                || span[0].spell
                || span[1..]
                    .iter()
                    .any(|w| w.phones.is_some() || w.spell || w.attach)
            {
                continue;
            }
            let key: Vec<String> = span.iter().map(|w| w.text.clone()).collect();
            if self.phrases.contains_key(&key) {
                return size;
            }
        }
        0
    }

    fn units(&self, words: &[Word], places: &[usize], written: &[String]) -> Vec<Unit> {
        let mut out = Vec::with_capacity(words.len());
        let mut index = 0usize;
        while index < words.len() {
            let token = &words[index];
            if let Some(phones) = &token.phones {
                out.push(Unit {
                    word: token.text.clone(),
                    phones: phones.clone(),
                    kind: "p".into(),
                    final_form: None,
                    attach: token.attach,
                });
            } else if token.spell {
                out.push(Unit {
                    word: token.text.clone(),
                    phones: self.spell(&token.text),
                    kind: "p".into(),
                    final_form: None,
                    attach: token.attach,
                });
            } else {
                let name_size = if self.name_starts.contains(&token.text) {
                    self.match_name(words, index)
                } else {
                    0
                };
                if name_size > 0 {
                    let key: Vec<String> = words[index..index + name_size]
                        .iter()
                        .map(|w| w.text.clone())
                        .collect();
                    let entries = &self.names[&key];
                    for (pos, (text, entry)) in key.iter().zip(entries.iter()).enumerate() {
                        out.push(Unit {
                            word: text.clone(),
                            phones: self.entry_phones(text, entry),
                            kind: "p".into(),
                            final_form: None,
                            attach: token.attach && pos == 0,
                        });
                    }
                    index += name_size;
                    continue;
                }

                let phrase_size = self.match_phrase(words, index);
                if phrase_size > 0 {
                    let key: Vec<String> = words[index..index + phrase_size]
                        .iter()
                        .map(|w| w.text.clone())
                        .collect();
                    let entry = &self.phrases[&key];
                    if entry.forms.len() == 1 {
                        out.push(Unit {
                            word: key.join(" "),
                            phones: entry.forms[0].clone(),
                            kind: entry.kind.clone(),
                            final_form: entry.final_form.clone(),
                            attach: token.attach,
                        });
                    } else {
                        for (pos, (text, form)) in key.iter().zip(entry.forms.iter()).enumerate() {
                            out.push(Unit {
                                word: text.clone(),
                                phones: form.clone(),
                                kind: entry.kind.clone(),
                                final_form: None,
                                attach: token.attach && pos == 0,
                            });
                        }
                    }
                    index += phrase_size;
                    continue;
                }

                if let Some(homo) = &self.homographs
                    && !written.is_empty()
                    && homo.covers(&token.text)
                    && !self.exceptions.contains_key(&token.text)
                {
                    let (phones_str, ending) =
                        homo.pronounce(&token.text, written, places[index], token.attach);
                    let parsed = from_text(phones_str).unwrap_or_default();
                    let phones = if ending {
                        morphology::plural(&parsed)
                    } else {
                        parsed
                    };
                    out.push(Unit {
                        word: token.text.clone(),
                        phones,
                        kind: "c".into(),
                        final_form: None,
                        attach: token.attach,
                    });
                } else if let Some(func) = self.functions.get(&token.text) {
                    out.push(Unit {
                        word: token.text.clone(),
                        phones: func.form.clone(),
                        kind: func.kind.clone(),
                        final_form: func.final_form.clone(),
                        attach: token.attach,
                    });
                } else {
                    let phones = self.word(&token.text);
                    out.push(Unit {
                        word: token.text.clone(),
                        phones,
                        kind: "c".into(),
                        final_form: None,
                        attach: token.attach,
                    });
                }
            }
            index += 1;
        }
        out
    }

    /// Analyses `text` into punctuation marks and spoken word groups ready for `symbols::tokenize`.
    pub fn pieces(&self, text: &str) -> Vec<Piece> {
        let stream = self.normalizer.tokens(text, &|w| self.is_word(w));
        let written: Vec<String> = stream
            .iter()
            .map(|tok| match tok {
                Token::Punct(m) => m.to_string(),
                Token::Word(w) => {
                    if !w.raw.is_empty() {
                        w.raw.clone()
                    } else if !w.text.is_empty() {
                        w.text.clone()
                    } else {
                        "x".into()
                    }
                }
            })
            .collect();

        let mut pieces = Vec::new();
        let mut words: Vec<Word> = Vec::new();
        let mut places: Vec<usize> = Vec::new();

        let flush = |words: &mut Vec<Word>, places: &mut Vec<usize>, pieces: &mut Vec<Piece>| {
            if !words.is_empty() {
                let mut units = self.units(words, places, &written);
                sentence::stress_clause(&mut units);
                sentence::join_clause(&mut units);
                pieces.push(Piece::Words(sentence::groups(&units)));
                words.clear();
                places.clear();
            }
        };

        for (place, tok) in stream.into_iter().enumerate() {
            match tok {
                Token::Punct(mark) => {
                    flush(&mut words, &mut places, &mut pieces);
                    pieces.push(Piece::Punctuation(mark));
                }
                Token::Word(word) => {
                    words.push(word);
                    places.push(place);
                }
            }
        }
        flush(&mut words, &mut places, &mut pieces);
        pieces
    }

    /// Converts English `text` into Kokoro/Misaki American English IPA using the full `dizione`
    /// pipeline (text normalization, lexicon, morphology, homograph disambiguation, neural G2P,
    /// and sentence prosody).
    pub fn to_kokoro_ipa(&self, text: &str) -> String {
        let pieces = self.pieces(text);
        super::ipa::pieces_to_kokoro_ipa(&pieces)
    }
}
