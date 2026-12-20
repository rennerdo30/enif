//! Sentence-level prosody, linking r, flapping, and weak forms (port of `dizione/sentence.py`, Apache-2.0).

use super::symbols::{Phone, is_vowel};

fn split_rhotic(p: &str) -> Option<&'static str> {
    Some(match p {
        "ɑːɹ" => "ɑː",
        "ɔːɹ" => "ɔː",
        "oːɹ" => "oː",
        "ɪɹ" => "ɪ",
        "ɛɹ" => "ɛ",
        "ʊɹ" => "ʊ",
        _ => return None,
    })
}

fn is_rhotic(p: &str) -> bool {
    matches!(p, "ɚ" | "ɜː" | "aɪɚ")
}

fn is_no_link_before(w: &str) -> bool {
    matches!(w, "and" | "or" | "if")
}

fn is_flap_before_vowel(w: &str) -> bool {
    matches!(w, "it" | "at")
}

#[derive(Debug, Clone)]
pub struct Unit {
    pub word: String,
    pub phones: Vec<Phone>,
    pub kind: String,
    pub final_form: Option<Vec<Phone>>,
    pub attach: bool,
}

impl Unit {
    pub fn last_word(&self) -> &str {
        self.word.rsplit(' ').next().unwrap_or(&self.word)
    }

    pub fn first_word(&self) -> &str {
        self.word.split(' ').next().unwrap_or(&self.word)
    }
}

pub fn unstress(phones: &[Phone]) -> Vec<Phone> {
    phones.iter().map(|(p, _)| (p.clone(), 0)).collect()
}

/// Gives the word a primary stress: on its last secondary-stressed vowel, else on its first vowel.
pub fn promote(phones: &[Phone]) -> Vec<Phone> {
    if phones.iter().any(|(_, s)| *s == 1) {
        return phones.to_vec();
    }
    let target = phones
        .iter()
        .rposition(|(_, s)| *s == 2)
        .or_else(|| phones.iter().position(|(p, _)| is_vowel(p)));
    phones
        .iter()
        .enumerate()
        .map(|(i, (p, s))| (p.clone(), if Some(i) == target { 1 } else { *s }))
        .collect()
}

/// Resolves the stress class of every unit of a clause, right to left.
pub fn stress_clause(units: &mut [Unit]) {
    let mut primary_follows = false;
    let last_idx = units.len().saturating_sub(1);
    for index in (0..units.len()).rev() {
        let unit = &mut units[index];
        let promoted = |u: &Unit| -> Vec<Phone> {
            match &u.final_form {
                Some(f) => f.clone(),
                None => promote(&u.phones),
            }
        };
        let phones = match unit.kind.as_str() {
            "u" => unstress(&unit.phones),
            "uf" => {
                if index == last_idx {
                    promoted(unit)
                } else {
                    unstress(&unit.phones)
                }
            }
            "ur" => {
                if primary_follows {
                    unstress(&unit.phones)
                } else {
                    promoted(unit)
                }
            }
            "s" => {
                if primary_follows {
                    unit.phones.clone()
                } else {
                    promoted(unit)
                }
            }
            "si" => {
                if !primary_follows {
                    promoted(unit)
                } else if index == 0 {
                    unit.phones.clone()
                } else {
                    unstress(&unit.phones)
                }
            }
            "pf" => {
                if index == last_idx {
                    promoted(unit)
                } else {
                    unit.phones.clone()
                }
            }
            _ => unit.phones.clone(),
        };
        primary_follows = primary_follows || phones.iter().any(|(_, s)| *s == 1);
        unit.phones = phones;
    }
    if !units.is_empty() && !units.iter().any(|u| u.phones.iter().any(|(_, s)| *s != 0)) {
        for unit in units.iter_mut().rev() {
            if unit.phones.iter().any(|(p, _)| is_vowel(p)) {
                unit.phones = promote(&unit.phones);
                break;
            }
        }
    }
}

/// Adjusts the end of each word to the beginning of the next ("the"/"to", linking r, flapping).
pub fn join_clause(units: &mut [Unit]) {
    if units.len() < 2 {
        return;
    }
    for i in 0..(units.len() - 1) {
        let next_starts_vowel = units[i + 1]
            .phones
            .first()
            .is_some_and(|(p, _)| is_vowel(p));
        if !next_starts_vowel || units[i].phones.is_empty() {
            continue;
        }
        let next_first_word = units[i + 1].first_word().to_string();
        let unit = &mut units[i];
        let last_idx = unit.phones.len() - 1;
        let (last, stress) = (unit.phones[last_idx].0.clone(), unit.phones[last_idx].1);
        if unit.last_word() == "the" && last == "ə" {
            unit.phones[last_idx] = ("ɪ".into(), stress);
        } else if unit.last_word() == "to" && last == "ə" {
            unit.phones[last_idx] = ("ʊ".into(), stress);
        } else if is_no_link_before(&next_first_word) {
            continue;
        } else if let Some(split) = split_rhotic(&last) {
            unit.phones[last_idx] = (split.into(), stress);
            unit.phones.push(("ɹ".into(), 0));
        } else if is_rhotic(&last) {
            unit.phones.push(("ɹ".into(), 0));
        } else if last == "t"
            && is_flap_before_vowel(&unit.word)
            && unit.phones.len() > 1
            && is_vowel(&unit.phones[unit.phones.len() - 2].0)
        {
            unit.phones[last_idx] = ("ɾ".into(), 0);
        }
    }
}

/// Groups units of a clause into spoken words: an attached unit continues the one before.
pub fn groups(units: &[Unit]) -> Vec<Vec<Phone>> {
    let mut out: Vec<Vec<Phone>> = Vec::new();
    for unit in units {
        if unit.attach
            && let Some(prev) = out.last_mut()
        {
            prev.extend(unit.phones.iter().cloned());
        } else {
            out.push(unit.phones.clone());
        }
    }
    out.into_iter().filter(|g| !g.is_empty()).collect()
}
