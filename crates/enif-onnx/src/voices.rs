//! The voices a speech model offers to clients, and how requested names map onto them.
//!
//! Clients often send OpenAI voice names (`alloy`, `nova`) that no local model has. Those map onto a voice
//! of the matching gender; anything unknown falls back to the model's first voice. Models with an accent
//! input also offer each speaker in standard German (`F2-standard`).

use serde::Serialize;

/// OpenAI voices that sound female; the others (except the neutral `alloy`) sound male.
const OPENAI_FEMALE: [&str; 6] = ["alloy", "coral", "nova", "sage", "shimmer", "marin"];
const OPENAI_MALE: [&str; 7] = ["ash", "ballad", "echo", "fable", "onyx", "verse", "cedar"];
/// Direct OpenAI -> Kokoro voice mapping (used when the target voice is present in the model).
const OPENAI_KOKORO_ALIASES: [(&str, &str); 13] = [
    ("alloy", "af_alloy"),
    ("nova", "af_nova"),
    ("shimmer", "af_sky"),
    ("coral", "af_bella"),
    ("sage", "af_sarah"),
    ("marin", "af_heart"),
    ("onyx", "am_onyx"),
    ("echo", "am_echo"),
    ("fable", "bm_fable"),
    ("ash", "am_adam"),
    ("ballad", "bm_george"),
    ("verse", "am_michael"),
    ("cedar", "am_fenrir"),
];
/// Preferred default Kokoro voice when present.
const KOKORO_DEFAULT_VOICE: &str = "af_heart";
const KOKORO_DEFAULT_MALE_VOICE: &str = "am_michael";
/// Suffix of the standard-German voice of an accent model.
const STANDARD_SUFFIX: &str = "-standard";
/// Accent strength of an accent model's plain voice names (1 = the accent it was trained on).
const DEFAULT_ACCENT: f32 = 1.0;
/// Accent strength of the `-standard` voices.
const STANDARD_ACCENT: f32 = 0.0;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Voice {
    /// Name clients send (`F2`, `M2-standard`, `af_heart`).
    pub id: String,
    /// The model's speaker behind it.
    pub speaker: String,
    /// `F` or `M` when the speaker's name says so.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gender: Option<char>,
    /// Accent strength for models with an accent input.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accent: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct VoiceCatalog {
    voices: Vec<Voice>,
}

fn gender_of(speaker: &str) -> Option<char> {
    let bytes = speaker.as_bytes();
    // Kokoro voices follow `<lang><gender>` or `<lang><gender>_<name>` (e.g. `af_heart`, `am_michael`, `ff_siwis`).
    if bytes.len() >= 2
        && bytes[0].is_ascii_alphabetic()
        && (bytes.len() == 2 || bytes[2] == b'_')
        && matches!(bytes[1], b'f' | b'F' | b'm' | b'M')
    {
        return Some(bytes[1].to_ascii_uppercase() as char);
    }
    speaker
        .chars()
        .next()
        .map(|c| c.to_ascii_uppercase())
        .filter(|c| *c == 'F' || *c == 'M')
}

impl VoiceCatalog {
    pub fn new(speakers: &[String], accent: bool) -> Self {
        let mut voices = Vec::new();
        for speaker in speakers {
            let gender = gender_of(speaker);
            voices.push(Voice {
                id: speaker.clone(),
                speaker: speaker.clone(),
                gender,
                accent: accent.then_some(DEFAULT_ACCENT),
            });
        }
        if accent {
            for speaker in speakers {
                voices.push(Voice {
                    id: format!("{speaker}{STANDARD_SUFFIX}"),
                    speaker: speaker.clone(),
                    gender: gender_of(speaker),
                    accent: Some(STANDARD_ACCENT),
                });
            }
        }
        Self { voices }
    }

    pub fn all(&self) -> &[Voice] {
        &self.voices
    }

    pub fn default_voice(&self) -> Option<&Voice> {
        self.voices
            .iter()
            .find(|v| v.id.eq_ignore_ascii_case(KOKORO_DEFAULT_VOICE))
            .or_else(|| self.voices.first())
    }

    /// The voice for a requested name: exact (any case), then exact OpenAI->Kokoro alias,
    /// then an OpenAI name by gender, then the default.
    pub fn resolve(&self, requested: Option<&str>) -> Option<&Voice> {
        let requested = requested.map(str::trim).filter(|r| !r.is_empty());
        let Some(name) = requested else {
            return self.default_voice();
        };
        if let Some(v) = self.voices.iter().find(|v| v.id.eq_ignore_ascii_case(name)) {
            return Some(v);
        }
        let lower = name.to_ascii_lowercase();
        if let Some((_, target)) = OPENAI_KOKORO_ALIASES
            .iter()
            .find(|(alias, _)| *alias == lower)
            && let Some(v) = self
                .voices
                .iter()
                .find(|v| v.id.eq_ignore_ascii_case(target))
        {
            return Some(v);
        }
        let gender = if OPENAI_FEMALE.contains(&lower.as_str()) {
            Some('F')
        } else if OPENAI_MALE.contains(&lower.as_str()) {
            Some('M')
        } else {
            None
        };
        if let Some(g) = gender {
            let preferred = if g == 'F' {
                KOKORO_DEFAULT_VOICE
            } else {
                KOKORO_DEFAULT_MALE_VOICE
            };
            if let Some(v) = self
                .voices
                .iter()
                .find(|v| v.id.eq_ignore_ascii_case(preferred))
            {
                return Some(v);
            }
            if let Some(v) = self.voices.iter().find(|v| v.gender == Some(g)) {
                return Some(v);
            }
        }
        self.default_voice()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn speakers() -> Vec<String> {
        vec!["F2".into(), "M2".into()]
    }

    #[test]
    fn maps_openai_names_by_gender_and_keeps_exact_names() {
        let c = VoiceCatalog::new(&speakers(), false);
        assert_eq!(c.resolve(Some("onyx")).unwrap().id, "M2");
        assert_eq!(c.resolve(Some("nova")).unwrap().id, "F2");
        assert_eq!(c.resolve(Some("alloy")).unwrap().id, "F2");
        assert_eq!(c.resolve(Some("m2")).unwrap().id, "M2");
        assert_eq!(c.resolve(None).unwrap().id, "F2");
        assert_eq!(c.resolve(Some("Wolfgang_de_M_1")).unwrap().id, "F2");
    }

    #[test]
    fn accent_models_offer_standard_german_voices() {
        let c = VoiceCatalog::new(&speakers(), true);
        let ids: Vec<&str> = c.all().iter().map(|v| v.id.as_str()).collect();
        assert_eq!(ids, ["F2", "M2", "F2-standard", "M2-standard"]);
        let v = c.resolve(Some("M2-standard")).unwrap();
        assert_eq!((v.speaker.as_str(), v.accent), ("M2", Some(0.0)));
        assert_eq!(c.resolve(Some("echo")).unwrap().accent, Some(1.0));
    }

    #[test]
    fn maps_kokoro_voices_and_openai_aliases() {
        let speakers: Vec<String> = [
            "af_alloy",
            "af_bella",
            "af_heart",
            "af_nova",
            "af_sarah",
            "af_sky",
            "am_adam",
            "am_echo",
            "am_fenrir",
            "am_michael",
            "am_onyx",
            "bf_emma",
            "bm_fable",
            "bm_george",
            "ff_siwis",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let c = VoiceCatalog::new(&speakers, false);

        assert_eq!(c.default_voice().unwrap().id, "af_heart");
        assert_eq!(c.resolve(None).unwrap().id, "af_heart");
        assert_eq!(c.resolve(Some("bf_emma")).unwrap().id, "bf_emma");
        assert_eq!(c.resolve(Some("BF_EMMA")).unwrap().gender, Some('F'));
        assert_eq!(c.resolve(Some("am_michael")).unwrap().gender, Some('M'));
        assert_eq!(c.resolve(Some("ff_siwis")).unwrap().gender, Some('F'));

        for (openai, kokoro) in OPENAI_KOKORO_ALIASES {
            assert_eq!(
                c.resolve(Some(openai)).unwrap().id,
                kokoro,
                "OpenAI voice {openai} should map to {kokoro}"
            );
        }

        // Minimal voice subset falls back cleanly by gender, then af_heart.
        let minimal = VoiceCatalog::new(&["af_heart".into(), "am_michael".into()], false);
        assert_eq!(minimal.resolve(Some("nova")).unwrap().id, "af_heart");
        assert_eq!(minimal.resolve(Some("onyx")).unwrap().id, "am_michael");
        assert_eq!(minimal.resolve(Some("unknown")).unwrap().id, "af_heart");
    }
}
