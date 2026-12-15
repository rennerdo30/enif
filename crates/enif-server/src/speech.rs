//! `/v1/audio/speech` for llama.cpp TTS models.
//!
//! OpenAI clients send OpenAI voice names (`alloy`), no language and `mp3` as the default format.
//! llama-server rejects voices its model does not ship, reads some models' text with the wrong
//! language when none is given, and only writes WAV or raw PCM. Requests for this server's own
//! llama-server are adapted here; providers and other Enif nodes get the request unchanged.

use std::time::Duration;

use serde_json::Value;

use crate::gateway::{ServerState, Upstream};

/// Architectures whose llama.cpp pipeline uses the request language (for its language token or
/// its number reading). Others ignore it or accept only their own codes, so it is left unset.
const LANGUAGE_ARCHITECTURES: [&str; 3] = ["qwen3tts", "zonos3", "lfm3"];
/// Formats llama-server's `/v1/audio/speech` writes; anything else falls back to its WAV default.
const NATIVE_FORMATS: [&str; 2] = ["wav", "pcm"];
const PROPS_TIMEOUT: Duration = Duration::from_secs(5);
/// Common German function words; a text with more of these than of `ENGLISH_MARKERS` is German.
const GERMAN_MARKERS: &[&str] = &[
    "der", "die", "das", "und", "ist", "nicht", "ich", "du", "er", "wir", "ihr", "sie", "es",
    "ein", "eine", "einen", "mit", "auf", "für", "von", "zu", "im", "den", "dem", "des", "wie",
    "was", "wer", "wo", "auch", "noch", "bitte", "danke", "hallo", "guten", "dir", "mir", "mich",
    "dich", "ja", "nein", "kann", "sind", "habe", "hast", "hat", "wird", "oder", "aber", "nach",
];
/// Common English function words, the counterweight to `GERMAN_MARKERS`.
const ENGLISH_MARKERS: &[&str] = &[
    "the", "and", "is", "are", "was", "were", "you", "it", "of", "to", "in", "on", "for", "with",
    "that", "this", "what", "how", "who", "where", "can", "please", "thanks", "hello", "my",
    "your", "be", "have", "has", "will", "or", "but", "not", "a", "an", "do", "does", "i",
];
const WAV_HEADER_MIN: usize = 12;
const CHUNK_HEADER: usize = 8;
const FMT_MIN: usize = 16;
const BITS_PER_BYTE: u32 = 8;
const STREAMED_SIZE: u32 = u32::MAX;

/// Adapts a speech request for this server's llama-server (see the module docs).
pub(crate) async fn adapt_for_local(state: &ServerState, upstream: &Upstream, body: &mut Value) {
    let voices = model_voices(state, &upstream.base).await;
    let architecture = state
        .models
        .read()
        .await
        .iter()
        .find(|m| m.id == upstream.model_id)
        .map(|m| m.architecture().to_ascii_lowercase());
    prepare_local(body, &voices, architecture.as_deref());
    tracing::debug!(
        model = %upstream.model_id,
        voice = body["voice"].as_str().unwrap_or("(model default)"),
        lang = body["lang"].as_str().unwrap_or("(not used)"),
        known_voices = voices.len(),
        "speech request adapted for llama-server"
    );
}

/// The predefined voices llama-server lists in `GET /props` (empty for voice-cloning models).
async fn model_voices(state: &ServerState, base: &str) -> Vec<String> {
    let response = state
        .http
        .get(format!("{base}/props"))
        .timeout(PROPS_TIMEOUT)
        .send()
        .await;
    let Ok(props) = (match response {
        Ok(r) => r.json::<Value>().await,
        Err(err) => {
            tracing::debug!("speech: reading voices from {base}/props failed: {err}");
            return Vec::new();
        }
    }) else {
        return Vec::new();
    };
    props["voices"]
        .as_array()
        .map(|v| {
            v.iter()
                .filter_map(|x| x.as_str().or_else(|| x["id"].as_str()))
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// Rewrites `voice`, `lang`, `response_format` and `stream_format` for llama-server.
pub(crate) fn prepare_local(body: &mut Value, voices: &[String], architecture: Option<&str>) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    let text = obj
        .get("input")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let lang = obj
        .get("lang")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| detect_language(&text).to_string());
    if !obj.contains_key("lang")
        && architecture.is_some_and(|a| LANGUAGE_ARCHITECTURES.contains(&a))
    {
        obj.insert("lang".into(), Value::String(lang.clone()));
    }

    let requested = obj
        .get("voice")
        .and_then(|v| v.as_str().or_else(|| v["id"].as_str()))
        .map(ToOwned::to_owned);
    match requested.filter(|v| voices.iter().any(|known| known == v)) {
        Some(voice) => {
            obj.insert("voice".into(), Value::String(voice));
        }
        None => match voice_for_language(voices, &lang) {
            Some(voice) => {
                obj.insert("voice".into(), Value::String(voice));
            }
            // The model's first voice, or its cloning voice when it has none.
            None => {
                obj.remove("voice");
            }
        },
    }

    let format_ok = obj
        .get("response_format")
        .and_then(Value::as_str)
        .is_some_and(|f| NATIVE_FORMATS.contains(&f));
    if !format_ok {
        obj.remove("response_format");
    }
    // Enif returns complete files; a streamed WAV header carries no length.
    obj.remove("stream_format");
}

/// A predefined voice for `lang`, named like llama.cpp's voice packs (`Liesel_de_F_1`,
/// `Savannah_en-American_F_1`). Prefers the gender of the model's default (first) voice.
pub(crate) fn voice_for_language(voices: &[String], lang: &str) -> Option<String> {
    let speaks = |voice: &str| {
        voice.split('_').skip(1).any(|part| {
            part.eq_ignore_ascii_case(lang)
                || part
                    .get(..lang.len() + 1)
                    .is_some_and(|p| p.eq_ignore_ascii_case(&format!("{lang}-")))
        })
    };
    let gender = |voice: &str| {
        voice
            .split('_')
            .skip(1)
            .find(|p| *p == "F" || *p == "M")
            .map(ToOwned::to_owned)
    };
    let default_gender = voices.first().and_then(|v| gender(v));
    let matching: Vec<&String> = voices.iter().filter(|v| speaks(v)).collect();
    matching
        .iter()
        .find(|v| default_gender.is_some() && gender(v) == default_gender)
        .or_else(|| matching.first())
        .map(|v| (*v).clone())
}

/// Language of `text` for TTS: `ja` (kana), `zh` (Han without kana), `ko` (Hangul), `de`
/// (umlauts or common German words) or `en`.
pub(crate) fn detect_language(text: &str) -> &'static str {
    let has = |range: std::ops::RangeInclusive<char>| text.chars().any(|c| range.contains(&c));
    if has('\u{3040}'..='\u{30FF}') {
        return "ja";
    }
    if has('\u{AC00}'..='\u{D7AF}') {
        return "ko";
    }
    if has('\u{4E00}'..='\u{9FFF}') {
        return "zh";
    }
    let lower = text.to_lowercase();
    if lower.contains(['ä', 'ö', 'ü', 'ß']) {
        return "de";
    }
    let count = |markers: &[&str]| {
        lower
            .split(|c: char| !c.is_alphabetic())
            .filter(|w| markers.contains(w))
            .count()
    };
    if count(GERMAN_MARKERS) > count(ENGLISH_MARKERS) {
        "de"
    } else {
        "en"
    }
}

/// Length in seconds of a PCM WAV file, for the request log.
pub fn wav_seconds(bytes: &[u8]) -> Option<f64> {
    if bytes.len() < WAV_HEADER_MIN || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let u16_at = |i: usize| {
        bytes
            .get(i..i + 2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
    };
    let u32_at = |i: usize| {
        bytes
            .get(i..i + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let mut pos = WAV_HEADER_MIN;
    let mut byte_rate: Option<u32> = None;
    while pos + CHUNK_HEADER <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32_at(pos + 4)?;
        let body = pos + CHUNK_HEADER;
        if id == b"fmt " && size as usize >= FMT_MIN {
            let channels = u32::from(u16_at(body + 2)?);
            let rate = u32_at(body + 4)?;
            let bits = u32::from(u16_at(body + 14)?);
            byte_rate = Some(rate * channels * bits / BITS_PER_BYTE);
        } else if id == b"data" {
            let available = bytes.len() - body;
            let len = if size == STREAMED_SIZE {
                available
            } else {
                (size as usize).min(available)
            };
            return byte_rate
                .filter(|r| *r > 0)
                .map(|r| len as f64 / f64::from(r));
        }
        pos = body + size as usize + (size as usize & 1);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn zonos_voices() -> Vec<String> {
        [
            "Savannah_en-American_F_1",
            "Haoran_zh-energetic_M_1",
            "Liesel_de_F_1",
            "Meilin_zh-energetic_F_1",
            "Wolfgang_de_M_1",
            "Wyatt_en-American_M_1",
        ]
        .map(String::from)
        .to_vec()
    }

    #[test]
    fn detects_the_four_target_languages() {
        assert_eq!(detect_language("おはようございます！"), "ja");
        assert_eq!(detect_language("会議は午後二時半に変更されました。"), "ja");
        assert_eq!(detect_language("早上好！今天有什么可以帮你的吗？"), "zh");
        assert_eq!(detect_language("안녕하세요"), "ko");
        assert_eq!(detect_language("Möchtest du eine Zusammenfassung?"), "de");
        assert_eq!(detect_language("Bitte starte die Anwendung neu."), "de");
        assert_eq!(detect_language("Guten Morgen! Wie geht es dir?"), "de");
        assert_eq!(detect_language("Der Zug fährt um 7:45 Uhr ab."), "de");
        assert_eq!(
            detect_language("Das Meeting wurde auf Donnerstag verschoben."),
            "de"
        );
        assert_eq!(detect_language("Please restart the application."), "en");
        assert_eq!(detect_language("The die is cast."), "en");
        assert_eq!(
            detect_language("I've forwarded the email to Ms. Thompson."),
            "en"
        );
        assert_eq!(detect_language(""), "en");
    }

    #[test]
    fn picks_a_voice_for_the_language_with_the_default_gender() {
        let voices = zonos_voices();
        assert_eq!(
            voice_for_language(&voices, "zh").as_deref(),
            Some("Meilin_zh-energetic_F_1")
        );
        assert_eq!(
            voice_for_language(&voices, "de").as_deref(),
            Some("Liesel_de_F_1")
        );
        assert_eq!(
            voice_for_language(&voices, "en").as_deref(),
            Some("Savannah_en-American_F_1")
        );
        assert_eq!(voice_for_language(&voices, "ja"), None);
        assert_eq!(voice_for_language(&[], "en"), None);
    }

    #[test]
    fn maps_an_openai_request_onto_a_zonos_model() {
        let mut body = json!({"model":"m","input":"Guten Morgen! Wie geht es dir?","voice":"alloy","response_format":"mp3","stream_format":"audio"});
        prepare_local(&mut body, &zonos_voices(), Some("zonos3"));
        assert_eq!(body["voice"], "Liesel_de_F_1");
        assert_eq!(body["lang"], "de");
        assert!(body.get("response_format").is_none());
        assert!(body.get("stream_format").is_none());
    }

    #[test]
    fn keeps_explicit_choices() {
        let mut body = json!({"input":"Hello there.","voice":{"id":"Wyatt_en-American_M_1"},"lang":"en","response_format":"pcm"});
        prepare_local(&mut body, &zonos_voices(), Some("zonos3"));
        assert_eq!(body["voice"], "Wyatt_en-American_M_1");
        assert_eq!(body["lang"], "en");
        assert_eq!(body["response_format"], "pcm");
    }

    #[test]
    fn cloning_models_drop_unknown_voices_and_others_get_no_language() {
        let mut qwen = json!({"input":"東京は今日およそ十二度です。","voice":"alloy"});
        prepare_local(&mut qwen, &[], Some("qwen3tts"));
        assert!(qwen.get("voice").is_none());
        assert_eq!(qwen["lang"], "ja");

        let mut kokoro = json!({"input":"Hello","voice":"af_heart"});
        prepare_local(
            &mut kokoro,
            &["af_heart".into(), "am_michael".into()],
            Some("kokoro"),
        );
        assert_eq!(kokoro["voice"], "af_heart");
        assert!(kokoro.get("lang").is_none());
    }

    fn wav(rate: u32, channels: u16, bits: u16, data: usize, streamed: bool) -> Vec<u8> {
        let mut b = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&channels.to_le_bytes());
        b.extend_from_slice(&rate.to_le_bytes());
        b.extend_from_slice(&(rate * u32::from(channels) * u32::from(bits) / 8).to_le_bytes());
        b.extend_from_slice(&(channels * bits / 8).to_le_bytes());
        b.extend_from_slice(&bits.to_le_bytes());
        b.extend_from_slice(b"data");
        let size = if streamed { u32::MAX } else { data as u32 };
        b.extend_from_slice(&size.to_le_bytes());
        b.extend(std::iter::repeat_n(0u8, data));
        b
    }

    #[test]
    fn measures_wav_length() {
        assert_eq!(wav_seconds(&wav(24_000, 1, 16, 48_000, false)), Some(1.0));
        assert_eq!(wav_seconds(&wav(44_100, 1, 16, 88_200, true)), Some(1.0));
        assert_eq!(wav_seconds(b"{\"error\":1}"), None);
    }
}
