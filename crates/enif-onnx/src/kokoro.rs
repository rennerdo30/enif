//! Speech synthesis with Kokoro-82M ONNX models (`onnx-community/Kokoro-82M-v1.0-ONNX`, Apache-2.0).
//!
//! Uses the pure-Rust Apache-2.0 `dizione` English phonemizer converted to Misaki US English IPA
//! (`crate::english::ipa`) — zero eSpeak, zero GPL — and runs ONNX inference through
//! [`SessionFactory::open`] so CUDA, CoreML, and DirectML are used automatically when configured.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use enif_core::{OnnxFamily, OnnxSpeechModel};
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;

use crate::english::Phonemizer as EnglishPhonemizer;
use crate::english::ipa::tokenize_kokoro_ipa;
use crate::multilingual::{self, KokoroLanguage};
use crate::{EngineError, SessionFactory};

/// Kokoro-82M output sample rate in Hz.
pub const SAMPLE_RATE: u32 = 24_000;
/// Dimension of each Kokoro speaker style embedding row.
pub const STYLE_DIM: usize = 256;
/// Maximum phoneme tokens per ONNX call (matching the 510-row `voices/*.bin` style table;
/// `input_ids` adds leading and trailing `0` pad tokens for a max tensor length of 512).
pub const MAX_PHONEME_TOKENS: usize = 510;
/// Speaking rate range accepted from requests (`1.0` = natural speed).
pub const SPEED_RANGE: (f32, f32) = (0.5, 2.0);
/// Silence inserted between synthesized sentences/chunks, in seconds.
const SENTENCE_GAP_SECONDS: f32 = 0.12;
/// Peak output level limiter threshold.
const PEAK_LIMIT: f32 = 0.95;

#[derive(Debug, Deserialize)]
struct TokenizerJson {
    model: TokenizerModel,
}

#[derive(Debug, Deserialize)]
struct TokenizerModel {
    vocab: HashMap<String, i64>,
}

/// Settings for one Kokoro synthesis request.
#[derive(Debug, Clone)]
pub struct SpeakOptions {
    /// Kokoro voice stem (e.g. `"af_heart"`, `"am_michael"`).
    pub voice: String,
    /// Speaking rate (`0.5..=2.0`, default `1.0`).
    pub speed: f32,
}

/// Model assets shared across Kokoro worker sessions: tokenizer vocab, lazy voice style cache,
/// and the `dizione` English phonemizer.
pub struct Shared {
    sample_rate: u32,
    vocab: HashMap<char, i64>,
    pad_id: i64,
    voices: Vec<String>,
    voice_paths: HashMap<String, PathBuf>,
    voice_cache: Mutex<HashMap<String, Arc<Vec<f32>>>>,
    phonemizer: Arc<EnglishPhonemizer>,
}

impl Shared {
    pub fn load(model: &Path, info: &OnnxSpeechModel) -> Result<Arc<Self>, EngineError> {
        if info.family != OnnxFamily::Kokoro {
            return Err(EngineError::Model(format!(
                "{} is not a Kokoro model",
                info.family.label()
            )));
        }
        let root = resolve_model_root(model, info)?;
        let tokenizer_path = root.join("tokenizer.json");
        let tokenizer_bytes = std::fs::read(&tokenizer_path).map_err(|e| {
            EngineError::Model(format!("reading {}: {e}", tokenizer_path.display()))
        })?;
        let tokenizer: TokenizerJson = serde_json::from_slice(&tokenizer_bytes)
            .map_err(|e| EngineError::Model(format!("{}: {e}", tokenizer_path.display())))?;

        let mut vocab = HashMap::with_capacity(tokenizer.model.vocab.len());
        for (sym, id) in tokenizer.model.vocab {
            let mut chars = sym.chars();
            if let (Some(ch), None) = (chars.next(), chars.next()) {
                vocab.insert(ch, id);
            }
        }
        let pad_id = vocab.get(&'$').copied().unwrap_or(0);

        let voices_dir = root.join("voices");
        let mut voice_paths = HashMap::new();
        let mut voices = Vec::new();
        let entries = std::fs::read_dir(&voices_dir).map_err(|e| {
            EngineError::Model(format!(
                "reading Kokoro voices directory {}: {e}",
                voices_dir.display()
            ))
        })?;
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if !path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("bin"))
            {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            voices.push(stem.to_string());
            voice_paths.insert(stem.to_ascii_lowercase(), path);
        }
        voices.sort();
        if voices.is_empty() {
            return Err(EngineError::Model(format!(
                "no Kokoro voice embeddings (*.bin) found in {}",
                voices_dir.display()
            )));
        }

        let phonemizer_dir = info
            .phonemizer_dir
            .clone()
            .unwrap_or_else(|| root.join("phonemizer"));
        let phonemizer = Arc::new(EnglishPhonemizer::load(&phonemizer_dir)?);

        Ok(Arc::new(Self {
            sample_rate: if info.sample_rate > 0 {
                info.sample_rate
            } else {
                SAMPLE_RATE
            },
            vocab,
            pad_id,
            voices,
            voice_paths,
            voice_cache: Mutex::new(HashMap::new()),
            phonemizer,
        }))
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn voices(&self) -> &[String] {
        &self.voices
    }

    pub fn supported_languages(&self) -> Vec<&'static str> {
        KokoroLanguage::list_for_voices(&self.voices)
    }

    pub fn has_voice(&self, name: &str) -> bool {
        let Ok(components) = parse_voice_blend(name) else {
            return false;
        };
        components
            .iter()
            .all(|(stem, _)| self.voice_paths.contains_key(&stem.to_ascii_lowercase()))
    }

    fn load_voice_data(&self, voice: &str) -> Result<Arc<Vec<f32>>, EngineError> {
        let key = voice.to_ascii_lowercase();
        let cached = {
            let cache = self
                .voice_cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            cache.get(&key).cloned()
        };
        match cached {
            Some(hit) => Ok(hit),
            None => {
                let path = self.voice_paths.get(&key).ok_or_else(|| {
                    EngineError::BadRequest(format!("unknown Kokoro voice '{voice}'"))
                })?;
                let loaded = Arc::new(read_voice_bin(path)?);
                let mut cache = self
                    .voice_cache
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                cache.insert(key, Arc::clone(&loaded));
                Ok(loaded)
            }
        }
    }

    /// Loads (or retrieves from cache) the style vector for `voice` (or a blended expression such
    /// as `af_heart+af_bella` or `0.6*af_heart+0.4*af_bella`) indexed by `phoneme_len`.
    pub fn style_vector(&self, voice: &str, phoneme_len: usize) -> Result<Vec<f32>, EngineError> {
        let components = parse_voice_blend(voice)?;
        let mut rows_and_weights = Vec::with_capacity(components.len());
        for (stem, weight) in components {
            let data = self.load_voice_data(&stem)?;
            let rows = data.len() / STYLE_DIM;
            if rows == 0 {
                return Err(EngineError::Model(format!(
                    "Kokoro voice '{stem}' has no style rows"
                )));
            }
            // Matches hexgrad/kokoro: pack[len(ps) - 1] for 1..=510 tokens -> row 0..=509.
            let row = phoneme_len.saturating_sub(1).min(rows - 1);
            let start = row * STYLE_DIM;
            rows_and_weights.push((data, start, weight));
        }
        if rows_and_weights.len() == 1 {
            let (data, start, _) = &rows_and_weights[0];
            return Ok(data[*start..*start + STYLE_DIM].to_vec());
        }
        let slices: Vec<(&[f32], f32)> = rows_and_weights
            .iter()
            .map(|(data, start, weight)| (&data[*start..*start + STYLE_DIM], *weight))
            .collect();
        Ok(blend_style_vectors(&slices))
    }

    /// Phonemizes `text` into Kokoro IPA for the language determined by the primary voice.
    pub fn phonemize_for_voice(&self, text: &str, voice: &str) -> String {
        let lang = KokoroLanguage::from_voice(primary_voice_stem(voice));
        match lang {
            KokoroLanguage::EnglishUs => self.phonemizer.to_kokoro_ipa(text),
            KokoroLanguage::EnglishGb => {
                let us_ipa = self.phonemizer.to_kokoro_ipa(text);
                multilingual::adapt_us_to_british_ipa(&us_ipa, text)
            }
            KokoroLanguage::Spanish => multilingual::spanish_to_kokoro_ipa(text),
            KokoroLanguage::French => multilingual::french_to_kokoro_ipa(text),
            KokoroLanguage::Italian => multilingual::italian_to_kokoro_ipa(text),
            KokoroLanguage::PortugueseBr => multilingual::portuguese_to_kokoro_ipa(text),
        }
    }

    /// Phonemizes and tokenizes `text` into Kokoro token IDs for American English
    /// (without leading/trailing pad `0`).
    pub fn tokenize_text(&self, text: &str) -> Vec<i64> {
        self.tokenize_text_for_voice(text, "af_default")
    }

    /// Phonemizes and tokenizes `text` into Kokoro token IDs routed by `voice` language prefix
    /// (`a`, `b`, `e`, `f`, `i`, `p`), without leading/trailing pad `0`.
    pub fn tokenize_text_for_voice(&self, text: &str, voice: &str) -> Vec<i64> {
        let primary = primary_voice_stem(voice);
        let lang = KokoroLanguage::from_voice(primary);
        let ipa = self.phonemize_for_voice(text, primary);
        let (ids, dropped) = tokenize_kokoro_ipa(&ipa, &self.vocab);
        if !dropped.is_empty() {
            tracing::debug!(
                lang = lang.tag(),
                voice = %voice,
                dropped = ?dropped,
                ipa = %ipa,
                "dropped unsupported symbols from Kokoro IPA"
            );
        }
        ids
    }

    /// Splits `text` into bounded phoneme token chunks for sentence-by-sentence synthesis.
    pub fn plan_chunks(&self, text: &str, voice: &str) -> Vec<Vec<i64>> {
        let primary = primary_voice_stem(voice);
        let lang = KokoroLanguage::from_voice(primary);
        let finished = crate::english::finished(text);
        let sentences = match lang {
            KokoroLanguage::EnglishUs | KokoroLanguage::EnglishGb => {
                crate::english::sentences(&finished)
            }
            KokoroLanguage::Spanish
            | KokoroLanguage::French
            | KokoroLanguage::Italian
            | KokoroLanguage::PortugueseBr => multilingual::sentences(&finished),
        };
        let mut chunks = Vec::new();
        for sentence in sentences {
            self.collect_chunks_for_voice(&sentence, primary, &mut chunks);
        }
        chunks
    }

    fn collect_chunks_for_voice(&self, sentence: &str, voice: &str, out: &mut Vec<Vec<i64>>) {
        let tokens = self.tokenize_text_for_voice(sentence, voice);
        if tokens.is_empty() {
            return;
        }
        if tokens.len() <= MAX_PHONEME_TOKENS {
            out.push(tokens);
            return;
        }
        let parts = crate::english::shorter(sentence);
        if parts.is_empty() {
            for slice in tokens.chunks(MAX_PHONEME_TOKENS) {
                out.push(slice.to_vec());
            }
            return;
        }
        for part in parts {
            self.collect_chunks_for_voice(&part, voice, out);
        }
    }
}

fn resolve_model_root(model: &Path, info: &OnnxSpeechModel) -> Result<PathBuf, EngineError> {
    if let Some(cfg) = info.config_path.as_deref()
        && let Some(parent) = cfg.parent()
    {
        return Ok(parent.to_path_buf());
    }
    let dir = model
        .parent()
        .ok_or_else(|| EngineError::Model(format!("invalid model path {}", model.display())))?;
    if dir
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("onnx"))
        && let Some(parent) = dir.parent()
    {
        return Ok(parent.to_path_buf());
    }
    Ok(dir.to_path_buf())
}

const MAX_VOICE_BIN_BYTES: u64 = 8 * 1024 * 1024;

fn read_voice_bin(path: &Path) -> Result<Vec<f32>, EngineError> {
    let meta = std::fs::metadata(path)
        .map_err(|e| EngineError::Model(format!("reading voice {}: {e}", path.display())))?;
    if meta.len() > MAX_VOICE_BIN_BYTES {
        return Err(EngineError::Model(format!(
            "Kokoro voice file {} exceeds {} byte limit",
            path.display(),
            MAX_VOICE_BIN_BYTES
        )));
    }
    let bytes = std::fs::read(path)
        .map_err(|e| EngineError::Model(format!("reading voice {}: {e}", path.display())))?;
    let row_bytes = STYLE_DIM * std::mem::size_of::<f32>();
    if bytes.is_empty() || !bytes.len().is_multiple_of(row_bytes) {
        return Err(EngineError::Model(format!(
            "invalid Kokoro voice file {} ({} bytes; expected a positive multiple of {row_bytes})",
            path.display(),
            bytes.len()
        )));
    }
    let (chunks, _) = bytes.as_chunks::<4>();
    let mut floats = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let v = f32::from_le_bytes(*chunk);
        if !v.is_finite() {
            return Err(EngineError::Model(format!(
                "Kokoro voice file {} contains non-finite float values",
                path.display()
            )));
        }
        floats.push(v);
    }
    Ok(floats)
}

/// One Kokoro inference worker holding its own ONNX Runtime session.
pub struct Worker {
    shared: Arc<Shared>,
    session: Session,
    input_ids_name: String,
    style_name: String,
    speed_name: String,
    output_name: Option<String>,
}

impl Worker {
    pub fn load(
        shared: Arc<Shared>,
        model: &Path,
        sessions: &SessionFactory,
    ) -> Result<Self, EngineError> {
        let session = sessions.open(model)?;
        let input_names: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();
        let output_names: Vec<String> = session
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .collect();

        let input_ids_name = if input_names.iter().any(|n| n == "input_ids") {
            "input_ids".to_string()
        } else if input_names.iter().any(|n| n == "tokens") {
            "tokens".to_string()
        } else {
            return Err(EngineError::Model(format!(
                "Kokoro model {} has unexpected inputs {input_names:?} (expected input_ids/tokens, style, speed)",
                model.display()
            )));
        };
        let style_name = if input_names.iter().any(|n| n == "style") {
            "style".to_string()
        } else {
            return Err(EngineError::Model(format!(
                "Kokoro model {} is missing 'style' input (found {input_names:?})",
                model.display()
            )));
        };
        let speed_name = if input_names.iter().any(|n| n == "speed") {
            "speed".to_string()
        } else {
            return Err(EngineError::Model(format!(
                "Kokoro model {} is missing 'speed' input (found {input_names:?})",
                model.display()
            )));
        };
        let output_name = output_names
            .iter()
            .find(|n| n.as_str() == "waveform" || n.as_str() == "audio")
            .cloned();

        Ok(Self {
            shared,
            session,
            input_ids_name,
            style_name,
            speed_name,
            output_name,
        })
    }

    /// Synthesizes `text` into mono 24 kHz float audio.
    pub fn speak(&mut self, text: &str, options: &SpeakOptions) -> Result<Vec<f32>, EngineError> {
        let raw_speed = if options.speed.is_finite() {
            options.speed
        } else {
            1.0
        };
        let speed = raw_speed.clamp(SPEED_RANGE.0, SPEED_RANGE.1);
        let chunks = self.shared.plan_chunks(text, &options.voice);
        if chunks.is_empty() {
            return Err(EngineError::BadRequest(
                "the text has nothing to pronounce".into(),
            ));
        }
        let gap = (SENTENCE_GAP_SECONDS * self.shared.sample_rate() as f32) as usize;
        let mut out = Vec::new();
        for tokens in chunks {
            let audio = self.synthesize_chunk(&tokens, &options.voice, speed)?;
            if !out.is_empty() && gap > 0 {
                out.extend(std::iter::repeat_n(0.0f32, gap));
            }
            out.extend(audio);
        }
        limit_peak(&mut out, PEAK_LIMIT);
        Ok(out)
    }

    /// Synthesizes one pre-tokenized phoneme chunk into peak-limited mono float audio.
    pub fn speak_chunk(
        &mut self,
        tokens: &[i64],
        voice: &str,
        speed: f32,
    ) -> Result<Vec<f32>, EngineError> {
        let raw_speed = if speed.is_finite() { speed } else { 1.0 };
        let speed = raw_speed.clamp(SPEED_RANGE.0, SPEED_RANGE.1);
        let mut audio = self.synthesize_chunk(tokens, voice, speed)?;
        limit_peak(&mut audio, PEAK_LIMIT);
        Ok(audio)
    }

    /// Inter-sentence silence length in samples.
    pub fn sentence_gap_samples(&self) -> usize {
        (SENTENCE_GAP_SECONDS * self.shared.sample_rate() as f32) as usize
    }

    fn synthesize_chunk(
        &mut self,
        tokens: &[i64],
        voice: &str,
        speed: f32,
    ) -> Result<Vec<f32>, EngineError> {
        let mut padded = Vec::with_capacity(tokens.len() + 2);
        padded.push(self.shared.pad_id);
        padded.extend_from_slice(tokens);
        padded.push(self.shared.pad_id);
        let seq_len = i64::try_from(padded.len()).unwrap_or(i64::MAX);

        let style = self.shared.style_vector(voice, tokens.len())?;
        let input_ids = Tensor::from_array(([1_i64, seq_len], padded))?;
        let style_tensor = Tensor::from_array(([1_i64, STYLE_DIM as i64], style))?;
        let speed_tensor = Tensor::from_array(([1_i64], vec![speed]))?;

        let feeds: Vec<(
            std::borrow::Cow<'_, str>,
            ort::session::SessionInputValue<'_>,
        )> = vec![
            (self.input_ids_name.as_str().into(), input_ids.into()),
            (self.style_name.as_str().into(), style_tensor.into()),
            (self.speed_name.as_str().into(), speed_tensor.into()),
        ];

        let outputs = self.session.run(feeds)?;
        let value = match &self.output_name {
            Some(name) => outputs.get(name.as_str()).ok_or_else(|| {
                EngineError::Model(format!("Kokoro model missing output {name:?}"))
            })?,
            None => {
                if outputs.len() == 0 {
                    return Err(EngineError::Model(
                        "Kokoro model returned no outputs".into(),
                    ));
                }
                &outputs[0]
            }
        };
        let (_, data) = value.try_extract_tensor::<f32>()?;
        Ok(data.to_vec())
    }
}

/// Parses a Kokoro voice expression into normalized `(voice_stem, weight)` pairs.
///
/// Supports:
/// - single voice: `"af_heart"` -> `[("af_heart", 1.0)]`
/// - equal blend: `"af_heart+af_bella"` -> `[("af_heart", 0.5), ("af_bella", 0.5)]`
/// - weighted blend: `"0.6*af_heart+0.4*af_bella"` (weights are clamped to `>= 0.0` and normalized
///   to sum to `1.0`).
pub fn parse_voice_blend(spec: &str) -> Result<Vec<(String, f32)>, EngineError> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(EngineError::BadRequest("voice name cannot be empty".into()));
    }
    const MAX_VOICE_BLEND_COMPONENTS: usize = 8;
    let mut parts: Vec<(String, f32)> = Vec::new();
    for raw in trimmed.split('+') {
        if parts.len() >= MAX_VOICE_BLEND_COMPONENTS {
            return Err(EngineError::BadRequest(format!(
                "voice blend supports at most {MAX_VOICE_BLEND_COMPONENTS} voices"
            )));
        }
        let item = raw.trim();
        if item.is_empty() {
            return Err(EngineError::BadRequest(format!(
                "invalid voice blend specification '{spec}'"
            )));
        }
        let (weight, name) = if let Some((w_raw, v_raw)) = item.split_once('*') {
            let w: f32 = w_raw.trim().parse().map_err(|_| {
                EngineError::BadRequest(format!(
                    "invalid weight '{}' in voice blend '{spec}'",
                    w_raw.trim()
                ))
            })?;
            if !w.is_finite() {
                return Err(EngineError::BadRequest(format!(
                    "non-finite weight in voice blend '{spec}'"
                )));
            }
            (w.clamp(0.0, 1_000.0), v_raw.trim())
        } else {
            (1.0f32, item)
        };
        if name.is_empty()
            || !name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
        {
            return Err(EngineError::BadRequest(format!(
                "invalid voice name '{name}' in '{spec}'"
            )));
        }
        parts.push((name.to_string(), weight));
    }
    let total: f32 = parts.iter().map(|(_, w)| *w).sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(EngineError::BadRequest(format!(
            "voice blend '{spec}' weights must sum to a positive number"
        )));
    }
    for (_, w) in &mut parts {
        *w /= total;
    }
    Ok(parts)
}

fn primary_voice_stem(spec: &str) -> &str {
    let Ok(parts) = parse_voice_blend(spec) else {
        return spec.trim();
    };
    let best_idx = parts
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.1.total_cmp(&b.1))
        .map_or(0, |(idx, _)| idx);
    let target = &parts[best_idx].0;
    spec.split('+')
        .map(|part| {
            let item = part.trim();
            item.split_once('*').map_or(item, |(_, v)| v.trim())
        })
        .find(|v| v == target)
        .unwrap_or_else(|| spec.trim())
}

fn blend_style_vectors(components: &[(&[f32], f32)]) -> Vec<f32> {
    let mut out = vec![0.0f32; STYLE_DIM];
    for &(vec, weight) in components {
        for (dst, &src) in out.iter_mut().zip(vec.iter()) {
            *dst += src * weight;
        }
    }
    out
}

fn limit_peak(audio: &mut [f32], limit: f32) {
    let peak = audio.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if peak > limit {
        let gain = limit / peak;
        for sample in audio.iter_mut() {
            *sample *= gain;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_bin_validation_and_row_indexing() {
        let dir =
            std::env::temp_dir().join(format!("enif-kokoro-voice-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let valid = dir.join("af_heart.bin");
        // 3 rows of 256 f32s where row r has value r as f32.
        let mut bytes = Vec::with_capacity(3 * STYLE_DIM * 4);
        for row in 0..3 {
            for _ in 0..STYLE_DIM {
                bytes.extend_from_slice(&(row as f32).to_le_bytes());
            }
        }
        std::fs::write(&valid, &bytes).unwrap();
        let floats = read_voice_bin(&valid).unwrap();
        assert_eq!(floats.len(), 3 * STYLE_DIM);
        assert_eq!(floats[0], 0.0);
        assert_eq!(floats[STYLE_DIM], 1.0);
        assert_eq!(floats[2 * STYLE_DIM], 2.0);

        let bad = dir.join("bad.bin");
        std::fs::write(&bad, [1u8, 2, 3]).unwrap();
        assert!(read_voice_bin(&bad).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn peak_limiter_prevents_clipping() {
        let mut audio = vec![0.0, 0.5, -1.5, 1.0];
        limit_peak(&mut audio, PEAK_LIMIT);
        let peak = audio.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!((peak - PEAK_LIMIT).abs() < 1e-6);
    }

    #[test]
    fn voice_blend_parsing_normalization_and_weighted_average() {
        let single = parse_voice_blend("af_heart").unwrap();
        assert_eq!(single, vec![("af_heart".into(), 1.0)]);

        let equal = parse_voice_blend("af_heart+af_bella").unwrap();
        assert_eq!(equal.len(), 2);
        assert!((equal[0].1 - 0.5).abs() < 1e-6);
        assert!((equal[1].1 - 0.5).abs() < 1e-6);

        let weighted = parse_voice_blend("0.6*af_heart + 0.4*af_bella").unwrap();
        assert_eq!(weighted[0].0, "af_heart");
        assert!((weighted[0].1 - 0.6).abs() < 1e-6);
        assert_eq!(weighted[1].0, "af_bella");
        assert!((weighted[1].1 - 0.4).abs() < 1e-6);

        // Unnormalized weights are normalized to sum to 1.0; negative weights clamp to 0.0.
        let unnorm = parse_voice_blend("3*af_heart+1*af_bella").unwrap();
        assert!((unnorm[0].1 - 0.75).abs() < 1e-6);
        assert!((unnorm[1].1 - 0.25).abs() < 1e-6);

        let clamped = parse_voice_blend("-1*af_heart+2*af_bella").unwrap();
        assert!((clamped[0].1 - 0.0).abs() < 1e-6);
        assert!((clamped[1].1 - 1.0).abs() < 1e-6);

        // Primary voice picks highest-weight component.
        assert_eq!(primary_voice_stem("0.3*af_heart+0.7*ef_dora"), "ef_dora");

        // Invalid specs rejected cleanly.
        assert!(parse_voice_blend("").is_err());
        assert!(parse_voice_blend("af_heart+").is_err());
        assert!(parse_voice_blend("0*af_heart+0*af_bella").is_err());
        assert!(parse_voice_blend("abc*af_heart").is_err());
        assert!(parse_voice_blend("NaN*af_heart").is_err());
        assert!(parse_voice_blend("0.5*../evil").is_err());

        // Weighted style embedding averaging.
        let v1 = vec![1.0f32; STYLE_DIM];
        let v2 = vec![3.0f32; STYLE_DIM];
        let blended = blend_style_vectors(&[(&v1, 0.25), (&v2, 0.75)]);
        assert_eq!(blended.len(), STYLE_DIM);
        assert!(blended.iter().all(|&x| (x - 2.5).abs() < 1e-6));
    }

    /// End-to-end Kokoro-82M synthesis test gated on `ENIF_ORT_LIB` and `ENIF_KOKORO_TEST_DIR`.
    /// Synthesizes real English speech with `af_heart` and `am_michael`, verifying sample rate,
    /// duration, RMS, finiteness, zero clipping, and saving WAVs when requested.
    #[test]
    fn synthesizes_real_kokoro_speech() {
        let Ok(dir) = std::env::var("ENIF_KOKORO_TEST_DIR") else {
            eprintln!("ENIF_KOKORO_TEST_DIR not set; skipped");
            return;
        };
        let Ok(ort_lib) = std::env::var("ENIF_ORT_LIB") else {
            eprintln!("ENIF_ORT_LIB not set; skipped");
            return;
        };
        let root = PathBuf::from(&dir);
        let model = [
            "onnx/model_quantized.onnx",
            "onnx/model_q8f16.onnx",
            "onnx/model.onnx",
        ]
        .into_iter()
        .map(|rel| root.join(rel))
        .find(|p| p.is_file())
        .expect("no Kokoro ONNX model found in ENIF_KOKORO_TEST_DIR");

        let enif_core::OnnxFileKind::Speech(info) = enif_core::classify_onnx_file(&model) else {
            panic!(
                "Kokoro model at {} not classified as Speech",
                model.display()
            );
        };
        assert_eq!(info.family, OnnxFamily::Kokoro);
        assert_eq!(info.sample_rate, SAMPLE_RATE);

        let shared = Shared::load(&model, &info).unwrap();
        let env = crate::init_ort(Path::new(&ort_lib)).unwrap();
        let sessions = SessionFactory::new(env, 4, crate::OnnxDevice::Cpu);
        let mut worker = Worker::load(Arc::clone(&shared), &model, &sessions).unwrap();

        let test_cases = [
            (
                "af_heart",
                "Hello! Welcome to Enif, running Kokoro eighty two million completely locally on March 3rd, 2024.",
                1.0f32,
            ),
            (
                "am_michael",
                "I read that book yesterday, and it cost $42.50. The quick brown fox jumps over the lazy dog!",
                1.0f32,
            ),
        ];

        for (voice, text, speed) in test_cases {
            let ipa = shared.phonemizer.to_kokoro_ipa(text);
            let started = std::time::Instant::now();
            let audio = worker
                .speak(
                    text,
                    &SpeakOptions {
                        voice: voice.to_string(),
                        speed,
                    },
                )
                .unwrap();
            let elapsed = started.elapsed();
            let duration_s = audio.len() as f64 / f64::from(shared.sample_rate());
            let rms = (audio.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>()
                / audio.len() as f64)
                .sqrt();
            let peak = audio.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            eprintln!(
                "Kokoro {voice}: {} samples ({duration_s:.2} s @ {} Hz) in {elapsed:?} | rms={rms:.4} peak={peak:.4} | ipa={ipa}",
                audio.len(),
                shared.sample_rate()
            );
            assert!(audio.iter().all(|v| v.is_finite()), "non-finite samples");
            assert!(
                duration_s > 1.5,
                "audio unexpectedly short: {duration_s:.2}s"
            );
            assert!(rms > 0.02 && rms < 0.5, "unexpected rms {rms:.4}");
            assert!(peak <= PEAK_LIMIT + 1e-5, "clipped peak {peak:.4}");

            let out_wav = root.join(format!("test_{voice}.wav"));
            std::fs::write(&out_wav, crate::wav::wav(&audio, shared.sample_rate())).unwrap();
            eprintln!("Wrote {}", out_wav.display());
        }
    }
}
