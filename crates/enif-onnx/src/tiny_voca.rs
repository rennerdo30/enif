//! Speech synthesis with tiny-voca models:
//! - German (`apptor-tiny-tts`, `apptor-tiny-tts-at`): German front end, speech model, optional Vocos
//!   vocoder, tail trim and peak limit.
//! - English (`n4ze3m/tiny-voca`): pure-Rust `dizione` front end, speech model, and reference peak limit.

use std::borrow::Cow;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::Path;
use std::sync::{Arc, LazyLock};

use enif_core::{OnnxFamily, OnnxSpeechModel};
use fancy_regex::Regex;
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;
use serde::Deserialize;

use crate::english::Phonemizer as EnglishPhonemizer;
use crate::german::g2p::{G2p, G2pShared};
use crate::german::phonemize as phonemize_german;
use crate::german::tokens::Tokens;
use crate::{EngineError, SessionFactory};

/// FFT size of the Vocos model's fixed STFT kernels.
const VOCOS_FFT: usize = 1024;
/// Silence between sentences for German tiny-voca, in seconds (the reference's `gap`).
const SENTENCE_GAP_SECONDS: f32 = 0.12;
/// Peak level German tiny-voca audio is limited to.
const PEAK_LIMIT: f32 = 0.95;
/// Peak level English tiny-voca audio is limited to (matches `tiny_voca.infer.PEAK`).
const ENGLISH_PEAK_LIMIT: f32 = 0.99;
/// Safety margin below `max_tokens` when chunking English sentences (matches `tiny_voca.infer`).
const ENGLISH_TOKEN_MARGIN: usize = 12;
/// Tail trim: keep up to the last 10 ms frame within this many dB of the loudest frame ...
const TAIL_FLOOR_DB: f64 = -30.0;
/// ... then fade out over this many milliseconds.
const TAIL_FADE_MS: f64 = 40.0;
/// Frames per second of the tail trim's energy analysis (10 ms frames).
const TAIL_FRAMES_PER_SECOND: usize = 100;
/// Token limit when the model description does not give one.
const DEFAULT_MAX_TOKENS: usize = 512;
/// From this accent strength on, the Austrian word readings are used.
const AUSTRIAN_READINGS_FROM: f32 = 0.5;
/// Accent strength range the Austrian model was trained for (0 = standard German, 1 = Austrian).
pub const ACCENT_RANGE: (f32, f32) = (0.0, 1.6);
/// Speaking rate range accepted from requests (1 = the model's natural rate).
pub const SPEED_RANGE: (f32, f32) = (0.5, 2.0);

/// The German speech model's description (`apptor-tiny-tts-de.json`).
#[derive(Debug, Deserialize)]
struct GermanSpeechMeta {
    sample_rate: u32,
    voices: Vec<String>,
    symbols: Vec<String>,
    #[serde(default)]
    max_tokens: Option<usize>,
}

/// The English speech model's description (`config.json`).
#[derive(Debug, Deserialize)]
struct EnglishConfig {
    #[serde(default)]
    sample_rate: Option<u32>,
    voices: Vec<String>,
    vocab: HashMap<String, i64>,
    #[serde(default)]
    model: EnglishModelConfig,
}

#[derive(Debug, Default, Deserialize)]
struct EnglishModelConfig {
    #[serde(default)]
    sample_rate: Option<u32>,
    #[serde(default)]
    max_tokens: Option<usize>,
}

/// Settings of one request.
#[derive(Debug, Clone, Copy)]
pub struct SpeakOptions {
    /// Index into the model's `voices`.
    pub voice: i64,
    pub speed: f32,
    /// Accent strength, used by models with an `accent` input.
    pub accent: f32,
}

enum SharedFrontend {
    German(Arc<G2pShared>),
    English(Arc<EnglishPhonemizer>),
}

/// What every worker shares: the model description and the front end / cache.
pub struct Shared {
    family: OnnxFamily,
    sample_rate: u32,
    voices: Vec<String>,
    symbol_ids: HashMap<String, i64>,
    frontend: SharedFrontend,
    max_tokens: usize,
}

impl Shared {
    pub fn load(model: &Path, info: &OnnxSpeechModel) -> Result<Arc<Self>, EngineError> {
        match info.family {
            OnnxFamily::TinyVocaGerman => {
                let json = info
                    .config_path
                    .clone()
                    .unwrap_or_else(|| model.with_extension("json"));
                let meta: GermanSpeechMeta =
                    serde_json::from_slice(&std::fs::read(&json).map_err(|e| {
                        EngineError::Model(format!("reading {}: {e}", json.display()))
                    })?)
                    .map_err(|e| EngineError::Model(format!("{}: {e}", json.display())))?;
                let g2p_path = info.g2p_path.as_deref().ok_or_else(|| {
                    EngineError::Model("German tiny-voca model is missing g2p_path".into())
                })?;
                let symbol_ids = meta
                    .symbols
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| Some((s.clone(), i64::try_from(i).ok()?)))
                    .collect();
                let max_tokens = meta.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
                Ok(Arc::new(Self {
                    family: OnnxFamily::TinyVocaGerman,
                    sample_rate: meta.sample_rate,
                    voices: meta.voices,
                    symbol_ids,
                    frontend: SharedFrontend::German(G2pShared::load(g2p_path)?),
                    max_tokens,
                }))
            }
            OnnxFamily::TinyVocaEnglish => {
                let config_path = info.config_path.clone().ok_or_else(|| {
                    EngineError::Model("English tiny-voca is missing config.json".into())
                })?;
                let phonemizer_dir = info.phonemizer_dir.as_deref().ok_or_else(|| {
                    EngineError::Model("English tiny-voca is missing phonemizer directory".into())
                })?;
                let cfg: EnglishConfig =
                    serde_json::from_slice(&std::fs::read(&config_path).map_err(|e| {
                        EngineError::Model(format!("reading {}: {e}", config_path.display()))
                    })?)
                    .map_err(|e| EngineError::Model(format!("{}: {e}", config_path.display())))?;
                let sample_rate = cfg
                    .sample_rate
                    .or(cfg.model.sample_rate)
                    .unwrap_or(info.sample_rate);
                let max_tokens = cfg.model.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
                let phonemizer = Arc::new(EnglishPhonemizer::load(phonemizer_dir)?);
                Ok(Arc::new(Self {
                    family: OnnxFamily::TinyVocaEnglish,
                    sample_rate,
                    voices: cfg.voices,
                    symbol_ids: cfg.vocab,
                    frontend: SharedFrontend::English(phonemizer),
                    max_tokens,
                }))
            }
            other => Err(EngineError::Model(format!(
                "{} is not a tiny-voca model",
                other.label()
            ))),
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Index of a voice in the model's voice list.
    pub fn voice_index(&self, name: &str) -> Option<i64> {
        self.voices
            .iter()
            .position(|v| v == name)
            .and_then(|i| i64::try_from(i).ok())
    }
}

/// One worker: its own ONNX sessions (ONNX Runtime sessions are not run concurrently).
pub struct Worker {
    shared: Arc<Shared>,
    g2p: Option<G2p>,
    tts: Session,
    tts_inputs: Vec<String>,
    vocos: Option<(Session, VocosKernels)>,
}

/// The fixed STFT / inverse STFT kernels the Vocos ONNX model takes as inputs (periodic Hann window).
pub struct VocosKernels {
    real: Tensor<f32>,
    imag: Tensor<f32>,
    synth: Tensor<f32>,
}

impl VocosKernels {
    fn new() -> Result<Self, EngineError> {
        let n = VOCOS_FFT;
        let bins = n / 2 + 1;
        let window: Vec<f64> = (0..n)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos())
            .collect();
        let mut real = vec![0f32; bins * n];
        let mut imag = vec![0f32; bins * n];
        let mut synth = vec![0f32; 2 * bins * n];
        for k in 0..bins {
            let scale = if k == 0 || k == n / 2 { 1.0 } else { 2.0 } / n as f64;
            for (i, w) in window.iter().enumerate() {
                // (k * i) mod n keeps the angle exact for large k * i
                let angle = 2.0 * PI * ((k * i) % n) as f64 / n as f64;
                let (sin, cos) = angle.sin_cos();
                real[k * n + i] = (w * cos) as f32;
                imag[k * n + i] = (-w * sin) as f32;
                synth[k * n + i] = (scale * cos * w) as f32;
                synth[(bins + k) * n + i] = (-scale * sin * w) as f32;
            }
        }
        let shape = |rows: usize| [rows as i64, 1, n as i64];
        Ok(Self {
            real: Tensor::from_array((shape(bins), real))?,
            imag: Tensor::from_array((shape(bins), imag))?,
            synth: Tensor::from_array((shape(2 * bins), synth))?,
        })
    }
}

impl Worker {
    pub fn load(
        shared: Arc<Shared>,
        model: &Path,
        info: &OnnxSpeechModel,
        sessions: &SessionFactory,
        use_vocoder: bool,
    ) -> Result<Self, EngineError> {
        let tts = sessions.open(model)?;
        let tts_inputs = tts.inputs().iter().map(|i| i.name().to_string()).collect();
        let g2p = match &shared.frontend {
            SharedFrontend::German(g2p_shared) => {
                let g2p_path = info.g2p_path.as_deref().ok_or_else(|| {
                    EngineError::Model("German tiny-voca model is missing g2p_path".into())
                })?;
                Some(G2p::new(
                    Arc::clone(g2p_shared),
                    sessions.open_single_thread(g2p_path)?,
                ))
            }
            SharedFrontend::English(_) => None,
        };
        let vocos = match (&info.vocoder_path, use_vocoder) {
            (Some(path), true) => Some((sessions.open(path)?, VocosKernels::new()?)),
            _ => None,
        };
        Ok(Self {
            shared,
            g2p,
            tts,
            tts_inputs,
            vocos,
        })
    }

    fn has_input(&self, name: &str) -> bool {
        self.tts_inputs.iter().any(|i| i == name)
    }

    /// `text` as mono float audio at the model's sample rate.
    pub fn speak(&mut self, text: &str, options: SpeakOptions) -> Result<Vec<f32>, EngineError> {
        match self.shared.family {
            OnnxFamily::TinyVocaGerman => self.speak_german(text, options),
            OnnxFamily::TinyVocaEnglish => self.speak_english(text, options),
            other => Err(EngineError::Model(format!(
                "{} is not handled by tiny-voca",
                other.label()
            ))),
        }
    }

    fn speak_german(&mut self, text: &str, options: SpeakOptions) -> Result<Vec<f32>, EngineError> {
        let has_accent = self.has_input("accent");
        let austrian = has_accent && options.accent >= AUSTRIAN_READINGS_FROM;
        let mut pieces = Vec::new();
        for sentence in split_sentences(text) {
            self.german_pieces(&sentence, austrian, &mut pieces)?;
        }
        if pieces.is_empty() {
            return Err(EngineError::BadRequest(
                "the text has nothing to pronounce".into(),
            ));
        }
        let rate = self.shared.sample_rate() as usize;
        let gap = (SENTENCE_GAP_SECONDS * rate as f32) as usize;
        let mut out = Vec::new();
        for tokens in pieces {
            let mut audio = self.synthesize(&tokens, options, has_accent)?;
            audio = trim_tail(audio, rate);
            limit_peak(&mut audio, PEAK_LIMIT);
            if !out.is_empty() {
                out.extend(std::iter::repeat_n(0f32, gap));
            }
            out.extend(audio);
        }
        Ok(out)
    }

    fn speak_english(
        &mut self,
        text: &str,
        options: SpeakOptions,
    ) -> Result<Vec<f32>, EngineError> {
        let mut pieces = Vec::new();
        let finished = crate::english::finished(text);
        for sentence in crate::english::sentences(&finished) {
            self.english_pieces(&sentence, &mut pieces);
        }
        if pieces.is_empty() {
            return Err(EngineError::BadRequest(
                "the text has nothing to pronounce".into(),
            ));
        }
        let mut out = Vec::new();
        for tokens in pieces {
            let audio = self.synthesize(&tokens, options, false)?;
            out.extend(audio);
        }
        limit_peak(&mut out, ENGLISH_PEAK_LIMIT);
        Ok(out)
    }

    fn english_pieces(&self, sentence: &str, out: &mut Vec<Tokens>) {
        let SharedFrontend::English(phonemizer) = &self.shared.frontend else {
            return;
        };
        let Some(tokens) = crate::english::phonemize(phonemizer, &self.shared.symbol_ids, sentence)
        else {
            return;
        };
        let limit = self.shared.max_tokens.saturating_sub(ENGLISH_TOKEN_MARGIN);
        if tokens.len() <= limit {
            out.push(tokens);
            return;
        }
        let parts = crate::english::shorter(sentence);
        if parts.is_empty() {
            let mut tokens = tokens;
            truncate_tokens(&mut tokens, self.shared.max_tokens);
            out.push(tokens);
            return;
        }
        for part in parts {
            self.english_pieces(&part, out);
        }
    }

    /// Tokens of a German sentence, split at clauses (then in halves) until each piece fits the model.
    fn german_pieces(
        &mut self,
        sentence: &str,
        austrian: bool,
        out: &mut Vec<Tokens>,
    ) -> Result<(), EngineError> {
        static CLAUSE: LazyLock<Regex> = LazyLock::new(|| crate::german::re::re(r"(?<=[,;:—])\s+"));
        let g2p = self
            .g2p
            .as_mut()
            .ok_or_else(|| EngineError::Model("German G2P session not loaded".into()))?;
        let Some(tokens) = phonemize_german(g2p, &self.shared.symbol_ids, sentence, austrian)?
        else {
            return Ok(());
        };
        if tokens.len() <= self.shared.max_tokens {
            out.push(tokens);
            return Ok(());
        }
        let mut parts = crate::split_keep(&CLAUSE, sentence);
        if parts.len() == 1 {
            let words: Vec<&str> = sentence.split_whitespace().collect();
            if words.len() < 2 {
                // one enormous word: keep what fits
                let mut tokens = tokens;
                truncate_tokens(&mut tokens, self.shared.max_tokens);
                out.push(tokens);
                return Ok(());
            }
            let half = words.len() / 2;
            parts = vec![words[..half].join(" "), words[half..].join(" ")];
        }
        for part in parts {
            self.german_pieces(&part, austrian, out)?;
        }
        Ok(())
    }

    fn synthesize(
        &mut self,
        tokens: &Tokens,
        options: SpeakOptions,
        has_accent: bool,
    ) -> Result<Vec<f32>, EngineError> {
        let n = i64::try_from(tokens.len()).unwrap_or(i64::MAX);
        let scalar = |v: f32| Tensor::from_array(([1_i64], vec![v]));
        let mut feeds: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = vec![
            (
                "tokens".into(),
                Tensor::from_array(([1, n], tokens.ids.clone()))?.into(),
            ),
            (
                "stress".into(),
                Tensor::from_array(([1, n], tokens.stress.clone()))?.into(),
            ),
            (
                "voice".into(),
                Tensor::from_array(([1_i64], vec![options.voice]))?.into(),
            ),
            ("speed".into(), scalar(options.speed)?.into()),
        ];
        if self.has_input("pitch_shift") {
            feeds.push(("pitch_shift".into(), scalar(0.0)?.into()));
        }
        if self.has_input("pitch_range") {
            feeds.push(("pitch_range".into(), scalar(1.0)?.into()));
        }
        if has_accent {
            feeds.push(("accent".into(), scalar(options.accent)?.into()));
        }
        let audio: Vec<f32> = {
            let outputs = self.tts.run(feeds)?;
            let (_, data) = outputs["audio"].try_extract_tensor::<f32>()?;
            data.to_vec()
        };
        let Some((vocos, kernels)) = self.vocos.as_mut() else {
            return Ok(audio);
        };
        let len = audio.len();
        let input = Tensor::from_array(([1_i64, len as i64], audio))?;
        let outputs = vocos.run(ort::inputs![
            "audio" => input,
            "a_real" => &kernels.real,
            "a_imag" => &kernels.imag,
            "synth" => &kernels.synth,
        ])?;
        let (_, data) = outputs[0].try_extract_tensor::<f32>()?;
        Ok(data[..data.len().min(len)].to_vec())
    }
}

fn limit_peak(audio: &mut [f32], limit: f32) {
    let peak = audio.iter().fold(0f32, |m, v| m.max(v.abs()));
    if peak > limit {
        let gain = limit / peak;
        audio.iter_mut().for_each(|v| *v *= gain);
    }
}

fn truncate_tokens(tokens: &mut Tokens, max: usize) {
    if tokens.len() <= max || max < 2 {
        return;
    }
    // keep <bos>, the first phones, and the final <eos>
    let eos = (tokens.symbols.pop(), tokens.ids.pop(), tokens.stress.pop());
    tokens.symbols.truncate(max - 1);
    tokens.ids.truncate(max - 1);
    tokens.stress.truncate(max - 1);
    if let (Some(s), Some(i), Some(st)) = eos {
        tokens.symbols.push(s);
        tokens.ids.push(i);
        tokens.stress.push(st);
    }
}

/// Sentences of `text` (split after `.`, `!`, `?` and `…`).
fn split_sentences(text: &str) -> Vec<String> {
    static SENTENCE_END: LazyLock<Regex> =
        LazyLock::new(|| crate::german::re::re(r"(?<=[.!?…])\s+"));
    crate::split_keep(&SENTENCE_END, text.trim())
}

/// Cuts the breathy noise after the last sound: keeps up to the last 10 ms frame within 30 dB of the
/// loudest one, then fades out over 40 ms.
fn trim_tail(mut audio: Vec<f32>, rate: usize) -> Vec<f32> {
    let hop = rate / TAIL_FRAMES_PER_SECOND;
    if hop == 0 {
        return audio;
    }
    let frames = audio.len() / hop;
    if frames == 0 {
        return audio;
    }
    let energy: Vec<f64> = audio[..frames * hop]
        .chunks_exact(hop)
        .map(|f| f.iter().map(|v| f64::from(*v) * f64::from(*v)).sum())
        .collect();
    let max = energy.iter().copied().fold(0f64, f64::max);
    if max <= 0.0 {
        return audio;
    }
    let floor = max * 10f64.powf(TAIL_FLOOR_DB / 10.0);
    let last = energy.iter().rposition(|e| *e >= floor).unwrap_or(0);
    let fade = (TAIL_FADE_MS * rate as f64 / 1000.0) as usize;
    let end = (last + 1) * hop + fade;
    if end >= audio.len() {
        return audio;
    }
    audio.truncate(end);
    let start = end - fade;
    for (i, v) in audio[start..].iter_mut().enumerate() {
        *v *= (0.5 + 0.5 * (PI * (i + 1) as f64 / fade as f64).cos()) as f32;
    }
    audio
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trims_the_noisy_tail_and_fades_out() {
        let rate = 24_000;
        let mut audio = vec![0.5f32; rate / 2];
        audio.extend(vec![0.001f32; rate / 2]);
        let trimmed = trim_tail(audio, rate);
        let fade = (TAIL_FADE_MS * rate as f64 / 1000.0) as usize;
        assert_eq!(trimmed.len(), rate / 2 + fade);
        assert!(trimmed.last().unwrap().abs() < 1e-6, "ends faded out");
    }

    /// Needs the model files (`ENIF_ONNX_TEST_MODELS`) and ONNX Runtime dylib (`ENIF_ORT_LIB`):
    /// the reference writes 124,224 samples for this text with voice F2 and the vocoder.
    /// `ENIF_ONNX_TEST_OUT` keeps the WAV for listening.
    #[test]
    fn speaks_like_the_reference() {
        let Ok(dir) = std::env::var("ENIF_ONNX_TEST_MODELS") else {
            eprintln!("ENIF_ONNX_TEST_MODELS not set; skipped");
            return;
        };
        let Ok(ort_lib) = std::env::var("ENIF_ORT_LIB") else {
            eprintln!("ENIF_ORT_LIB not set; skipped");
            return;
        };
        let model = std::path::PathBuf::from(dir).join("apptor-tiny-tts-de.onnx");
        let enif_core::OnnxFileKind::Speech(info) = enif_core::classify_onnx_file(&model) else {
            panic!("model files incomplete");
        };
        let shared = Shared::load(&model, &info).unwrap();
        let env = crate::init_ort(Path::new(&ort_lib)).unwrap();
        let sessions = SessionFactory::new(env, 4, crate::OnnxDevice::Cpu);
        let mut worker = Worker::load(Arc::clone(&shared), &model, &info, &sessions, true).unwrap();
        let options = SpeakOptions {
            voice: shared.voice_index("F2").unwrap(),
            speed: 1.0,
            accent: 0.0,
        };
        let text = "Am 3. Mai um 18:30 Uhr kostet das Ticket 12,50 Euro.";
        let started = std::time::Instant::now();
        let audio = worker.speak(text, options).unwrap();
        let elapsed = started.elapsed();
        eprintln!(
            "{} samples ({:.2} s audio) in {elapsed:?}",
            audio.len(),
            audio.len() as f64 / 24_000.0
        );
        let rms =
            (audio.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / audio.len() as f64).sqrt();
        eprintln!("rms {rms:.4} (reference 0.1449)");
        assert_eq!(audio.len(), 124_224);
        assert!((rms - 0.1449).abs() < 0.02, "rms {rms}");
        if let Ok(out) = std::env::var("ENIF_ONNX_TEST_OUT") {
            std::fs::write(out, crate::wav::wav(&audio, shared.sample_rate())).unwrap();
        }
    }

    #[test]
    fn speaks_english_like_the_reference() {
        let Ok(dir) = std::env::var("ENIF_ONNX_TEST_MODELS_EN") else {
            eprintln!("ENIF_ONNX_TEST_MODELS_EN not set; skipped");
            return;
        };
        let Ok(ort_lib) = std::env::var("ENIF_ORT_LIB") else {
            eprintln!("ENIF_ORT_LIB not set; skipped");
            return;
        };
        let model = std::path::PathBuf::from(dir)
            .join("onnx")
            .join("model.onnx");
        let enif_core::OnnxFileKind::Speech(info) = enif_core::classify_onnx_file(&model) else {
            panic!("English tiny-voca model files incomplete");
        };
        assert_eq!(info.family, OnnxFamily::TinyVocaEnglish);
        assert_eq!(info.languages(), ["en"]);
        assert_eq!(info.voices, ["F2", "M2"]);
        let shared = Shared::load(&model, &info).unwrap();
        let env = crate::init_ort(Path::new(&ort_lib)).unwrap();
        let sessions = SessionFactory::new(env, 4, crate::OnnxDevice::Cpu);
        let mut worker =
            Worker::load(Arc::clone(&shared), &model, &info, &sessions, false).unwrap();
        let options = SpeakOptions {
            voice: shared.voice_index("F2").unwrap(),
            speed: 1.0,
            accent: 0.0,
        };
        let text = "Hello! Did you really pay $42.50 for that on March 3rd, 2024?";
        let started = std::time::Instant::now();
        let audio = worker.speak(text, options).unwrap();
        let elapsed = started.elapsed();
        let duration_s = audio.len() as f64 / f64::from(shared.sample_rate());
        let rms =
            (audio.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / audio.len() as f64).sqrt();
        eprintln!(
            "EN F2: {} samples ({duration_s:.2} s audio) in {elapsed:?}, rms={rms:.4} (reference 0.1397)",
            audio.len()
        );
        assert!(audio.iter().all(|v| v.is_finite()));
        assert_eq!(audio.len(), 140_544);
        assert!((rms - 0.1397).abs() < 0.02, "rms {rms}");
        if let Ok(out) = std::env::var("ENIF_ONNX_TEST_OUT_EN") {
            std::fs::write(out, crate::wav::wav(&audio, shared.sample_rate())).unwrap();
        }

        // Verify M2 voice and speed control on a homograph sentence.
        let m2_audio = worker
            .speak(
                "I read that book yesterday, and I will read another one tomorrow.",
                SpeakOptions {
                    voice: shared.voice_index("M2").unwrap(),
                    speed: 1.15,
                    accent: 0.0,
                },
            )
            .unwrap();
        assert!(m2_audio.iter().all(|v| v.is_finite()));
        assert!(
            m2_audio.len() > 24_000,
            "M2 audio too short: {}",
            m2_audio.len()
        );
    }

    #[test]
    fn splits_sentences_after_their_punctuation() {
        assert_eq!(
            split_sentences("Hallo! Wie geht's? Gut…  Danke."),
            ["Hallo!", "Wie geht's?", "Gut…", "Danke."]
        );
    }
}
