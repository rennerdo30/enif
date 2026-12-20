//! NVIDIA Parakeet-TDT (0.6B v2/v3) ONNX Speech-to-Text engine.
//!
//! Pipeline:
//! 1. Decode WAV (16/24/32-bit PCM or 32-bit IEEE float, mono or multi-channel) or raw 16 kHz
//!    PCM16 and resample to 16 kHz mono `f32`.
//! 2. Split long recordings at low-energy silence boundaries (up to 240 s per chunk) so peak
//!    RAM/VRAM stays bounded.
//! 3. Run the NeMo feature preprocessor (`nemo128.onnx`), FastConformer encoder
//!    (`encoder-model*.onnx`), and TDT decoder/joint network (`decoder_joint-model*.onnx`) with
//!    greedy duration-aware decoding.
//! 4. Detokenize SentencePiece pieces (`▁` U+2581 → space) and format OpenAI-compatible outputs
//!    (`json`, `text`, `verbose_json`, `srt`, `vtt`).

use std::f64::consts::PI;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use enif_core::{OnnxFamily, OnnxSpeechModel};
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{EngineError, SessionFactory};

/// Expected input sample rate of NeMo Parakeet models.
pub const SAMPLE_RATE: u32 = 16_000;
/// Hop size of `nemo128.onnx` log-mel frames in seconds (10 ms = 160 samples at 16 kHz).
const MEL_HOP_SECS: f64 = 0.01;
/// Default maximum audio length per encoder pass (240 seconds at 16 kHz).
const MAX_CHUNK_SAMPLES: usize = 240 * SAMPLE_RATE as usize;
/// Minimum samples required by the 512-point STFT inside `nemo128.onnx`.
const MIN_STFT_SAMPLES: usize = 512;
/// Window before the chunk ceiling searched for a low-energy silence split point (15 s).
const SILENCE_SEARCH_SAMPLES: usize = 15 * SAMPLE_RATE as usize;
/// Analysis window for silence detection (50 ms at 16 kHz).
const SILENCE_WINDOW_SAMPLES: usize = (SAMPLE_RATE as usize) / 20;
/// Cap on non-blank tokens emitted at a single encoder frame with duration 0 (prevents loops).
const MAX_SYMBOLS_PER_FRAME: usize = 10;
/// Pause threshold (in seconds) that starts a new transcript segment.
const SEGMENT_PAUSE_SECS: f64 = 1.0;
/// Soft cap on a single subtitle/verbose segment duration (in seconds).
const SEGMENT_MAX_SECS: f64 = 15.0;
/// Standard TDT duration head bins (`[0, 1, 2, 3, 4]` frames).
const DEFAULT_TDT_DURATIONS: [usize; 5] = [0, 1, 2, 3, 4];

// WAV format constants.
const WAV_HEADER_MIN: usize = 12;
const CHUNK_HEADER: usize = 8;
const FMT_MIN: usize = 16;
const FORMAT_PCM: u16 = 1;
const FORMAT_FLOAT: u16 = 3;
const FORMAT_EXTENSIBLE: u16 = 0xFFFE;
const STREAMED_SIZE: u32 = u32::MAX;
const I16_SCALE: f32 = 32_768.0;
const I24_SCALE: f32 = 8_388_608.0;
const I32_SCALE: f32 = 2_147_483_648.0;

// Sinc resampler constants.
const KERNEL_HALF_WIDTH: usize = 16;
const CUTOFF_SHARE: f64 = 0.92;

/// Parsed `config.json` shipped with `istupakov/parakeet-tdt-0.6b-v{2,3}-onnx`.
#[derive(Debug, Clone, Deserialize)]
struct ParakeetConfig {
    #[serde(default = "default_max_audio_samples")]
    max_audio_samples: usize,
    #[serde(default = "default_subsampling_factor")]
    subsampling_factor: usize,
    #[serde(default = "default_decoder_layers")]
    decoder_layers: usize,
    #[serde(default = "default_decoder_hidden_size")]
    decoder_hidden_size: usize,
}

fn default_max_audio_samples() -> usize {
    6_399_999
}

fn default_subsampling_factor() -> usize {
    8
}

fn default_decoder_layers() -> usize {
    2
}

fn default_decoder_hidden_size() -> usize {
    640
}

/// Output format requested via OpenAI `/v1/audio/transcriptions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResponseFormat {
    #[default]
    Json,
    Text,
    VerboseJson,
    Srt,
    Vtt,
}

impl ResponseFormat {
    pub fn parse(value: Option<&str>) -> Result<Self, EngineError> {
        let Some(raw) = value.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self::Json);
        };
        match raw.to_ascii_lowercase().as_str() {
            "json" => Ok(Self::Json),
            "text" => Ok(Self::Text),
            "verbose_json" => Ok(Self::VerboseJson),
            "srt" => Ok(Self::Srt),
            "vtt" => Ok(Self::Vtt),
            other => Err(EngineError::BadRequest(format!(
                "unsupported response_format '{other}' (expected json, text, verbose_json, srt, or vtt)"
            ))),
        }
    }

    pub fn content_type(self) -> &'static str {
        match self {
            Self::Json | Self::VerboseJson => "application/json",
            Self::Text | Self::Srt => "text/plain; charset=utf-8",
            Self::Vtt => "text/vtt; charset=utf-8",
        }
    }
}

/// A single timed segment in a transcription result.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Segment {
    pub id: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub tokens: Vec<usize>,
}

/// Complete transcription result returned by [`ParakeetWorker::transcribe`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TranscriptionResult {
    pub text: String,
    pub duration: f64,
    pub language: String,
    pub segments: Vec<Segment>,
}

impl TranscriptionResult {
    /// Formats this transcription in the requested OpenAI response format.
    pub fn format(&self, fmt: ResponseFormat, task: &str) -> Vec<u8> {
        match fmt {
            ResponseFormat::Json => json!({ "text": self.text }).to_string().into_bytes(),
            ResponseFormat::Text => self.text.as_bytes().to_vec(),
            ResponseFormat::VerboseJson => {
                let segments: Vec<Value> = self
                    .segments
                    .iter()
                    .map(|s| {
                        json!({
                            "id": s.id,
                            "seek": 0,
                            "start": round_millis(s.start),
                            "end": round_millis(s.end),
                            "text": s.text,
                            "tokens": s.tokens,
                        })
                    })
                    .collect();
                json!({
                    "task": task,
                    "language": self.language,
                    "duration": round_millis(self.duration),
                    "text": self.text,
                    "segments": segments,
                })
                .to_string()
                .into_bytes()
            }
            ResponseFormat::Srt => format_srt(&self.segments).into_bytes(),
            ResponseFormat::Vtt => format_vtt(&self.segments).into_bytes(),
        }
    }
}

fn round_millis(secs: f64) -> f64 {
    (secs * 1000.0).round() / 1000.0
}

/// Shared read-only model assets (vocabulary, config, companion paths).
pub struct ParakeetShared {
    config: ParakeetConfig,
    tokens: Vec<String>,
    blank_id: usize,
    frame_stride_secs: f64,
    chunk_samples: usize,
    default_language: String,
    encoder_path: PathBuf,
    decoder_path: PathBuf,
    preprocessor_path: PathBuf,
}

impl ParakeetShared {
    pub fn load(encoder_path: &Path, info: &OnnxSpeechModel) -> Result<Arc<Self>, EngineError> {
        if info.family != OnnxFamily::ParakeetTdt {
            return Err(EngineError::Model(format!(
                "{} is not a Parakeet TDT model",
                info.family.label()
            )));
        }
        let config_path = info.config_path.as_deref().ok_or_else(|| {
            EngineError::Model("Parakeet TDT model is missing config.json".into())
        })?;
        let decoder_path = info.decoder_path.clone().ok_or_else(|| {
            EngineError::Model("Parakeet TDT model is missing decoder_joint-model*.onnx".into())
        })?;
        let preprocessor_path = info.preprocessor_path.clone().ok_or_else(|| {
            EngineError::Model("Parakeet TDT model is missing nemo128.onnx".into())
        })?;
        let vocab_path = info
            .vocab_path
            .as_deref()
            .ok_or_else(|| EngineError::Model("Parakeet TDT model is missing vocab.txt".into()))?;

        let config: ParakeetConfig =
            serde_json::from_slice(&std::fs::read(config_path).map_err(|e| {
                EngineError::Model(format!("reading {}: {e}", config_path.display()))
            })?)
            .map_err(|e| EngineError::Model(format!("parsing {}: {e}", config_path.display())))?;

        let vocab_text = std::fs::read_to_string(vocab_path)
            .map_err(|e| EngineError::Model(format!("reading {}: {e}", vocab_path.display())))?;
        let (tokens, blank_id) = parse_vocab(&vocab_text)?;

        let frame_stride_secs = MEL_HOP_SECS * (config.subsampling_factor.max(1) as f64);
        let chunk_samples =
            MAX_CHUNK_SAMPLES.min(config.max_audio_samples.max(SAMPLE_RATE as usize));
        let default_language = if info.multilingual == Some(false) {
            "en".to_string()
        } else {
            "auto".to_string()
        };

        Ok(Arc::new(Self {
            config,
            tokens,
            blank_id,
            frame_stride_secs,
            chunk_samples,
            default_language,
            encoder_path: encoder_path.to_path_buf(),
            decoder_path,
            preprocessor_path,
        }))
    }

    pub fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn blank_id(&self) -> usize {
        self.blank_id
    }

    pub fn frame_stride_secs(&self) -> f64 {
        self.frame_stride_secs
    }
}

/// One worker holding its own ONNX Runtime sessions for preprocessor, encoder, and decoder/joint.
pub struct ParakeetWorker {
    shared: Arc<ParakeetShared>,
    preprocessor: Session,
    encoder: Session,
    decoder_joint: Session,
}

impl ParakeetWorker {
    pub fn load(
        shared: Arc<ParakeetShared>,
        sessions: &SessionFactory,
    ) -> Result<Self, EngineError> {
        let preprocessor = sessions.open(&shared.preprocessor_path)?;
        let encoder = sessions.open(&shared.encoder_path)?;
        let decoder_joint = sessions.open(&shared.decoder_path)?;
        Ok(Self {
            shared,
            preprocessor,
            encoder,
            decoder_joint,
        })
    }

    /// Transcribes uploaded audio bytes (WAV or raw 16 kHz mono PCM16 when indicated by
    /// `content_type`/`file_name`).
    pub fn transcribe_bytes(
        &mut self,
        bytes: &[u8],
        content_type: Option<&str>,
        file_name: Option<&str>,
        language: Option<&str>,
    ) -> Result<TranscriptionResult, EngineError> {
        let samples = decode_audio_to_16k(bytes, content_type, file_name)?;
        self.transcribe_samples(&samples, language)
    }

    /// Transcribes 16 kHz mono `f32` samples (in `-1.0..=1.0`).
    pub fn transcribe_samples(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
    ) -> Result<TranscriptionResult, EngineError> {
        let duration = samples.len() as f64 / f64::from(SAMPLE_RATE);
        let lang = language
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| self.shared.default_language.clone());

        if samples.is_empty() {
            return Ok(TranscriptionResult {
                text: String::new(),
                duration: 0.0,
                language: lang,
                segments: Vec::new(),
            });
        }

        let chunks = split_audio_chunks(samples, self.shared.chunk_samples);
        let mut all_emitted: Vec<TimedToken> = Vec::new();
        for (start_sample, chunk) in chunks {
            let offset_secs = start_sample as f64 / f64::from(SAMPLE_RATE);
            let emitted = self.transcribe_chunk(chunk, offset_secs)?;
            all_emitted.extend(emitted);
        }

        let text = detokenize(&self.shared.tokens, all_emitted.iter().map(|t| t.token_id));
        let segments = build_segments(&self.shared.tokens, &all_emitted, duration);

        Ok(TranscriptionResult {
            text,
            duration,
            language: lang,
            segments,
        })
    }

    fn transcribe_chunk(
        &mut self,
        samples: &[f32],
        offset_secs: f64,
    ) -> Result<Vec<TimedToken>, EngineError> {
        if samples.is_empty() {
            return Ok(Vec::new());
        }
        let mut padded = samples.to_vec();
        if padded.len() < MIN_STFT_SAMPLES {
            padded.resize(MIN_STFT_SAMPLES, 0.0);
        }
        let n = padded.len();
        let waveforms = Tensor::from_array(([1_i64, n as i64], padded))?;
        let waveforms_lens = Tensor::from_array(([1_i64], vec![n as i64]))?;

        let (features_shape, features_data, features_len) = {
            let pre_out = self.preprocessor.run(ort::inputs![
                "waveforms" => waveforms,
                "waveforms_lens" => waveforms_lens,
            ])?;
            let (f_shape, f_slice) = pre_out
                .get("features")
                .ok_or_else(|| {
                    EngineError::Model("Parakeet preprocessor missing `features` output".into())
                })?
                .try_extract_tensor::<f32>()?;
            let (_, fl_slice) = pre_out
                .get("features_lens")
                .ok_or_else(|| {
                    EngineError::Model(
                        "Parakeet preprocessor missing `features_lens` output".into(),
                    )
                })?
                .try_extract_tensor::<i64>()?;
            let fl = fl_slice.first().copied().unwrap_or(0);
            (
                f_shape.iter().copied().collect::<Vec<i64>>(),
                f_slice.to_vec(),
                fl,
            )
        };
        if features_len <= 0 || features_shape.len() != 3 {
            return Ok(Vec::new());
        }

        let audio_signal = Tensor::from_array((features_shape, features_data))?;
        let length = Tensor::from_array(([1_i64], vec![features_len]))?;
        let (enc_dim, enc_total_t, enc_valid_t, enc_data) = {
            let enc_out = self.encoder.run(ort::inputs![
                "audio_signal" => audio_signal,
                "length" => length,
            ])?;
            let (e_shape, e_slice) = enc_out
                .get("outputs")
                .ok_or_else(|| {
                    EngineError::Model("Parakeet encoder missing `outputs` tensor".into())
                })?
                .try_extract_tensor::<f32>()?;
            let (_, el_slice) = enc_out
                .get("encoded_lengths")
                .ok_or_else(|| {
                    EngineError::Model("Parakeet encoder missing `encoded_lengths` tensor".into())
                })?
                .try_extract_tensor::<i64>()?;
            if e_shape.len() != 3 || e_shape[0] <= 0 {
                return Err(EngineError::Model(format!(
                    "unexpected Parakeet encoder output shape: {e_shape:?}"
                )));
            }
            let dim = usize::try_from(e_shape[1]).unwrap_or(0);
            let total_t = usize::try_from(e_shape[2]).unwrap_or(0);
            let required = dim.checked_mul(total_t).ok_or_else(|| {
                EngineError::Model("Parakeet encoder output size overflow".into())
            })?;
            if e_slice.len() < required {
                return Err(EngineError::Model(format!(
                    "Parakeet encoder output truncated: got {} elements, expected at least {required}",
                    e_slice.len()
                )));
            }
            let valid_t = usize::try_from(el_slice.first().copied().unwrap_or(0))
                .unwrap_or(0)
                .min(total_t);
            (dim, total_t, valid_t, e_slice.to_vec())
        };
        if enc_dim == 0 || enc_valid_t == 0 {
            return Ok(Vec::new());
        }

        let layers = self.shared.config.decoder_layers;
        let hidden = self.shared.config.decoder_hidden_size;
        let state_len = layers
            .checked_mul(hidden)
            .filter(|&n| n > 0 && n <= 16 * 1024 * 1024)
            .ok_or_else(|| {
                EngineError::Model(format!(
                    "invalid Parakeet decoder state dimensions: layers={layers}, hidden={hidden}"
                ))
            })?;
        let state_shape = [layers as i64, 1_i64, hidden as i64];
        let mut state_1 = vec![0.0f32; state_len];
        let mut state_2 = vec![0.0f32; state_len];
        let vocab_size = self.shared.vocab_size();
        let blank_id = self.shared.blank_id();
        let stride = self.shared.frame_stride_secs();

        let mut last_token = blank_id as i32;
        let mut t = 0usize;
        let mut emitted_on_frame = 0usize;
        let mut frame_buf = vec![0.0f32; enc_dim];
        let mut emitted = Vec::new();

        while t < enc_valid_t {
            for (d, slot) in frame_buf.iter_mut().enumerate() {
                *slot = enc_data[d * enc_total_t + t];
            }
            let enc_tensor =
                Tensor::from_array(([1_i64, enc_dim as i64, 1_i64], frame_buf.clone()))?;
            let targets = Tensor::from_array(([1_i64, 1_i64], vec![last_token]))?;
            let target_length = Tensor::from_array(([1_i64], vec![1_i32]))?;
            let in_s1 = Tensor::from_array((state_shape, state_1.clone()))?;
            let in_s2 = Tensor::from_array((state_shape, state_2.clone()))?;

            let dec_out = self.decoder_joint.run(ort::inputs![
                "encoder_outputs" => enc_tensor,
                "targets" => targets,
                "target_length" => target_length,
                "input_states_1" => in_s1,
                "input_states_2" => in_s2,
            ])?;
            let (_, logits) = dec_out
                .get("outputs")
                .ok_or_else(|| {
                    EngineError::Model("Parakeet decoder missing `outputs` tensor".into())
                })?
                .try_extract_tensor::<f32>()?;
            if logits.len() < vocab_size {
                return Err(EngineError::Model(format!(
                    "decoder output length {} is smaller than vocab size {vocab_size}",
                    logits.len()
                )));
            }
            let durations_count = logits.len() - vocab_size;
            let durations: Vec<usize> = if durations_count == DEFAULT_TDT_DURATIONS.len() {
                DEFAULT_TDT_DURATIONS.to_vec()
            } else {
                (0..durations_count).collect()
            };

            let step = tdt_decode_step(
                logits,
                vocab_size,
                blank_id,
                &durations,
                t,
                emitted_on_frame,
                MAX_SYMBOLS_PER_FRAME,
            );

            if let Some(tok) = step.emitted_token {
                let start_secs = offset_secs + (t as f64) * stride;
                let end_secs = offset_secs + ((t + step.duration_frames.max(1)) as f64) * stride;
                emitted.push(TimedToken {
                    token_id: tok,
                    start_secs,
                    end_secs,
                });
                let (_, new_s1) = dec_out
                    .get("output_states_1")
                    .ok_or_else(|| {
                        EngineError::Model("Parakeet decoder missing `output_states_1`".into())
                    })?
                    .try_extract_tensor::<f32>()?;
                let (_, new_s2) = dec_out
                    .get("output_states_2")
                    .ok_or_else(|| {
                        EngineError::Model("Parakeet decoder missing `output_states_2`".into())
                    })?
                    .try_extract_tensor::<f32>()?;
                if new_s1.len() != state_1.len() || new_s2.len() != state_2.len() {
                    return Err(EngineError::Model(format!(
                        "Parakeet decoder state size mismatch: got ({}, {}), expected ({}, {})",
                        new_s1.len(),
                        new_s2.len(),
                        state_1.len(),
                        state_2.len()
                    )));
                }
                state_1.copy_from_slice(new_s1);
                state_2.copy_from_slice(new_s2);
                last_token = tok as i32;
            }
            t = step.next_frame;
            emitted_on_frame = step.next_emitted_on_frame;
        }

        Ok(emitted)
    }
}

/// Pure result of a single TDT greedy decoder step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TdtStep {
    pub emitted_token: Option<usize>,
    pub duration_frames: usize,
    pub next_frame: usize,
    pub next_emitted_on_frame: usize,
}

/// Evaluates one TDT greedy decoding step over `logits` (`[..vocab_size]` token logits,
/// `[vocab_size..]` duration logits).
pub(crate) fn tdt_decode_step(
    logits: &[f32],
    vocab_size: usize,
    blank_id: usize,
    durations: &[usize],
    frame: usize,
    emitted_on_frame: usize,
    max_symbols_per_frame: usize,
) -> TdtStep {
    let token_id = argmax(&logits[..vocab_size]);
    let duration_frames = if !durations.is_empty() && logits.len() > vocab_size {
        let dur_idx = argmax(&logits[vocab_size..]);
        durations.get(dur_idx).copied().unwrap_or(1)
    } else {
        1
    };

    if token_id == blank_id {
        TdtStep {
            emitted_token: None,
            duration_frames,
            next_frame: frame.saturating_add(duration_frames.max(1)),
            next_emitted_on_frame: 0,
        }
    } else if duration_frames > 0 {
        TdtStep {
            emitted_token: Some(token_id),
            duration_frames,
            next_frame: frame.saturating_add(duration_frames),
            next_emitted_on_frame: 0,
        }
    } else {
        let count = emitted_on_frame + 1;
        if count >= max_symbols_per_frame {
            TdtStep {
                emitted_token: Some(token_id),
                duration_frames: 1,
                next_frame: frame.saturating_add(1),
                next_emitted_on_frame: 0,
            }
        } else {
            TdtStep {
                emitted_token: Some(token_id),
                duration_frames: 0,
                next_frame: frame,
                next_emitted_on_frame: count,
            }
        }
    }
}

fn argmax(values: &[f32]) -> usize {
    let mut best_idx = 0;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in values.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}

#[derive(Debug, Clone)]
struct TimedToken {
    token_id: usize,
    start_secs: f64,
    end_secs: f64,
}

/// Parses NeMo `vocab.txt` (`<piece> <id>` per line) and returns `(tokens, blank_id)`.
pub(crate) fn parse_vocab(text: &str) -> Result<(Vec<String>, usize), EngineError> {
    let mut entries: Vec<(usize, String)> = Vec::new();
    let mut max_id = 0usize;
    let mut blank_id = None;
    for raw_line in text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        let Some((piece, id_str)) = line.rsplit_once(' ') else {
            continue;
        };
        let Ok(id) = id_str.trim().parse::<usize>() else {
            continue;
        };
        if piece == "<blk>" {
            blank_id = Some(id);
        }
        max_id = max_id.max(id);
        entries.push((id, piece.to_string()));
    }
    if entries.is_empty() {
        return Err(EngineError::Model("vocab.txt is empty or malformed".into()));
    }
    const MAX_VOCAB_SIZE: usize = 262_144;
    if max_id >= MAX_VOCAB_SIZE {
        return Err(EngineError::Model(format!(
            "Parakeet vocab token id {max_id} exceeds maximum supported vocab size {MAX_VOCAB_SIZE}"
        )));
    }
    let mut tokens = vec![String::new(); max_id + 1];
    for (id, piece) in entries {
        tokens[id] = piece;
    }
    let blank_id = blank_id.unwrap_or(tokens.len() - 1);
    Ok((tokens, blank_id))
}

fn is_special_token(piece: &str) -> bool {
    piece.is_empty() || (piece.starts_with('<') && piece.ends_with('>'))
}

/// Detokenizes a sequence of SentencePiece token ids (`▁` U+2581 → space, special `<...>` tokens
/// dropped, leading/trailing whitespace trimmed).
pub(crate) fn detokenize(vocab: &[String], ids: impl IntoIterator<Item = usize>) -> String {
    let mut out = String::new();
    for id in ids {
        let Some(piece) = vocab.get(id) else {
            continue;
        };
        if is_special_token(piece) {
            continue;
        }
        for ch in piece.chars() {
            if ch == '\u{2581}' {
                out.push(' ');
            } else {
                out.push(ch);
            }
        }
    }
    out.trim().to_string()
}

fn ends_sentence(piece: &str) -> bool {
    let trimmed = piece.trim_end_matches(['"', '\'', ')', ']', '”', '’', '»']);
    trimmed.ends_with(['.', '!', '?', '…'])
}

fn build_segments(vocab: &[String], tokens: &[TimedToken], max_duration: f64) -> Vec<Segment> {
    let mut segments = Vec::new();
    let mut current: Vec<&TimedToken> = Vec::new();

    let flush = |segments: &mut Vec<Segment>, current: &mut Vec<&TimedToken>| {
        if current.is_empty() {
            return;
        }
        let text = detokenize(vocab, current.iter().map(|t| t.token_id));
        if !text.is_empty() {
            let start = current
                .first()
                .map_or(0.0, |t| t.start_secs)
                .min(max_duration);
            let end = current
                .last()
                .map_or(start, |t| t.end_secs)
                .min(max_duration)
                .max(start);
            let id = segments.len();
            segments.push(Segment {
                id,
                start,
                end,
                text,
                tokens: current.iter().map(|t| t.token_id).collect(),
            });
        }
        current.clear();
    };

    for tok in tokens {
        let Some(piece) = vocab.get(tok.token_id) else {
            continue;
        };
        if is_special_token(piece) {
            continue;
        }
        if let Some(prev) = current.last() {
            let gap = tok.start_secs - prev.end_secs;
            let seg_len = tok.end_secs - current[0].start_secs;
            let starts_word = piece.starts_with('\u{2581}');
            if gap >= SEGMENT_PAUSE_SECS || (seg_len >= SEGMENT_MAX_SECS && starts_word) {
                flush(&mut segments, &mut current);
            }
        }
        current.push(tok);
        if ends_sentence(piece) {
            flush(&mut segments, &mut current);
        }
    }
    flush(&mut segments, &mut current);
    segments
}

/// Formats segments as SubRip (`.srt`).
pub(crate) fn format_srt(segments: &[Segment]) -> String {
    let mut out = String::new();
    for (idx, seg) in segments.iter().enumerate() {
        let _ = writeln!(out, "{}", idx + 1);
        let _ = writeln!(
            out,
            "{} --> {}",
            format_timestamp(seg.start, ','),
            format_timestamp(seg.end, ',')
        );
        let _ = writeln!(out, "{}\n", seg.text);
    }
    out
}

/// Formats segments as WebVTT (`.vtt`).
pub(crate) fn format_vtt(segments: &[Segment]) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for seg in segments {
        let _ = writeln!(
            out,
            "{} --> {}",
            format_timestamp(seg.start, '.'),
            format_timestamp(seg.end, '.')
        );
        let _ = writeln!(out, "{}\n", seg.text);
    }
    out
}

fn format_timestamp(secs: f64, millis_sep: char) -> String {
    let total_ms = (secs.max(0.0) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_secs = total_ms / 1000;
    let s = total_secs % 60;
    let total_mins = total_secs / 60;
    let m = total_mins % 60;
    let h = total_mins / 60;
    format!("{h:02}:{m:02}:{s:02}{millis_sep}{ms:03}")
}

/// Splits long 16 kHz audio into chunks no longer than `max_chunk_samples`, preferring the
/// quietest 50 ms window near the end of each chunk so words are not cut mid-syllable.
pub(crate) fn split_audio_chunks(
    samples: &[f32],
    max_chunk_samples: usize,
) -> Vec<(usize, &[f32])> {
    let cap = max_chunk_samples.max(SAMPLE_RATE as usize);
    if samples.len() <= cap {
        return vec![(0, samples)];
    }
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < samples.len() {
        let remaining = samples.len() - start;
        if remaining <= cap {
            chunks.push((start, &samples[start..]));
            break;
        }
        let search_end = start + cap;
        let search_start = search_end
            .saturating_sub(SILENCE_SEARCH_SAMPLES)
            .max(start + cap / 2);
        let split_at = find_quietest_point(samples, search_start, search_end);
        chunks.push((start, &samples[start..split_at]));
        start = split_at;
    }
    chunks
}

fn find_quietest_point(samples: &[f32], search_start: usize, search_end: usize) -> usize {
    if search_end <= search_start + SILENCE_WINDOW_SAMPLES {
        return search_end;
    }
    let mut best_pos = search_end;
    let mut best_energy = f64::INFINITY;
    let mut pos = search_start;
    while pos + SILENCE_WINDOW_SAMPLES <= search_end {
        let energy: f64 = samples[pos..pos + SILENCE_WINDOW_SAMPLES]
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum();
        if energy < best_energy {
            best_energy = energy;
            best_pos = pos + SILENCE_WINDOW_SAMPLES / 2;
        }
        pos += SILENCE_WINDOW_SAMPLES;
    }
    best_pos
}

/// Decodes WAV (16/24/32-bit PCM or 32-bit float, mono or multi-channel), explicitly tagged raw
/// 16 kHz mono signed 16-bit PCM, or compressed audio (mp3, flac, ogg/vorbis, m4a, mp4, aac,
/// webm/mkv, alac) via `symphonia` into 16 kHz mono `f32` samples.
pub fn decode_audio_to_16k(
    bytes: &[u8],
    content_type: Option<&str>,
    file_name: Option<&str>,
) -> Result<Vec<f32>, EngineError> {
    if bytes.is_empty() {
        return Err(EngineError::BadRequest("audio file is empty".into()));
    }
    if bytes.len() >= WAV_HEADER_MIN && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        let (rate, mono) = decode_wav_mono(bytes)?;
        check_decoded_cap(mono.len(), rate)?;
        return Ok(resample_f32(&mono, rate, SAMPLE_RATE));
    }
    let is_raw_pcm = content_type.is_some_and(|ct| {
        let l = ct.to_ascii_lowercase();
        l.starts_with("audio/pcm") || l.starts_with("audio/l16")
    }) || file_name.is_some_and(|f| f.to_ascii_lowercase().ends_with(".pcm"));
    if is_raw_pcm {
        if !bytes.len().is_multiple_of(2) {
            return Err(EngineError::BadRequest(
                "raw 16-bit PCM audio length must be a multiple of 2 bytes".into(),
            ));
        }
        if bytes.len() / 2 > MAX_DECODED_SAMPLES {
            return Err(EngineError::BadRequest(
                "audio duration exceeds the 2-hour maximum".into(),
            ));
        }
        let samples = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from(i16::from_le_bytes(*b)) / I16_SCALE)
            .collect();
        return Ok(samples);
    }
    decode_via_symphonia(bytes, content_type, file_name)
}

/// Hard cap on decoded 16 kHz mono samples (2 hours = 115,200,000 samples).
const MAX_DECODED_SAMPLES: usize = (SAMPLE_RATE as usize) * 7_200;
/// Hard cap on raw pre-resample mono f32 samples buffered in memory (~256 MiB) to stop
/// high-sample-rate decompression bombs (e.g. 384 kHz compressed silence).
const MAX_SOURCE_SAMPLES: usize = 64 * 1024 * 1024;
/// Maximum consecutive corrupt/reset frames tolerated before aborting decode.
const MAX_CONSECUTIVE_DECODE_ERRORS: usize = 64;
const MIN_AUDIO_RATE: u32 = 8_000;
const MAX_AUDIO_RATE: u32 = 384_000;

fn check_decoded_cap(src_frames: usize, src_rate: u32) -> Result<(), EngineError> {
    if src_rate == 0 {
        return Err(EngineError::BadRequest("audio sample rate is zero".into()));
    }
    let expected_out =
        ((src_frames as f64) * (f64::from(SAMPLE_RATE) / f64::from(src_rate))).round();
    if !expected_out.is_finite() || expected_out > MAX_DECODED_SAMPLES as f64 {
        return Err(EngineError::BadRequest(
            "audio duration exceeds the 2-hour maximum".into(),
        ));
    }
    Ok(())
}

fn symphonia_extension_hint(
    content_type: Option<&str>,
    file_name: Option<&str>,
) -> Option<&'static str> {
    if let Some(ext) = file_name
        .and_then(|f| Path::new(f).extension())
        .and_then(|e| e.to_str())
    {
        match ext.to_ascii_lowercase().as_str() {
            "mp3" => return Some("mp3"),
            "flac" => return Some("flac"),
            "ogg" | "oga" => return Some("ogg"),
            "m4a" | "mp4" | "m4b" | "alac" => return Some("m4a"),
            "aac" => return Some("aac"),
            "webm" => return Some("webm"),
            "mkv" | "mka" => return Some("mkv"),
            "wav" | "wave" => return Some("wav"),
            _ => {}
        }
    }
    if let Some(ct) = content_type {
        let lower = ct
            .split(';')
            .next()
            .unwrap_or(ct)
            .trim()
            .to_ascii_lowercase();
        return match lower.as_str() {
            "audio/mpeg" | "audio/mp3" => Some("mp3"),
            "audio/flac" | "audio/x-flac" => Some("flac"),
            "audio/ogg" | "application/ogg" => Some("ogg"),
            "audio/mp4" | "audio/m4a" | "audio/x-m4a" | "video/mp4" => Some("m4a"),
            "audio/aac" | "audio/x-aac" => Some("aac"),
            "audio/webm" | "video/webm" => Some("webm"),
            "audio/x-matroska" | "video/x-matroska" => Some("mkv"),
            "audio/wav" | "audio/x-wav" | "audio/wave" => Some("wav"),
            _ => None,
        };
    }
    None
}

/// Decodes compressed or container audio formats using pure-Rust `symphonia` into 16 kHz mono `f32`.
pub(crate) fn decode_via_symphonia(
    bytes: &[u8],
    content_type: Option<&str>,
    file_name: Option<&str>,
) -> Result<Vec<f32>, EngineError> {
    use std::io::{Cursor, ErrorKind};
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
    use symphonia::core::errors::Error as SymphoniaError;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let mut hint = Hint::new();
    if let Some(ext) = symphonia_extension_hint(content_type, file_name) {
        hint.with_extension(ext);
    }
    if let Some(ct) = content_type
        .and_then(|s| s.split(';').next())
        .map(str::trim)
        && !ct.is_empty()
    {
        hint.mime_type(ct);
    }

    let cursor = Cursor::new(bytes.to_vec());
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| {
            EngineError::BadRequest(format!("unsupported or invalid audio format: {e}"))
        })?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| EngineError::BadRequest("no supported audio track found".into()))?;
    let track_id = track.id;
    let mut sample_rate = track.codec_params.sample_rate;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| EngineError::BadRequest(format!("unsupported audio codec: {e}")))?;

    let mut mono: Vec<f32> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    let mut consecutive_errors = 0usize;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(err)) if err.kind() == ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => break,
            Err(err) => {
                if mono.is_empty() {
                    return Err(EngineError::BadRequest(format!(
                        "failed reading audio stream: {err}"
                    )));
                }
                tracing::warn!("stopping compressed audio decode after stream error: {err}");
                break;
            }
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => {
                consecutive_errors = 0;
                d
            }
            Err(SymphoniaError::DecodeError(msg)) => {
                consecutive_errors += 1;
                if consecutive_errors >= MAX_CONSECUTIVE_DECODE_ERRORS {
                    return Err(EngineError::BadRequest(format!(
                        "audio stream exceeded {MAX_CONSECUTIVE_DECODE_ERRORS} consecutive decode errors: {msg}"
                    )));
                }
                tracing::debug!("skipping corrupt audio frame: {msg}");
                continue;
            }
            Err(SymphoniaError::ResetRequired) => {
                consecutive_errors += 1;
                if consecutive_errors >= MAX_CONSECUTIVE_DECODE_ERRORS {
                    return Err(EngineError::BadRequest(
                        "audio stream repeatedly requested decoder reset".into(),
                    ));
                }
                decoder.reset();
                continue;
            }
            Err(err) => {
                return Err(EngineError::BadRequest(format!(
                    "failed decoding audio frame: {err}"
                )));
            }
        };
        let spec = *decoded.spec();
        let rate = sample_rate.get_or_insert(spec.rate);
        if spec.rate != *rate {
            return Err(EngineError::BadRequest(format!(
                "mid-stream sample rate change from {rate} Hz to {} Hz is not supported",
                spec.rate
            )));
        }
        if !(*rate >= MIN_AUDIO_RATE && *rate <= MAX_AUDIO_RATE) {
            return Err(EngineError::BadRequest(format!(
                "unsupported audio sample rate {rate} Hz (expected {MIN_AUDIO_RATE}..={MAX_AUDIO_RATE} Hz)"
            )));
        }
        let channels = spec.channels.count().max(1);
        let frames = decoded.frames();
        if frames == 0 {
            continue;
        }
        let next_len = mono.len().saturating_add(frames);
        if next_len > MAX_SOURCE_SAMPLES {
            return Err(EngineError::BadRequest(
                "decoded audio exceeds the 256 MiB memory limit".into(),
            ));
        }
        check_decoded_cap(next_len, *rate)?;

        let buf = sample_buf
            .get_or_insert_with(|| SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
        if buf.capacity() < frames * channels {
            *buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        }
        buf.copy_interleaved_ref(decoded);
        let interleaved = buf.samples();
        mono.reserve(frames);
        if channels == 1 {
            for &s in &interleaved[..frames] {
                mono.push(if s.is_finite() {
                    s.clamp(-1.0, 1.0)
                } else {
                    0.0
                });
            }
        } else {
            let inv_ch = 1.0 / channels as f32;
            for frame in interleaved[..frames * channels].chunks_exact(channels) {
                let sum: f32 = frame
                    .iter()
                    .map(|&s| if s.is_finite() { s } else { 0.0 })
                    .sum();
                mono.push((sum * inv_ch).clamp(-1.0, 1.0));
            }
        }
    }

    if mono.is_empty() {
        return Err(EngineError::BadRequest(
            "audio file contains no decodable samples".into(),
        ));
    }
    let rate = sample_rate.unwrap_or(SAMPLE_RATE);
    check_decoded_cap(mono.len(), rate)?;
    let out = resample_f32(&mono, rate, SAMPLE_RATE);
    if out.len() > MAX_DECODED_SAMPLES {
        return Err(EngineError::BadRequest(
            "audio duration exceeds the 2-hour maximum".into(),
        ));
    }
    Ok(out)
}

/// Parses a WAV buffer into `(sample_rate, mono_f32_samples)`.
pub(crate) fn decode_wav_mono(bytes: &[u8]) -> Result<(u32, Vec<f32>), EngineError> {
    if bytes.len() < WAV_HEADER_MIN || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(EngineError::BadRequest(
            "invalid WAV header (missing RIFF/WAVE signature)".into(),
        ));
    }
    let u16_at = |i: usize| -> Option<u16> {
        bytes
            .get(i..i + 2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
    };
    let u32_at = |i: usize| -> Option<u32> {
        bytes
            .get(i..i + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };

    let mut pos = WAV_HEADER_MIN;
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    while pos + CHUNK_HEADER <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32_at(pos + 4).unwrap_or(0);
        let body = pos + CHUNK_HEADER;
        if id == b"fmt " {
            if (size as usize) < FMT_MIN || body + FMT_MIN > bytes.len() {
                return Err(EngineError::BadRequest("truncated WAV fmt chunk".into()));
            }
            let mut format = u16_at(body).unwrap_or(0);
            let channels = u16_at(body + 2).unwrap_or(0);
            let rate = u32_at(body + 4).unwrap_or(0);
            let bits = u16_at(body + 14).unwrap_or(0);
            if format == FORMAT_EXTENSIBLE {
                // WAVE_FORMAT_EXTENSIBLE carries the actual format tag in the first 2 bytes of SubFormat (offset 24).
                format = if (size as usize) >= 40 && body + 26 <= bytes.len() {
                    u16_at(body + 24).unwrap_or(FORMAT_PCM)
                } else if bits == 32 {
                    FORMAT_FLOAT
                } else {
                    FORMAT_PCM
                };
            }
            fmt = Some((format, channels, rate, bits));
        } else if id == b"data" {
            let Some((format, channels, rate, bits)) = fmt else {
                return Err(EngineError::BadRequest(
                    "WAV data chunk appeared before fmt chunk".into(),
                ));
            };
            const MIN_WAV_RATE: u32 = 8_000;
            const MAX_WAV_RATE: u32 = 384_000;
            if channels == 0 || !(MIN_WAV_RATE..=MAX_WAV_RATE).contains(&rate) {
                return Err(EngineError::BadRequest(format!(
                    "unsupported WAV header (channels={channels}, sample_rate={rate}; expected {MIN_WAV_RATE}..={MAX_WAV_RATE} Hz)"
                )));
            }
            let available = bytes.len() - body;
            let len = if size == STREAMED_SIZE || size == 0 {
                available
            } else {
                (size as usize).min(available)
            };
            let data = &bytes[body..body + len];
            let interleaved: Vec<f32> = match (format, bits) {
                (FORMAT_PCM, 16) => data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f32::from(i16::from_le_bytes(*b)) / I16_SCALE)
                    .collect(),
                (FORMAT_PCM, 24) => data
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|b| {
                        let sign = if b[2] & 0x80 != 0 { 0xFF } else { 0x00 };
                        let val = i32::from_le_bytes([b[0], b[1], b[2], sign]);
                        val as f32 / I24_SCALE
                    })
                    .collect(),
                (FORMAT_PCM, 32) => data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| i32::from_le_bytes(*b) as f32 / I32_SCALE)
                    .collect(),
                (FORMAT_FLOAT, 32) => data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| {
                        let v = f32::from_le_bytes(*b);
                        if v.is_finite() {
                            v.clamp(-1.0, 1.0)
                        } else {
                            0.0
                        }
                    })
                    .collect(),
                _ => {
                    return Err(EngineError::BadRequest(format!(
                        "unsupported WAV encoding (format={format}, bits={bits}): expected 16/24/32-bit PCM or 32-bit float"
                    )));
                }
            };
            let ch = usize::from(channels);
            let mono = if ch == 1 {
                interleaved
            } else {
                interleaved
                    .chunks_exact(ch)
                    .map(|frame| frame.iter().sum::<f32>() / ch as f32)
                    .collect()
            };
            return Ok((rate, mono));
        }
        let step = (size as usize).saturating_add(size as usize & 1);
        let Some(next) = body.checked_add(step) else {
            break;
        };
        pos = next;
    }
    Err(EngineError::BadRequest(
        "WAV file is missing a data chunk".into(),
    ))
}

/// Resamples mono `f32` audio from `from_rate` to `to_rate` using a Hann-windowed sinc filter.
pub(crate) fn resample_f32(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if from_rate == to_rate || samples.is_empty() || from_rate == 0 || to_rate == 0 {
        return samples.to_vec();
    }
    let ratio = f64::from(to_rate) / f64::from(from_rate);
    let cutoff = CUTOFF_SHARE * ratio.min(1.0) * 0.5;
    let half = KERNEL_HALF_WIDTH as f64 / ratio.min(1.0);
    let out_len = ((samples.len() as f64) * ratio).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    for n in 0..out_len {
        let center = (n as f64) / ratio;
        let first = (center - half).ceil().max(0.0) as usize;
        let last = ((center + half).floor() as usize).min(samples.len() - 1);
        let (mut acc, mut norm) = (0.0, 0.0);
        for (k, &x) in samples.iter().enumerate().take(last + 1).skip(first) {
            let t = (k as f64) - center;
            let sinc = if t.abs() < f64::EPSILON {
                2.0 * cutoff
            } else {
                (2.0 * PI * cutoff * t).sin() / (PI * t)
            };
            let window = 0.5 + 0.5 * (PI * t / half).cos();
            let w = sinc * window;
            acc += f64::from(x) * w;
            norm += w;
        }
        let v = if norm.abs() > f64::EPSILON {
            (acc / norm) as f32
        } else {
            0.0
        };
        out.push(v.clamp(-1.0, 1.0));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wav_pcm24(rate: u32, channels: u16, samples: &[i32]) -> Vec<u8> {
        let data_len = (samples.len() * 3) as u32;
        let mut out = Vec::with_capacity(44 + data_len as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&FORMAT_PCM.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * u32::from(channels) * 3).to_le_bytes());
        out.extend_from_slice(&(channels * 3).to_le_bytes());
        out.extend_from_slice(&24u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for &s in samples {
            let b = s.to_le_bytes();
            out.extend_from_slice(&b[..3]);
        }
        out
    }

    fn make_wav_f32(rate: u32, channels: u16, samples: &[f32]) -> Vec<u8> {
        let data_len = (samples.len() * 4) as u32;
        let mut out = Vec::with_capacity(44 + data_len as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&FORMAT_FLOAT.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * u32::from(channels) * 4).to_le_bytes());
        out.extend_from_slice(&(channels * 4).to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn decodes_pcm16_pcm24_float32_stereo_and_rejects_non_wav() {
        // 16-bit mono WAV at 16 kHz
        let w16 = crate::wav::wav(&[0.0, 0.5, -0.5], 16_000);
        let decoded = decode_audio_to_16k(&w16, Some("audio/wav"), Some("a.wav")).unwrap();
        assert_eq!(decoded.len(), 3);
        assert!((decoded[1] - 0.5).abs() < 1e-3);
        assert!((decoded[2] + 0.5).abs() < 1e-3);

        // 24-bit stereo WAV downmixed to mono
        let half = 4_194_304i32; // 0.5 * 2^23
        let w24 = make_wav_pcm24(16_000, 2, &[half, 0, -half, -half]);
        let (rate, mono24) = decode_wav_mono(&w24).unwrap();
        assert_eq!(rate, 16_000);
        assert_eq!(mono24.len(), 2);
        assert!((mono24[0] - 0.25).abs() < 1e-5);
        assert!((mono24[1] + 0.5).abs() < 1e-5);

        // 32-bit float stereo WAV at 48 kHz resampled to 16 kHz
        let n = 4_800;
        let mut stereo48 = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = (2.0 * PI * 440.0 * (i as f64) / 48_000.0).sin() as f32 * 0.5;
            stereo48.push(v);
            stereo48.push(v);
        }
        let w32 = make_wav_f32(48_000, 2, &stereo48);
        let out16 = decode_audio_to_16k(&w32, None, Some("speech.wav")).unwrap();
        assert_eq!(out16.len(), 1_600);
        let rms = (out16[100..1500]
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            / 1400.0)
            .sqrt();
        let expected_rms = 0.5 / 2.0_f64.sqrt();
        assert!(
            (rms - expected_rms).abs() < 0.02,
            "440 Hz tone RMS preserved across 48k->16k resample: {rms:.4} vs {expected_rms:.4}"
        );

        // Raw 16 kHz PCM16 when explicitly indicated
        let raw_pcm = crate::wav::pcm16(&[0.25, -0.25]);
        let dec_pcm = decode_audio_to_16k(&raw_pcm, Some("audio/pcm"), None).unwrap();
        assert_eq!(dec_pcm.len(), 2);
        assert!((dec_pcm[0] - 0.25).abs() < 1e-3);

        // Non-WAV rejected with BadRequest
        let err = decode_audio_to_16k(
            b"ID3\x03\x00\x00not-a-wav",
            Some("audio/mpeg"),
            Some("a.mp3"),
        )
        .unwrap_err();
        assert!(matches!(err, EngineError::BadRequest(_)));
    }

    #[test]
    fn detokenizes_sentencepiece_and_skips_special_tokens() {
        let raw = "<unk> 0\n<|startoftranscript|> 1\n▁Hello 2\n, 3\n▁world 4\n! 5\n<blk> 6\n";
        let (vocab, blank) = parse_vocab(raw).unwrap();
        assert_eq!(blank, 6);
        assert_eq!(vocab.len(), 7);
        let text = detokenize(&vocab, [1, 2, 3, 4, 5, 6]);
        assert_eq!(text, "Hello, world!");
    }

    #[test]
    fn tdt_step_advances_frames_correctly_for_blank_and_duration_bins() {
        let durations = [0, 1, 2, 3, 4];
        let vocab_size = 4;
        let blank_id = 3;

        // 1. Blank with duration 0 still advances by at least 1 frame.
        let logits_blank_d0 = [0.0, 0.0, 0.0, 5.0, 9.0, 0.0, 0.0, 0.0, 0.0];
        let s = tdt_decode_step(
            &logits_blank_d0,
            vocab_size,
            blank_id,
            &durations,
            10,
            3,
            10,
        );
        assert_eq!(s.emitted_token, None);
        assert_eq!(s.next_frame, 11);
        assert_eq!(s.next_emitted_on_frame, 0);

        // 2. Blank with duration 3 jumps ahead by 3 frames.
        let logits_blank_d3 = [0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 9.0, 0.0];
        let s = tdt_decode_step(
            &logits_blank_d3,
            vocab_size,
            blank_id,
            &durations,
            10,
            0,
            10,
        );
        assert_eq!(s.emitted_token, None);
        assert_eq!(s.next_frame, 13);

        // 3. Non-blank token with duration 2 emits token and advances 2 frames.
        let logits_tok_d2 = [0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0];
        let s = tdt_decode_step(&logits_tok_d2, vocab_size, blank_id, &durations, 5, 2, 10);
        assert_eq!(s.emitted_token, Some(1));
        assert_eq!(s.duration_frames, 2);
        assert_eq!(s.next_frame, 7);
        assert_eq!(s.next_emitted_on_frame, 0);

        // 4. Non-blank token with duration 0 stays on frame until max_symbols_per_frame is hit.
        let logits_tok_d0 = [0.0, 0.0, 8.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0];
        let s = tdt_decode_step(&logits_tok_d0, vocab_size, blank_id, &durations, 5, 0, 10);
        assert_eq!(s.emitted_token, Some(2));
        assert_eq!(s.next_frame, 5);
        assert_eq!(s.next_emitted_on_frame, 1);

        // At cap (emitted_on_frame == 9 with cap 10), force frame advance.
        let s_cap = tdt_decode_step(&logits_tok_d0, vocab_size, blank_id, &durations, 5, 9, 10);
        assert_eq!(s_cap.emitted_token, Some(2));
        assert_eq!(s_cap.next_frame, 6);
        assert_eq!(s_cap.next_emitted_on_frame, 0);
    }

    #[test]
    fn formats_srt_vtt_and_verbose_json() {
        let result = TranscriptionResult {
            text: "Hello! How are you?".into(),
            duration: 3.5,
            language: "en".into(),
            segments: vec![
                Segment {
                    id: 0,
                    start: 0.08,
                    end: 1.2,
                    text: "Hello!".into(),
                    tokens: vec![1, 2],
                },
                Segment {
                    id: 1,
                    start: 1.44,
                    end: 3.5,
                    text: "How are you?".into(),
                    tokens: vec![3, 4, 5],
                },
            ],
        };
        let srt = String::from_utf8(result.format(ResponseFormat::Srt, "transcribe")).unwrap();
        assert!(srt.contains("1\n00:00:00,080 --> 00:00:01,200\nHello!\n"));
        assert!(srt.contains("2\n00:00:01,440 --> 00:00:03,500\nHow are you?\n"));

        let vtt = String::from_utf8(result.format(ResponseFormat::Vtt, "transcribe")).unwrap();
        assert!(vtt.starts_with("WEBVTT\n\n"));
        assert!(vtt.contains("00:00:00.080 --> 00:00:01.200\nHello!\n"));

        let vjson: Value =
            serde_json::from_slice(&result.format(ResponseFormat::VerboseJson, "transcribe"))
                .unwrap();
        assert_eq!(vjson["task"], "transcribe");
        assert_eq!(vjson["language"], "en");
        assert_eq!(vjson["duration"], 3.5);
        assert_eq!(vjson["text"], "Hello! How are you?");
        assert_eq!(vjson["segments"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn splits_long_audio_at_silence_boundary() {
        // 30 seconds of loud signal with a silent gap at 18..19 s, chunk cap = 20 s.
        let rate = SAMPLE_RATE as usize;
        let mut samples = vec![0.4f32; 30 * rate];
        for s in &mut samples[18 * rate..19 * rate] {
            *s = 0.0;
        }
        let chunks = split_audio_chunks(&samples, 20 * rate);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].0, 0);
        assert!(
            (18 * rate..=19 * rate).contains(&chunks[1].0),
            "expected split inside quiet window 18..19s, got {:.2}s",
            chunks[1].0 as f64 / rate as f64
        );
        assert_eq!(chunks[0].1.len() + chunks[1].1.len(), samples.len());
    }

    /// End-to-end Parakeet-TDT verification gated by `ENIF_ORT_LIB` and `ENIF_PARAKEET_TEST_DIR`.
    /// Also inspects exact ONNX input/output tensor metadata and transcribes `ENIF_PARAKEET_TEST_WAV`
    /// (plus optional `ENIF_PARAKEET_TEST_WAV_DE` for German multilingual v3).
    #[test]
    fn transcribes_real_audio_with_parakeet_tdt() {
        let Ok(model_dir) = std::env::var("ENIF_PARAKEET_TEST_DIR") else {
            eprintln!("ENIF_PARAKEET_TEST_DIR not set; skipped");
            return;
        };
        let Ok(ort_lib) = std::env::var("ENIF_ORT_LIB") else {
            eprintln!("ENIF_ORT_LIB not set; skipped");
            return;
        };
        let dir = PathBuf::from(model_dir);
        let encoder = [
            "encoder-model.int8.onnx",
            "encoder-model.fp16.onnx",
            "encoder-model.onnx",
        ]
        .into_iter()
        .map(|n| dir.join(n))
        .find(|p| p.is_file())
        .expect("no Parakeet encoder-model*.onnx found in ENIF_PARAKEET_TEST_DIR");

        let enif_core::OnnxFileKind::Speech(info) = enif_core::classify_onnx_file(&encoder) else {
            panic!("Parakeet bundle incomplete at {}", encoder.display());
        };
        assert_eq!(info.family, OnnxFamily::ParakeetTdt);
        assert_eq!(info.task, enif_core::OnnxTask::Transcription);

        let shared = ParakeetShared::load(&encoder, &info).unwrap();
        let env = crate::init_ort(Path::new(&ort_lib)).unwrap();
        let sessions = SessionFactory::new(env, 4, crate::OnnxDevice::Cpu);
        let mut worker = ParakeetWorker::load(Arc::clone(&shared), &sessions).unwrap();

        // Log exact tensor signatures from the live ONNX sessions.
        for (label, sess) in [
            ("preprocessor", &worker.preprocessor),
            ("encoder", &worker.encoder),
            ("decoder_joint", &worker.decoder_joint),
        ] {
            eprintln!("=== {label} ===");
            for inp in sess.inputs() {
                eprintln!("  in : {} -> {:?}", inp.name(), inp.dtype());
            }
            for out in sess.outputs() {
                eprintln!("  out: {} -> {:?}", out.name(), out.dtype());
            }
        }

        if let Ok(wav_path) = std::env::var("ENIF_PARAKEET_TEST_WAV") {
            let wav_bytes = std::fs::read(&wav_path).unwrap();
            let started = std::time::Instant::now();
            let result = worker
                .transcribe_bytes(&wav_bytes, Some("audio/wav"), Some(&wav_path), None)
                .unwrap();
            let elapsed = started.elapsed().as_secs_f64();
            let rtf = if result.duration > 0.0 {
                elapsed / result.duration
            } else {
                0.0
            };
            eprintln!(
                "[EN] duration={:.2}s elapsed={:.3}s rtf={:.3} text={:?}",
                result.duration, elapsed, rtf, result.text
            );
            assert!(
                !result.text.is_empty(),
                "expected non-empty English transcript"
            );
            assert!(!result.segments.is_empty(), "expected timed segments");
            let srt = String::from_utf8(result.format(ResponseFormat::Srt, "transcribe")).unwrap();
            assert!(srt.contains("-->"));
            let vtt = String::from_utf8(result.format(ResponseFormat::Vtt, "transcribe")).unwrap();
            assert!(vtt.starts_with("WEBVTT\n\n"));
        }

        // Verify 1 second of silence (as sent by Enif's health check probe) returns clean JSON.
        let silence = crate::wav::wav(&vec![0.0f32; SAMPLE_RATE as usize], SAMPLE_RATE);
        let silent_res = worker
            .transcribe_bytes(&silence, Some("audio/wav"), Some("silence.wav"), None)
            .unwrap();
        assert!((silent_res.duration - 1.0).abs() < 0.01);

        if let Ok(de_path) = std::env::var("ENIF_PARAKEET_TEST_WAV_DE") {
            let wav_bytes = std::fs::read(&de_path).unwrap();
            let started = std::time::Instant::now();
            let result = worker
                .transcribe_bytes(&wav_bytes, Some("audio/wav"), Some(&de_path), Some("de"))
                .unwrap();
            let elapsed = started.elapsed().as_secs_f64();
            let rtf = if result.duration > 0.0 {
                elapsed / result.duration
            } else {
                0.0
            };
            eprintln!(
                "[DE] duration={:.2}s elapsed={:.3}s rtf={:.3} text={:?}",
                result.duration, elapsed, rtf, result.text
            );
            assert!(
                !result.text.is_empty(),
                "expected non-empty German transcript"
            );
        }
    }

    #[test]
    fn rejects_extreme_wav_sample_rates_and_huge_vocab_ids() {
        let mut low_rate = crate::wav::wav(&[0.0; 16], 16_000);
        // Patch sample rate (offset 24..28) to 1 Hz
        low_rate[24..28].copy_from_slice(&1u32.to_le_bytes());
        assert!(decode_wav_mono(&low_rate).is_err());

        let mut high_rate = crate::wav::wav(&[0.0; 16], 16_000);
        high_rate[24..28].copy_from_slice(&10_000_000u32.to_le_bytes());
        assert!(decode_wav_mono(&high_rate).is_err());

        assert!(parse_vocab("bad 999999999\n").is_err());
    }

    #[test]
    fn symphonia_fallback_decodes_valid_audio_hints_and_enforces_2h_cap() {
        // Exercise the full symphonia probe/decode/downmix/resample pipeline on a stereo 32 kHz WAV.
        let n = 1_600;
        let mut stereo = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = (2.0 * PI * 440.0 * (i as f64) / 32_000.0).sin() as f32 * 0.4;
            stereo.push(v);
            stereo.push(v);
        }
        let wav_bytes = make_wav_f32(32_000, 2, &stereo);
        let decoded =
            decode_via_symphonia(&wav_bytes, Some("audio/wav"), Some("clip.wav")).unwrap();
        assert_eq!(decoded.len(), 800);
        assert!(
            decoded
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
        );

        // Hint mapping covers compressed container types.
        assert_eq!(symphonia_extension_hint(None, Some("a.mp3")), Some("mp3"));
        assert_eq!(
            symphonia_extension_hint(Some("audio/flac"), None),
            Some("flac")
        );
        assert_eq!(
            symphonia_extension_hint(Some("audio/ogg; codecs=vorbis"), None),
            Some("ogg")
        );
        assert_eq!(
            symphonia_extension_hint(None, Some("memo.m4a")),
            Some("m4a")
        );
        assert_eq!(
            symphonia_extension_hint(Some("audio/webm"), None),
            Some("webm")
        );
        assert_eq!(
            symphonia_extension_hint(None, Some("track.alac")),
            Some("m4a")
        );

        // Corrupt compressed input returns BadRequest cleanly.
        let err = decode_audio_to_16k(b"not-valid-flac", Some("audio/flac"), Some("bad.flac"))
            .unwrap_err();
        assert!(matches!(err, EngineError::BadRequest(_)));

        // 2-hour cap accepts exactly 2h and rejects 2h + 1 sample across sample rates.
        assert!(check_decoded_cap(MAX_DECODED_SAMPLES, SAMPLE_RATE).is_ok());
        assert!(matches!(
            check_decoded_cap(MAX_DECODED_SAMPLES + 1, SAMPLE_RATE),
            Err(EngineError::BadRequest(_))
        ));
        assert!(check_decoded_cap(MAX_DECODED_SAMPLES * 3, 48_000).is_ok());
        assert!(matches!(
            check_decoded_cap(MAX_DECODED_SAMPLES * 3 + 3, 48_000),
            Err(EngineError::BadRequest(_))
        ));
    }
}
