//! Neural voice activity detection powered by Silero VAD (MIT, ONNX).
//!
//! Runs on a single CPU thread (<1 ms per 32 ms frame) without allocating GPU/VRAM, accepting
//! either raw 16 kHz float frames (`speech_probability_16k`) or arbitrary-rate PCM16 audio
//! streams (`push_pcm16`, e.g. 24 kHz OpenAI Realtime audio).

use std::borrow::Cow;
use std::path::Path;

use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;

use crate::{EngineError, OnnxDevice, SessionFactory, init_ort};

/// Sample rate expected by Silero VAD (`16_000` Hz).
pub const SAMPLE_RATE: u32 = 16_000;
/// Number of 16 kHz samples per Silero VAD inference window (32 ms).
pub const CHUNK_SAMPLES: usize = 512;
/// Context samples prepended to each 512-sample chunk in Silero VAD v5/v6.
pub const CONTEXT_SAMPLES: usize = 64;
/// Hidden RNN state tensor shape (`[2, batch=1, 128]`).
pub const STATE_SHAPE: [i64; 3] = [2, 1, 128];
const STATE_LEN: usize = 2 * 128;
const I16_SCALE: f32 = 32_768.0;

/// Streaming linear resampler from an arbitrary PCM16 input rate to 16 kHz `f32` (`-1.0..=1.0`).
#[derive(Debug, Default)]
struct StreamResampler {
    in_rate: u32,
    phase: f64,
    buf: Vec<f32>,
}

impl StreamResampler {
    fn reset(&mut self) {
        self.phase = 0.0;
        self.buf.clear();
    }

    fn push_pcm16(
        &mut self,
        samples: &[i16],
        rate: u32,
        out: &mut Vec<f32>,
    ) -> Result<(), EngineError> {
        if rate == 0 {
            return Err(EngineError::BadRequest(
                "audio sample rate must be greater than zero".into(),
            ));
        }
        if samples.is_empty() {
            return Ok(());
        }
        if rate == SAMPLE_RATE {
            if self.in_rate != SAMPLE_RATE {
                self.reset();
                self.in_rate = SAMPLE_RATE;
            }
            out.reserve(samples.len());
            out.extend(samples.iter().map(|&s| f32::from(s) / I16_SCALE));
            return Ok(());
        }
        if self.in_rate != rate {
            self.reset();
            self.in_rate = rate;
        }
        self.buf.reserve(samples.len());
        self.buf
            .extend(samples.iter().map(|&s| f32::from(s) / I16_SCALE));

        let step = f64::from(rate) / f64::from(SAMPLE_RATE);
        let len = self.buf.len() as f64;
        while self.phase + 1.0 < len {
            let idx = self.phase.floor() as usize;
            let frac = (self.phase - idx as f64) as f32;
            let s0 = self.buf[idx];
            let s1 = self.buf[idx + 1];
            out.push(s0 + (s1 - s0) * frac);
            self.phase += step;
        }

        let consume = (self.phase.floor() as usize).min(self.buf.len());
        if consume > 0 {
            self.buf.drain(..consume);
            self.phase -= consume as f64;
        }
        Ok(())
    }
}

/// Stateful Silero VAD ONNX session (single-threaded CPU, zero GPU/VRAM usage).
pub struct SileroVad {
    session: Session,
    state: Vec<f32>,
    context: [f32; CONTEXT_SAMPLES],
    use_context: bool,
    sr_scalar: bool,
    input_name: String,
    state_name: String,
    sr_name: Option<String>,
    resampler: StreamResampler,
    pending_16k: Vec<f32>,
}

impl SileroVad {
    /// Loads `model_path` (Silero VAD ONNX v5/v6) using the ONNX Runtime shared library at
    /// `ort_lib`. Always runs on a single CPU thread so VAD never allocates GPU memory.
    pub fn load(ort_lib: &Path, model_path: &Path) -> Result<Self, EngineError> {
        let env = init_ort(ort_lib)?;
        let factory = SessionFactory::new(env, 1, OnnxDevice::Cpu);
        let session = factory.open_single_thread(model_path)?;

        let mut input_name = None;
        let mut state_name = None;
        let mut sr_name = None;
        let mut use_context = true;
        let mut sr_scalar = true;

        for input in session.inputs() {
            let name = input.name();
            let shape = input.dtype().tensor_shape();
            tracing::debug!(
                model = %model_path.display(),
                input = name,
                shape = ?shape,
                "silero vad input"
            );
            match name {
                "input" => {
                    input_name = Some(name.to_string());
                    if let Some(dims) = shape
                        && dims.len() == 2
                        && dims[1] == CHUNK_SAMPLES as i64
                    {
                        use_context = false;
                    }
                }
                "state" => {
                    state_name = Some(name.to_string());
                }
                "sr" => {
                    sr_name = Some(name.to_string());
                    if let Some(dims) = shape {
                        sr_scalar = dims.is_empty();
                    }
                }
                _ => {}
            }
        }

        for output in session.outputs() {
            tracing::debug!(
                model = %model_path.display(),
                output = output.name(),
                shape = ?output.dtype().tensor_shape(),
                "silero vad output"
            );
        }

        let input_name = input_name.ok_or_else(|| {
            EngineError::Model(format!(
                "{} is missing Silero VAD 'input' tensor",
                model_path.display()
            ))
        })?;
        let state_name = state_name.ok_or_else(|| {
            EngineError::Model(format!(
                "{} is missing Silero VAD 'state' tensor (Silero VAD v5/v6 required)",
                model_path.display()
            ))
        })?;
        if session.outputs().len() < 2 {
            return Err(EngineError::Model(format!(
                "{} has {} outputs; expected probability and state outputs",
                model_path.display(),
                session.outputs().len()
            )));
        }

        Ok(Self {
            session,
            state: vec![0.0; STATE_LEN],
            context: [0.0; CONTEXT_SAMPLES],
            use_context,
            sr_scalar,
            input_name,
            state_name,
            sr_name,
            resampler: StreamResampler::default(),
            pending_16k: Vec::with_capacity(CHUNK_SAMPLES * 2),
        })
    }

    /// Resets the RNN hidden state, 64-sample context window, and streaming resampler buffer.
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
        self.resampler.reset();
        self.pending_16k.clear();
    }

    /// Computes speech probability (`0.0..=1.0`) for one 512-sample (32 ms) 16 kHz mono frame.
    pub fn speech_probability_16k(&mut self, samples_512: &[f32]) -> Result<f32, EngineError> {
        if samples_512.len() != CHUNK_SAMPLES {
            return Err(EngineError::BadRequest(format!(
                "Silero VAD expects {CHUNK_SAMPLES} samples at {SAMPLE_RATE} Hz, got {}",
                samples_512.len()
            )));
        }

        let input_tensor = if self.use_context {
            let mut framed = Vec::with_capacity(CONTEXT_SAMPLES + CHUNK_SAMPLES);
            framed.extend_from_slice(&self.context);
            framed.extend_from_slice(samples_512);
            Tensor::from_array(([1_i64, framed.len() as i64], framed))?
        } else {
            Tensor::from_array(([1_i64, CHUNK_SAMPLES as i64], samples_512.to_vec()))?
        };

        let state_tensor = Tensor::from_array((STATE_SHAPE, self.state.clone()))?;
        let mut feeds: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = Vec::with_capacity(3);
        feeds.push((self.input_name.as_str().into(), input_tensor.into()));
        feeds.push((self.state_name.as_str().into(), state_tensor.into()));
        if let Some(sr_name) = &self.sr_name {
            let sr_tensor = if self.sr_scalar {
                Tensor::from_array((Vec::<i64>::new(), vec![i64::from(SAMPLE_RATE)]))?
            } else {
                Tensor::from_array(([1_i64], vec![i64::from(SAMPLE_RATE)]))?
            };
            feeds.push((sr_name.as_str().into(), sr_tensor.into()));
        }

        let outputs = self.session.run(feeds)?;
        let (_, prob_data) = outputs[0].try_extract_tensor::<f32>()?;
        let prob = prob_data
            .first()
            .copied()
            .filter(|p| p.is_finite())
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);

        let (_, next_state) = outputs[1].try_extract_tensor::<f32>()?;
        if next_state.len() != STATE_LEN {
            return Err(EngineError::Model(format!(
                "Silero VAD returned state of length {}, expected {STATE_LEN}",
                next_state.len()
            )));
        }
        self.state.copy_from_slice(next_state);
        self.context
            .copy_from_slice(&samples_512[CHUNK_SAMPLES - CONTEXT_SAMPLES..]);

        Ok(prob)
    }

    /// Streams mono PCM16 audio at `rate` Hz (resampling automatically to 16 kHz) and returns
    /// one speech probability (`0.0..=1.0`) per complete 32 ms (512-sample) 16 kHz chunk.
    pub fn push_pcm16(&mut self, samples: &[i16], rate: u32) -> Result<Vec<f32>, EngineError> {
        self.resampler
            .push_pcm16(samples, rate, &mut self.pending_16k)?;
        let mut probs = Vec::new();
        while self.pending_16k.len() >= CHUNK_SAMPLES {
            let chunk: Vec<f32> = self.pending_16k.drain(..CHUNK_SAMPLES).collect();
            probs.push(self.speech_probability_16k(&chunk)?);
        }
        Ok(probs)
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

    #[test]
    fn resampler_converts_24k_to_16k_without_chunk_boundary_drift() {
        // 1 second of 440 Hz tone at 24 kHz (OpenAI Realtime wire rate).
        let rate = 24_000_u32;
        let samples: Vec<i16> = (0..rate)
            .map(|i| ((2.0 * PI * 440.0 * f64::from(i) / f64::from(rate)).sin() * 16_000.0) as i16)
            .collect();

        let mut whole = StreamResampler::default();
        let mut out_whole = Vec::new();
        whole.push_pcm16(&samples, rate, &mut out_whole).unwrap();

        let mut chunked = StreamResampler::default();
        let mut out_chunked = Vec::new();
        for piece in samples.chunks(480) {
            chunked.push_pcm16(piece, rate, &mut out_chunked).unwrap();
        }

        // Exact 3:2 decimation: 24_000 samples -> 16_000 samples.
        assert_eq!(out_whole.len(), 16_000);
        assert_eq!(out_chunked.len(), 16_000);
        for (a, b) in out_whole.iter().zip(out_chunked.iter()) {
            assert!((a - b).abs() < 1e-6, "chunk drift: {a} vs {b}");
        }

        // 768 samples at 24 kHz (32 ms) must produce exact 512 samples (1 Silero VAD frame).
        let mut frame = StreamResampler::default();
        let mut out_frame = Vec::new();
        frame
            .push_pcm16(&samples[..768], rate, &mut out_frame)
            .unwrap();
        assert_eq!(out_frame.len(), CHUNK_SAMPLES);
    }

    #[test]
    fn resampler_handles_passthrough_and_other_rates() {
        let pcm_16k: Vec<i16> = (0..512).map(|i| (i * 10) as i16).collect();
        let mut r = StreamResampler::default();
        let mut out = Vec::new();
        r.push_pcm16(&pcm_16k, 16_000, &mut out).unwrap();
        assert_eq!(out.len(), 512);
        assert!((out[100] - (1000.0 / 32_768.0)).abs() < 1e-6);

        // 48 kHz -> 16 kHz (3:1): 1536 samples = 512 output samples.
        let pcm_48k = vec![16_384_i16; 1536];
        let mut out48 = Vec::new();
        r.push_pcm16(&pcm_48k, 48_000, &mut out48).unwrap();
        assert_eq!(out48.len(), 512);
        assert!((out48[0] - 0.5).abs() < 1e-6);

        // Rate 0 is rejected.
        assert!(r.push_pcm16(&[0], 0, &mut out).is_err());
    }

    /// Minimal WAV reader (PCM16 mono) for the live Silero VAD test.
    fn read_test_wav_pcm16(bytes: &[u8]) -> Option<(u32, Vec<i16>)> {
        if bytes.len() < 44 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return None;
        }
        let mut pos = 12;
        let mut rate = 0u32;
        let mut channels = 1usize;
        while pos + 8 <= bytes.len() {
            let id = &bytes[pos..pos + 4];
            let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
            let body = pos + 8;
            if id == b"fmt " && size >= 16 && body + 16 <= bytes.len() {
                channels =
                    u16::from_le_bytes(bytes[body + 2..body + 4].try_into().ok()?).max(1) as usize;
                rate = u32::from_le_bytes(bytes[body + 4..body + 8].try_into().ok()?);
            } else if id == b"data" && body <= bytes.len() {
                let end = (body + size).min(bytes.len());
                let raw: Vec<i16> = bytes[body..end]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| i16::from_le_bytes(*c))
                    .collect();
                let mono: Vec<i16> = if channels == 1 {
                    raw
                } else {
                    raw.chunks_exact(channels)
                        .map(|f| {
                            (f.iter().map(|&s| i32::from(s)).sum::<i32>() / channels as i32) as i16
                        })
                        .collect()
                };
                return (rate > 0).then_some((rate, mono));
            }
            pos = body + size + (size & 1);
        }
        None
    }

    #[test]
    fn live_silero_vad_distinguishes_silence_noise_and_speech() {
        let (Ok(ort_lib), Ok(model_path)) = (
            std::env::var("ENIF_ORT_LIB"),
            std::env::var("ENIF_SILERO_VAD_MODEL"),
        ) else {
            return;
        };
        let mut vad =
            SileroVad::load(Path::new(&ort_lib), Path::new(&model_path)).expect("load Silero VAD");

        // (a) Pure silence (2 seconds at 24 kHz)
        let silence = vec![0i16; 24_000 * 2];
        let t0 = std::time::Instant::now();
        let silence_probs = vad.push_pcm16(&silence, 24_000).unwrap();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let max_silence = silence_probs.iter().copied().fold(0.0f32, f32::max);
        assert!(
            max_silence < 0.2,
            "silence max prob too high: {max_silence:.4}"
        );
        eprintln!(
            "silero silence: {} chunks in {:.2} ms ({:.3} ms/chunk), max_prob={:.4}",
            silence_probs.len(),
            elapsed_ms,
            elapsed_ms / silence_probs.len().max(1) as f64,
            max_silence
        );

        // (b) Deterministic white noise (2 seconds at 24 kHz, moderate level ~ -26 dBFS)
        vad.reset();
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let noise: Vec<i16> = (0..24_000 * 2)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed as i64 % 3200) - 1600) as i16
            })
            .collect();
        let noise_probs = vad.push_pcm16(&noise, 24_000).unwrap();
        let max_noise = noise_probs.iter().copied().fold(0.0f32, f32::max);
        assert!(
            max_noise < 0.2,
            "white noise max prob too high: {max_noise:.4}"
        );
        eprintln!(
            "silero white noise: {} chunks, max_prob={:.4}",
            noise_probs.len(),
            max_noise
        );

        // (c) Real speech WAV if provided via ENIF_SILERO_TEST_WAV
        if let Ok(wav_path) = std::env::var("ENIF_SILERO_TEST_WAV") {
            vad.reset();
            let wav_bytes = std::fs::read(&wav_path).expect("read test wav");
            let (rate, samples) = read_test_wav_pcm16(&wav_bytes).expect("parse test wav");
            let t1 = std::time::Instant::now();
            let speech_probs = vad.push_pcm16(&samples, rate).unwrap();
            let speech_ms = t1.elapsed().as_secs_f64() * 1_000.0;
            let peak_speech = speech_probs.iter().copied().fold(0.0f32, f32::max);
            let voiced_chunks = speech_probs.iter().filter(|&&p| p >= 0.5).count();
            eprintln!(
                "silero speech ({rate} Hz, {} samples): {} chunks in {:.2} ms ({:.3} ms/chunk), peak_prob={:.4}, voiced_chunks={voiced_chunks}",
                samples.len(),
                speech_probs.len(),
                speech_ms,
                speech_ms / speech_probs.len().max(1) as f64,
                peak_speech
            );
            assert!(
                peak_speech > 0.8,
                "speech peak prob too low: {peak_speech:.4}"
            );
        }
    }
}
