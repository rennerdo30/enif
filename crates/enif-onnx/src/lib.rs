//! Enif's ONNX Runtime engine.
//!
//! ONNX models run in a child process of Enif's CLI (`<enif> onnx-serve --ort-lib <lib> ...`), so the
//! scheduler loads, health-checks, logs and stops them exactly like `whisper-server` or `sd-server`. The
//! ONNX Runtime shared library (`onnxruntime.dll` / `libonnxruntime.so` / `libonnxruntime.dylib`) is loaded
//! dynamically at startup, with optional GPU execution providers (CUDA, CoreML, DirectML).
//!
//! An ONNX file holds only the network; each model family needs its own front end. Supported families:
//! - tiny-voca German (`apptor-tiny-tts`, `apptor-tiny-tts-at`): German text normalization (numbers, dates,
//!   times, money, formulas), a letter-to-sound model, the speech model and an optional Vocos vocoder.
//! - tiny-voca English (`n4ze3m/tiny-voca`): pure-Rust port of the `dizione` English phonemizer (text
//!   normalization, CMUdict-derived lexicon, homograph disambiguator, neural G2P) and the speech model.
//! - Kokoro-82M (`onnx-community/Kokoro-82M-v1.0-ONNX`): multi-voice neural TTS driven by our pure-Rust
//!   `dizione` English phonemizer mapped to Kokoro/Misaki IPA (zero eSpeak, GPU-capable).
//! - NVIDIA Parakeet-TDT (`istupakov/parakeet-tdt-0.6b-v2-onnx`, `v3-onnx`): 16 kHz speech-to-text
//!   with NeMo feature preprocessor, FastConformer encoder, and TDT duration-aware greedy decoder.

pub mod english;
pub mod german;
pub mod kokoro;
pub mod multilingual;
pub mod parakeet;
mod server;
pub mod tiny_voca;
pub mod vad;
mod voices;
pub mod wav;

use std::borrow::Cow;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use fancy_regex::Regex;
use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;

pub use enif_core::onnx::{CHILD_COMMAND, HEALTH_PATH, ONNX_RUNTIME_VERSION, OnnxServeArgs};
pub use server::run as serve;
pub use voices::{Voice, VoiceCatalog};

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("{0}")]
    Model(String),
    #[error("ONNX Runtime: {0}")]
    Ort(#[from] ort::Error),
    #[error("{0}")]
    BadRequest(String),
}

/// Execution device for ONNX Runtime sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnnxDevice {
    #[default]
    Cpu,
    Cuda(i32),
    CoreMl,
    DirectMl,
}

impl OnnxDevice {
    pub fn parse(value: &str) -> Result<Self, String> {
        let trimmed = value.trim();
        let lower = trimmed.to_ascii_lowercase();
        if lower.is_empty() || lower == "cpu" {
            return Ok(Self::Cpu);
        }
        if lower == "cuda" {
            return Ok(Self::Cuda(0));
        }
        if let Some(rest) = lower.strip_prefix("cuda:") {
            let id: i32 = rest
                .parse()
                .map_err(|_| format!("invalid CUDA device id '{rest}' in '{trimmed}'"))?;
            if id < 0 {
                return Err(format!("CUDA device id must be non-negative: '{trimmed}'"));
            }
            return Ok(Self::Cuda(id));
        }
        if lower == "coreml" {
            return Ok(Self::CoreMl);
        }
        if lower == "directml" {
            return Ok(Self::DirectMl);
        }
        Err(format!(
            "unknown ONNX device '{trimmed}' (expected cpu, cuda[:id], coreml, or directml)"
        ))
    }

    pub fn as_str(&self) -> Cow<'static, str> {
        match self {
            Self::Cpu => Cow::Borrowed("cpu"),
            Self::Cuda(0) => Cow::Borrowed("cuda"),
            Self::Cuda(id) => Cow::Owned(format!("cuda:{id}")),
            Self::CoreMl => Cow::Borrowed("coreml"),
            Self::DirectMl => Cow::Borrowed("directml"),
        }
    }
}

impl fmt::Display for OnnxDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.as_str())
    }
}

static ORT_ENV: OnceLock<Arc<Environment>> = OnceLock::new();
static ORT_INIT_LOCK: Mutex<()> = Mutex::new(());

/// Dynamically loads ONNX Runtime from `lib_path` and initializes the process-wide environment.
/// Safe and idempotent to call multiple times in the same process.
pub fn init_ort(lib_path: &Path) -> Result<Arc<Environment>, EngineError> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(Arc::clone(env));
    }
    let _guard = ORT_INIT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(env) = ORT_ENV.get() {
        return Ok(Arc::clone(env));
    }
    let env = ort::init_from(lib_path)
        .map_err(|e| {
            EngineError::Model(format!(
                "loading ONNX Runtime from {}: {e}",
                lib_path.display()
            ))
        })?
        .with_name("enif-onnx")
        .build()?;
    let env = Arc::new(env);
    let _ = ORT_ENV.set(Arc::clone(&env));
    Ok(env)
}

/// Execution provider name for `device`.
fn ep_name_for(device: OnnxDevice) -> &'static str {
    match device {
        OnnxDevice::Cpu => "cpu",
        OnnxDevice::Cuda(_) => "cuda",
        OnnxDevice::CoreMl => "coreml",
        OnnxDevice::DirectMl => "directml",
    }
}

/// Probes whether the requested execution provider can register with the loaded ONNX Runtime.
/// Returns `(active_ep_name, optional_warning)` where `active_ep_name` falls back to `"cpu"` if
/// registration fails.
pub fn probe_execution_provider(
    env: &Arc<Environment>,
    device: OnnxDevice,
) -> (&'static str, Option<String>) {
    if device == OnnxDevice::Cpu {
        return ("cpu", None);
    }
    let mut builder = match Session::builder(env) {
        Ok(b) => b,
        Err(err) => {
            return (
                "cpu",
                Some(format!(
                    "could not create ONNX session builder to probe {device}: {err}; falling back to CPU"
                )),
            );
        }
    };
    let ep = match device {
        OnnxDevice::Cpu => unreachable!(),
        OnnxDevice::Cuda(id) => ep::CUDA::default().with_device_id(id).build(),
        OnnxDevice::CoreMl => ep::CoreML::default().build(),
        OnnxDevice::DirectMl => ep::DirectML::default().build(),
    };
    match ep.register(&mut builder) {
        Ok(()) => (ep_name_for(device), None),
        Err(err) => (
            "cpu",
            Some(format!(
                "ONNX execution provider {} unavailable ({err}); falling back to CPU",
                ep.name()
            )),
        ),
    }
}

/// Opens ONNX Runtime sessions with the engine's thread and execution-provider settings.
pub struct SessionFactory {
    env: Arc<Environment>,
    threads: usize,
    device: OnnxDevice,
    active_ep: Mutex<&'static str>,
}

impl SessionFactory {
    pub fn new(env: Arc<Environment>, threads: usize, device: OnnxDevice) -> Self {
        Self {
            env,
            threads: threads.max(1),
            device,
            active_ep: Mutex::new("cpu"),
        }
    }

    pub fn device(&self) -> OnnxDevice {
        self.device
    }

    /// Execution provider actually active after opening sessions (falls back to `"cpu"` on error).
    pub fn active_execution_provider(&self) -> &'static str {
        *self
            .active_ep
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn record_active_ep(&self, ep_name: &'static str) {
        *self
            .active_ep
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = ep_name;
    }

    fn open_with(
        &self,
        path: &Path,
        threads: usize,
        device: OnnxDevice,
    ) -> Result<Session, EngineError> {
        let mut builder = Session::builder(&self.env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(ort::Error::from)?
            .with_intra_threads(threads)
            .map_err(ort::Error::from)?
            .with_inter_threads(1)
            .map_err(ort::Error::from)?;

        let ep = match device {
            OnnxDevice::Cpu => None,
            OnnxDevice::Cuda(id) => Some(ep::CUDA::default().with_device_id(id).build()),
            OnnxDevice::CoreMl => Some(ep::CoreML::default().build()),
            OnnxDevice::DirectMl => Some(ep::DirectML::default().build()),
        };
        let mut active_ep = "cpu";
        if let Some(ep) = ep {
            match ep.register(&mut builder) {
                Ok(()) => active_ep = ep_name_for(device),
                Err(err) => {
                    tracing::warn!(
                        device = %device,
                        ep = ep.name(),
                        model = %path.display(),
                        "ONNX execution provider unavailable ({err}); falling back to CPU"
                    );
                }
            }
        }
        if device == self.device && device != OnnxDevice::Cpu {
            self.record_active_ep(active_ep);
        }

        let session = builder
            .commit_from_file(path)
            .map_err(|e| EngineError::Model(format!("loading {}: {e}", path.display())))?;
        Ok(session)
    }

    /// A session using the factory's configured device and CPU threads (speech model, vocoder, ASR).
    pub fn open(&self, path: &Path) -> Result<Session, EngineError> {
        self.open_with(path, self.threads, self.device)
    }

    /// A single-threaded CPU session (tiny letter-to-sound models run on short words, where GPU
    /// transfers and extra threads only add overhead).
    pub fn open_single_thread(&self, path: &Path) -> Result<Session, EngineError> {
        self.open_with(path, 1, OnnxDevice::Cpu)
    }
}

/// Splits `text` at the matches of `re` (dropping them) and drops empty pieces, like Python's
/// `[p for p in re.split(...) if p]`.
pub(crate) fn split_keep(re: &Regex, text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0;
    for m in re.find_iter(text).filter_map(Result::ok) {
        out.push(text[start..m.start()].to_string());
        start = m.end();
    }
    out.push(text[start..].to_string());
    out.retain(|p| !p.is_empty());
    out
}

/// Runs the ONNX model server when the process was started as one (`<exe> onnx-serve ...`), returning its
/// exit code. Call this first thing in `main`, before any other setup.
pub fn run_child_if_requested() -> Option<std::process::ExitCode> {
    let mut args = std::env::args().skip(1);
    if args.next().as_deref() != Some(CHILD_COMMAND) {
        return None;
    }
    Some(server::main(args.collect()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_formats_onnx_devices() {
        assert_eq!(OnnxDevice::parse("cpu"), Ok(OnnxDevice::Cpu));
        assert_eq!(OnnxDevice::parse("CPU"), Ok(OnnxDevice::Cpu));
        assert_eq!(OnnxDevice::parse(""), Ok(OnnxDevice::Cpu));
        assert_eq!(OnnxDevice::parse("cuda"), Ok(OnnxDevice::Cuda(0)));
        assert_eq!(OnnxDevice::parse("cuda:0"), Ok(OnnxDevice::Cuda(0)));
        assert_eq!(OnnxDevice::parse("cuda:2"), Ok(OnnxDevice::Cuda(2)));
        assert_eq!(OnnxDevice::parse("coreml"), Ok(OnnxDevice::CoreMl));
        assert_eq!(OnnxDevice::parse("CoreML"), Ok(OnnxDevice::CoreMl));
        assert_eq!(OnnxDevice::parse("directml"), Ok(OnnxDevice::DirectMl));
        assert!(OnnxDevice::parse("cuda:-1").is_err());
        assert!(OnnxDevice::parse("cuda:abc").is_err());
        assert!(OnnxDevice::parse("vulkan").is_err());

        assert_eq!(OnnxDevice::Cpu.as_str(), "cpu");
        assert_eq!(OnnxDevice::Cuda(0).as_str(), "cuda");
        assert_eq!(OnnxDevice::Cuda(2).as_str(), "cuda:2");
        assert_eq!(OnnxDevice::CoreMl.as_str(), "coreml");
        assert_eq!(OnnxDevice::DirectMl.as_str(), "directml");
    }
}
