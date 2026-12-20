//! Enif's built-in ONNX Runtime engine.
//!
//! Small CPU speech models run in a child process of Enif's own executable (`<enif> onnx-serve ...`), so the
//! scheduler loads, health-checks, logs and stops them exactly like `whisper-server` or `sd-server`. The
//! child serves an OpenAI-style `/v1/audio/speech` on loopback. ONNX Runtime is linked statically.
//!
//! An ONNX file holds only the network; each model family needs its own front end. Supported families:
//! - tiny-voca German (`apptor-tiny-tts`, `apptor-tiny-tts-at`): German text normalization (numbers, dates,
//!   times, money, formulas), a letter-to-sound model, the speech model and an optional Vocos vocoder.
//! - tiny-voca English (`n4ze3m/tiny-voca`): pure-Rust port of the `dizione` English phonemizer (text
//!   normalization, CMUdict-derived lexicon, homograph disambiguator, neural G2P) and the speech model.

pub mod english;
pub mod german;
mod server;
pub mod tiny_voca;
mod voices;
pub mod wav;

use std::path::Path;

use fancy_regex::Regex;
use ort::environment::Environment;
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

/// Opens ONNX Runtime sessions with the engine's thread settings.
pub struct SessionFactory {
    env: Environment,
    threads: usize,
}

impl SessionFactory {
    pub fn new(threads: usize) -> Result<Self, EngineError> {
        let env = ort::init().with_name("enif-onnx").build()?;
        Ok(Self {
            env,
            threads: threads.max(1),
        })
    }

    fn open_with(&self, path: &Path, threads: usize) -> Result<Session, EngineError> {
        let session = Session::builder(&self.env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(ort::Error::from)?
            .with_intra_threads(threads)
            .map_err(ort::Error::from)?
            .with_inter_threads(1)
            .map_err(ort::Error::from)?
            .commit_from_file(path)
            .map_err(|e| EngineError::Model(format!("loading {}: {e}", path.display())))?;
        Ok(session)
    }

    /// A session with the engine's CPU threads (speech model, vocoder).
    pub fn open(&self, path: &Path) -> Result<Session, EngineError> {
        self.open_with(path, self.threads)
    }

    /// A single-threaded session (letter-to-sound runs on short words, where threads only add overhead).
    pub fn open_single_thread(&self, path: &Path) -> Result<Session, EngineError> {
        self.open_with(path, 1)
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
