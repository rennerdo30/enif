//! The child process: loads one ONNX speech model and serves it on loopback.
//!
//! `GET /health`, `GET /v1/models`, `GET /props` (voices, sample rate, languages) and
//! `POST /v1/audio/speech` (OpenAI request; WAV or raw 16-bit PCM back). `POST /tts` is the same as
//! `/v1/audio/speech` (the path llama-server uses). Arguments: [`OnnxServeArgs`](enif_core::onnx::OnnxServeArgs).

use std::net::SocketAddr;
use std::process::ExitCode;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use enif_core::onnx::{HEALTH_PATH, OnnxServeArgs as ServeArgs};
use enif_core::{OnnxFileKind, OnnxSpeechModel, classify_onnx_file};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::Semaphore;

use crate::tiny_voca::{ACCENT_RANGE, SPEED_RANGE, Shared, SpeakOptions, Worker};
use crate::voices::VoiceCatalog;
use crate::wav::{pcm16, wav};
use crate::{EngineError, OnnxDevice, SessionFactory, init_ort};

/// Longest input accepted in one request, in characters.
const MAX_INPUT_CHARS: usize = 20_000;
/// Runtime threads of the HTTP side (synthesis runs on blocking threads).
const HTTP_THREADS: usize = 2;
const PCM_CONTENT_TYPE: &str = "audio/pcm";
const WAV_CONTENT_TYPE: &str = "audio/wav";
const EXIT_USAGE: u8 = 2;

struct Engine {
    id: String,
    info: OnnxSpeechModel,
    shared: Arc<Shared>,
    voices: VoiceCatalog,
    workers: Vec<Arc<Mutex<Worker>>>,
    permits: Semaphore,
}

impl Engine {
    fn load(args: &ServeArgs) -> Result<Self, EngineError> {
        let device = OnnxDevice::parse(&args.device).map_err(EngineError::Model)?;
        let env = init_ort(&args.ort_lib)?;
        tracing::info!(
            ort_lib = %args.ort_lib.display(),
            device = %device,
            "loaded ONNX Runtime dynamic library"
        );
        let info = match classify_onnx_file(&args.model) {
            OnnxFileKind::Speech(info) => *info,
            OnnxFileKind::Incomplete(missing) => {
                return Err(EngineError::Model(format!(
                    "{} is missing its {missing}",
                    args.model.display()
                )));
            }
            OnnxFileKind::Companion | OnnxFileKind::Unknown => {
                return Err(EngineError::Model(format!(
                    "{} is not an ONNX speech model this engine supports",
                    args.model.display()
                )));
            }
        };
        let shared = Shared::load(&args.model, &info)?;
        let sessions = SessionFactory::new(env, args.threads, device);
        let workers = (0..args.parallel)
            .map(|_| {
                Worker::load(
                    Arc::clone(&shared),
                    &args.model,
                    &info,
                    &sessions,
                    args.vocoder,
                )
                .map(|w| Arc::new(Mutex::new(w)))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            id: args.id.clone(),
            voices: VoiceCatalog::new(&info.voices, info.accent),
            info,
            shared,
            permits: Semaphore::new(workers.len()),
            workers,
        })
    }

    async fn speak(&self, text: String, options: SpeakOptions) -> Result<Vec<f32>, EngineError> {
        let _permit = self
            .permits
            .acquire()
            .await
            .map_err(|e| EngineError::Model(e.to_string()))?;
        let workers = self.workers.clone();
        tokio::task::spawn_blocking(move || {
            // A permit guarantees one idle worker.
            let worker = workers.iter().find_map(|w| match w.try_lock() {
                Ok(guard) => Some(guard),
                Err(std::sync::TryLockError::Poisoned(p)) => Some(p.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => None,
            });
            let mut worker = match worker {
                Some(w) => w,
                None => workers[0].lock().unwrap_or_else(PoisonError::into_inner),
            };
            worker.speak(&text, options)
        })
        .await
        .map_err(|e| EngineError::Model(format!("synthesis stopped: {e}")))?
    }
}

#[derive(Debug, Deserialize)]
struct SpeechRequest {
    input: Option<String>,
    #[serde(default)]
    voice: Option<Value>,
    #[serde(default)]
    speed: Option<f32>,
    #[serde(default)]
    response_format: Option<String>,
    /// Accent strength for accent models (0 = standard German, 1 = Austrian, up to 1.6).
    #[serde(default)]
    accent: Option<f32>,
}

fn error(status: StatusCode, message: impl Into<String>) -> Response {
    let kind = if status.is_client_error() {
        "invalid_request_error"
    } else {
        "server_error"
    };
    (
        status,
        Json(json!({"error": {"message": message.into(), "type": kind}})),
    )
        .into_response()
}

async fn speech(State(engine): State<Arc<Engine>>, body: axum::body::Bytes) -> Response {
    let request: SpeechRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => return error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
    };
    let Some(input) = request.input.filter(|t| !t.trim().is_empty()) else {
        return error(
            StatusCode::BAD_REQUEST,
            "`input` must be a non-empty string",
        );
    };
    if input.chars().count() > MAX_INPUT_CHARS {
        return error(
            StatusCode::BAD_REQUEST,
            format!("`input` is longer than {MAX_INPUT_CHARS} characters"),
        );
    }
    let requested = request
        .voice
        .as_ref()
        .and_then(|v| v.as_str().or_else(|| v["id"].as_str()));
    let Some(voice) = engine.voices.resolve(requested) else {
        return error(StatusCode::INTERNAL_SERVER_ERROR, "the model has no voices");
    };
    let Some(voice_index) = engine.shared.voice_index(&voice.speaker) else {
        return error(StatusCode::INTERNAL_SERVER_ERROR, "voice not in the model");
    };
    let options = SpeakOptions {
        voice: voice_index,
        speed: request
            .speed
            .unwrap_or(1.0)
            .clamp(SPEED_RANGE.0, SPEED_RANGE.1),
        accent: request
            .accent
            .or(voice.accent)
            .unwrap_or_default()
            .clamp(ACCENT_RANGE.0, ACCENT_RANGE.1),
    };
    let started = Instant::now();
    let chars = input.chars().count();
    let audio = match engine.speak(input, options).await {
        Ok(a) => a,
        Err(EngineError::BadRequest(m)) => return error(StatusCode::BAD_REQUEST, m),
        Err(e) => {
            tracing::error!("speech failed: {e}");
            return error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
    };
    let rate = engine.shared.sample_rate();
    tracing::info!(
        voice = %voice.id,
        chars,
        audio_seconds = format!("{:.2}", audio.len() as f64 / f64::from(rate)),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "speech done"
    );
    let pcm = request.response_format.as_deref() == Some("pcm");
    let (bytes, content_type) = if pcm {
        (pcm16(&audio), PCM_CONTENT_TYPE)
    } else {
        (wav(&audio, rate), WAV_CONTENT_TYPE)
    };
    ([(header::CONTENT_TYPE, content_type)], bytes).into_response()
}

async fn props(State(engine): State<Arc<Engine>>) -> Json<Value> {
    Json(json!({
        "model": engine.id,
        "family": engine.info.family,
        "voices": engine.voices.all().iter().map(|v| v.id.clone()).collect::<Vec<_>>(),
        "voice_details": engine.voices.all(),
        "default_voice": engine.voices.default_voice().map(|v| v.id.clone()),
        "sample_rate": engine.shared.sample_rate(),
        "languages": engine.info.languages(),
        "accent": engine.info.accent,
        "vocoder": engine.info.vocoder_path.is_some(),
    }))
}

async fn models(State(engine): State<Arc<Engine>>) -> Json<Value> {
    Json(
        json!({"object": "list", "data": [{"id": engine.id, "object": "model", "owned_by": "enif"}]}),
    )
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

fn init_logging() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .try_init();
}

/// Serves `args` until the process is stopped.
pub async fn run(args: ServeArgs) -> Result<(), EngineError> {
    let started = Instant::now();
    let load_args = args.clone();
    let engine = tokio::task::spawn_blocking(move || Engine::load(&load_args))
        .await
        .map_err(|e| EngineError::Model(e.to_string()))??;
    tracing::info!(
        model = %args.model.display(),
        family = engine.info.family.label(),
        device = %args.device,
        voices = engine.voices.all().len(),
        vocoder = args.vocoder && engine.info.vocoder_path.is_some(),
        threads = args.threads,
        parallel = args.parallel,
        load_ms = started.elapsed().as_millis() as u64,
        "ONNX speech model loaded"
    );
    let engine = Arc::new(engine);
    let app = Router::new()
        .route(HEALTH_PATH, get(health))
        .route("/v1/models", get(models))
        .route("/props", get(props))
        .route("/v1/audio/speech", post(speech))
        .route("/tts", post(speech))
        .with_state(engine);
    let addr: SocketAddr = format!("{}:{}", args.host, args.port)
        .parse()
        .map_err(|e| EngineError::Model(format!("listen address: {e}")))?;
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|e| EngineError::Model(format!("binding {addr}: {e}")))?;
    tracing::info!("listening on http://{addr}");
    axum::serve(listener, app)
        .await
        .map_err(|e| EngineError::Model(e.to_string()))
}

/// Entry point of the child process (arguments after `onnx-serve`).
pub fn main(args: Vec<String>) -> ExitCode {
    init_logging();
    let args = match ServeArgs::parse(&args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("onnx-serve: {e}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    if args.check {
        return match init_ort(&args.ort_lib) {
            Ok(_env) => {
                println!("onnxruntime ok ({})", ort::info());
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("onnx-serve: {e}");
                ExitCode::FAILURE
            }
        };
    }
    if let Err(e) = OnnxDevice::parse(&args.device) {
        eprintln!("onnx-serve: {e}");
        return ExitCode::from(EXIT_USAGE);
    }
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(HTTP_THREADS)
        .enable_all()
        .build()
    {
        Ok(r) => r,
        Err(e) => {
            eprintln!("onnx-serve: {e}");
            return ExitCode::FAILURE;
        }
    };
    match runtime.block_on(run(args)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            tracing::error!("{e}");
            ExitCode::FAILURE
        }
    }
}
