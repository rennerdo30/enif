//! The child process: loads one ONNX speech or transcription model and serves it on loopback.
//!
//! Speech models (`OnnxTask::Speech`):
//! `GET /health`, `GET /v1/models`, `GET /props` (voices, sample rate, languages) and
//! `POST /v1/audio/speech` (OpenAI request; WAV or raw 16-bit PCM back). `POST /tts` is the same as
//! `/v1/audio/speech` (the path llama-server uses).
//!
//! Transcription models (`OnnxTask::Transcription`, e.g. Parakeet-TDT):
//! `POST /v1/audio/transcriptions`, `POST /v1/audio/translations`, and `POST /inference`
//! (multipart `file`, optional `response_format` and `language`).
//!
//! Arguments: [`OnnxServeArgs`](enif_core::onnx::OnnxServeArgs).

use std::net::SocketAddr;
use std::process::ExitCode;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use enif_core::onnx::{HEALTH_PATH, OnnxServeArgs as ServeArgs};
use enif_core::{OnnxFamily, OnnxFileKind, OnnxSpeechModel, classify_onnx_file};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::Semaphore;

use crate::kokoro;
use crate::parakeet::{ParakeetShared, ParakeetWorker, ResponseFormat, TranscriptionResult};
use crate::tiny_voca::{self, ACCENT_RANGE, SPEED_RANGE};
use crate::voices::{Voice, VoiceCatalog};
use crate::wav::{pcm16, wav};
use crate::{EngineError, OnnxDevice, SessionFactory, init_ort};

/// Longest TTS input accepted in one request, in characters.
const MAX_INPUT_CHARS: usize = 20_000;
/// Largest audio upload accepted by `/v1/audio/transcriptions` (128 MiB).
const MAX_AUDIO_UPLOAD_BYTES: usize = 128 * 1024 * 1024;
/// Runtime threads of the HTTP side (inference runs on blocking threads).
const HTTP_THREADS: usize = 2;
const PCM_CONTENT_TYPE: &str = "audio/pcm";
const WAV_CONTENT_TYPE: &str = "audio/wav";
const EXIT_USAGE: u8 = 2;

enum EngineBackend {
    TinyVoca {
        shared: Arc<tiny_voca::Shared>,
        voices: VoiceCatalog,
        workers: Vec<Arc<Mutex<tiny_voca::Worker>>>,
    },
    Kokoro {
        shared: Arc<kokoro::Shared>,
        voices: VoiceCatalog,
        workers: Vec<Arc<Mutex<kokoro::Worker>>>,
    },
    Parakeet {
        shared: Arc<ParakeetShared>,
        workers: Vec<Arc<Mutex<ParakeetWorker>>>,
    },
}

impl EngineBackend {
    fn sample_rate(&self) -> u32 {
        match self {
            Self::TinyVoca { shared, .. } => shared.sample_rate(),
            Self::Kokoro { shared, .. } => shared.sample_rate(),
            Self::Parakeet { shared, .. } => shared.sample_rate(),
        }
    }

    fn voices(&self) -> Option<&VoiceCatalog> {
        match self {
            Self::TinyVoca { voices, .. } | Self::Kokoro { voices, .. } => Some(voices),
            Self::Parakeet { .. } => None,
        }
    }

    fn has_voice(&self, speaker: &str) -> bool {
        match self {
            Self::TinyVoca { shared, .. } => shared.voice_index(speaker).is_some(),
            Self::Kokoro { shared, .. } => shared.has_voice(speaker),
            Self::Parakeet { .. } => false,
        }
    }
}

struct Engine {
    id: String,
    info: OnnxSpeechModel,
    backend: EngineBackend,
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
                    "{} is not an ONNX model this engine supports",
                    args.model.display()
                )));
            }
        };
        let sessions = SessionFactory::new(env, args.threads, device);
        let (backend, worker_count) = match info.family {
            OnnxFamily::TinyVocaGerman | OnnxFamily::TinyVocaEnglish => {
                let shared = tiny_voca::Shared::load(&args.model, &info)?;
                let workers = (0..args.parallel)
                    .map(|_| {
                        tiny_voca::Worker::load(
                            Arc::clone(&shared),
                            &args.model,
                            &info,
                            &sessions,
                            args.vocoder,
                        )
                        .map(|w| Arc::new(Mutex::new(w)))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let count = workers.len();
                let voices = VoiceCatalog::new(&info.voices, info.accent);
                (
                    EngineBackend::TinyVoca {
                        shared,
                        voices,
                        workers,
                    },
                    count,
                )
            }
            OnnxFamily::Kokoro => {
                let shared = kokoro::Shared::load(&args.model, &info)?;
                let workers = (0..args.parallel)
                    .map(|_| {
                        kokoro::Worker::load(Arc::clone(&shared), &args.model, &sessions)
                            .map(|w| Arc::new(Mutex::new(w)))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let count = workers.len();
                let voices = VoiceCatalog::new(&info.voices, false);
                (
                    EngineBackend::Kokoro {
                        shared,
                        voices,
                        workers,
                    },
                    count,
                )
            }
            OnnxFamily::ParakeetTdt => {
                let shared = ParakeetShared::load(&args.model, &info)?;
                let workers = (0..args.parallel)
                    .map(|_| {
                        ParakeetWorker::load(Arc::clone(&shared), &sessions)
                            .map(|w| Arc::new(Mutex::new(w)))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let count = workers.len();
                (EngineBackend::Parakeet { shared, workers }, count)
            }
        };
        Ok(Self {
            id: args.id.clone(),
            info,
            backend,
            permits: Semaphore::new(worker_count),
        })
    }

    async fn speak(
        &self,
        text: String,
        voice: &Voice,
        speed: f32,
        accent: f32,
    ) -> Result<Vec<f32>, EngineError> {
        if matches!(self.backend, EngineBackend::Parakeet { .. }) {
            return Err(EngineError::BadRequest(
                "this ONNX model serves audio transcription, not speech synthesis".into(),
            ));
        }
        let _permit = self
            .permits
            .acquire()
            .await
            .map_err(|e| EngineError::Model(e.to_string()))?;
        match &self.backend {
            EngineBackend::TinyVoca {
                shared, workers, ..
            } => {
                let Some(voice_index) = shared.voice_index(&voice.speaker) else {
                    return Err(EngineError::Model("voice not in the model".into()));
                };
                let options = tiny_voca::SpeakOptions {
                    voice: voice_index,
                    speed: speed.clamp(SPEED_RANGE.0, SPEED_RANGE.1),
                    accent: accent.clamp(ACCENT_RANGE.0, ACCENT_RANGE.1),
                };
                let workers = workers.clone();
                tokio::task::spawn_blocking(move || {
                    let mut worker = lock_idle_worker(&workers);
                    worker.speak(&text, options)
                })
                .await
                .map_err(|e| EngineError::Model(format!("synthesis stopped: {e}")))?
            }
            EngineBackend::Kokoro { workers, .. } => {
                let options = kokoro::SpeakOptions {
                    voice: voice.speaker.clone(),
                    speed: speed.clamp(kokoro::SPEED_RANGE.0, kokoro::SPEED_RANGE.1),
                };
                let workers = workers.clone();
                tokio::task::spawn_blocking(move || {
                    let mut worker = lock_idle_worker(&workers);
                    worker.speak(&text, &options)
                })
                .await
                .map_err(|e| EngineError::Model(format!("synthesis stopped: {e}")))?
            }
            EngineBackend::Parakeet { .. } => unreachable!(),
        }
    }

    async fn transcribe(
        &self,
        bytes: Vec<u8>,
        content_type: Option<String>,
        file_name: Option<String>,
        language: Option<String>,
    ) -> Result<TranscriptionResult, EngineError> {
        let EngineBackend::Parakeet { workers, .. } = &self.backend else {
            return Err(EngineError::BadRequest(
                "this ONNX model serves speech synthesis, not audio transcription".into(),
            ));
        };
        let _permit = self
            .permits
            .acquire()
            .await
            .map_err(|e| EngineError::Model(e.to_string()))?;
        let workers = workers.clone();
        tokio::task::spawn_blocking(move || {
            let mut worker = lock_idle_worker(&workers);
            worker.transcribe_bytes(
                &bytes,
                content_type.as_deref(),
                file_name.as_deref(),
                language.as_deref(),
            )
        })
        .await
        .map_err(|e| EngineError::Model(format!("transcription stopped: {e}")))?
    }
}

fn lock_idle_worker<W>(workers: &[Arc<Mutex<W>>]) -> std::sync::MutexGuard<'_, W> {
    let worker = workers.iter().find_map(|w| match w.try_lock() {
        Ok(guard) => Some(guard),
        Err(std::sync::TryLockError::Poisoned(p)) => Some(p.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    });
    match worker {
        Some(w) => w,
        None => workers[0].lock().unwrap_or_else(PoisonError::into_inner),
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
    let Some(voices) = engine.backend.voices() else {
        return error(
            StatusCode::BAD_REQUEST,
            "this ONNX model serves audio transcription, not speech synthesis",
        );
    };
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
    let Some(voice) = voices.resolve(requested) else {
        return error(StatusCode::INTERNAL_SERVER_ERROR, "the model has no voices");
    };
    if !engine.backend.has_voice(&voice.speaker) {
        return error(StatusCode::INTERNAL_SERVER_ERROR, "voice not in the model");
    }
    let speed = request.speed.unwrap_or(1.0);
    let accent = request.accent.or(voice.accent).unwrap_or_default();
    let started = Instant::now();
    let chars = input.chars().count();
    let audio = match engine.speak(input, voice, speed, accent).await {
        Ok(a) => a,
        Err(EngineError::BadRequest(m)) => return error(StatusCode::BAD_REQUEST, m),
        Err(e) => {
            tracing::error!("speech failed: {e}");
            return error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
    };
    let rate = engine.backend.sample_rate();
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

async fn transcriptions(State(engine): State<Arc<Engine>>, multipart: Multipart) -> Response {
    handle_transcription(engine, multipart, "transcribe").await
}

async fn translations(State(engine): State<Arc<Engine>>, multipart: Multipart) -> Response {
    handle_transcription(engine, multipart, "translate").await
}

async fn inference(State(engine): State<Arc<Engine>>, multipart: Multipart) -> Response {
    handle_transcription(engine, multipart, "transcribe").await
}

async fn handle_transcription(
    engine: Arc<Engine>,
    mut multipart: Multipart,
    default_task: &'static str,
) -> Response {
    if !matches!(engine.backend, EngineBackend::Parakeet { .. }) {
        return error(
            StatusCode::BAD_REQUEST,
            "this ONNX model serves speech synthesis, not audio transcription",
        );
    }

    let mut file_bytes: Option<Vec<u8>> = None;
    let mut file_name: Option<String> = None;
    let mut content_type: Option<String> = None;
    let mut response_format_raw: Option<String> = None;
    let mut language: Option<String> = None;
    let mut task = default_task;

    loop {
        let next = multipart.next_field().await;
        let field = match next {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => {
                return error(
                    StatusCode::BAD_REQUEST,
                    format!("invalid multipart body: {e}"),
                );
            }
        };
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "file" => {
                file_name = field.file_name().map(ToOwned::to_owned);
                content_type = field.content_type().map(ToOwned::to_owned);
                match field.bytes().await {
                    Ok(b) => file_bytes = Some(Vec::from(b)),
                    Err(e) => {
                        return error(
                            StatusCode::BAD_REQUEST,
                            format!("failed reading `file` field: {e}"),
                        );
                    }
                }
            }
            "response_format" => {
                if let Ok(text) = field.text().await {
                    response_format_raw = Some(text);
                }
            }
            "language" => {
                if let Ok(text) = field.text().await {
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        language = Some(trimmed.to_string());
                    }
                }
            }
            "translate" => {
                if let Ok(text) = field.text().await
                    && text.trim().eq_ignore_ascii_case("true")
                {
                    task = "translate";
                }
            }
            _ => {
                let _ = field.bytes().await;
            }
        }
    }

    if task == "translate" {
        return error(
            StatusCode::BAD_REQUEST,
            "Parakeet-TDT supports transcription only, not translation",
        );
    }

    let Some(bytes) = file_bytes.filter(|b| !b.is_empty()) else {
        return error(
            StatusCode::BAD_REQUEST,
            "`file` multipart field is required and must be non-empty",
        );
    };
    let format = match ResponseFormat::parse(response_format_raw.as_deref()) {
        Ok(f) => f,
        Err(EngineError::BadRequest(m)) => return error(StatusCode::BAD_REQUEST, m),
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    let started = Instant::now();
    let result = match engine
        .transcribe(bytes, content_type, file_name, language)
        .await
    {
        Ok(r) => r,
        Err(EngineError::BadRequest(m)) => return error(StatusCode::BAD_REQUEST, m),
        Err(e) => {
            tracing::error!("transcription failed: {e}");
            return error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
    };
    tracing::info!(
        task,
        audio_seconds = format!("{:.2}", result.duration),
        chars = result.text.chars().count(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "transcription done"
    );
    let body = result.format(format, task);
    ([(header::CONTENT_TYPE, format.content_type())], body).into_response()
}

async fn props(State(engine): State<Arc<Engine>>) -> Json<Value> {
    if let Some(voices) = engine.backend.voices() {
        Json(json!({
            "model": engine.id,
            "family": engine.info.family,
            "task": engine.info.task,
            "voices": voices.all().iter().map(|v| v.id.clone()).collect::<Vec<_>>(),
            "voice_details": voices.all(),
            "default_voice": voices.default_voice().map(|v| v.id.clone()),
            "sample_rate": engine.backend.sample_rate(),
            "languages": engine.info.languages(),
            "accent": engine.info.accent,
            "vocoder": engine.info.vocoder_path.is_some(),
        }))
    } else {
        Json(json!({
            "model": engine.id,
            "family": engine.info.family,
            "task": engine.info.task,
            "voices": [],
            "voice_details": [],
            "default_voice": null,
            "sample_rate": engine.backend.sample_rate(),
            "languages": engine.info.languages(),
            "accent": false,
            "vocoder": false,
        }))
    }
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
    let voice_count = engine
        .backend
        .voices()
        .map_or(0, |voices| voices.all().len());
    tracing::info!(
        model = %args.model.display(),
        family = engine.info.family.label(),
        task = ?engine.info.task,
        device = %args.device,
        voices = voice_count,
        vocoder = args.vocoder && engine.info.vocoder_path.is_some(),
        threads = args.threads,
        parallel = args.parallel,
        load_ms = started.elapsed().as_millis() as u64,
        "ONNX model loaded"
    );
    let engine = Arc::new(engine);
    let upload_routes = Router::new()
        .route("/v1/audio/transcriptions", post(transcriptions))
        .route("/v1/audio/translations", post(translations))
        .route("/inference", post(inference))
        .layer(DefaultBodyLimit::max(MAX_AUDIO_UPLOAD_BYTES));
    let app = Router::new()
        .route(HEALTH_PATH, get(health))
        .route("/v1/models", get(models))
        .route("/props", get(props))
        .route("/v1/audio/speech", post(speech))
        .route("/tts", post(speech))
        .merge(upload_routes)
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
