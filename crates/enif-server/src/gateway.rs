//! OpenAI-compatible inference gateway (`/v1/*`) plus the legacy `/enif/*` control routes used
//! by the `enif` CLI. Requests are admitted to model slots through the [`Scheduler`].

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{ConnectInfo, Multipart, State};
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use chrono::{DateTime, Utc};
use enif_core::{AppConfig, LoadPreset, LocalModel, Role};
use enif_hw::HardwareSnapshot;
use enif_runtime::{
    ConverterToolsStatus, Lease, LoadedSlotInfo, RuntimeBinary, RuntimeManager, ScheduleError,
    Scheduler, SchedulerSnapshot, SlotStatus, estimate_slot_vram_bytes,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{RwLock, broadcast};
use uuid::Uuid;

use crate::auth::{AuthError, AuthService, AuthSource, ClientInfo, Principal};
use crate::cluster::{self, Candidate, ClusterManager, NodeModel, Route};
use crate::forward::{self, Endpoint, InferenceCall, MultipartPart, UploadBody, UploadCall};
use crate::usage::UsageStore;

const MAX_REQUEST_LOGS: usize = 250;
const LOG_CHANNEL_CAPACITY: usize = 128;
const UPSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Seconds clients are told to wait after a queue timeout or a full queue.
pub(crate) const RETRY_AFTER_SECS: &str = "5";
/// Largest `/v1` request body: images and long agent conversations exceed axum's 2 MB default.
const MAX_INFERENCE_BODY_BYTES: usize = 64 * 1024 * 1024;
/// Characters of the spoken text kept in the request log.
const SPEECH_PREVIEW_CHARS: usize = 240;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RequestLogEntry {
    #[serde(skip)]
    pub local_generation: Option<u64>,
    #[serde(default)]
    pub previous_targets: Vec<String>,
    #[serde(default)]
    pub images: u64,
    pub audio_seconds: Option<f64>,
    pub id: Uuid,
    pub timestamp: DateTime<Utc>,
    pub method: String,
    pub path: String,
    pub model: String,
    pub status: u16,
    pub streaming: bool,
    pub duration_ms: u64,
    pub ttft_ms: Option<u64>,
    /// Time spent waiting in the model-swap queue (including the model load).
    #[serde(default)]
    pub queue_ms: Option<u64>,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub tokens_per_sec: Option<f64>,
    pub request_preview: String,
    pub response_preview: String,
    pub error: Option<String>,
    /// Cluster node that served the request (`None` = this server).
    #[serde(default)]
    pub node: Option<String>,
    /// Who sent the request: account name, `key:<name>` for API keys, or the client address.
    #[serde(default)]
    pub client: Option<String>,
    /// External provider that served the request.
    #[serde(default)]
    pub provider: Option<String>,
    /// Routing preset the client asked for.
    #[serde(default)]
    pub preset: Option<String>,
    /// Estimated cost (external providers with known prices).
    #[serde(default)]
    pub cost_usd: Option<f64>,
    /// Prompt tokens served from a cache (llama.cpp KV cache reuse or provider prompt caching).
    #[serde(default)]
    pub cached_tokens: Option<u64>,
    /// Prompt tokens written to a provider prompt cache.
    #[serde(default)]
    pub cache_write_tokens: Option<u64>,
    /// Prompt processing speed (tokens/s), when the backend reports it.
    #[serde(default)]
    pub prefill_tps: Option<f64>,
}

/// Identity attached to `/v1` requests by the auth middleware, for logs and statistics.
#[derive(Debug, Clone, Default)]
pub struct RequestClient(pub Option<String>);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnifStatusResponse {
    pub running: bool,
    pub host: String,
    pub port: u16,
    pub cors_enabled: bool,
    pub auth_enabled: bool,
    pub jit_load: bool,
    pub idle_ttl_secs: u64,
    pub local_models_count: usize,
    pub runtime: Option<RuntimeBinary>,
    pub hardware: HardwareSnapshot,
    pub slots: Vec<LoadedSlotInfo>,
    #[serde(default)]
    pub scheduler: SchedulerSnapshot,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub converter_tools: Option<ConverterToolsStatus>,
}

#[derive(Debug, Deserialize)]
pub struct LoadModelRequest {
    pub model_id: String,
    /// A complete preset that replaces the saved one for this load.
    #[serde(default)]
    pub preset: Option<LoadPreset>,
    /// Preset fields to change for this load, applied on top of the model's saved preset
    /// (e.g. `{"context_length": 32768}`); ignored when `preset` is given.
    #[serde(default)]
    pub overrides: Option<serde_json::Map<String, Value>>,
}

/// `saved` with the fields in `overrides` replaced.
pub(crate) fn apply_preset_overrides(
    saved: &LoadPreset,
    overrides: &serde_json::Map<String, Value>,
) -> Result<LoadPreset, String> {
    let mut value = serde_json::to_value(saved).map_err(|e| e.to_string())?;
    if let Some(obj) = value.as_object_mut() {
        for (key, v) in overrides {
            if !obj.contains_key(key) {
                return Err(format!("Unknown preset field '{key}'"));
            }
            obj.insert(key.clone(), v.clone());
        }
    }
    serde_json::from_value(value).map_err(|e| format!("Invalid preset override: {e}"))
}

#[derive(Debug, Deserialize)]
pub struct UnloadModelRequest {
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub all: bool,
}

/// Shared state of the gateway: configuration, model library, scheduler, telemetry, auth.
#[derive(Clone)]
pub struct ServerState {
    pub config: Arc<RwLock<AppConfig>>,
    pub models: Arc<RwLock<Vec<LocalModel>>>,
    pub runtime: RuntimeManager,
    pub scheduler: Scheduler,
    pub hardware: Arc<RwLock<HardwareSnapshot>>,
    pub http: reqwest::Client,
    pub logs: Arc<Mutex<VecDeque<RequestLogEntry>>>,
    pub log_tx: broadcast::Sender<RequestLogEntry>,
    pub idle_ttl_secs: Arc<AtomicU64>,
    pub startup_ready: Arc<AtomicBool>,
    pub startup_failed: Arc<AtomicBool>,
    pub auth: Arc<AuthService>,
    pub cluster: ClusterManager,
    pub usage: UsageStore,
}

impl ServerState {
    pub fn new(
        config: AppConfig,
        models: Vec<LocalModel>,
        hardware: HardwareSnapshot,
        runtime: RuntimeManager,
        auth: Arc<AuthService>,
    ) -> Self {
        let ttl = Arc::new(AtomicU64::new(config.server.idle_ttl_secs));
        let (log_tx, _) = broadcast::channel(LOG_CHANNEL_CAPACITY);
        let http = reqwest::Client::builder()
            .connect_timeout(UPSTREAM_CONNECT_TIMEOUT)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let scheduler = Scheduler::new(runtime.clone());
        scheduler.configure(&config, &hardware);
        Self {
            config: Arc::new(RwLock::new(config)),
            models: Arc::new(RwLock::new(models)),
            scheduler,
            runtime,
            hardware: Arc::new(RwLock::new(hardware)),
            http,
            logs: Arc::new(Mutex::new(VecDeque::with_capacity(MAX_REQUEST_LOGS))),
            log_tx,
            idle_ttl_secs: ttl,
            startup_ready: Arc::new(AtomicBool::new(true)),
            startup_failed: Arc::new(AtomicBool::new(false)),
            auth,
            cluster: ClusterManager::new(),
            usage: UsageStore::in_memory(),
        }
    }

    pub fn set_startup_ready(&self, ready: bool) {
        self.startup_ready.store(ready, Ordering::Release);
    }

    pub fn set_startup_failed(&self, failed: bool) {
        self.startup_failed.store(failed, Ordering::Release);
    }

    /// Readiness response for RunPod load-balancing serverless and container probes.
    pub fn ping_response(&self) -> Response {
        if self.startup_failed.load(Ordering::Acquire) {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({ "status": "error" })),
            )
                .into_response();
        }
        if !self.startup_ready.load(Ordering::Acquire) {
            return StatusCode::NO_CONTENT.into_response();
        }
        (StatusCode::OK, Json(json!({ "status": "healthy" }))).into_response()
    }

    pub fn record_log(&self, entry: RequestLogEntry) {
        if let Some(generation) = entry.local_generation {
            self.scheduler.observe(
                &entry.model,
                generation,
                (200..300).contains(&entry.status) && entry.error.is_none(),
                entry.error.as_deref(),
                entry
                    .duration_ms
                    .saturating_sub(entry.queue_ms.unwrap_or_default()),
                entry.tokens_per_sec,
            );
        }
        self.usage.record(&entry);
        if let Ok(mut guard) = self.logs.lock() {
            if guard.len() >= MAX_REQUEST_LOGS {
                guard.pop_front();
            }
            guard.push_back(entry.clone());
        }
        let _ = self.log_tx.send(entry);
    }

    pub fn recent_logs(&self) -> Vec<RequestLogEntry> {
        self.logs
            .lock()
            .map(|q| q.iter().rev().cloned().collect())
            .unwrap_or_default()
    }

    pub fn clear_logs(&self) {
        if let Ok(mut q) = self.logs.lock() {
            q.clear();
        }
    }

    /// Resolves a local model by id and loads it through the scheduler queue.
    pub async fn load_model(
        &self,
        model_id: &str,
        preset: Option<LoadPreset>,
    ) -> Result<LoadedSlotInfo, String> {
        let model = {
            let models = self.models.read().await;
            find_local_model(&models, model_id).cloned()
        }
        .ok_or_else(|| format!("Local model '{model_id}' not found"))?;
        let cfg = self.config.read().await.clone();
        let hw = self.hardware.read().await.clone();
        let preset = preset.unwrap_or_else(|| cfg.preset_for(&model.id));
        self.scheduler
            .load(&model, preset, &cfg, &hw)
            .await
            .map_err(|e| e.to_string())
    }

    /// Authenticates a request for management access (`/enif/*`, `/api/*`).
    pub async fn principal(
        &self,
        method: &axum::http::Method,
        headers: &HeaderMap,
        peer: SocketAddr,
    ) -> Result<(Principal, ClientInfo), AuthError> {
        let cfg = self.config.read().await;
        let client = ClientInfo::from_request(peer, headers, &cfg.web);
        let principal = self
            .auth
            .authenticate(method, headers, &client, &cfg)?
            .ok_or(AuthError::Unauthenticated)?;
        Ok((principal, client))
    }
}

/// Verbatim `llama-server` arguments, RPC worker addresses, and MLX distributed hostfiles can
/// write files, rebind backends, or reach arbitrary hosts, so only admins may change them;
/// operators may load with values an admin already saved.
pub fn extra_args_allowed(role: Option<Role>, saved: &LoadPreset, requested: &LoadPreset) -> bool {
    role.is_some_and(|r| r >= Role::Admin)
        || (requested.extra_args == saved.extra_args
            && requested.rpc_servers == saved.rpc_servers
            && requested.mlx_distributed == saved.mlx_distributed)
}

/// OpenAI-compatible inference routes (`/v1`); the caller may add CORS to these only.
pub fn inference_routes(state: ServerState) -> Router {
    Router::new()
        .route("/v1/models", get(handle_list_models))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/completions", post(handle_completions))
        .route("/v1/embeddings", post(handle_embeddings))
        .route("/v1/rerank", post(handle_rerank))
        .route("/v1/reranking", post(handle_rerank))
        .route(
            "/v1/audio/transcriptions",
            post(handle_audio_transcriptions),
        )
        .route("/v1/audio/translations", post(handle_audio_translations))
        .route("/v1/audio/speech", post(handle_audio_speech))
        .route("/v1/realtime", get(crate::realtime::handle_realtime))
        .route("/v1/images/generations", post(handle_images_generations))
        .route("/v1/images/edits", post(handle_images_edits))
        .route("/v1/responses", post(handle_responses_shim))
        .route("/v1/messages", post(handle_anthropic_messages))
        .route(
            "/v1/messages/count_tokens",
            post(handle_anthropic_count_tokens),
        )
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            inference_auth_middleware,
        ))
        .layer(axum::extract::DefaultBodyLimit::max(
            MAX_INFERENCE_BODY_BYTES,
        ))
        .with_state(state)
}

/// Health check and the `/enif/*` control routes used by the CLI (never CORS-enabled).
pub fn control_routes(state: ServerState) -> Router {
    Router::new()
        .route("/enif/status", get(handle_status))
        .route("/enif/logs", get(handle_logs))
        .route("/enif/models", get(handle_models))
        .route("/enif/models/load", post(handle_load_model))
        .route("/enif/models/unload", post(handle_unload_model))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            control_auth_middleware,
        ))
        .route("/health", get(handle_health))
        .route("/ping", get(handle_ping))
        .with_state(state)
}

/// Minimal unauthenticated health listener (`/ping` and `/health`) for dedicated health ports.
pub fn health_routes(state: ServerState) -> Router {
    Router::new()
        .route("/ping", get(handle_ping))
        .route("/health", get(handle_health))
        .with_state(state)
}

async fn inference_auth_middleware(
    State(state): State<ServerState>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    mut req: Request<Body>,
    next: Next,
) -> Response {
    if req.method() == axum::http::Method::OPTIONS {
        return next.run(req).await;
    }
    let decision = {
        let cfg = state.config.read().await;
        let client = ClientInfo::from_request(peer, req.headers(), &cfg.web);
        let required = state.auth.inference_auth_required(&cfg);
        // First-run loopback trust covers management only; configured inference keys always apply.
        let principal = state
            .auth
            .authenticate(req.method(), req.headers(), &client, &cfg)
            .map(|p| p.filter(|p| p.source != AuthSource::LocalTrust));
        // Statistics group requests by account or key, falling back to the client address.
        let label = |p: Option<&Principal>| {
            RequestClient(Some(
                p.map_or_else(|| client.ip.to_string(), |p| p.username.clone()),
            ))
        };
        match principal {
            Ok(Some(p)) if p.may_infer() => Ok(label(Some(&p))),
            // An open /v1 serves everyone: clients that must send some key (placeholder values),
            // unknown keys and viewer sessions are served like anonymous requests.
            Ok(Some(p)) if !required => Ok(label(Some(&p))),
            _ if !required => Ok(label(None)),
            Ok(Some(_)) => Err((StatusCode::FORBIDDEN, "This API key may not run inference")),
            Ok(None) => Err((StatusCode::UNAUTHORIZED, "Invalid or missing API key")),
            Err(AuthError::Csrf) => Err((StatusCode::FORBIDDEN, "Missing or invalid CSRF token")),
            Err(_) => Err((StatusCode::UNAUTHORIZED, "Invalid or missing API key")),
        }
    };
    match decision {
        Ok(client) => {
            req.extensions_mut().insert(client);
            next.run(req).await
        }
        Err((status, msg)) => openai_error(status, msg, "authentication_error"),
    }
}

async fn control_auth_middleware(
    State(state): State<ServerState>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    mut req: Request<Body>,
    next: Next,
) -> Response {
    let min_role = if req.method() == axum::http::Method::GET {
        Role::Viewer
    } else {
        Role::Operator
    };
    match state.principal(req.method(), req.headers(), peer).await {
        Ok((p, _)) if p.require(min_role).is_ok() => {
            req.extensions_mut().insert(p);
            next.run(req).await
        }
        Ok(_) => openai_error(
            StatusCode::FORBIDDEN,
            "Your role does not allow this action",
            "permission_error",
        ),
        Err(err) => openai_error(
            StatusCode::UNAUTHORIZED,
            &err.to_string(),
            "authentication_error",
        ),
    }
}

async fn handle_health() -> Json<Value> {
    Json(json!({ "status": "ok", "service": "enif" }))
}

async fn handle_ping(State(state): State<ServerState>) -> Response {
    state.ping_response()
}

async fn handle_status(State(state): State<ServerState>) -> Json<EnifStatusResponse> {
    let cfg = state.config.read().await.clone();
    let hw = state.hardware.read().await.clone();
    let slots = state.runtime.list_slots().await;
    let local_models_count = state.models.read().await.len();
    let runtime = state.runtime.discover(&cfg, &hw);
    let converter_tools = Some(enif_runtime::discover_converter_tools(&cfg, &hw));

    Json(EnifStatusResponse {
        running: true,
        auth_enabled: state.auth.inference_auth_required(&cfg),
        host: cfg.server.host,
        port: cfg.server.port,
        cors_enabled: cfg.server.cors_enabled,
        jit_load: cfg.server.jit_load,
        idle_ttl_secs: state.idle_ttl_secs.load(Ordering::Relaxed),
        local_models_count,
        runtime,
        hardware: hw,
        slots,
        scheduler: state.scheduler.snapshot(),
        converter_tools,
    })
}

async fn handle_logs(State(state): State<ServerState>) -> Json<Vec<RequestLogEntry>> {
    Json(state.recent_logs())
}

/// Local model library with estimated VRAM per model (polled by cluster masters).
async fn handle_models(State(state): State<ServerState>) -> Json<Vec<NodeModel>> {
    let cfg = state.config.read().await.clone();
    let hw = state.hardware.read().await.clone();
    let backend = state
        .runtime
        .discover(&cfg, &hw)
        .map_or(hw.recommended_backend, |r| r.backend);
    let models = state.models.read().await;
    Json(
        models
            .iter()
            .map(|m| NodeModel {
                id: m.id.clone(),
                display_name: m.display_name.clone(),
                total_bytes: m.total_bytes,
                estimated_vram_bytes: estimate_slot_vram_bytes(
                    m,
                    &cfg.preset_for(&m.id),
                    backend,
                    hw.total_vram_bytes(),
                    hw.ram_available_bytes,
                ),
            })
            .collect(),
    )
}

async fn handle_load_model(
    State(state): State<ServerState>,
    Extension(principal): Extension<Principal>,
    Json(req): Json<LoadModelRequest>,
) -> Response {
    // Resolve partial names first so the saved preset of the right model is used.
    let model_id = {
        let models = state.models.read().await;
        find_local_model(&models, &req.model_id).map(|m| m.id.clone())
    };
    let Some(model_id) = model_id else {
        return openai_error(
            StatusCode::NOT_FOUND,
            &format!(
                "No local model matches '{}', or several do; use the full model id",
                req.model_id
            ),
            "model_not_found",
        );
    };
    let saved = state.config.read().await.preset_for(&model_id);
    let preset = match (req.preset, req.overrides) {
        (Some(p), _) => Some(p),
        (None, Some(o)) => match apply_preset_overrides(&saved, &o) {
            Ok(p) => Some(p),
            Err(msg) => {
                return openai_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error");
            }
        },
        (None, None) => None,
    };
    if let Some(preset) = &preset
        && !extra_args_allowed(principal.role, &saved, preset)
    {
        return openai_error(
            StatusCode::FORBIDDEN,
            "Only admins may change extra llama-server arguments",
            "permission_error",
        );
    }
    match state.load_model(&model_id, preset).await {
        Ok(slot) => (StatusCode::OK, Json(slot)).into_response(),
        Err(err) => openai_error(StatusCode::INTERNAL_SERVER_ERROR, &err, "server_error"),
    }
}

async fn handle_unload_model(
    State(state): State<ServerState>,
    Json(req): Json<UnloadModelRequest>,
) -> Response {
    if req.all {
        state.scheduler.unload_all().await;
        return (StatusCode::OK, Json(json!({ "unloaded": "all" }))).into_response();
    }
    let Some(id) = req.model_id else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "Provide `model_id` or `all: true`",
            "invalid_request_error",
        );
    };
    match state.scheduler.unload(&id).await {
        Ok(()) => (StatusCode::OK, Json(json!({ "unloaded": id }))).into_response(),
        Err(err) => openai_error(
            StatusCode::NOT_FOUND,
            &err.to_string(),
            "invalid_request_error",
        ),
    }
}

async fn handle_list_models(State(state): State<ServerState>) -> Json<Value> {
    let slots = state.runtime.list_slots().await;
    let jit_load = state.config.read().await.server.jit_load;
    let local_models = state.models.read().await.clone();

    let mut data = Vec::new();
    for slot in &slots {
        if slot.status == SlotStatus::Ready {
            data.push(json!({
                "id": slot.model_id,
                "object": "model",
                "created": slot.loaded_at.timestamp(),
                "owned_by": "enif",
                "enif_state": "loaded",
            }));
        }
    }

    if jit_load {
        for m in local_models {
            if !slots.iter().any(|s| s.model_id == m.id) {
                data.push(json!({
                    "id": m.id,
                    "object": "model",
                    "created": m.modified_at.map_or(0, |t| t.timestamp()),
                    "owned_by": "enif",
                    "enif_state": "available_jit",
                }));
            }
        }
    }

    if state.config.read().await.cluster.enabled {
        for (id, nodes) in state.cluster.remote_models().await {
            if !data.iter().any(|d| d["id"] == id.as_str()) {
                data.push(json!({
                    "id": id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "enif",
                    "enif_state": "cluster",
                    "enif_nodes": nodes,
                }));
            }
        }
    }

    let cfg = state.config.read().await.clone();
    for preset in cfg
        .presets
        .iter()
        .filter(|p| p.enabled && !p.name.is_empty())
    {
        data.push(json!({
            "id": preset.name,
            "object": "model",
            "created": 0,
            "owned_by": "enif",
            "enif_state": "preset",
            "enif_targets": preset.targets,
        }));
    }
    for provider in cfg.providers.iter().filter(|p| p.enabled) {
        for model in &provider.models {
            data.push(json!({
                "id": format!("{}/{}", provider.name, model.id),
                "object": "model",
                "created": 0,
                "owned_by": provider.name,
                "enif_state": "provider",
            }));
        }
    }

    Json(json!({
        "object": "list",
        "data": data,
    }))
}

async fn handle_chat_completions(
    State(state): State<ServerState>,
    Extension(client): Extension<RequestClient>,
    Json(payload): Json<Value>,
) -> Response {
    let call = InferenceCall::openai("/v1/chat/completions", Endpoint::Chat, payload, client.0);
    forward::run(&state, call).await
}

async fn handle_completions(
    State(state): State<ServerState>,
    Extension(client): Extension<RequestClient>,
    Json(payload): Json<Value>,
) -> Response {
    let call = InferenceCall::openai("/v1/completions", Endpoint::Completions, payload, client.0);
    forward::run(&state, call).await
}

async fn handle_embeddings(
    State(state): State<ServerState>,
    Extension(client): Extension<RequestClient>,
    Json(payload): Json<Value>,
) -> Response {
    let call = InferenceCall::openai("/v1/embeddings", Endpoint::Embeddings, payload, client.0);
    forward::run(&state, call).await
}

async fn handle_rerank(
    State(state): State<ServerState>,
    Extension(client): Extension<RequestClient>,
    Json(payload): Json<Value>,
) -> Response {
    let call = InferenceCall::openai("/v1/rerank", Endpoint::Rerank, payload, client.0);
    forward::run(&state, call).await
}

async fn handle_images_generations(
    State(state): State<ServerState>,
    Extension(client): Extension<RequestClient>,
    Json(payload): Json<Value>,
) -> Response {
    let call = InferenceCall::openai(
        "/v1/images/generations",
        Endpoint::ImagesGenerations,
        payload,
        client.0,
    );
    forward::run(&state, call).await
}

async fn parse_multipart(
    mut multipart: Multipart,
) -> Result<(String, String, Vec<MultipartPart>), Response> {
    let mut parts = Vec::new();
    let mut model = String::new();
    let mut prompt = String::new();
    let mut file_label = String::new();
    while let Some(field) = multipart.next_field().await.map_err(|err| {
        openai_error(
            StatusCode::BAD_REQUEST,
            &format!("Invalid multipart body: {err}"),
            "invalid_request_error",
        )
    })? {
        let name = field.name().unwrap_or_default().to_string();
        let file_name = field.file_name().map(ToOwned::to_owned);
        let content_type = field.content_type().map(ToOwned::to_owned);
        let bytes = field.bytes().await.map_err(|err| {
            openai_error(
                StatusCode::BAD_REQUEST,
                &format!("Failed reading multipart field '{name}': {err}"),
                "invalid_request_error",
            )
        })?;
        if name == "model" {
            model = String::from_utf8_lossy(&bytes).trim().to_string();
        } else if name == "prompt" {
            prompt = String::from_utf8_lossy(&bytes).trim().to_string();
        } else if let Some(fname) = &file_name
            && file_label.is_empty()
        {
            file_label = format!("{fname} ({} B)", bytes.len());
        }
        parts.push(MultipartPart {
            name,
            file_name,
            content_type,
            bytes,
        });
    }
    let preview = if !prompt.is_empty() {
        truncate_preview(&prompt, 240)
    } else if !file_label.is_empty() {
        truncate_preview(&file_label, 240)
    } else {
        String::new()
    };
    Ok((model, preview, parts))
}

async fn handle_audio_transcriptions(
    State(state): State<ServerState>,
    Extension(client): Extension<RequestClient>,
    multipart: Multipart,
) -> Response {
    let (model, preview, parts) = match parse_multipart(multipart).await {
        Ok(parsed) => parsed,
        Err(resp) => return resp,
    };
    forward::run_upload(
        &state,
        UploadCall {
            path: "/v1/audio/transcriptions",
            endpoint: Endpoint::AudioTranscriptions,
            model,
            preview,
            body: UploadBody::Multipart(parts),
            client: client.0,
        },
    )
    .await
}

async fn handle_audio_translations(
    State(state): State<ServerState>,
    Extension(client): Extension<RequestClient>,
    multipart: Multipart,
) -> Response {
    let (model, preview, parts) = match parse_multipart(multipart).await {
        Ok(parsed) => parsed,
        Err(resp) => return resp,
    };
    forward::run_upload(
        &state,
        UploadCall {
            path: "/v1/audio/translations",
            endpoint: Endpoint::AudioTranslations,
            model,
            preview,
            body: UploadBody::Multipart(parts),
            client: client.0,
        },
    )
    .await
}

async fn handle_images_edits(
    State(state): State<ServerState>,
    Extension(client): Extension<RequestClient>,
    multipart: Multipart,
) -> Response {
    let (model, preview, parts) = match parse_multipart(multipart).await {
        Ok(parsed) => parsed,
        Err(resp) => return resp,
    };
    forward::run_upload(
        &state,
        UploadCall {
            path: "/v1/images/edits",
            endpoint: Endpoint::ImagesEdits,
            model,
            preview,
            body: UploadBody::Multipart(parts),
            client: client.0,
        },
    )
    .await
}

/// OpenAI Speech API: text in, an audio file out (llama.cpp TTS model or provider).
async fn handle_audio_speech(
    State(state): State<ServerState>,
    Extension(client): Extension<RequestClient>,
    Json(payload): Json<Value>,
) -> Response {
    let input = payload
        .get("input")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if input.trim().is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "'input' must be a non-empty string.",
            "invalid_request_error",
        );
    }
    let model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let preview = truncate_preview(input, SPEECH_PREVIEW_CHARS);
    forward::run_upload(
        &state,
        UploadCall {
            path: "/v1/audio/speech",
            endpoint: Endpoint::AudioSpeech,
            model,
            preview,
            body: UploadBody::Json(payload),
            client: client.0,
        },
    )
    .await
}

/// Anthropic Messages API (`/v1/messages`): streaming, tools and images, for any target.
async fn handle_anthropic_messages(
    State(state): State<ServerState>,
    Extension(client): Extension<RequestClient>,
    Json(payload): Json<Value>,
) -> Response {
    forward::run(&state, InferenceCall::anthropic(payload, client.0)).await
}

/// Anthropic `count_tokens`: an estimate (clients use it to decide when to compact context).
async fn handle_anthropic_count_tokens(Json(payload): Json<Value>) -> Json<Value> {
    let openai = crate::translate::anthropic::request_to_openai(&payload);
    Json(json!({ "input_tokens": forward::estimate_prompt_tokens(&openai) }))
}

/// OpenAI `/v1/responses` compatibility shim mapped onto chat completions (non-streaming).
async fn handle_responses_shim(
    State(state): State<ServerState>,
    Extension(client): Extension<RequestClient>,
    Json(payload): Json<Value>,
) -> Response {
    let model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let mut messages = Vec::new();
    if let Some(inst) = payload.get("instructions").and_then(Value::as_str) {
        messages.push(json!({ "role": "system", "content": inst }));
    }
    match payload.get("input") {
        Some(Value::String(s)) => messages.push(json!({ "role": "user", "content": s })),
        Some(Value::Array(items)) => {
            for item in items {
                if item["type"] == "function_call" {
                    let tool = json!({"type":"function","id":item["call_id"],
                        "function":{"name":item["name"],"arguments":item["arguments"]}});
                    if let Some(calls) = messages
                        .last_mut()
                        .and_then(|m| m.get_mut("tool_calls"))
                        .and_then(Value::as_array_mut)
                    {
                        calls.push(tool);
                    } else {
                        messages
                            .push(json!({"role":"assistant","content":null,"tool_calls":[tool]}));
                    }
                    continue;
                }
                if item["type"] == "function_call_output" {
                    messages.push(json!({"role":"tool","tool_call_id":item["call_id"],"content":item["output"]}));
                    continue;
                }
                if let Some(role) = item.get("role").and_then(Value::as_str)
                    && let Some(content) = item.get("content")
                {
                    messages.push(json!({ "role": role, "content": content }));
                }
            }
        }
        _ => {}
    }
    let mut chat_body = json!({ "model": model, "messages": messages, "stream": false });
    if let Some(effort) = payload
        .pointer("/reasoning/effort")
        .or_else(|| payload.get("reasoning_effort"))
    {
        chat_body["reasoning_effort"] = effort.clone();
    }
    if let Some(tools) = payload["tools"].as_array() {
        chat_body["tools"] = Value::Array(
            tools
                .iter()
                .map(|tool| {
                    if tool["type"] == "function" && tool.get("function").is_none() {
                        let mut function = tool.clone();
                        if let Some(obj) = function.as_object_mut() {
                            obj.remove("type");
                        }
                        json!({"type":"function","function":function})
                    } else {
                        tool.clone()
                    }
                })
                .collect(),
        );
    }
    if let Some(t) = payload.get("temperature") {
        chat_body["temperature"] = t.clone();
    }
    if let Some(m) = payload.get("max_output_tokens") {
        chat_body["max_tokens"] = m.clone();
    }
    let call = InferenceCall::openai("/v1/responses", Endpoint::Chat, chat_body, client.0);
    let resp = forward::run(&state, call).await;
    if !resp.status().is_success() {
        return resp;
    }
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap_or_default();
    let body: Value = serde_json::from_slice(&bytes).unwrap_or_default();
    let text = body
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let input = body
        .pointer("/usage/prompt_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output = body
        .pointer("/usage/completion_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let mut items = Vec::new();
    if let Some(calls) = body
        .pointer("/choices/0/message/tool_calls")
        .and_then(Value::as_array)
    {
        for call in calls {
            items.push(json!({"type":"function_call","status":"completed","id":format!("fc_{}",Uuid::new_v4().simple()),
                "call_id":call["id"],"name":call["function"]["name"],"arguments":call["function"]["arguments"]}));
        }
    }
    if !text.is_empty() || items.is_empty() {
        items.insert(0,json!({"type":"message","role":"assistant","content":[{"type":"output_text","text":text}]}));
    }
    let out = json!({
        "id": format!("resp_{}", Uuid::new_v4().simple()),
        "object": "response",
        "created_at": Utc::now().timestamp(),
        "status": "completed",
        "model": body.get("model").cloned().unwrap_or_else(|| json!(model)),
        "output": items,
        "output_text": text,
        "usage": { "input_tokens": input, "output_tokens": output, "total_tokens": input + output }
    });
    (status, Json(out)).into_response()
}

/// Where a request is sent: a local `llama-server` slot (holding a scheduler lease) or a cluster
/// worker (counted as forwarding). Dropping it releases the slot or the forwarding count.
pub(crate) struct Upstream {
    pub(crate) base: String,
    pub(crate) model_id: String,
    pub(crate) bearer: Option<String>,
    pub(crate) node: Option<String>,
    pub(crate) queue_ms: Option<u64>,
    pub(crate) _lease: Option<Lease>,
    _forwarding: Option<cluster::Forwarding>,
}

/// Picks this server or a worker for `requested_model` (cluster mode), then admits locally if
/// this server wins. `exclude` lists workers that already failed for this request. A conversation
/// goes back to the node that served its earlier turns while that node still has the model ready,
/// so its prompt cache is reused.
pub(crate) async fn resolve_upstream(
    state: &ServerState,
    endpoint: Endpoint,
    requested_model: &str,
    exclude: &[String],
    conversation: Option<u64>,
) -> Result<Upstream, Response> {
    let requested = requested_model.trim();
    let cfg = state.config.read().await.clone();
    if cfg.cluster.enabled && !requested.is_empty() && requested != "default" {
        let mut candidates = state.cluster.node_candidates(requested, exclude).await;
        if cfg.cluster.serve_locally
            && let Some(local) = local_candidate(state, &cfg, requested).await
        {
            candidates.push(local);
        }
        state.cluster.apply_affinity(conversation, &mut candidates);
        let chosen = cluster::choose(&candidates).map(|c| c.route.clone());
        if let Some(route) = &chosen {
            state.cluster.remember_affinity(conversation, route);
        }
        match chosen {
            Some(Route::Node {
                name,
                url,
                api_key,
                model_id,
            }) => {
                return Ok(Upstream {
                    base: url,
                    model_id,
                    bearer: api_key,
                    _forwarding: Some(state.cluster.begin_forwarding(&name)),
                    node: Some(name),
                    queue_ms: None,
                    _lease: None,
                });
            }
            Some(Route::Local) => {}
            None if !cfg.cluster.serve_locally => {
                return Err(openai_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    &format!("No online cluster node offers model '{requested}'."),
                    "model_not_found",
                ));
            }
            None => {}
        }
    }
    let (lease, queue_ms) = resolve_or_jit_load(state, requested_model, endpoint.task()).await?;
    state.runtime.touch_slot(lease.model_id()).await;
    Ok(Upstream {
        base: lease.upstream_base_url().to_string(),
        model_id: lease.model_id().to_string(),
        bearer: None,
        node: None,
        queue_ms,
        _lease: Some(lease),
        _forwarding: None,
    })
}

/// This server as a routing candidate, if it has the model.
async fn local_candidate(state: &ServerState, cfg: &AppConfig, model: &str) -> Option<Candidate> {
    let local = {
        let models = state.models.read().await;
        find_local_model(&models, model).cloned()
    }?;
    let hw = state.hardware.read().await.clone();
    let backend = state
        .runtime
        .discover(cfg, &hw)
        .map_or(hw.recommended_backend, |r| r.backend);
    let vram = estimate_slot_vram_bytes(
        &local,
        &cfg.preset_for(&local.id),
        backend,
        hw.total_vram_bytes(),
        hw.ram_available_bytes,
    );
    let mut snapshot = state.scheduler.snapshot();
    snapshot.max_loaded_models = cfg.server.max_loaded_models;
    if !cfg.server.vram_aware_scheduling {
        snapshot.vram_budget_bytes = None;
    }
    let hardware = cfg.server.vram_aware_scheduling.then_some(&hw);
    let (phase, running_on_model, running_total, queued, fits) =
        cluster::candidate_facts(&snapshot, hardware, &local.id, vram);
    Some(Candidate {
        route: Route::Local,
        phase,
        running_on_model,
        running_total,
        queued,
        fits,
        latency_ms: 0,
        affinity: false,
    })
}

/// Admits the request to a slot for `requested_model`, loading or swapping models through the
/// scheduler queue when needed. Returns the lease and how long the request waited, if it queued.
async fn resolve_or_jit_load(
    state: &ServerState,
    requested_model: &str,
    task: &str,
) -> Result<(Lease, Option<u64>), Response> {
    let trimmed = requested_model.trim();

    if trimmed.is_empty() || trimmed == "default" {
        return state
            .scheduler
            .acquire_default(task)
            .map(|lease| (lease, None))
            .ok_or_else(|| {
                openai_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    &format!("No ready model for {task}. Load a compatible model first."),
                    "model_not_loaded",
                )
            });
    }

    let incompatible = || {
        openai_error(
            StatusCode::BAD_REQUEST,
            &format!("Model '{trimmed}' does not serve {task}."),
            "incompatible_model",
        )
    };
    if let Some(lease) = state.scheduler.try_acquire_loaded(trimmed) {
        if lease.task() != task {
            return Err(incompatible());
        }
        return Ok((lease, None));
    }
    let slots = state.runtime.list_slots().await;
    if let Some(slot) = slots.iter().find(|s| {
        s.model_id.eq_ignore_ascii_case(trimmed) || s.display_name.eq_ignore_ascii_case(trimmed)
    }) && let Some(lease) = state.scheduler.try_acquire_loaded(&slot.model_id)
    {
        if lease.task() != task {
            return Err(incompatible());
        }
        return Ok((lease, None));
    }

    let cfg = state.config.read().await.clone();
    let local = {
        let models = state.models.read().await;
        find_local_model(&models, trimmed).cloned()
    };
    let Some(model) = local else {
        return Err(openai_error(
            StatusCode::NOT_FOUND,
            &format!("Model '{trimmed}' was not found in the Enif model library."),
            "model_not_found",
        ));
    };
    // A loaded model that is draining or reloading queues even when JIT loading is off.
    let known = slots.iter().any(|s| s.model_id == model.id);
    if !cfg.server.jit_load && !known {
        return Err(openai_error(
            StatusCode::NOT_FOUND,
            &format!(
                "Model '{}' is not loaded. Load it in Enif or enable load-on-request.",
                model.id
            ),
            "model_not_found",
        ));
    }
    let hw = state.hardware.read().await.clone();
    let preset = cfg.preset_for(&model.id);
    if model.task(&preset) != task {
        return Err(incompatible());
    }
    let started = Instant::now();
    match state.scheduler.acquire(&model, preset, &cfg, &hw).await {
        Ok(lease) => Ok((lease, Some(elapsed_ms(started)))),
        Err(err) => Err(schedule_error_response(&err)),
    }
}

fn schedule_error_response(err: &ScheduleError) -> Response {
    let (status, kind) = match err {
        ScheduleError::QueueFull(_) => (StatusCode::TOO_MANY_REQUESTS, "rate_limit_error"),
        ScheduleError::QueueTimeout { .. } => (StatusCode::SERVICE_UNAVAILABLE, "server_error"),
        ScheduleError::LoadFailed(_) => (StatusCode::SERVICE_UNAVAILABLE, "server_error"),
    };
    let mut resp = openai_error(status, &err.to_string(), kind);
    if !matches!(err, ScheduleError::LoadFailed(_)) {
        resp.headers_mut().insert(
            header::RETRY_AFTER,
            HeaderValue::from_static(RETRY_AFTER_SECS),
        );
    }
    resp
}

pub(crate) fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

pub(crate) fn find_local_model<'a>(
    models: &'a [LocalModel],
    query: &str,
) -> Option<&'a LocalModel> {
    let q = query.trim();
    models
        .iter()
        .find(|m| m.id == q)
        .or_else(|| models.iter().find(|m| m.id.eq_ignore_ascii_case(q)))
        .or_else(|| {
            models
                .iter()
                .find(|m| m.display_name.eq_ignore_ascii_case(q))
        })
        .or_else(|| {
            // A partial name only counts when exactly one model matches; otherwise a typo
            // could silently pick a different model with an overlapping name.
            let q_lower = q.to_ascii_lowercase();
            let mut matches = models
                .iter()
                .filter(|m| m.id.to_ascii_lowercase().contains(&q_lower));
            let first = matches.next()?;
            matches.next().is_none().then_some(first)
        })
}

fn openai_error(status: StatusCode, message: &str, err_type: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message,
                "type": err_type,
                "code": status.as_u16()
            }
        })),
    )
        .into_response()
}

pub(crate) fn preview_request(payload: &Value) -> String {
    if let Some(msgs) = payload.get("messages").and_then(Value::as_array)
        && let Some(last) = msgs.last()
        && let Some(text) = last.get("content").and_then(Value::as_str)
    {
        return truncate_preview(text, 280);
    }
    if let Some(prompt) = payload.get("prompt").and_then(Value::as_str) {
        return truncate_preview(prompt, 280);
    }
    if let Some(input) = payload.get("input").and_then(Value::as_str) {
        return truncate_preview(input, 280);
    }
    if let Some(query) = payload.get("query").and_then(Value::as_str) {
        let docs = payload
            .get("documents")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        return truncate_preview(&format!("{query} ({docs} docs)"), 280);
    }
    truncate_preview(&payload.to_string(), 240)
}

pub(crate) fn truncate_preview(s: &str, max_chars: usize) -> String {
    let clean = s.replace(['\r', '\n'], " ");
    if clean.chars().count() <= max_chars {
        clean
    } else {
        let mut out: String = clean.chars().take(max_chars).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod lookup_tests {
    use super::*;

    fn model(id: &str) -> LocalModel {
        LocalModel {
            id: id.into(),
            display_name: id.into(),
            path: std::path::PathBuf::from(format!("{id}.gguf")),
            shard_paths: Vec::new(),
            total_bytes: 0,
            modified_at: None,
            quant: None,
            metadata: None,
            mmproj_path: None,
            mmproj_bytes: 0,
            draft_path: None,
            draft_bytes: 0,
            variant_of: None,
            source_repo: None,
            engine: enif_core::ModelEngine::LlamaCpp,
            sd_components: None,
            onnx: None,
        }
    }

    #[test]
    fn partial_names_only_match_when_unambiguous() {
        let models = vec![
            model("Qwen3.8-Flash-Next-UD-Q3_K_XL"),
            model("Qwen3.8-Flash-Next-UD-Q3_K_XL-MoECache"),
            model("gemma-4-26b"),
        ];
        assert_eq!(
            find_local_model(&models, "Qwen3.8-Flash-Next-UD-Q3_K_XL")
                .unwrap()
                .id,
            "Qwen3.8-Flash-Next-UD-Q3_K_XL"
        );
        assert_eq!(
            find_local_model(&models, "gemma").unwrap().id,
            "gemma-4-26b"
        );
        assert!(
            find_local_model(&models, "Flash-Next").is_none(),
            "two models contain it"
        );
    }
}
