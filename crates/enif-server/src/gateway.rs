//! OpenAI-compatible inference gateway (`/v1/*`) plus the legacy `/enif/*` control routes used
//! by the `enif` CLI. Requests are admitted to model slots through the [`Scheduler`].

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use bytes::Bytes;
use chrono::{DateTime, Utc};
use enif_core::{AppConfig, LoadPreset, LocalModel, Role};
use enif_hw::HardwareSnapshot;
use enif_runtime::{
    Lease, LoadedSlotInfo, RuntimeBinary, RuntimeManager, ScheduleError, Scheduler,
    SchedulerSnapshot, SlotStatus, estimate_slot_vram_bytes,
};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{RwLock, broadcast};
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

use crate::auth::{AuthError, AuthService, AuthSource, ClientInfo, Principal};
use crate::cluster::{self, Candidate, ClusterManager, NodeModel, Route};
use crate::translate::UsageInfo;
use crate::usage::UsageStore;

const MAX_REQUEST_LOGS: usize = 250;
const LOG_CHANNEL_CAPACITY: usize = 128;
const UPSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Seconds clients are told to wait after a queue timeout or a full queue.
const RETRY_AFTER_SECS: &str = "5";
/// Other nodes tried after a worker fails to answer before the client sees an error.
const MAX_FAILOVERS: usize = 2;
/// Largest error body read back from a routing failure to log its message.
const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RequestLogEntry {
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
}

#[derive(Debug, Deserialize)]
pub struct LoadModelRequest {
    pub model_id: String,
    #[serde(default)]
    pub preset: Option<LoadPreset>,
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
        Self {
            config: Arc::new(RwLock::new(config)),
            models: Arc::new(RwLock::new(models)),
            scheduler: Scheduler::new(runtime.clone()),
            runtime,
            hardware: Arc::new(RwLock::new(hardware)),
            http,
            logs: Arc::new(Mutex::new(VecDeque::with_capacity(MAX_REQUEST_LOGS))),
            log_tx,
            idle_ttl_secs: ttl,
            auth,
            cluster: ClusterManager::new(),
            usage: UsageStore::in_memory(),
        }
    }

    pub fn record_log(&self, entry: RequestLogEntry) {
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

/// Verbatim `llama-server` arguments can write files or rebind the backend, so only admins may
/// change them; operators may load with the extra arguments an admin already saved.
pub fn extra_args_allowed(role: Option<Role>, saved: &LoadPreset, requested: &LoadPreset) -> bool {
    role.is_some_and(|r| r >= Role::Admin) || requested.extra_args == saved.extra_args
}

/// OpenAI-compatible inference routes (`/v1`); the caller may add CORS to these only.
pub fn inference_routes(state: ServerState) -> Router {
    Router::new()
        .route("/v1/models", get(handle_list_models))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/completions", post(handle_completions))
        .route("/v1/embeddings", post(handle_embeddings))
        .route("/v1/responses", post(handle_responses_shim))
        .route("/v1/messages", post(handle_anthropic_messages_shim))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            inference_auth_middleware,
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
            Ok(Some(_)) => Err((StatusCode::FORBIDDEN, "This API key may not run inference")),
            Ok(None) if !required => Ok(label(None)),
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

async fn handle_status(State(state): State<ServerState>) -> Json<EnifStatusResponse> {
    let cfg = state.config.read().await.clone();
    let hw = state.hardware.read().await.clone();
    let slots = state.runtime.list_slots().await;
    let local_models_count = state.models.read().await.len();
    let runtime = state.runtime.discover(&cfg, &hw);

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
    if let Some(preset) = &req.preset {
        let saved = state.config.read().await.preset_for(&req.model_id);
        if !extra_args_allowed(principal.role, &saved, preset) {
            return openai_error(
                StatusCode::FORBIDDEN,
                "Only admins may change extra llama-server arguments",
                "permission_error",
            );
        }
    }
    match state.load_model(&req.model_id, req.preset).await {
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
    proxy_inference_request(state, "/v1/chat/completions", payload, client.0).await
}

async fn handle_completions(
    State(state): State<ServerState>,
    Extension(client): Extension<RequestClient>,
    Json(payload): Json<Value>,
) -> Response {
    proxy_inference_request(state, "/v1/completions", payload, client.0).await
}

async fn handle_embeddings(
    State(state): State<ServerState>,
    Extension(client): Extension<RequestClient>,
    Json(payload): Json<Value>,
) -> Response {
    proxy_inference_request(state, "/v1/embeddings", payload, client.0).await
}

/// Result of a non-streaming chat call made on behalf of a compatibility shim.
struct ShimReply {
    status: StatusCode,
    model: String,
    text: String,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
}

/// Runs `chat_body` against `/v1/chat/completions` of the model's slot and records the request.
async fn shim_chat(
    state: &ServerState,
    client: &Option<String>,
    path: &'static str,
    model: &str,
    payload: &Value,
    chat_body: Value,
) -> Result<ShimReply, Response> {
    let started = Instant::now();
    let req_preview = preview_request(payload);
    let upstream = resolve_upstream(state, model, &[]).await?;
    let resolved_model = upstream.model_id.clone();
    let queue_ms = upstream.queue_ms;
    let node = upstream.node.clone();
    let mut chat_body = chat_body;
    chat_body["model"] = Value::String(resolved_model.clone());
    let resp = match upstream
        .request(&state.http, "/v1/chat/completions")
        .json(&chat_body)
        .send()
        .await
    {
        Ok(r) => r,
        Err(err) => {
            return Err(record_and_return_err(
                state,
                client.clone(),
                path,
                &resolved_model,
                started,
                req_preview,
                StatusCode::BAD_GATEWAY,
                &format!("Upstream error: {err}"),
            ));
        }
    };
    let status = resp.status();
    let body: Value = match resp.json().await {
        Ok(v) => v,
        Err(err) => {
            return Err(record_and_return_err(
                state,
                client.clone(),
                path,
                &resolved_model,
                started,
                req_preview,
                StatusCode::BAD_GATEWAY,
                &format!("Invalid upstream JSON: {err}"),
            ));
        }
    };
    drop(upstream);
    let mut usage = UsageInfo::default();
    usage.absorb(&body);

    let text = body
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let prompt_tokens = body.pointer("/usage/prompt_tokens").and_then(Value::as_u64);
    let completion_tokens = body
        .pointer("/usage/completion_tokens")
        .and_then(Value::as_u64);
    let generation_secs = started.elapsed().as_secs_f64() - queue_ms.unwrap_or(0) as f64 / 1000.0;
    let tps = completion_tokens
        .and_then(|c| (generation_secs > 0.0).then_some(c as f64 / generation_secs));

    state.record_log(RequestLogEntry {
        id: Uuid::new_v4(),
        timestamp: Utc::now(),
        method: "POST".into(),
        path: path.into(),
        model: resolved_model.clone(),
        status: status.as_u16(),
        streaming: false,
        duration_ms: elapsed_ms(started),
        ttft_ms: None,
        queue_ms,
        prompt_tokens,
        completion_tokens,
        tokens_per_sec: tps,
        request_preview: req_preview,
        response_preview: truncate_preview(&text, 360),
        error: (!status.is_success()).then(|| format!("Upstream HTTP {}", status.as_u16())),
        node,
        client: client.clone(),
        cached_tokens: usage.cached_tokens,
        prefill_tps: usage.prefill_tps,
        ..Default::default()
    });

    Ok(ShimReply {
        status,
        model: resolved_model,
        text,
        prompt_tokens,
        completion_tokens,
    })
}

/// OpenAI `/v1/responses` compatibility shim mapped onto `/v1/chat/completions`.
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
        Some(Value::String(s)) => {
            messages.push(json!({ "role": "user", "content": s }));
        }
        Some(Value::Array(items)) => {
            for item in items {
                if let Some(role) = item.get("role").and_then(Value::as_str)
                    && let Some(content) = item.get("content")
                {
                    messages.push(json!({ "role": role, "content": content }));
                }
            }
        }
        _ => {}
    }

    let mut chat_body = json!({
        "model": model,
        "messages": messages,
        "stream": false,
    });
    if let Some(t) = payload.get("temperature") {
        chat_body["temperature"] = t.clone();
    }
    if let Some(m) = payload.get("max_output_tokens") {
        chat_body["max_tokens"] = m.clone();
    }

    let reply = match shim_chat(
        &state,
        &client.0,
        "/v1/responses",
        &model,
        &payload,
        chat_body,
    )
    .await
    {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let (input, output) = (
        reply.prompt_tokens.unwrap_or(0),
        reply.completion_tokens.unwrap_or(0),
    );
    let out = json!({
        "id": format!("resp_{}", Uuid::new_v4().simple()),
        "object": "response",
        "created_at": Utc::now().timestamp(),
        "status": "completed",
        "model": reply.model,
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": reply.text }]
        }],
        "output_text": reply.text,
        "usage": {
            "input_tokens": input,
            "output_tokens": output,
            "total_tokens": input + output
        }
    });
    (reply.status, Json(out)).into_response()
}

/// Anthropic-style `/v1/messages` compatibility shim mapped onto `/v1/chat/completions`.
async fn handle_anthropic_messages_shim(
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
    if let Some(sys) = payload.get("system").and_then(Value::as_str) {
        messages.push(json!({ "role": "system", "content": sys }));
    }
    if let Some(arr) = payload.get("messages").and_then(Value::as_array) {
        for msg in arr {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
            let content_text = match msg.get("content") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(blocks)) => blocks
                    .iter()
                    .filter_map(|b| b.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("\n"),
                _ => String::new(),
            };
            messages.push(json!({ "role": role, "content": content_text }));
        }
    }

    let mut chat_body = json!({
        "model": model,
        "messages": messages,
        "stream": false,
    });
    if let Some(m) = payload.get("max_tokens") {
        chat_body["max_tokens"] = m.clone();
    }
    if let Some(t) = payload.get("temperature") {
        chat_body["temperature"] = t.clone();
    }

    let reply = match shim_chat(
        &state,
        &client.0,
        "/v1/messages",
        &model,
        &payload,
        chat_body,
    )
    .await
    {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let out = json!({
        "id": format!("msg_{}", Uuid::new_v4().simple()),
        "type": "message",
        "role": "assistant",
        "model": reply.model,
        "content": [{ "type": "text", "text": reply.text }],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {
            "input_tokens": reply.prompt_tokens.unwrap_or(0),
            "output_tokens": reply.completion_tokens.unwrap_or(0)
        }
    });
    (reply.status, Json(out)).into_response()
}

async fn proxy_inference_request(
    state: ServerState,
    path: &'static str,
    payload: Value,
    client: Option<String>,
) -> Response {
    let requested_model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let streaming = payload
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let req_preview = preview_request(&payload);
    let started = Instant::now();

    // Request usage stats on SSE streams so we capture exact token counts when upstream supports it.
    let mut forward_payload = payload;
    if streaming
        && path == "/v1/chat/completions"
        && let Some(obj) = forward_payload.as_object_mut()
    {
        obj.entry("stream_options")
            .or_insert_with(|| json!({ "include_usage": true }));
    }

    let mut failed_nodes: Vec<String> = Vec::new();
    let (upstream, upstream_resp) = loop {
        let upstream = match resolve_upstream(&state, &requested_model, &failed_nodes).await {
            Ok(u) => u,
            Err(resp) => {
                let status = resp.status();
                // Keep the real reason (e.g. which model was missing) for logs and statistics.
                let (parts, body) = resp.into_parts();
                let bytes = axum::body::to_bytes(body, MAX_ERROR_BODY_BYTES)
                    .await
                    .unwrap_or_default();
                let reason = Some(crate::translate::error_message(&bytes))
                    .filter(|m| !m.trim().is_empty())
                    .unwrap_or_else(|| {
                        status
                            .canonical_reason()
                            .unwrap_or("Model unavailable")
                            .to_string()
                    });
                let resp = Response::from_parts(parts, Body::from(bytes));
                state.record_log(RequestLogEntry {
                    id: Uuid::new_v4(),
                    timestamp: Utc::now(),
                    method: "POST".into(),
                    path: path.into(),
                    model: if requested_model.is_empty() {
                        "(none)".into()
                    } else {
                        requested_model
                    },
                    status: status.as_u16(),
                    streaming,
                    duration_ms: elapsed_ms(started),
                    ttft_ms: None,
                    queue_ms: None,
                    prompt_tokens: None,
                    completion_tokens: None,
                    tokens_per_sec: None,
                    request_preview: req_preview,
                    response_preview: String::new(),
                    error: Some(reason),
                    node: None,
                    client: client.clone(),
                    ..Default::default()
                });
                return resp;
            }
        };
        let mut body = forward_payload.clone();
        if let Some(obj) = body.as_object_mut()
            && obj.contains_key("model")
        {
            obj.insert("model".into(), Value::String(upstream.model_id.clone()));
        }
        match upstream.request(&state.http, path).json(&body).send().await {
            Ok(resp) => break (upstream, resp),
            Err(err) => {
                if let Some(node) = upstream.node.clone()
                    && failed_nodes.len() < MAX_FAILOVERS
                {
                    tracing::warn!("Cluster node '{node}' failed ({err}); trying another node");
                    state
                        .cluster
                        .mark_failed(&node, &cluster::describe_send_error(&err))
                        .await;
                    failed_nodes.push(node);
                    continue;
                }
                return record_and_return_err(
                    &state,
                    client.clone(),
                    path,
                    &upstream.model_id,
                    started,
                    req_preview,
                    StatusCode::BAD_GATEWAY,
                    &format!("Failed to reach model backend: {err}"),
                );
            }
        }
    };
    let resolved_model = upstream.model_id.clone();
    let queue_ms = upstream.queue_ms;
    let node = upstream.node.clone();

    let status = upstream_resp.status();
    let content_type = upstream_resp
        .headers()
        .get(header::CONTENT_TYPE)
        .cloned()
        .unwrap_or_else(|| {
            HeaderValue::from_static(if streaming {
                "text/event-stream"
            } else {
                "application/json"
            })
        });

    if streaming && status.is_success() {
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(32);
        let state_clone = state.clone();
        let model_clone = resolved_model.clone();
        let client_clone = client.clone();

        tokio::spawn(async move {
            // The slot stays busy (not evictable) until the stream ends.
            let _upstream = upstream;
            let mut stream = upstream_resp.bytes_stream();
            let mut ttft_ms: Option<u64> = None;
            let mut preview = String::new();
            let mut chunk_tokens: u64 = 0;
            let mut prompt_tokens: Option<u64> = None;
            let mut completion_tokens: Option<u64> = None;
            let mut line_buf = String::new();
            let mut stream_err: Option<String> = None;
            let mut usage_info = UsageInfo::default();

            while let Some(item) = stream.next().await {
                match item {
                    Ok(chunk) => {
                        if let Ok(text) = std::str::from_utf8(&chunk) {
                            line_buf.push_str(text);
                            while let Some(pos) = line_buf.find('\n') {
                                let line = line_buf[..pos].trim().to_string();
                                line_buf.drain(..=pos);
                                if let Some(data) = line.strip_prefix("data: ")
                                    && data != "[DONE]"
                                    && let Ok(val) = serde_json::from_str::<Value>(data)
                                {
                                    usage_info.absorb(&val);
                                    if let Some(delta) = val
                                        .pointer("/choices/0/delta/content")
                                        .and_then(Value::as_str)
                                        .or_else(|| {
                                            val.pointer("/choices/0/text").and_then(Value::as_str)
                                        })
                                        && !delta.is_empty()
                                    {
                                        if ttft_ms.is_none() {
                                            ttft_ms = Some(started.elapsed().as_millis() as u64);
                                        }
                                        chunk_tokens = chunk_tokens.saturating_add(1);
                                        if preview.len() < 360 {
                                            preview.push_str(delta);
                                        }
                                    }
                                    if let Some(pt) =
                                        val.pointer("/usage/prompt_tokens").and_then(Value::as_u64)
                                    {
                                        prompt_tokens = Some(pt);
                                    }
                                    if let Some(ct) = val
                                        .pointer("/usage/completion_tokens")
                                        .and_then(Value::as_u64)
                                    {
                                        completion_tokens = Some(ct);
                                    }
                                }
                            }
                        }
                        if tx.send(Ok(chunk)).await.is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        stream_err = Some(err.to_string());
                        let _ = tx.send(Err(std::io::Error::other(err.to_string()))).await;
                        break;
                    }
                }
            }

            let duration_ms = started.elapsed().as_millis() as u64;
            let final_comp =
                completion_tokens.or_else(|| (chunk_tokens > 0).then_some(chunk_tokens));
            let gen_ms = duration_ms.saturating_sub(ttft_ms.unwrap_or(0)).max(1);
            let tps = usage_info
                .decode_tps
                .or_else(|| final_comp.map(|c| (c as f64) / (gen_ms as f64 / 1000.0)));

            state_clone.record_log(RequestLogEntry {
                id: Uuid::new_v4(),
                timestamp: Utc::now(),
                method: "POST".into(),
                path: path.into(),
                model: model_clone,
                status: status.as_u16(),
                streaming: true,
                duration_ms,
                ttft_ms,
                queue_ms,
                prompt_tokens,
                completion_tokens: final_comp,
                tokens_per_sec: tps,
                request_preview: req_preview,
                response_preview: truncate_preview(&preview, 360),
                error: stream_err,
                node,
                client: client_clone,
                cached_tokens: usage_info.cached_tokens,
                prefill_tps: usage_info.prefill_tps,
                ..Default::default()
            });
        });

        let body = Body::from_stream(ReceiverStream::new(rx));
        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_TYPE, content_type);
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        return (status, headers, body).into_response();
    }

    let bytes = upstream_resp.bytes().await;
    drop(upstream);
    let bytes = match bytes {
        Ok(b) => b,
        Err(err) => {
            return record_and_return_err(
                &state,
                client.clone(),
                path,
                &resolved_model,
                started,
                req_preview,
                StatusCode::BAD_GATEWAY,
                &format!("Failed reading upstream body: {err}"),
            );
        }
    };

    let duration_ms = started.elapsed().as_millis() as u64;
    let parsed: Option<Value> = serde_json::from_slice(&bytes).ok();
    let mut usage_info = UsageInfo::default();
    if let Some(v) = &parsed {
        usage_info.absorb(v);
    }
    let prompt_tokens = parsed
        .as_ref()
        .and_then(|v| v.pointer("/usage/prompt_tokens").and_then(Value::as_u64));
    let completion_tokens = parsed.as_ref().and_then(|v| {
        v.pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
    });
    let tps = completion_tokens.and_then(|c| {
        let secs = started.elapsed().as_secs_f64();
        (secs > 0.0).then_some(c as f64 / secs)
    });
    let tps = usage_info.decode_tps.or(tps);
    let resp_preview = parsed
        .as_ref()
        .and_then(|v| {
            v.pointer("/choices/0/message/content")
                .or_else(|| v.pointer("/choices/0/text"))
                .and_then(Value::as_str)
                .map(|s| truncate_preview(s, 360))
        })
        .unwrap_or_else(|| truncate_preview(&String::from_utf8_lossy(&bytes), 240));

    state.record_log(RequestLogEntry {
        id: Uuid::new_v4(),
        timestamp: Utc::now(),
        method: "POST".into(),
        path: path.into(),
        model: resolved_model,
        status: status.as_u16(),
        streaming: false,
        duration_ms,
        ttft_ms: None,
        queue_ms,
        prompt_tokens,
        completion_tokens,
        tokens_per_sec: tps,
        request_preview: req_preview,
        response_preview: resp_preview,
        error: (!status.is_success()).then(|| format!("Upstream HTTP {}", status.as_u16())),
        node,
        client,
        cached_tokens: usage_info.cached_tokens,
        prefill_tps: usage_info.prefill_tps,
        ..Default::default()
    });

    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, content_type);
    (status, headers, bytes).into_response()
}

/// Where a request is sent: a local `llama-server` slot (holding a scheduler lease) or a cluster
/// worker (counted as forwarding). Dropping it releases the slot or the forwarding count.
struct Upstream {
    base: String,
    model_id: String,
    bearer: Option<String>,
    node: Option<String>,
    queue_ms: Option<u64>,
    _lease: Option<Lease>,
    _forwarding: Option<cluster::Forwarding>,
}

impl Upstream {
    fn request(&self, http: &reqwest::Client, path: &str) -> reqwest::RequestBuilder {
        let req = http.post(format!("{}{path}", self.base));
        match &self.bearer {
            Some(key) if !key.trim().is_empty() => req.bearer_auth(key.trim()),
            _ => req,
        }
    }
}

/// Picks this server or a worker for `requested_model` (cluster mode), then admits locally if
/// this server wins. `exclude` lists workers that already failed for this request.
async fn resolve_upstream(
    state: &ServerState,
    requested_model: &str,
    exclude: &[String],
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
        match cluster::choose(&candidates).map(|c| c.route.clone()) {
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
    let (lease, queue_ms) = resolve_or_jit_load(state, requested_model).await?;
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
    })
}

/// Admits the request to a slot for `requested_model`, loading or swapping models through the
/// scheduler queue when needed. Returns the lease and how long the request waited, if it queued.
async fn resolve_or_jit_load(
    state: &ServerState,
    requested_model: &str,
) -> Result<(Lease, Option<u64>), Response> {
    let trimmed = requested_model.trim();

    if trimmed.is_empty() || trimmed == "default" {
        return state
            .scheduler
            .any_ready_model()
            .and_then(|id| state.scheduler.try_acquire_loaded(&id))
            .map(|lease| (lease, None))
            .ok_or_else(|| {
                openai_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "No models are currently loaded in Enif. Load a model first.",
                    "model_not_loaded",
                )
            });
    }

    if let Some(lease) = state.scheduler.try_acquire_loaded(trimmed) {
        return Ok((lease, None));
    }
    let slots = state.runtime.list_slots().await;
    if let Some(slot) = slots.iter().find(|s| {
        s.model_id.eq_ignore_ascii_case(trimmed) || s.display_name.eq_ignore_ascii_case(trimmed)
    }) && let Some(lease) = state.scheduler.try_acquire_loaded(&slot.model_id)
    {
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

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn find_local_model<'a>(models: &'a [LocalModel], query: &str) -> Option<&'a LocalModel> {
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
            let q_lower = q.to_ascii_lowercase();
            models
                .iter()
                .find(|m| m.id.to_ascii_lowercase().contains(&q_lower))
        })
}

#[allow(clippy::too_many_arguments)] // replaced by a request context in the provider layer
fn record_and_return_err(
    state: &ServerState,
    client: Option<String>,
    path: &str,
    model: &str,
    started: Instant,
    req_preview: String,
    status: StatusCode,
    msg: &str,
) -> Response {
    state.record_log(RequestLogEntry {
        id: Uuid::new_v4(),
        timestamp: Utc::now(),
        method: "POST".into(),
        path: path.into(),
        model: model.into(),
        status: status.as_u16(),
        streaming: false,
        duration_ms: started.elapsed().as_millis() as u64,
        ttft_ms: None,
        queue_ms: None,
        prompt_tokens: None,
        completion_tokens: None,
        tokens_per_sec: None,
        request_preview: req_preview,
        response_preview: String::new(),
        error: Some(msg.to_string()),
        node: None,
        client,
        ..Default::default()
    });
    openai_error(status, msg, "server_error")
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

fn preview_request(payload: &Value) -> String {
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
    truncate_preview(&payload.to_string(), 240)
}

fn truncate_preview(s: &str, max_chars: usize) -> String {
    let clean = s.replace(['\r', '\n'], " ");
    if clean.chars().count() <= max_chars {
        clean
    } else {
        let mut out: String = clean.chars().take(max_chars).collect();
        out.push('…');
        out
    }
}
