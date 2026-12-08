use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, Method, Request, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use chrono::{DateTime, Utc};
use enif_core::{AppConfig, LoadPreset, LocalModel};
use enif_hw::HardwareSnapshot;
use enif_runtime::{LoadedSlotInfo, RuntimeBinary, RuntimeManager, SlotStatus};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::net::TcpListener;
use tokio::sync::{RwLock, broadcast, oneshot};
use tokio_stream::wrappers::ReceiverStream;
use tower_http::cors::{Any, CorsLayer};
use uuid::Uuid;

const MAX_REQUEST_LOGS: usize = 250;

#[derive(Debug, Error)]
pub enum ServerError {
    #[error("Failed to bind {addr}: {source}")]
    Bind {
        addr: String,
        source: std::io::Error,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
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
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub tokens_per_sec: Option<f64>,
    pub request_preview: String,
    pub response_preview: String,
    pub error: Option<String>,
}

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

#[derive(Clone)]
pub struct ServerState {
    pub config: Arc<RwLock<AppConfig>>,
    pub models: Arc<RwLock<Vec<LocalModel>>>,
    pub runtime: RuntimeManager,
    pub hardware: Arc<RwLock<HardwareSnapshot>>,
    pub http: reqwest::Client,
    pub logs: Arc<Mutex<VecDeque<RequestLogEntry>>>,
    pub log_tx: broadcast::Sender<RequestLogEntry>,
    pub idle_ttl_secs: Arc<AtomicU64>,
}

impl ServerState {
    pub fn new(
        config: AppConfig,
        models: Vec<LocalModel>,
        hardware: HardwareSnapshot,
        runtime: RuntimeManager,
    ) -> Self {
        let ttl = Arc::new(AtomicU64::new(config.server.idle_ttl_secs));
        let (log_tx, _) = broadcast::channel(128);
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            config: Arc::new(RwLock::new(config)),
            models: Arc::new(RwLock::new(models)),
            runtime,
            hardware: Arc::new(RwLock::new(hardware)),
            http,
            logs: Arc::new(Mutex::new(VecDeque::with_capacity(MAX_REQUEST_LOGS))),
            log_tx,
            idle_ttl_secs: ttl,
        }
    }

    pub fn record_log(&self, entry: RequestLogEntry) {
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
}

pub struct ServerHandle {
    pub bound_addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    reaper_handle: tokio::task::JoinHandle<()>,
}

impl ServerHandle {
    pub fn stop(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        self.reaper_handle.abort();
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        self.reaper_handle.abort();
    }
}

pub fn build_router(state: ServerState, cors_enabled: bool) -> Router {
    let api = Router::new()
        .route("/v1/models", get(handle_list_models))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/completions", post(handle_completions))
        .route("/v1/embeddings", post(handle_embeddings))
        .route("/v1/responses", post(handle_responses_shim))
        .route("/v1/messages", post(handle_anthropic_messages_shim))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            auth_middleware,
        ));

    let control = Router::new()
        .route("/health", get(handle_health))
        .route("/enif/status", get(handle_status))
        .route("/enif/logs", get(handle_logs))
        .route("/enif/models/load", post(handle_load_model))
        .route("/enif/models/unload", post(handle_unload_model));

    let router = Router::new().merge(api).merge(control).with_state(state);

    if cors_enabled {
        let cors = CorsLayer::new()
            .allow_origin(Any)
            .allow_methods([Method::GET, Method::POST, Method::OPTIONS, Method::DELETE])
            .allow_headers(Any);
        router.layer(cors)
    } else {
        router
    }
}

pub async fn start_server(
    state: ServerState,
    host: &str,
    port: u16,
    cors_enabled: bool,
) -> Result<ServerHandle, ServerError> {
    let addr_str = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr_str)
        .await
        .map_err(|source| ServerError::Bind {
            addr: addr_str.clone(),
            source,
        })?;
    let bound_addr = listener.local_addr().map_err(|source| ServerError::Bind {
        addr: addr_str,
        source,
    })?;

    let reaper_handle = state
        .runtime
        .spawn_idle_reaper(Arc::clone(&state.idle_ttl_secs));
    let app = build_router(state, cors_enabled);
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    tokio::spawn(async move {
        let server = axum::serve(listener, app).with_graceful_shutdown(async {
            let _ = shutdown_rx.await;
        });
        if let Err(err) = server.await {
            tracing::error!("Enif HTTP server exited with error: {err}");
        }
    });

    tracing::info!("Enif OpenAI-compatible server listening on http://{bound_addr}/v1");

    Ok(ServerHandle {
        bound_addr,
        shutdown_tx: Some(shutdown_tx),
        reaper_handle,
    })
}

async fn auth_middleware(
    State(state): State<ServerState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    if req.method() == Method::OPTIONS {
        return next.run(req).await;
    }

    let expected_key = {
        let cfg = state.config.read().await;
        cfg.server
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    };

    if let Some(expected) = expected_key {
        let bearer = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")));
        let x_api_key = req
            .headers()
            .get("x-api-key")
            .and_then(|v| v.to_str().ok());

        let authorized = bearer.is_some_and(|k| k == expected)
            || x_api_key.is_some_and(|k| k == expected);
        if !authorized {
            return openai_error(
                StatusCode::UNAUTHORIZED,
                "Invalid or missing API key",
                "authentication_error",
            );
        }
    }

    next.run(req).await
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
        host: cfg.server.host,
        port: cfg.server.port,
        cors_enabled: cfg.server.cors_enabled,
        auth_enabled: cfg
            .server
            .api_key
            .as_deref()
            .is_some_and(|k| !k.trim().is_empty()),
        jit_load: cfg.server.jit_load,
        idle_ttl_secs: state.idle_ttl_secs.load(Ordering::Relaxed),
        local_models_count,
        runtime,
        hardware: hw,
        slots,
    })
}

async fn handle_logs(State(state): State<ServerState>) -> Json<Vec<RequestLogEntry>> {
    Json(state.recent_logs())
}

async fn handle_load_model(
    State(state): State<ServerState>,
    Json(req): Json<LoadModelRequest>,
) -> Response {
    let model = {
        let models = state.models.read().await;
        find_local_model(&models, &req.model_id).cloned()
    };
    let Some(model) = model else {
        return openai_error(
            StatusCode::NOT_FOUND,
            &format!("Local model '{}' not found", req.model_id),
            "invalid_request_error",
        );
    };
    let cfg = state.config.read().await.clone();
    let hw = state.hardware.read().await.clone();
    let preset = req.preset.unwrap_or_else(|| cfg.preset_for(&model.id));

    match state.runtime.load_model(&model, preset, &cfg, &hw).await {
        Ok(slot) => (StatusCode::OK, Json(slot)).into_response(),
        Err(err) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            &err.to_string(),
            "server_error",
        ),
    }
}

async fn handle_unload_model(
    State(state): State<ServerState>,
    Json(req): Json<UnloadModelRequest>,
) -> Response {
    if req.all {
        state.runtime.unload_all().await;
        return (StatusCode::OK, Json(json!({ "unloaded": "all" }))).into_response();
    }
    let Some(id) = req.model_id else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "Provide `model_id` or `all: true`",
            "invalid_request_error",
        );
    };
    match state.runtime.unload_model(&id).await {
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

    Json(json!({
        "object": "list",
        "data": data,
    }))
}

async fn handle_chat_completions(
    State(state): State<ServerState>,
    Json(payload): Json<Value>,
) -> Response {
    proxy_inference_request(state, "/v1/chat/completions", payload).await
}

async fn handle_completions(
    State(state): State<ServerState>,
    Json(payload): Json<Value>,
) -> Response {
    proxy_inference_request(state, "/v1/completions", payload).await
}

async fn handle_embeddings(
    State(state): State<ServerState>,
    Json(payload): Json<Value>,
) -> Response {
    proxy_inference_request(state, "/v1/embeddings", payload).await
}

/// OpenAI `/v1/responses` compatibility shim mapped cleanly to `/v1/chat/completions`.
async fn handle_responses_shim(
    State(state): State<ServerState>,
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

    let (resolved_model, upstream_base) = match resolve_or_jit_load(&state, &model).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    let started = Instant::now();
    let req_preview = preview_request(&payload);
    let url = format!("{upstream_base}/v1/chat/completions");
    let resp = match state.http.post(&url).json(&chat_body).send().await {
        Ok(r) => r,
        Err(err) => {
            return record_and_return_err(
                &state,
                "/v1/responses",
                &resolved_model,
                started,
                req_preview,
                StatusCode::BAD_GATEWAY,
                &format!("Upstream error: {err}"),
            );
        }
    };

    let status = resp.status();
    let body: Value = match resp.json().await {
        Ok(v) => v,
        Err(err) => {
            return record_and_return_err(
                &state,
                "/v1/responses",
                &resolved_model,
                started,
                req_preview,
                StatusCode::BAD_GATEWAY,
                &format!("Invalid upstream JSON: {err}"),
            );
        }
    };

    let text = body
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let prompt_tokens = body.pointer("/usage/prompt_tokens").and_then(Value::as_u64);
    let completion_tokens = body
        .pointer("/usage/completion_tokens")
        .and_then(Value::as_u64);
    let duration_ms = started.elapsed().as_millis() as u64;
    let tps = completion_tokens.and_then(|c| {
        let secs = started.elapsed().as_secs_f64();
        (secs > 0.0).then_some(c as f64 / secs)
    });

    state.record_log(RequestLogEntry {
        id: Uuid::new_v4(),
        timestamp: Utc::now(),
        method: "POST".into(),
        path: "/v1/responses".into(),
        model: resolved_model.clone(),
        status: status.as_u16(),
        streaming: false,
        duration_ms,
        ttft_ms: None,
        prompt_tokens,
        completion_tokens,
        tokens_per_sec: tps,
        request_preview: req_preview,
        response_preview: truncate_preview(&text, 360),
        error: None,
    });

    let out = json!({
        "id": format!("resp_{}", Uuid::new_v4().simple()),
        "object": "response",
        "created_at": Utc::now().timestamp(),
        "status": "completed",
        "model": resolved_model,
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": text }]
        }],
        "output_text": text,
        "usage": {
            "input_tokens": prompt_tokens.unwrap_or(0),
            "output_tokens": completion_tokens.unwrap_or(0),
            "total_tokens": prompt_tokens.unwrap_or(0) + completion_tokens.unwrap_or(0)
        }
    });

    (status, Json(out)).into_response()
}

/// Anthropic `/v1/messages` compatibility shim mapped cleanly to `/v1/chat/completions`.
async fn handle_anthropic_messages_shim(
    State(state): State<ServerState>,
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

    let (resolved_model, upstream_base) = match resolve_or_jit_load(&state, &model).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    let started = Instant::now();
    let req_preview = preview_request(&payload);
    let url = format!("{upstream_base}/v1/chat/completions");
    let resp = match state.http.post(&url).json(&chat_body).send().await {
        Ok(r) => r,
        Err(err) => {
            return record_and_return_err(
                &state,
                "/v1/messages",
                &resolved_model,
                started,
                req_preview,
                StatusCode::BAD_GATEWAY,
                &format!("Upstream error: {err}"),
            );
        }
    };

    let status = resp.status();
    let body: Value = match resp.json().await {
        Ok(v) => v,
        Err(err) => {
            return record_and_return_err(
                &state,
                "/v1/messages",
                &resolved_model,
                started,
                req_preview,
                StatusCode::BAD_GATEWAY,
                &format!("Invalid upstream JSON: {err}"),
            );
        }
    };

    let text = body
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let prompt_tokens = body.pointer("/usage/prompt_tokens").and_then(Value::as_u64);
    let completion_tokens = body
        .pointer("/usage/completion_tokens")
        .and_then(Value::as_u64);
    let duration_ms = started.elapsed().as_millis() as u64;
    let tps = completion_tokens.and_then(|c| {
        let secs = started.elapsed().as_secs_f64();
        (secs > 0.0).then_some(c as f64 / secs)
    });

    state.record_log(RequestLogEntry {
        id: Uuid::new_v4(),
        timestamp: Utc::now(),
        method: "POST".into(),
        path: "/v1/messages".into(),
        model: resolved_model.clone(),
        status: status.as_u16(),
        streaming: false,
        duration_ms,
        ttft_ms: None,
        prompt_tokens,
        completion_tokens,
        tokens_per_sec: tps,
        request_preview: req_preview,
        response_preview: truncate_preview(&text, 360),
        error: None,
    });

    let out = json!({
        "id": format!("msg_{}", Uuid::new_v4().simple()),
        "type": "message",
        "role": "assistant",
        "model": resolved_model,
        "content": [{ "type": "text", "text": text }],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {
            "input_tokens": prompt_tokens.unwrap_or(0),
            "output_tokens": completion_tokens.unwrap_or(0)
        }
    });

    (status, Json(out)).into_response()
}

async fn proxy_inference_request(state: ServerState, path: &'static str, payload: Value) -> Response {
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

    let (resolved_model, upstream_base) = match resolve_or_jit_load(&state, &requested_model).await {
        Ok(v) => v,
        Err(resp) => {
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
                status: resp.status().as_u16(),
                streaming,
                duration_ms: started.elapsed().as_millis() as u64,
                ttft_ms: None,
                prompt_tokens: None,
                completion_tokens: None,
                tokens_per_sec: None,
                request_preview: req_preview,
                response_preview: String::new(),
                error: Some("Model not loaded or not found".into()),
            });
            return resp;
        }
    };

    state.runtime.touch_slot(&resolved_model).await;

    // Request usage stats on SSE streams so we capture exact token counts when upstream supports it.
    let mut forward_payload = payload;
    if streaming
        && path == "/v1/chat/completions"
        && let Some(obj) = forward_payload.as_object_mut()
    {
        obj.entry("stream_options")
            .or_insert_with(|| json!({ "include_usage": true }));
    }

    let url = format!("{upstream_base}{path}");
    let upstream_resp = match state.http.post(&url).json(&forward_payload).send().await {
        Ok(r) => r,
        Err(err) => {
            return record_and_return_err(
                &state,
                path,
                &resolved_model,
                started,
                req_preview,
                StatusCode::BAD_GATEWAY,
                &format!("Failed to reach model backend: {err}"),
            );
        }
    };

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

        tokio::spawn(async move {
            let mut stream = upstream_resp.bytes_stream();
            let mut ttft_ms: Option<u64> = None;
            let mut preview = String::new();
            let mut chunk_tokens: u64 = 0;
            let mut prompt_tokens: Option<u64> = None;
            let mut completion_tokens: Option<u64> = None;
            let mut line_buf = String::new();
            let mut stream_err: Option<String> = None;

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
            let final_comp = completion_tokens.or_else(|| (chunk_tokens > 0).then_some(chunk_tokens));
            let gen_ms = duration_ms.saturating_sub(ttft_ms.unwrap_or(0)).max(1);
            let tps = final_comp.map(|c| (c as f64) / (gen_ms as f64 / 1000.0));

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
                prompt_tokens,
                completion_tokens: final_comp,
                tokens_per_sec: tps,
                request_preview: req_preview,
                response_preview: truncate_preview(&preview, 360),
                error: stream_err,
            });
        });

        let body = Body::from_stream(ReceiverStream::new(rx));
        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_TYPE, content_type);
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        return (status, headers, body).into_response();
    }

    let bytes = match upstream_resp.bytes().await {
        Ok(b) => b,
        Err(err) => {
            return record_and_return_err(
                &state,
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
    let prompt_tokens = parsed
        .as_ref()
        .and_then(|v| v.pointer("/usage/prompt_tokens").and_then(Value::as_u64));
    let completion_tokens = parsed
        .as_ref()
        .and_then(|v| v.pointer("/usage/completion_tokens").and_then(Value::as_u64));
    let tps = completion_tokens.and_then(|c| {
        let secs = started.elapsed().as_secs_f64();
        (secs > 0.0).then_some(c as f64 / secs)
    });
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
        prompt_tokens,
        completion_tokens,
        tokens_per_sec: tps,
        request_preview: req_preview,
        response_preview: resp_preview,
        error: (!status.is_success()).then(|| format!("Upstream HTTP {}", status.as_u16())),
    });

    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, content_type);
    (status, headers, bytes).into_response()
}

async fn resolve_or_jit_load(
    state: &ServerState,
    requested_model: &str,
) -> Result<(String, String), Response> {
    let trimmed = requested_model.trim();

    if !trimmed.is_empty() && trimmed != "default" {
        if let Some(url) = state.runtime.upstream_url_for(trimmed).await {
            return Ok((trimmed.to_string(), url));
        }

        // Try fuzzy match against currently loaded slots.
        for slot in state.runtime.list_slots().await {
            if slot.status == SlotStatus::Ready
                && (slot.model_id.eq_ignore_ascii_case(trimmed)
                    || slot.display_name.eq_ignore_ascii_case(trimmed))
            {
                return Ok((slot.model_id.clone(), slot.upstream_base_url()));
            }
        }

        // JIT auto-load if enabled.
        let cfg = state.config.read().await.clone();
        if cfg.server.jit_load {
            let local = {
                let models = state.models.read().await;
                find_local_model(&models, trimmed).cloned()
            };
            if let Some(model) = local {
                let hw = state.hardware.read().await.clone();
                let preset = cfg.preset_for(&model.id);
                tracing::info!("JIT auto-loading model '{}' on incoming request", model.id);
                match state.runtime.load_model(&model, preset, &cfg, &hw).await {
                    Ok(slot) => return Ok((slot.model_id.clone(), slot.upstream_base_url())),
                    Err(err) => {
                        return Err(openai_error(
                            StatusCode::SERVICE_UNAVAILABLE,
                            &format!("JIT model load failed for '{}': {err}", model.id),
                            "server_error",
                        ));
                    }
                }
            }
        }

        return Err(openai_error(
            StatusCode::NOT_FOUND,
            &format!("Model '{trimmed}' is not loaded. Load a model in Enif or enable JIT auto-load."),
            "model_not_found",
        ));
    }

    // Empty or "default" model -> route to first ready slot.
    if let Some(first_id) = state.runtime.first_ready_model_id().await
        && let Some(url) = state.runtime.upstream_url_for(&first_id).await
    {
        return Ok((first_id, url));
    }

    Err(openai_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "No models are currently loaded in Enif. Load a model first.",
        "model_not_loaded",
    ))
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

fn record_and_return_err(
    state: &ServerState,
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
        prompt_tokens: None,
        completion_tokens: None,
        tokens_per_sec: None,
        request_preview: req_preview,
        response_preview: String::new(),
        error: Some(msg.to_string()),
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

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::Request as HttpRequest;

    #[tokio::test]
    async fn health_and_models_and_auth_work() {
        let mut cfg = AppConfig::default();
        cfg.server.api_key = Some("secret-test-key".into());
        let hw = enif_hw::detect_hardware();
        let state = ServerState::new(cfg, Vec::new(), hw, RuntimeManager::new());

        let handle = start_server(state.clone(), "127.0.0.1", 0, true)
            .await
            .expect("bind ephemeral server");
        let base = format!("http://{}", handle.bound_addr);
        let client = reqwest::Client::new();

        // /health is open
        let health = client.get(format!("{base}/health")).send().await.unwrap();
        assert_eq!(health.status(), 200);

        // /v1/models requires bearer key
        let unauth = client
            .get(format!("{base}/v1/models"))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), 401);

        let auth = client
            .get(format!("{base}/v1/models"))
            .header("Authorization", "Bearer secret-test-key")
            .send()
            .await
            .unwrap();
        assert_eq!(auth.status(), 200);
        let body: Value = auth.json().await.unwrap();
        assert_eq!(body["object"], "list");

        // Suppress unused import warning
        let _ = HttpRequest::builder();
        handle.stop();
    }
}
