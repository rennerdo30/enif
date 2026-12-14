//! Request forwarding for `/v1`: routing presets, target resolution (this server, cluster nodes,
//! external providers), protocol translation, fallback and request logging.
//!
//! Enif's canonical format is the OpenAI chat format. A request arrives in the client's protocol
//! (OpenAI or Anthropic Messages), is matched against routing presets, and is sent to the first
//! target that answers. Responses and streams are translated back to the client's protocol; when
//! client and upstream speak the same protocol the bytes pass through unchanged.

use std::time::Instant;

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use chrono::Utc;
use enif_core::{AppConfig, ProviderConfig, ProviderKind, ProviderModel, RouteCondition};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

use crate::cluster;
use crate::gateway::{
    RequestLogEntry, ServerState, Upstream, elapsed_ms, preview_request, resolve_upstream,
    truncate_preview,
};
use crate::translate::{
    SseEvent, SseParser, StreamTranslator, UsageInfo, anthropic, error_message, gemini,
    openai_error_body,
};

/// Other cluster nodes tried for one target after a node fails to answer.
const MAX_NODE_FAILOVERS: usize = 2;
const STREAM_CHANNEL: usize = 32;
const RESPONSE_PREVIEW_CHARS: usize = 360;
const ERROR_PREVIEW_CHARS: usize = 240;
/// Rough characters per token for routing decisions (long-context rules).
const CHARS_PER_TOKEN: usize = 4;
/// `reasoning_effort` value that turns reasoning off (the reasoning routing rule ignores it).
const REASONING_OFF: &str = "none";
const TOKENS_PER_MILLION: f64 = 1_000_000.0;
const MS_PER_SEC: f64 = 1000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Protocol {
    OpenAi,
    Anthropic,
    Gemini,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endpoint {
    Chat,
    Completions,
    Embeddings,
}

impl Endpoint {
    fn openai_suffix(self) -> &'static str {
        match self {
            Self::Chat => "/chat/completions",
            Self::Completions => "/completions",
            Self::Embeddings => "/embeddings",
        }
    }
}

/// One `/v1` request, normalized.
pub struct InferenceCall {
    /// Client endpoint, for logs (e.g. `/v1/messages`).
    pub path: &'static str,
    pub endpoint: Endpoint,
    /// `OpenAi` or `Anthropic`.
    pub protocol: Protocol,
    /// Body as the client sent it.
    pub client_body: Value,
    /// Body in OpenAI format (equal to `client_body` for OpenAI clients).
    pub openai_body: Value,
    pub model: String,
    pub stream: bool,
    pub client: Option<String>,
}

impl InferenceCall {
    /// An OpenAI-format call (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`).
    pub fn openai(
        path: &'static str,
        endpoint: Endpoint,
        body: Value,
        client: Option<String>,
    ) -> Self {
        let model = body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        Self {
            path,
            endpoint,
            protocol: Protocol::OpenAi,
            openai_body: body.clone(),
            client_body: body,
            model,
            stream,
            client,
        }
    }

    /// An Anthropic Messages call (`/v1/messages`).
    pub fn anthropic(body: Value, client: Option<String>) -> Self {
        let model = body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        Self {
            path: "/v1/messages",
            endpoint: Endpoint::Chat,
            protocol: Protocol::Anthropic,
            openai_body: anthropic::request_to_openai(&body),
            client_body: body,
            model,
            stream,
            client,
        }
    }
}

// ---------------------------------------------------------------------------
// Routing
// ---------------------------------------------------------------------------

/// Case-insensitive glob with `*` wildcards.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p = pattern.to_ascii_lowercase();
    let t = text.to_ascii_lowercase();
    let parts: Vec<&str> = p.split('*').collect();
    if parts.len() == 1 {
        return p == t;
    }
    let mut rest = t.as_str();
    for (i, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if i == 0 {
            let Some(stripped) = rest.strip_prefix(part) else {
                return false;
            };
            rest = stripped;
        } else if i == parts.len() - 1 {
            return rest.ends_with(part);
        } else {
            let Some(pos) = rest.find(part) else {
                return false;
            };
            rest = &rest[pos + part.len()..];
        }
    }
    true
}

/// Estimated prompt tokens of an OpenAI-format body.
pub fn estimate_prompt_tokens(body: &Value) -> u64 {
    let mut chars = 0usize;
    for msg in body
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        chars += match msg.get("content") {
            Some(Value::String(s)) => s.len(),
            Some(other) => other.to_string().len(),
            None => 0,
        };
        if let Some(calls) = msg.get("tool_calls") {
            chars += calls.to_string().len();
        }
    }
    for key in ["prompt", "input", "tools"] {
        if let Some(v) = body.get(key) {
            chars += v.to_string().len();
        }
    }
    (chars / CHARS_PER_TOKEN) as u64
}

fn condition_matches(cond: &RouteCondition, body: &Value) -> bool {
    match cond {
        RouteCondition::LongContext { min_tokens } => estimate_prompt_tokens(body) >= *min_tokens,
        RouteCondition::Tools => body
            .get("tools")
            .and_then(Value::as_array)
            .is_some_and(|t| !t.is_empty()),
        RouteCondition::Images => body
            .get("messages")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|m| m.get("content").and_then(Value::as_array))
            .flatten()
            .any(|p| p.get("type").and_then(Value::as_str) == Some("image_url")),
        RouteCondition::Reasoning => body
            .get("reasoning_effort")
            .is_some_and(|e| !e.is_null() && e.as_str() != Some(REASONING_OFF)),
    }
}

/// The preset a model name refers to (by name, then by alias) and the targets to try.
pub fn plan(cfg: &AppConfig, model: &str, openai_body: &Value) -> (Option<String>, Vec<String>) {
    let requested = model.trim();
    let preset = cfg
        .presets
        .iter()
        .filter(|p| p.enabled && !p.name.is_empty())
        .find(|p| p.name.eq_ignore_ascii_case(requested))
        .or_else(|| {
            cfg.presets
                .iter()
                .filter(|p| p.enabled)
                .find(|p| p.aliases.iter().any(|a| glob_match(a, requested)))
        });
    match preset {
        Some(p) => {
            let targets = p
                .rules
                .iter()
                .find(|r| !r.targets.is_empty() && condition_matches(&r.when, openai_body))
                .map_or_else(|| p.targets.clone(), |r| r.targets.clone());
            (Some(p.name.clone()), targets)
        }
        None => (None, vec![requested.to_string()]),
    }
}

/// `<provider>/<model>` → the provider and the model's settings, if such a provider exists.
pub fn find_provider<'a>(
    cfg: &'a AppConfig,
    target: &str,
    local_exact: bool,
) -> Option<(&'a ProviderConfig, ProviderModel)> {
    let (name, model) = target.split_once('/')?;
    let provider = cfg
        .providers
        .iter()
        .find(|p| p.enabled && p.name.eq_ignore_ascii_case(name))?;
    let listed = provider.models.iter().find(|m| m.id == model).cloned();
    // A local model with exactly this id wins unless the provider lists the model. A provider
    // with a model list only serves those models (each costs money); one without a list passes
    // any model through.
    if listed.is_none() && (local_exact || !provider.models.is_empty()) {
        return None;
    }
    Some((
        provider,
        listed.unwrap_or_else(|| ProviderModel {
            id: model.to_string(),
            ..ProviderModel::default()
        }),
    ))
}

// ---------------------------------------------------------------------------
// Upstream requests
// ---------------------------------------------------------------------------

/// A target that accepted the request.
struct Sent {
    response: reqwest::Response,
    protocol: Protocol,
    /// Model id as logged (`<provider>/<model>` for providers).
    model: String,
    node: Option<String>,
    provider: Option<ProviderConfig>,
    price: Option<ProviderModel>,
    queue_ms: Option<u64>,
    /// Keeps the local slot leased (or the node's forwarding count) until the response ends.
    guard: Option<Upstream>,
}

enum Attempt {
    Sent(Box<Sent>),
    /// Try the next target; the message explains why this one was skipped.
    Next {
        status: StatusCode,
        message: String,
    },
}

/// Status codes after which the next target is tried (client mistakes like 400 are returned).
fn retryable(status: StatusCode) -> bool {
    status.is_server_error()
        || matches!(
            status,
            StatusCode::TOO_MANY_REQUESTS
                | StatusCode::UNAUTHORIZED
                | StatusCode::FORBIDDEN
                | StatusCode::NOT_FOUND
                | StatusCode::REQUEST_TIMEOUT
        )
}

/// Body for an OpenAI-protocol upstream (Enif slots, cluster nodes, OpenAI-compatible providers).
fn openai_body_for(call: &InferenceCall, model: &str) -> Value {
    let mut body = call.openai_body.clone();
    if let Some(obj) = body.as_object_mut() {
        obj.insert("model".into(), json!(model));
        if call.stream && call.endpoint == Endpoint::Chat {
            obj.entry("stream_options")
                .or_insert_with(|| json!({ "include_usage": true }));
        }
    }
    body
}

async fn try_provider(
    state: &ServerState,
    call: &InferenceCall,
    provider: &ProviderConfig,
    model: ProviderModel,
) -> Attempt {
    let base = provider.endpoint();
    let key = provider
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty());
    let (protocol, request) = match provider.kind {
        ProviderKind::OpenAi => {
            let mut req = state
                .http
                .post(format!("{base}{}", call.endpoint.openai_suffix()))
                .json(&openai_body_for(call, &model.id));
            if let Some(key) = key {
                req = req.bearer_auth(key);
            }
            (Protocol::OpenAi, req)
        }
        ProviderKind::Anthropic | ProviderKind::Gemini if call.endpoint != Endpoint::Chat => {
            return Attempt::Next {
                status: StatusCode::BAD_REQUEST,
                message: format!("Provider '{}' only supports chat requests", provider.name),
            };
        }
        ProviderKind::Anthropic => {
            let body = if call.protocol == Protocol::Anthropic {
                let mut b = call.client_body.clone();
                b["model"] = json!(model.id);
                b
            } else {
                anthropic::request_from_openai(&call.openai_body, &model.id)
            };
            let mut req = state
                .http
                .post(format!("{base}/messages"))
                .header(anthropic::VERSION_HEADER, anthropic::API_VERSION)
                .json(&body);
            if let Some(key) = key {
                req = req.header(anthropic::KEY_HEADER, key);
            }
            (Protocol::Anthropic, req)
        }
        ProviderKind::Gemini => {
            let body = gemini::request_from_openai(&call.openai_body);
            let mut req = state
                .http
                .post(format!(
                    "{base}{}",
                    gemini::call_path(&model.id, call.stream)
                ))
                .json(&body);
            if let Some(key) = key {
                req = req.header(gemini::KEY_HEADER, key);
            }
            (Protocol::Gemini, req)
        }
    };
    let mut request = request;
    for (name, value) in &provider.headers {
        request = request.header(name, value);
    }
    match request.send().await {
        Ok(response) => Attempt::Sent(Box::new(Sent {
            response,
            protocol,
            model: format!("{}/{}", provider.name, model.id),
            node: None,
            provider: Some(provider.clone()),
            price: Some(model),
            queue_ms: None,
            guard: None,
        })),
        Err(err) => Attempt::Next {
            status: StatusCode::BAD_GATEWAY,
            message: format!(
                "Provider '{}': {}",
                provider.name,
                cluster::describe_send_error(&err)
            ),
        },
    }
}

/// This server or a cluster node, with node failover.
async fn try_enif(state: &ServerState, call: &InferenceCall, target: &str) -> Attempt {
    let mut failed: Vec<String> = Vec::new();
    let conversation = cluster::conversation_key(target, &call.openai_body);
    loop {
        let upstream = match resolve_upstream(state, target, &failed, conversation).await {
            Ok(u) => u,
            Err(resp) => {
                let status = resp.status();
                let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
                    .await
                    .unwrap_or_default();
                return Attempt::Next {
                    status,
                    message: error_message(&bytes),
                };
            }
        };
        let body = openai_body_for(call, &upstream.model_id);
        let url = format!("{}/v1{}", upstream.base, call.endpoint.openai_suffix());
        let mut req = state.http.post(url).json(&body);
        if let Some(key) = upstream
            .bearer
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
        {
            req = req.bearer_auth(key);
        }
        match req.send().await {
            Ok(response) => {
                return Attempt::Sent(Box::new(Sent {
                    response,
                    protocol: Protocol::OpenAi,
                    model: upstream.model_id.clone(),
                    node: upstream.node.clone(),
                    provider: None,
                    price: None,
                    queue_ms: upstream.queue_ms,
                    guard: Some(upstream),
                }));
            }
            Err(err) => {
                let reason = cluster::describe_send_error(&err);
                if let Some(node) = upstream.node.clone()
                    && failed.len() < MAX_NODE_FAILOVERS
                {
                    tracing::warn!("Cluster node '{node}' failed ({reason}); trying another node");
                    state.cluster.mark_failed(&node, &reason).await;
                    failed.push(node);
                    continue;
                }
                return Attempt::Next {
                    status: StatusCode::BAD_GATEWAY,
                    message: format!("Failed to reach the model backend: {reason}"),
                };
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------

/// Error response in the client's protocol.
pub fn client_error(protocol: Protocol, status: StatusCode, message: &str) -> Response {
    let body = match protocol {
        Protocol::Anthropic => anthropic::error_body(message, status.as_u16()),
        _ => openai_error_body(message, error_kind(status), status.as_u16()),
    };
    (status, axum::Json(body)).into_response()
}

fn error_kind(status: StatusCode) -> &'static str {
    match status {
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::FORBIDDEN => "permission_error",
        StatusCode::NOT_FOUND => "model_not_found",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        s if s.is_client_error() => "invalid_request_error",
        _ => "server_error",
    }
}

fn cost(price: Option<&ProviderModel>, usage: &UsageInfo) -> Option<f64> {
    let price = price?;
    let input = price.input_price_per_mtok?;
    let output = price.output_price_per_mtok.unwrap_or(input);
    let cached = usage.cached_tokens.unwrap_or(0);
    let prompt = usage.prompt_tokens.unwrap_or(0).saturating_sub(cached);
    let cached_price = price.cached_price_per_mtok.unwrap_or(input);
    Some(
        (prompt as f64 * input
            + cached as f64 * cached_price
            + usage.completion_tokens.unwrap_or(0) as f64 * output)
            / TOKENS_PER_MILLION,
    )
}

/// Runs a `/v1` request against its targets and answers in the client's protocol.
pub async fn run(state: &ServerState, call: InferenceCall) -> Response {
    let started = Instant::now();
    let cfg = state.config.read().await.clone();
    let req_preview = preview_request(&call.openai_body);
    let (preset, targets) = plan(&cfg, &call.model, &call.openai_body);
    let mut log = RequestLogEntry {
        id: Uuid::new_v4(),
        timestamp: Utc::now(),
        method: "POST".into(),
        path: call.path.into(),
        model: if call.model.trim().is_empty() {
            "(none)".into()
        } else {
            call.model.clone()
        },
        streaming: call.stream,
        request_preview: req_preview,
        client: call.client.clone(),
        preset: preset.clone(),
        ..Default::default()
    };
    if targets.is_empty() {
        let msg = format!(
            "Routing preset '{}' has no targets",
            preset.unwrap_or_default()
        );
        return finish_error(
            state,
            log,
            started,
            call.protocol,
            StatusCode::SERVICE_UNAVAILABLE,
            &msg,
        );
    }

    let local_exact = {
        let models = state.models.read().await;
        move |id: &str| models.iter().any(|m| m.id == id)
    };
    let mut last = (
        StatusCode::NOT_FOUND,
        format!("Model '{}' was not found", call.model),
    );
    let mut sent: Option<Box<Sent>> = None;
    for (i, target) in targets.iter().enumerate() {
        let more = i + 1 < targets.len();
        let attempt = match find_provider(&cfg, target, local_exact(target)) {
            Some((provider, model)) => try_provider(state, &call, provider, model).await,
            None => try_enif(state, &call, target).await,
        };
        match attempt {
            Attempt::Sent(s) if more && retryable(s.response.status()) => {
                let status = s.response.status();
                let model = s.model.clone();
                let bytes = s.response.bytes().await.unwrap_or_default();
                last = (status, format!("{model}: {}", error_message(&bytes)));
                tracing::info!("Target {target} answered {status}; trying the next target");
            }
            Attempt::Sent(s) => {
                sent = Some(s);
                break;
            }
            Attempt::Next { status, message } => {
                if more {
                    tracing::info!(
                        "Target {target} unavailable ({message}); trying the next target"
                    );
                }
                last = (status, message);
            }
        }
    }
    drop(local_exact);
    let Some(sent) = sent else {
        return finish_error(state, log, started, call.protocol, last.0, &last.1);
    };

    let Sent {
        response,
        protocol: upstream,
        model,
        node,
        provider,
        price,
        queue_ms,
        guard,
    } = *sent;
    log.model = model.clone();
    log.node = node;
    log.provider = provider.map(|p| p.name);
    log.queue_ms = queue_ms;
    let status = response.status();
    let client_model = if call.model.trim().is_empty() {
        model.clone()
    } else {
        call.model.clone()
    };

    if !status.is_success() {
        let bytes = response.bytes().await.unwrap_or_default();
        drop(guard);
        let message = error_message(&bytes);
        if upstream == call.protocol {
            log_finish(state, log, started, status, Some(message), String::new());
            let mut headers = HeaderMap::new();
            headers.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
            return (status, headers, bytes).into_response();
        }
        return finish_error(state, log, started, call.protocol, status, &message);
    }

    if call.stream {
        return stream_response(
            state.clone(),
            log,
            started,
            call.protocol,
            upstream,
            response,
            guard,
            client_model,
            price,
        );
    }

    let bytes = response.bytes().await;
    drop(guard);
    let bytes = match bytes {
        Ok(b) => b,
        Err(err) => {
            let msg = format!("Failed reading the upstream response: {err}");
            return finish_error(
                state,
                log,
                started,
                call.protocol,
                StatusCode::BAD_GATEWAY,
                &msg,
            );
        }
    };
    let parsed: Option<Value> = serde_json::from_slice(&bytes).ok();
    let canonical = parsed.as_ref().map(|v| match upstream {
        Protocol::OpenAi => v.clone(),
        Protocol::Anthropic => anthropic::response_to_openai(v, &client_model),
        Protocol::Gemini => gemini::response_to_openai(v, &client_model),
    });
    let mut usage = UsageInfo::default();
    if let Some(c) = &canonical {
        usage.absorb(c);
    }
    let preview = canonical
        .as_ref()
        .and_then(|v| {
            v.pointer("/choices/0/message/content")
                .or_else(|| v.pointer("/choices/0/text"))
                .and_then(Value::as_str)
                .map(|s| truncate_preview(s, RESPONSE_PREVIEW_CHARS))
        })
        .unwrap_or_else(|| truncate_preview(&String::from_utf8_lossy(&bytes), ERROR_PREVIEW_CHARS));
    let secs = started.elapsed().as_secs_f64() - queue_ms.unwrap_or(0) as f64 / MS_PER_SEC;
    log.prompt_tokens = usage.prompt_tokens;
    log.completion_tokens = usage.completion_tokens;
    log.cached_tokens = usage.cached_tokens;
    log.cache_write_tokens = usage.cache_write_tokens;
    log.prefill_tps = usage.prefill_tps;
    log.tokens_per_sec = usage.decode_tps.or_else(|| {
        usage
            .completion_tokens
            .and_then(|c| (secs > 0.0).then_some(c as f64 / secs))
    });
    log.cost_usd = cost(price.as_ref(), &usage);
    log_finish(state, log, started, status, None, preview);

    let body: Bytes = match (upstream == call.protocol, call.protocol, canonical) {
        (true, _, _) | (_, _, None) => bytes,
        (false, Protocol::Anthropic, Some(c)) => {
            Bytes::from(anthropic::response_from_openai(&c, &client_model).to_string())
        }
        (false, _, Some(c)) => Bytes::from(c.to_string()),
    };
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    (status, headers, body).into_response()
}

fn log_finish(
    state: &ServerState,
    mut log: RequestLogEntry,
    started: Instant,
    status: StatusCode,
    error: Option<String>,
    preview: String,
) {
    log.timestamp = Utc::now();
    log.status = status.as_u16();
    log.duration_ms = elapsed_ms(started);
    log.error = error
        .or_else(|| (!status.is_success()).then(|| format!("Upstream HTTP {}", status.as_u16())));
    log.response_preview = preview;
    state.record_log(log);
}

fn finish_error(
    state: &ServerState,
    log: RequestLogEntry,
    started: Instant,
    protocol: Protocol,
    status: StatusCode,
    message: &str,
) -> Response {
    log_finish(
        state,
        log,
        started,
        status,
        Some(message.to_string()),
        String::new(),
    );
    let mut response = client_error(protocol, status, message);
    // A full queue or a load that took too long clears up on its own; tell clients when to retry.
    if matches!(
        status,
        StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE
    ) {
        response.headers_mut().insert(
            header::RETRY_AFTER,
            HeaderValue::from_static(crate::gateway::RETRY_AFTER_SECS),
        );
    }
    response
}

/// Watches the canonical (OpenAI) chunks of a stream for timing, preview and usage.
#[derive(Default)]
struct StreamStats {
    ttft_ms: Option<u64>,
    preview: String,
    chunks: u64,
    usage: UsageInfo,
}

impl StreamStats {
    fn observe(&mut self, event: &SseEvent, started: Instant) {
        let Some(v) = event.parse_json() else { return };
        self.usage.absorb(&v);
        let delta = v.pointer("/choices/0/delta");
        let text = delta
            .and_then(|d| d.get("content"))
            .and_then(Value::as_str)
            .or_else(|| v.pointer("/choices/0/text").and_then(Value::as_str))
            .unwrap_or_default();
        let produced = !text.is_empty()
            || delta
                .and_then(|d| d.get("reasoning_content"))
                .and_then(Value::as_str)
                .is_some_and(|r| !r.is_empty())
            || delta.and_then(|d| d.get("tool_calls")).is_some();
        if produced {
            if self.ttft_ms.is_none() {
                self.ttft_ms = Some(elapsed_ms(started));
            }
            self.chunks += 1;
            if self.preview.len() < RESPONSE_PREVIEW_CHARS {
                self.preview.push_str(text);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stream_response(
    state: ServerState,
    mut log: RequestLogEntry,
    started: Instant,
    client: Protocol,
    upstream: Protocol,
    response: reqwest::Response,
    guard: Option<Upstream>,
    client_model: String,
    price: Option<ProviderModel>,
) -> Response {
    let status = response.status();
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(STREAM_CHANNEL);
    tokio::spawn(async move {
        // The slot stays busy (not evictable) until the stream ends.
        let _guard = guard;
        let passthrough = upstream == client;
        let mut to_openai: Option<Box<dyn StreamTranslator>> = match upstream {
            Protocol::OpenAi => None,
            Protocol::Anthropic => Some(Box::new(anthropic::ToOpenAiStream::new(&client_model))),
            Protocol::Gemini => Some(Box::new(gemini::ToOpenAiStream::new(&client_model))),
        };
        let mut from_openai: Option<Box<dyn StreamTranslator>> = match client {
            Protocol::Anthropic if !passthrough => {
                Some(Box::new(anthropic::FromOpenAiStream::new(&client_model)))
            }
            _ => None,
        };
        let mut parser = SseParser::default();
        let mut stats = StreamStats::default();
        let mut stream_err: Option<String> = None;
        let mut stream = response.bytes_stream();

        // Translates upstream events; returns what the client receives.
        let mut process =
            |events: Vec<SseEvent>, finishing: bool, stats: &mut StreamStats| -> Vec<u8> {
                let mut canonical: Vec<SseEvent> = Vec::new();
                match to_openai.as_mut() {
                    Some(t) => {
                        for e in &events {
                            canonical.extend(t.on_event(e));
                        }
                        if finishing {
                            canonical.extend(t.finish());
                        }
                    }
                    None => canonical.extend(events.iter().cloned()),
                }
                for e in &canonical {
                    stats.observe(e, started);
                }
                let out: Vec<SseEvent> = if passthrough {
                    events
                } else if let Some(f) = from_openai.as_mut() {
                    let mut out: Vec<SseEvent> =
                        canonical.iter().flat_map(|e| f.on_event(e)).collect();
                    if finishing {
                        out.extend(f.finish());
                    }
                    out
                } else {
                    canonical
                };
                out.iter().flat_map(SseEvent::to_bytes).collect()
            };

        while let Some(item) = stream.next().await {
            match item {
                Ok(chunk) => {
                    let events = parser.feed(&chunk);
                    if events.is_empty() {
                        continue;
                    }
                    let bytes = process(events, false, &mut stats);
                    if !bytes.is_empty() && tx.send(Ok(Bytes::from(bytes))).await.is_err() {
                        stream_err = Some("Client disconnected".into());
                        break;
                    }
                }
                Err(err) => {
                    stream_err = Some(err.to_string());
                    break;
                }
            }
        }
        let tail = process(parser.finish(), true, &mut stats);
        if !tail.is_empty() {
            let _ = tx.send(Ok(Bytes::from(tail))).await;
        }
        if let Some(err) = &stream_err
            && err != "Client disconnected"
        {
            let _ = tx.send(Err(std::io::Error::other(err.clone()))).await;
        }

        let duration = elapsed_ms(started);
        let completion = stats
            .usage
            .completion_tokens
            .or_else(|| (stats.chunks > 0).then_some(stats.chunks));
        let gen_ms = duration.saturating_sub(stats.ttft_ms.unwrap_or(0)).max(1);
        log.ttft_ms = stats.ttft_ms;
        log.prompt_tokens = stats.usage.prompt_tokens;
        log.completion_tokens = completion;
        log.cached_tokens = stats.usage.cached_tokens;
        log.cache_write_tokens = stats.usage.cache_write_tokens;
        log.prefill_tps = stats.usage.prefill_tps;
        log.tokens_per_sec = stats
            .usage
            .decode_tps
            .or_else(|| completion.map(|c| c as f64 / (gen_ms as f64 / MS_PER_SEC)));
        let mut usage = stats.usage.clone();
        usage.completion_tokens = completion;
        log.cost_usd = cost(price.as_ref(), &usage);
        let preview = truncate_preview(&stats.preview, RESPONSE_PREVIEW_CHARS);
        log_finish(&state, log, started, status, stream_err, preview);
    });

    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    (status, headers, Body::from_stream(ReceiverStream::new(rx))).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use enif_core::{RoutePreset, RouteRule};

    #[test]
    fn glob_matches_wildcards_case_insensitively() {
        assert!(glob_match("claude-*-haiku-*", "Claude-3-5-Haiku-20241022"));
        assert!(glob_match("*sonnet*", "claude-sonnet-4-5"));
        assert!(glob_match("gpt-4o", "GPT-4o"));
        assert!(!glob_match("claude-*-haiku-*", "claude-sonnet-4"));
        assert!(!glob_match("gpt-4o", "gpt-4o-mini"));
    }

    #[test]
    fn presets_pick_rule_targets_then_defaults() {
        let mut cfg = AppConfig::default();
        cfg.presets.push(RoutePreset {
            name: "coder".into(),
            aliases: vec!["claude-*".into()],
            targets: vec!["local/qwen".into(), "openrouter/x".into()],
            rules: vec![
                RouteRule {
                    when: RouteCondition::Images,
                    targets: vec!["vision".into()],
                },
                RouteRule {
                    when: RouteCondition::LongContext { min_tokens: 100 },
                    targets: vec!["big".into()],
                },
            ],
            ..RoutePreset::default()
        });
        let plain = json!({ "messages": [{ "role": "user", "content": "hi" }] });
        assert_eq!(
            plan(&cfg, "Coder", &plain),
            (
                Some("coder".into()),
                vec!["local/qwen".into(), "openrouter/x".into()]
            )
        );
        assert_eq!(
            plan(&cfg, "claude-sonnet-4", &plain).0.as_deref(),
            Some("coder")
        );
        let long = json!({ "messages": [{ "role": "user", "content": "x".repeat(800) }] });
        assert_eq!(plan(&cfg, "coder", &long).1, vec!["big".to_string()]);
        let image = json!({ "messages": [{ "role": "user", "content": [{ "type": "image_url", "image_url": { "url": "u" } }] }] });
        assert_eq!(plan(&cfg, "coder", &image).1, vec!["vision".to_string()]);
        assert_eq!(plan(&cfg, "other", &plain), (None, vec!["other".into()]));
    }

    #[test]
    fn provider_targets_resolve_by_prefix() {
        let mut cfg = AppConfig::default();
        cfg.providers.push(ProviderConfig {
            name: "openrouter".into(),
            models: vec![ProviderModel {
                id: "meta/llama".into(),
                input_price_per_mtok: Some(1.0),
                ..ProviderModel::default()
            }],
            ..ProviderConfig::default()
        });
        let (p, m) = find_provider(&cfg, "OpenRouter/meta/llama", false).unwrap();
        assert_eq!(p.name, "openrouter");
        assert_eq!(m.input_price_per_mtok, Some(1.0));
        assert!(
            find_provider(&cfg, "openrouter/unlisted", false).is_none(),
            "a provider with a model list only serves those models"
        );
        assert!(find_provider(&cfg, "bartowski/model", false).is_none());

        cfg.providers.push(ProviderConfig {
            name: "ollama".into(),
            ..ProviderConfig::default()
        });
        assert!(
            find_provider(&cfg, "ollama/anything", false).is_some(),
            "a provider without a list passes any model through"
        );
        assert!(
            find_provider(&cfg, "ollama/anything", true).is_none(),
            "an exact local id wins"
        );
        assert_eq!(cfg.providers[1].endpoint(), "https://api.openai.com/v1");
        cfg.providers[1].kind = enif_core::ProviderKind::Anthropic;
        assert_eq!(
            cfg.providers[1].endpoint(),
            "https://api.anthropic.com/v1",
            "an empty address follows the provider kind"
        );
    }

    #[test]
    fn cost_uses_cached_price() {
        let price = ProviderModel {
            input_price_per_mtok: Some(3.0),
            output_price_per_mtok: Some(15.0),
            cached_price_per_mtok: Some(0.3),
            ..ProviderModel::default()
        };
        let usage = UsageInfo {
            prompt_tokens: Some(1_000_000),
            completion_tokens: Some(100_000),
            cached_tokens: Some(500_000),
            ..UsageInfo::default()
        };
        let c = cost(Some(&price), &usage).unwrap();
        assert!((c - (1.5 + 0.15 + 1.5)).abs() < 1e-9, "{c}");
    }
}
