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
use enif_core::{
    AppConfig, ProviderConfig, ProviderKind, ProviderModel, ReasoningEffort, RouteCondition,
    RouteRequestSettings,
};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

use crate::audio_encode::{self, SSE_AUDIO_CHUNK_BYTES, StreamFormat};
use crate::auth::ApiKeyPolicy;
use crate::cluster;
use crate::gateway::{
    RequestLogEntry, ServerState, Upstream, elapsed_ms, preview_request, truncate_preview,
};
use crate::speech;
use crate::translate::{
    SseEvent, SseParser, StreamTranslator, UsageInfo, anthropic, error_message, gemini,
    openai_error_body, reasoning_text,
};

/// Name under which `mlx_lm.server` serves the model it was started with. Any other name makes
/// it look for that model on Hugging Face.
pub(crate) const MLX_WIRE_MODEL: &str = "default_model";

/// Other cluster nodes tried for one target after a node fails to answer.
const MAX_NODE_FAILOVERS: usize = 2;
const STREAM_CHANNEL: usize = 32;
const RESPONSE_PREVIEW_CHARS: usize = 360;
const ERROR_PREVIEW_CHARS: usize = 240;
/// Rough characters per token for routing decisions (long-context rules).
const CHARS_PER_TOKEN: usize = 4;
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
    Rerank,
    ImagesGenerations,
    ImagesEdits,
    AudioTranscriptions,
    AudioTranslations,
    AudioSpeech,
}

impl Endpoint {
    fn openai_suffix(self) -> &'static str {
        match self {
            Self::Chat => "/chat/completions",
            Self::Completions => "/completions",
            Self::Embeddings => "/embeddings",
            Self::Rerank => "/rerank",
            Self::ImagesGenerations => "/images/generations",
            Self::ImagesEdits => "/images/edits",
            Self::AudioTranscriptions => "/audio/transcriptions",
            Self::AudioTranslations => "/audio/translations",
            Self::AudioSpeech => "/audio/speech",
        }
    }

    pub(crate) fn task(self) -> &'static str {
        match self {
            Self::ImagesGenerations | Self::ImagesEdits => "images",
            Self::AudioTranscriptions | Self::AudioTranslations => "audio",
            Self::AudioSpeech => "speech",
            Self::Embeddings => "embeddings",
            Self::Rerank => "rerank",
            _ => "chat",
        }
    }

    fn is_audio(self) -> bool {
        matches!(self, Self::AudioTranscriptions | Self::AudioTranslations)
    }
}

/// One field of an incoming `multipart/form-data` inference request (audio upload or image edit).
#[derive(Debug, Clone)]
pub struct MultipartPart {
    pub name: String,
    pub file_name: Option<String>,
    pub content_type: Option<String>,
    pub bytes: Bytes,
}

/// Body of a `/v1` request whose response may be a file rather than chat JSON.
pub enum UploadBody {
    /// `multipart/form-data` fields (audio upload or image edit).
    Multipart(Vec<MultipartPart>),
    /// JSON body (`/v1/audio/speech`).
    Json(Value),
}

/// One `/v1` request answered with a file or plain JSON, without chat translation
/// (`/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/images/edits`, `/v1/audio/speech`).
pub struct UploadCall {
    pub path: &'static str,
    pub endpoint: Endpoint,
    pub model: String,
    pub preview: String,
    pub body: UploadBody,
    pub client: Option<String>,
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
    pub key_policy: Option<ApiKeyPolicy>,
}

impl InferenceCall {
    pub fn with_key_policy(mut self, policy: Option<ApiKeyPolicy>) -> Self {
        self.key_policy = policy;
        self
    }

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
            key_policy: None,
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
            key_policy: None,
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

fn request_reasoning_effort(body: &Value) -> Option<ReasoningEffort> {
    body.get("reasoning_effort")
        .and_then(Value::as_str)
        .and_then(ReasoningEffort::parse)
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
        RouteCondition::Reasoning { effort: None } => {
            body.get("reasoning_effort").is_some_and(|e| {
                !e.is_null() && request_reasoning_effort(body) != Some(ReasoningEffort::None)
            })
        }
        RouteCondition::Reasoning {
            effort: Some(ReasoningEffort::None),
        } => match body.get("reasoning_effort") {
            None | Some(Value::Null) => true,
            Some(Value::String(s)) => ReasoningEffort::parse(s) == Some(ReasoningEffort::None),
            _ => false,
        },
        RouteCondition::Reasoning {
            effort: Some(target),
        } => request_reasoning_effort(body) == Some(*target),
    }
}

/// Result of matching a request against routing presets.
#[derive(Debug, Clone, PartialEq)]
pub struct RoutePlan {
    pub rule: Option<usize>,
    pub preset: Option<String>,
    pub targets: Vec<String>,
    pub base_settings: RouteRequestSettings,
    pub rule_settings: Option<RouteRequestSettings>,
}

/// The preset a model name refers to (by name, then by alias), the targets to try,
/// and any request-time parameter defaults/overrides to apply.
pub fn plan(cfg: &AppConfig, model: &str, openai_body: &Value) -> RoutePlan {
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
            let index = p.rules.iter().position(|r| {
                (!r.targets.is_empty() || !r.settings.is_empty())
                    && condition_matches(&r.when, openai_body)
                    && r.and
                        .iter()
                        .all(|extra| condition_matches(extra, openai_body))
            });
            let matched = index.map(|i| &p.rules[i]);
            let targets = match matched {
                Some(r) if !r.targets.is_empty() => r.targets.clone(),
                _ => p.targets.clone(),
            };
            RoutePlan {
                rule: index.map(|i| i + 1),
                preset: Some(p.name.clone()),
                targets,
                base_settings: p.settings.clone(),
                rule_settings: matched
                    .filter(|r| !r.settings.is_empty())
                    .map(|r| r.settings.clone()),
            }
        }
        None => RoutePlan {
            rule: None,
            preset: None,
            targets: vec![requested.to_string()],
            base_settings: RouteRequestSettings::default(),
            rule_settings: None,
        },
    }
}

/// Resolves one optional setting across the matched rule and base preset.
fn pick_setting<T: Copy>(
    base: &RouteRequestSettings,
    rule: Option<&RouteRequestSettings>,
    get: impl Fn(&RouteRequestSettings) -> Option<T>,
) -> Option<(T, bool)> {
    if let Some(r) = rule
        && let Some(v) = get(r)
    {
        return Some((v, r.override_client));
    }
    get(base).map(|v| (v, base.override_client))
}

fn missing_or_null(obj: &serde_json::Map<String, Value>, key: &str) -> bool {
    obj.get(key).is_none_or(Value::is_null)
}

/// Applies routing preset / rule request settings to an inference call before forwarding.
pub fn apply_route_settings(
    call: &mut InferenceCall,
    base: &RouteRequestSettings,
    rule: Option<&RouteRequestSettings>,
) {
    if matches!(
        call.endpoint,
        Endpoint::Embeddings
            | Endpoint::Rerank
            | Endpoint::ImagesGenerations
            | Endpoint::ImagesEdits
            | Endpoint::AudioTranscriptions
            | Endpoint::AudioTranslations
    ) || (base.is_empty() && rule.is_none_or(RouteRequestSettings::is_empty))
    {
        return;
    }

    let effort = pick_setting(base, rule, |s| s.reasoning_effort);
    let temp = pick_setting(base, rule, |s| s.temperature);
    let top_p = pick_setting(base, rule, |s| s.top_p);
    let max_tokens = pick_setting(base, rule, |s| s.max_tokens);

    if let Some(obj) = call.openai_body.as_object_mut() {
        if let Some((e, force)) = effort
            && (force || missing_or_null(obj, "reasoning_effort"))
        {
            obj.insert("reasoning_effort".into(), json!(e.as_str()));
        }
        if let Some((t, force)) = temp
            && (force || missing_or_null(obj, "temperature"))
        {
            obj.insert("temperature".into(), json!(t));
        }
        if let Some((tp, force)) = top_p
            && (force || missing_or_null(obj, "top_p"))
        {
            obj.insert("top_p".into(), json!(tp));
        }
        if let Some((mt, force)) = max_tokens {
            let has_any = !missing_or_null(obj, "max_tokens")
                || !missing_or_null(obj, "max_completion_tokens");
            if force || !has_any {
                if force {
                    obj.remove("max_completion_tokens");
                }
                obj.insert("max_tokens".into(), json!(mt));
            }
        }
    }

    // Keep Anthropic client pass-through in sync when forwarding directly to an Anthropic provider.
    if call.protocol == Protocol::Anthropic
        && let Some(obj) = call.client_body.as_object_mut()
    {
        if let Some((e, force)) = effort
            && (force || missing_or_null(obj, "thinking"))
        {
            match e {
                ReasoningEffort::None => {
                    if force {
                        obj.remove("thinking");
                    }
                }
                ReasoningEffort::Minimal | ReasoningEffort::Low => {
                    apply_anthropic_thinking(obj, anthropic::BUDGET_LOW);
                }
                ReasoningEffort::Medium => {
                    apply_anthropic_thinking(obj, anthropic::BUDGET_MEDIUM);
                }
                ReasoningEffort::High => {
                    apply_anthropic_thinking(obj, anthropic::BUDGET_HIGH);
                }
            }
        }
        let thinking_enabled = obj
            .get("thinking")
            .and_then(|v| v.get("type"))
            .and_then(Value::as_str)
            == Some("enabled");
        if !thinking_enabled {
            if let Some((t, force)) = temp
                && (force || missing_or_null(obj, "temperature"))
            {
                obj.insert("temperature".into(), json!(t));
            }
            if let Some((tp, force)) = top_p
                && (force || missing_or_null(obj, "top_p"))
            {
                obj.insert("top_p".into(), json!(tp));
            }
        }
        if let Some((mt, force)) = max_tokens
            && (force || missing_or_null(obj, "max_tokens"))
        {
            let min_budget = obj
                .get("thinking")
                .and_then(|v| v.get("budget_tokens"))
                .and_then(Value::as_u64)
                .map(|b| b.saturating_add(anthropic::ANSWER_HEADROOM))
                .unwrap_or(0);
            obj.insert("max_tokens".into(), json!(u64::from(mt).max(min_budget)));
        }
    }
}

fn apply_anthropic_thinking(obj: &mut serde_json::Map<String, Value>, budget: u64) {
    obj.insert(
        "thinking".into(),
        json!({ "type": "enabled", "budget_tokens": budget }),
    );
    obj.remove("temperature");
    obj.remove("top_p");
    let current = obj
        .get("max_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(4096);
    if current < budget + anthropic::ANSWER_HEADROOM {
        obj.insert(
            "max_tokens".into(),
            json!(budget + anthropic::ANSWER_HEADROOM),
        );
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
    openai_body_for_engine(call, model, None)
}

/// Body for an OpenAI-protocol upstream, rewriting `"model"` to `"default_model"` for local
/// `mlx_lm.server` slots so it never unloads the loaded model or hits Hugging Face Hub.
fn openai_body_for_engine(
    call: &InferenceCall,
    model: &str,
    local_engine: Option<enif_core::ModelEngine>,
) -> Value {
    let mut body = call.openai_body.clone();
    if let Some(obj) = body.as_object_mut() {
        let wire_model = if local_engine == Some(enif_core::ModelEngine::Mlx) {
            MLX_WIRE_MODEL
        } else {
            model
        };
        obj.insert("model".into(), json!(wire_model));
        if call.stream && matches!(call.endpoint, Endpoint::Chat | Endpoint::Completions) {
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

fn is_node_overloaded(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE
    )
}

fn parse_audio_duration_header(headers: &HeaderMap) -> Option<f64> {
    headers
        .get("x-audio-duration")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|s| *s > 0.0 && s.is_finite())
}

/// This server or a cluster node, with node failover.
async fn try_enif(state: &ServerState, call: &InferenceCall, target: &str) -> Attempt {
    let mut failed: Vec<String> = Vec::new();
    let mut last_busy: Option<Box<Sent>> = None;
    let conversation = cluster::conversation_key(target, &call.openai_body);
    loop {
        let upstream = match crate::gateway::resolve_upstream_for_client(
            state,
            call.endpoint,
            target,
            &failed,
            conversation,
            call.client.as_deref(),
        )
        .await
        {
            Ok(u) => u,
            Err(resp) => {
                if let Some(prev) = last_busy {
                    return Attempt::Sent(prev);
                }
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
        let local_engine = if upstream.node.is_none() {
            state
                .runtime
                .get_slot(&upstream.model_id)
                .await
                .map(|s| s.engine)
        } else {
            None
        };
        let body = openai_body_for_engine(call, &upstream.model_id, local_engine);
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
                let status = response.status();
                if let Some(node) = upstream.node.clone()
                    && failed.len() < MAX_NODE_FAILOVERS
                    && is_node_overloaded(status)
                {
                    tracing::warn!(
                        "Cluster node '{node}' returned HTTP {status}; trying another candidate"
                    );
                    failed.push(node);
                    last_busy = Some(Box::new(Sent {
                        response,
                        protocol: Protocol::OpenAi,
                        model: upstream.model_id.clone(),
                        node: upstream.node.clone(),
                        provider: None,
                        price: None,
                        queue_ms: upstream.queue_ms,
                        guard: None,
                    }));
                    drop(upstream);
                    continue;
                }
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
    if usage.prompt_tokens.is_none() && usage.completion_tokens.is_none() {
        return None;
    }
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
pub async fn run(state: &ServerState, mut call: InferenceCall) -> Response {
    let started = Instant::now();
    let cfg = state.config.read().await.clone();
    let req_preview = preview_request(&call.openai_body);
    let tpm_key_id = call
        .key_policy
        .as_ref()
        .filter(|p| p.rate_limit_tpm.is_some())
        .map(|p| p.id);
    if let Some(policy) = &call.key_policy
        && !policy.allows_model(&call.model)
    {
        let log = RequestLogEntry {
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
            ..Default::default()
        };
        let msg = format!(
            "This API key is not allowed to use model '{}'",
            call.model.trim()
        );
        return finish_error(
            state,
            log,
            started,
            call.protocol,
            StatusCode::FORBIDDEN,
            &msg,
        );
    }
    let route = plan(&cfg, &call.model, &call.openai_body);
    apply_route_settings(
        &mut call,
        &route.base_settings,
        route.rule_settings.as_ref(),
    );
    let (preset, targets) = (route.preset, route.targets);
    let mut log = RequestLogEntry {
        local_generation: None,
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
        let models: std::collections::HashSet<_> = state
            .models
            .read()
            .await
            .iter()
            .map(|m| m.id.clone())
            .collect();
        move |id: &str| models.contains(id)
    };
    let mut last = (
        StatusCode::NOT_FOUND,
        format!("Model '{}' was not found", call.model),
    );
    let mut sent: Option<Box<Sent>> = None;
    for (i, target) in targets.iter().enumerate() {
        let more = i + 1 < targets.len();
        if i > 0 {
            log.previous_targets.push(targets[i - 1].clone());
        }
        if let Some(policy) = &call.key_policy
            && !policy.allows_model(target)
        {
            last = (
                StatusCode::FORBIDDEN,
                format!("This API key is not allowed to use target model '{target}'"),
            );
            continue;
        }
        let destination = find_provider(&cfg, target, local_exact(target));
        log.provider = destination
            .as_ref()
            .map(|(provider, _)| provider.name.clone());
        log.model = target.clone();
        let attempt = match destination {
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
    log.local_generation = guard
        .as_ref()
        .and_then(|u| u._lease.as_ref())
        .map(|l| l.generation());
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
            tpm_key_id,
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
    if call.endpoint == Endpoint::ImagesGenerations {
        log.images = canonical
            .as_ref()
            .and_then(|v| v["data"].as_array())
            .map_or(0, |a| a.len() as u64);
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
    if let Some(key_id) = tpm_key_id {
        let total = usage
            .prompt_tokens
            .unwrap_or(0)
            .saturating_add(usage.completion_tokens.unwrap_or(0));
        state.rate_limiter.record_tokens(key_id, total);
    }
    let mut canonical = canonical;
    let renamed = canonical
        .as_mut()
        .is_some_and(|body| restore_model_name(body, &log.model));
    log_finish(state, log, started, status, None, preview);

    let body: Bytes = match (upstream == call.protocol, call.protocol, canonical) {
        (true, _, Some(c)) if renamed => Bytes::from(c.to_string()),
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

/// Replaces the wire name an MLX server echoes with the model's real id. Returns whether the
/// body changed.
fn restore_model_name(body: &mut Value, model: &str) -> bool {
    if model == MLX_WIRE_MODEL || body.get("model").and_then(Value::as_str) != Some(MLX_WIRE_MODEL)
    {
        return false;
    }
    body["model"] = json!(model);
    true
}

/// [`restore_model_name`] for one streamed event; events from other servers are not re-encoded.
fn event_with_model_name(event: SseEvent, model: &str) -> SseEvent {
    if !event.data.contains(MLX_WIRE_MODEL) {
        return event;
    }
    match event.parse_json() {
        Some(mut body) if body.is_object() => {
            if restore_model_name(&mut body, model) {
                SseEvent {
                    event: event.event,
                    data: body.to_string(),
                }
            } else {
                event
            }
        }
        _ => event,
    }
}

/// Watches the canonical (OpenAI) chunks of a stream for timing, preview and usage.
#[derive(Default)]
struct StreamStats {
    ttft_ms: Option<u64>,
    preview: String,
    error: Option<String>,
    usage: UsageInfo,
}

impl StreamStats {
    fn observe(&mut self, event: &SseEvent, started: Instant) {
        let Some(v) = event.parse_json() else { return };
        if v.get("error").is_some_and(|e| !e.is_null()) || event.event.as_deref() == Some("error") {
            self.error = Some(error_message(event.data.as_bytes()));
        }
        self.usage.absorb(&v);
        let delta = v.pointer("/choices/0/delta");
        let text = delta
            .and_then(|d| d.get("content"))
            .and_then(Value::as_str)
            .or_else(|| v.pointer("/choices/0/text").and_then(Value::as_str))
            .unwrap_or_default();
        let produced = !text.is_empty()
            || delta.and_then(reasoning_text).is_some()
            || delta.and_then(|d| d.get("tool_calls")).is_some();
        if produced {
            if self.ttft_ms.is_none() {
                self.ttft_ms = Some(elapsed_ms(started));
            }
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
    tpm_key_id: Option<Uuid>,
) -> Response {
    let status = response.status();
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(STREAM_CHANNEL);
    tokio::spawn(async move {
        // The slot stays busy (not evictable) until the stream ends.
        let _guard = guard;
        let passthrough = upstream == client;
        let served_model = log.model.clone();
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
                        .into_iter()
                        .map(|e| event_with_model_name(e, &served_model))
                        .collect()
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

        loop {
            let next = tokio::select! {
                biased;
                _ = tx.closed() => {
                    stream_err = Some("Client disconnected".into());
                    break;
                }
                item = stream.next() => item,
            };
            let Some(item) = next else { break };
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
        drop(stream);
        drop(_guard);
        if stream_err.as_deref() != Some("Client disconnected") {
            let tail = process(parser.finish(), true, &mut stats);
            if !tail.is_empty() {
                let _ = tx.send(Ok(Bytes::from(tail))).await;
            }
            if let Some(err) = &stream_err {
                let _ = tx.send(Err(std::io::Error::other(err.clone()))).await;
            }
        }

        let duration = elapsed_ms(started);
        let completion = stats.usage.completion_tokens;
        if let Some(key_id) = tpm_key_id {
            let total = stats
                .usage
                .prompt_tokens
                .unwrap_or(0)
                .saturating_add(completion.unwrap_or(0));
            state.rate_limiter.record_tokens(key_id, total);
        }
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
        log_finish(
            &state,
            log,
            started,
            status,
            stream_err.or(stats.error),
            preview,
        );
    });

    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    (status, headers, Body::from_stream(ReceiverStream::new(rx))).into_response()
}

fn build_multipart_form(
    parts: &[MultipartPart],
    model: &str,
    whisper_local: bool,
    translate: bool,
) -> reqwest::multipart::Form {
    let mut form = reqwest::multipart::Form::new();
    let mut has_response_format = false;
    for part in parts {
        if part.name == "model" {
            if !whisper_local {
                form = form.text("model", model.to_string());
            }
            continue;
        }
        if part.name == "response_format" {
            has_response_format = true;
        }
        let mut p = reqwest::multipart::Part::bytes(part.bytes.to_vec());
        if let Some(fname) = &part.file_name {
            p = p.file_name(fname.clone());
        }
        if let Some(ct) = &part.content_type
            && let Ok(with_ct) = p.mime_str(ct)
        {
            p = with_ct;
        } else {
            p = reqwest::multipart::Part::bytes(part.bytes.to_vec());
            if let Some(fname) = &part.file_name {
                p = p.file_name(fname.clone());
            }
        }
        form = form.part(part.name.clone(), p);
    }
    if whisper_local {
        if !has_response_format {
            form = form.text("response_format", "json");
        }
        if translate {
            form = form.text("translate", "true");
        }
    }
    form
}

/// Runs an upload `/v1` request (`/v1/audio/transcriptions`, `/v1/audio/translations`,
/// `/v1/images/edits`, `/v1/audio/speech`) through routing presets, scheduler leases, and
/// cluster/provider failover. The response body passes through with its content type.
pub async fn run_upload(state: &ServerState, call: UploadCall) -> Response {
    run_upload_with_policy(state, call, None).await
}

/// Like [`run_upload`], also enforcing an API key's model ACL policy.
pub async fn run_upload_with_policy(
    state: &ServerState,
    call: UploadCall,
    key_policy: Option<ApiKeyPolicy>,
) -> Response {
    let started = Instant::now();
    if let Some(policy) = &key_policy
        && !policy.allows_model(&call.model)
    {
        let log = RequestLogEntry {
            id: Uuid::new_v4(),
            timestamp: Utc::now(),
            method: "POST".into(),
            path: call.path.into(),
            model: if call.model.trim().is_empty() {
                "(none)".into()
            } else {
                call.model.clone()
            },
            streaming: false,
            request_preview: call.preview.clone(),
            client: call.client.clone(),
            ..Default::default()
        };
        let msg = format!(
            "This API key is not allowed to use model '{}'",
            call.model.trim()
        );
        return finish_error(
            state,
            log,
            started,
            Protocol::OpenAi,
            StatusCode::FORBIDDEN,
            &msg,
        );
    }
    let client_speech = match (&call.endpoint, &call.body) {
        (Endpoint::AudioSpeech, UploadBody::Json(body)) => {
            Some(speech::extract_client_options(body))
        }
        _ => None,
    };
    let cfg = state.config.read().await.clone();
    let route = plan(&cfg, &call.model, &json!({}));
    let (preset, targets) = (route.preset, route.targets);
    let mut log = RequestLogEntry {
        local_generation: None,
        id: Uuid::new_v4(),
        timestamp: Utc::now(),
        method: "POST".into(),
        path: call.path.into(),
        model: if call.model.trim().is_empty() {
            "(none)".into()
        } else {
            call.model.clone()
        },
        streaming: false,
        request_preview: call.preview.clone(),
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
            Protocol::OpenAi,
            StatusCode::SERVICE_UNAVAILABLE,
            &msg,
        );
    }

    let local_exact = {
        let models: std::collections::HashSet<_> = state
            .models
            .read()
            .await
            .iter()
            .map(|m| m.id.clone())
            .collect();
        move |id: &str| models.contains(id)
    };
    let mut last = (
        StatusCode::NOT_FOUND,
        format!("Model '{}' was not found", call.model),
    );
    let mut sent: Option<Box<Sent>> = None;

    for (i, target) in targets.iter().enumerate() {
        let more = i + 1 < targets.len();
        if i > 0 {
            log.previous_targets.push(targets[i - 1].clone());
        }
        if let Some(policy) = &key_policy
            && !policy.allows_model(target)
        {
            last = (
                StatusCode::FORBIDDEN,
                format!("This API key is not allowed to use target model '{target}'"),
            );
            continue;
        }
        let destination = find_provider(&cfg, target, local_exact(target));
        log.provider = destination
            .as_ref()
            .map(|(provider, _)| provider.name.clone());
        log.model = target.clone();
        let attempt = match destination {
            Some((provider, model)) => {
                if provider.kind != ProviderKind::OpenAi {
                    Attempt::Next {
                        status: StatusCode::BAD_REQUEST,
                        message: format!(
                            "Provider '{}' only supports chat requests",
                            provider.name
                        ),
                    }
                } else {
                    let base = provider.endpoint();
                    let url = format!("{base}{}", call.endpoint.openai_suffix());
                    let mut req = match &call.body {
                        UploadBody::Multipart(parts) => state
                            .http
                            .post(url)
                            .multipart(build_multipart_form(parts, &model.id, false, false)),
                        UploadBody::Json(body) => {
                            state.http.post(url).json(&with_model(body, &model.id))
                        }
                    };
                    if let Some(key) = provider
                        .api_key
                        .as_deref()
                        .map(str::trim)
                        .filter(|k| !k.is_empty())
                    {
                        req = req.bearer_auth(key);
                    }
                    for (name, value) in &provider.headers {
                        req = req.header(name, value);
                    }
                    match req.send().await {
                        Ok(response) => Attempt::Sent(Box::new(Sent {
                            response,
                            protocol: Protocol::OpenAi,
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
            }
            None => try_enif_upload(state, &call, target).await,
        };
        match attempt {
            Attempt::Sent(s) if more && retryable(s.response.status()) => {
                let status = s.response.status();
                let model = s.model.clone();
                let bytes = s.response.bytes().await.unwrap_or_default();
                last = (status, format!("{model}: {}", error_message(&bytes)));
            }
            Attempt::Sent(s) => {
                sent = Some(s);
                break;
            }
            Attempt::Next { status, message } => {
                last = (status, message);
            }
        }
    }
    drop(local_exact);

    let Some(sent) = sent else {
        return finish_error(state, log, started, Protocol::OpenAi, last.0, &last.1);
    };
    let Sent {
        response,
        model,
        node,
        provider,
        queue_ms,
        guard,
        ..
    } = *sent;
    log.model = model;
    log.local_generation = guard
        .as_ref()
        .and_then(|u| u._lease.as_ref())
        .map(|l| l.generation());
    log.node = node;
    log.provider = provider.map(|p| p.name);
    log.queue_ms = queue_ms;
    let status = response.status();
    let content_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .cloned()
        .unwrap_or_else(|| HeaderValue::from_static("application/json"));
    let is_local_speech =
        call.endpoint == Endpoint::AudioSpeech && log.node.is_none() && log.provider.is_none();
    let ct_str = content_type.to_str().unwrap_or_default().to_string();
    let is_sse_upstream = ct_str.to_ascii_lowercase().contains("text/event-stream");
    let pass_through_stream = is_local_speech
        && status.is_success()
        && (is_sse_upstream
            || (client_speech.is_some_and(|o| o.stream_format == Some(StreamFormat::Audio))
                && response.content_length().is_none()));
    if pass_through_stream {
        log.streaming = true;
        let preview = if is_sse_upstream {
            "streaming speech SSE".to_string()
        } else {
            "streaming speech audio".to_string()
        };
        log_finish(state, log, started, status, None, preview);
        let upstream_stream = response.bytes_stream();
        let stream = futures_util::stream::unfold(
            (upstream_stream, guard),
            |(mut inner, held_guard)| async move {
                match inner.next().await {
                    Some(item) => Some((item, (inner, held_guard))),
                    None => {
                        drop(held_guard);
                        None
                    }
                }
            },
        );
        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_TYPE, content_type);
        if is_sse_upstream {
            headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        }
        return (status, headers, Body::from_stream(stream)).into_response();
    }

    let header_audio_seconds = parse_audio_duration_header(response.headers());
    let bytes = match response.bytes().await {
        Ok(b) => b,
        Err(err) => {
            drop(guard);
            let msg = format!("Failed reading the upstream response: {err}");
            return finish_error(
                state,
                log,
                started,
                Protocol::OpenAi,
                StatusCode::BAD_GATEWAY,
                &msg,
            );
        }
    };
    drop(guard);

    if status.is_success()
        && let Ok(result) = serde_json::from_slice::<Value>(&bytes)
    {
        if call.endpoint == Endpoint::ImagesEdits {
            log.images = result["data"].as_array().map_or(0, |a| a.len() as u64);
        } else if call.endpoint.task() == "audio" {
            log.audio_seconds = result["duration"]
                .as_f64()
                .or_else(|| result.pointer("/usage/seconds").and_then(Value::as_f64))
                .filter(|s| *s > 0. && s.is_finite())
                .or(header_audio_seconds);
        }
    } else if status.is_success() && call.endpoint.task() == "audio" {
        log.audio_seconds = header_audio_seconds;
    }
    if status.is_success() && call.endpoint == Endpoint::AudioSpeech {
        log.audio_seconds = speech::wav_seconds(&bytes);
    }

    let (bytes, content_type) = if is_local_speech && status.is_success() {
        let opts = client_speech.unwrap_or_default();
        let (encoded, encoded_ct) = match opts.response_format {
            Some(fmt) => audio_encode::transcode_speech(bytes, &ct_str, fmt).await,
            None => (bytes, ""),
        };
        let final_ct = if encoded_ct.is_empty() {
            content_type
        } else {
            HeaderValue::from_static(encoded_ct)
        };
        if opts.stream_format == Some(StreamFormat::Sse) {
            log.streaming = true;
            log_finish(
                state,
                log,
                started,
                status,
                None,
                "streaming speech SSE".into(),
            );
            let mut headers = HeaderMap::new();
            headers.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/event-stream"),
            );
            headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
            let sse_stream =
                audio_encode::audio_to_sse_stream(encoded, SSE_AUDIO_CHUNK_BYTES, opts.input_chars);
            return (status, headers, Body::from_stream(sse_stream)).into_response();
        }
        (encoded, final_ct)
    } else {
        (bytes, content_type)
    };

    let preview = if content_type
        .to_str()
        .is_ok_and(|ct| ct.contains("json") || ct.starts_with("text/"))
    {
        truncate_preview(&String::from_utf8_lossy(&bytes), RESPONSE_PREVIEW_CHARS)
    } else {
        format!("binary response ({} B)", bytes.len())
    };
    let err = (!status.is_success()).then(|| error_message(&bytes));
    log_finish(state, log, started, status, err, preview);

    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, content_type);
    if log_is_sse(&headers) {
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    }
    (status, headers, bytes).into_response()
}

fn log_is_sse(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.contains("text/event-stream"))
}

/// `body` with its `model` field set to the id the upstream knows.
fn with_model(body: &Value, model: &str) -> Value {
    let mut body = body.clone();
    if let Some(obj) = body.as_object_mut() {
        obj.insert("model".into(), Value::String(model.to_string()));
    }
    body
}

/// Upstream URL and whisper-server mode for an audio upload (transcription or translation).
/// Local `whisper.cpp` servers expose `/inference`; local ONNX transcription servers (Parakeet)
/// and remote Enif cluster nodes expose OpenAI `/v1/audio/{transcriptions,translations}`.
fn local_upload_target(
    base: &str,
    endpoint: Endpoint,
    is_remote_node: bool,
    engine: Option<enif_core::ModelEngine>,
) -> (String, bool) {
    let is_local_whisper =
        !is_remote_node && endpoint.is_audio() && engine != Some(enif_core::ModelEngine::Onnx);
    let url = if is_local_whisper {
        format!("{base}/inference")
    } else {
        format!("{base}/v1{}", endpoint.openai_suffix())
    };
    (url, is_local_whisper)
}

async fn try_enif_upload(state: &ServerState, call: &UploadCall, target: &str) -> Attempt {
    let mut failed: Vec<String> = Vec::new();
    let mut last_busy: Option<Box<Sent>> = None;
    loop {
        let upstream = match crate::gateway::resolve_upstream_for_client(
            state,
            call.endpoint,
            target,
            &failed,
            None,
            call.client.as_deref(),
        )
        .await
        {
            Ok(u) => u,
            Err(resp) => {
                if let Some(prev) = last_busy {
                    return Attempt::Sent(prev);
                }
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
        let local_engine = if upstream.node.is_none() && call.endpoint.is_audio() {
            state
                .models
                .read()
                .await
                .iter()
                .find(|m| m.id == upstream.model_id)
                .map(|m| m.engine)
        } else {
            None
        };
        let (url, is_local_whisper) = local_upload_target(
            &upstream.base,
            call.endpoint,
            upstream.node.is_some(),
            local_engine,
        );
        let mut req = match &call.body {
            UploadBody::Multipart(parts) => state.http.post(url).multipart(build_multipart_form(
                parts,
                &upstream.model_id,
                is_local_whisper,
                call.endpoint == Endpoint::AudioTranslations,
            )),
            UploadBody::Json(body) => {
                let mut body = with_model(body, &upstream.model_id);
                // Another Enif node adapts the request to its own model; only this server's
                // llama-server needs it here.
                if upstream.node.is_none() && call.endpoint == Endpoint::AudioSpeech {
                    speech::adapt_for_local(state, &upstream, &mut body).await;
                }
                state.http.post(url).json(&body)
            }
        };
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
                let status = response.status();
                if let Some(node) = upstream.node.clone()
                    && failed.len() < MAX_NODE_FAILOVERS
                    && is_node_overloaded(status)
                {
                    tracing::warn!(
                        "Cluster node '{node}' returned HTTP {status}; trying another candidate"
                    );
                    failed.push(node);
                    last_busy = Some(Box::new(Sent {
                        response,
                        protocol: Protocol::OpenAi,
                        model: upstream.model_id.clone(),
                        node: upstream.node.clone(),
                        provider: None,
                        price: None,
                        queue_ms: upstream.queue_ms,
                        guard: None,
                    }));
                    drop(upstream);
                    continue;
                }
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

#[cfg(test)]
mod tests {
    use super::*;
    use enif_core::{RoutePreset, RouteRule};

    #[test]
    fn disabled_effort_does_not_match_any_reasoning() {
        for value in ["none", "NONE", " off "] {
            assert!(!condition_matches(
                &RouteCondition::Reasoning { effort: None },
                &json!({"reasoning_effort":value})
            ));
        }
    }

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
                    and: vec![],
                    when: RouteCondition::Images,
                    targets: vec!["vision".into()],
                    settings: RouteRequestSettings::default(),
                },
                RouteRule {
                    and: vec![],
                    when: RouteCondition::LongContext { min_tokens: 100 },
                    targets: vec!["big".into()],
                    settings: RouteRequestSettings::default(),
                },
            ],
            ..RoutePreset::default()
        });
        let plain = json!({ "messages": [{ "role": "user", "content": "hi" }] });
        let r = plan(&cfg, "Coder", &plain);
        assert_eq!(r.preset.as_deref(), Some("coder"));
        assert_eq!(r.targets, vec!["local/qwen", "openrouter/x"]);
        assert_eq!(
            plan(&cfg, "claude-sonnet-4", &plain).preset.as_deref(),
            Some("coder")
        );
        let long = json!({ "messages": [{ "role": "user", "content": "x".repeat(800) }] });
        assert_eq!(plan(&cfg, "coder", &long).targets, vec!["big".to_string()]);
        let image = json!({ "messages": [{ "role": "user", "content": [{ "type": "image_url", "image_url": { "url": "u" } }] }] });
        assert_eq!(
            plan(&cfg, "coder", &image).targets,
            vec!["vision".to_string()]
        );
        cfg.presets[0].rules[0].and.push(RouteCondition::Tools);
        assert_eq!(plan(&cfg, "coder", &image).rule, None);
        let mut both = image;
        both["tools"] = json!([{"type":"function"}]);
        let matched = plan(&cfg, "coder", &both);
        assert_eq!(matched.rule, Some(1));
        assert_eq!(matched.targets, vec!["vision"]);
        let other = plan(&cfg, "other", &plain);
        assert_eq!(other.preset, None);
        assert_eq!(other.targets, vec!["other".to_string()]);
    }

    #[test]
    fn routing_matches_reasoning_effort_levels_and_legacy_json() {
        // Legacy configs wrote `{"type":"reasoning"}` without `effort`.
        let legacy: RouteCondition = serde_json::from_str(r#"{"type":"reasoning"}"#).unwrap();
        assert_eq!(legacy, RouteCondition::Reasoning { effort: None });
        assert_eq!(
            serde_json::to_string(&legacy).unwrap(),
            r#"{"type":"reasoning"}"#
        );

        let mut cfg = AppConfig::default();
        cfg.presets.push(RoutePreset {
            name: "auto".into(),
            targets: vec!["default-model".into()],
            rules: vec![
                RouteRule {
                    and: vec![],
                    when: RouteCondition::Reasoning {
                        effort: Some(ReasoningEffort::High),
                    },
                    targets: vec!["deep-model".into()],
                    settings: RouteRequestSettings::default(),
                },
                RouteRule {
                    and: vec![],
                    when: RouteCondition::Reasoning {
                        effort: Some(ReasoningEffort::Low),
                    },
                    targets: vec!["fast-think".into()],
                    settings: RouteRequestSettings::default(),
                },
                RouteRule {
                    and: vec![],
                    when: RouteCondition::Reasoning {
                        effort: Some(ReasoningEffort::None),
                    },
                    targets: vec!["instant-model".into()],
                    settings: RouteRequestSettings::default(),
                },
            ],
            ..RoutePreset::default()
        });

        assert_eq!(
            plan(&cfg, "auto", &json!({ "reasoning_effort": "high" })).targets,
            vec!["deep-model"]
        );
        assert_eq!(
            plan(&cfg, "auto", &json!({ "reasoning_effort": "low" })).targets,
            vec!["fast-think"]
        );
        assert_eq!(
            plan(&cfg, "auto", &json!({ "reasoning_effort": "none" })).targets,
            vec!["instant-model"]
        );
        assert_eq!(
            plan(&cfg, "auto", &json!({})).targets,
            vec!["instant-model"]
        );
        assert_eq!(
            plan(&cfg, "auto", &json!({ "reasoning_effort": "medium" })).targets,
            vec!["default-model"]
        );
    }

    #[test]
    fn routing_applies_request_settings_and_rule_overrides() {
        let mut cfg = AppConfig::default();
        cfg.presets.push(RoutePreset {
            name: "coder".into(),
            targets: vec!["qwen-coder".into()],
            settings: RouteRequestSettings {
                override_client: false,
                reasoning_effort: Some(ReasoningEffort::Low),
                temperature: Some(0.6),
                top_p: Some(0.95),
                max_tokens: Some(4096),
            },
            rules: vec![RouteRule {
                and: vec![],
                when: RouteCondition::Tools,
                // Empty targets inherits preset targets while overriding request settings.
                targets: vec![],
                settings: RouteRequestSettings {
                    override_client: true,
                    reasoning_effort: Some(ReasoningEffort::Medium),
                    temperature: Some(0.2),
                    top_p: None,
                    max_tokens: None,
                },
            }],
            ..RoutePreset::default()
        });

        // Plain request: preset defaults apply only to missing fields.
        let mut plain = InferenceCall::openai(
            "/v1/chat/completions",
            Endpoint::Chat,
            json!({ "model": "coder", "temperature": 0.9, "messages": [] }),
            None,
        );
        let r = plan(&cfg, &plain.model, &plain.openai_body);
        apply_route_settings(&mut plain, &r.base_settings, r.rule_settings.as_ref());
        assert_eq!(r.targets, vec!["qwen-coder"]);
        assert_eq!(plain.openai_body["reasoning_effort"], "low");
        assert_eq!(plain.openai_body["temperature"], 0.9);
        assert!((plain.openai_body["top_p"].as_f64().unwrap() - 0.95).abs() < 1e-6);
        assert_eq!(plain.openai_body["max_tokens"], 4096);

        // Tools request: rule inherits targets and forces reasoning_effort + temperature.
        let mut with_tools = InferenceCall::openai(
            "/v1/chat/completions",
            Endpoint::Chat,
            json!({
                "model": "coder",
                "temperature": 0.9,
                "reasoning_effort": "none",
                "tools": [{ "type": "function", "function": { "name": "ls" } }],
                "messages": []
            }),
            None,
        );
        let r = plan(&cfg, &with_tools.model, &with_tools.openai_body);
        apply_route_settings(&mut with_tools, &r.base_settings, r.rule_settings.as_ref());
        assert_eq!(r.targets, vec!["qwen-coder"]);
        assert_eq!(with_tools.openai_body["reasoning_effort"], "medium");
        assert!((with_tools.openai_body["temperature"].as_f64().unwrap() - 0.2).abs() < 1e-6);
        assert!((with_tools.openai_body["top_p"].as_f64().unwrap() - 0.95).abs() < 1e-6);

        // Anthropic pass-through keeps `client_body` thinking budget & headroom in sync.
        let mut anth = InferenceCall::anthropic(
            json!({
                "model": "coder",
                "max_tokens": 2048,
                "temperature": 0.7,
                "messages": [{ "role": "user", "content": "hi" }]
            }),
            None,
        );
        let force_high = RouteRequestSettings {
            override_client: true,
            reasoning_effort: Some(ReasoningEffort::High),
            temperature: Some(0.3),
            top_p: None,
            max_tokens: None,
        };
        apply_route_settings(&mut anth, &force_high, None);
        assert_eq!(anth.client_body["thinking"]["type"], "enabled");
        assert_eq!(anth.client_body["thinking"]["budget_tokens"], 16_384);
        assert!(anth.client_body.get("temperature").is_none());
        assert!(anth.client_body["max_tokens"].as_u64().unwrap() >= 16_384 + 1024);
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

    #[test]
    fn mlx_local_slot_rewrites_model_to_default_model() {
        let call = InferenceCall::openai(
            "/v1/chat/completions",
            Endpoint::Chat,
            json!({
                "model": "mlx-community/Qwen3-8B-4bit",
                "messages": [{"role": "user", "content": "hi"}]
            }),
            None,
        );
        let mlx = openai_body_for_engine(
            &call,
            "mlx-community/Qwen3-8B-4bit",
            Some(enif_core::ModelEngine::Mlx),
        );
        assert_eq!(mlx["model"], "default_model");

        let llama = openai_body_for_engine(
            &call,
            "demo/model-Q4_K_M",
            Some(enif_core::ModelEngine::LlamaCpp),
        );
        assert_eq!(llama["model"], "demo/model-Q4_K_M");

        let remote = openai_body_for_engine(&call, "mlx-community/Qwen3-8B-4bit", None);
        assert_eq!(remote["model"], "mlx-community/Qwen3-8B-4bit");
    }

    #[test]
    fn mlx_replies_carry_the_real_model_name() {
        let id = "mlx-community/Qwen3-8B-4bit";
        let mut body = json!({ "model": "default_model", "choices": [] });
        assert!(restore_model_name(&mut body, id));
        assert_eq!(body["model"], id);
        assert!(!restore_model_name(&mut body, id), "already right");

        let chunk = json!({
            "model": "default_model",
            "choices": [{ "index": 0, "delta": { "content": "Hi" } }]
        });
        let renamed = event_with_model_name(SseEvent::json(&chunk), id)
            .parse_json()
            .expect("still JSON");
        assert_eq!(renamed["model"], id);
        assert_eq!(renamed["choices"], chunk["choices"]);

        // Other servers' events pass through untouched, even when they mention the name.
        for data in [
            r#"{"model": "other",  "choices": [{"delta": {"content": "default_model"}}]}"#,
            "[DONE]",
        ] {
            assert_eq!(event_with_model_name(SseEvent::data(data), id).data, data);
        }
    }

    #[test]
    fn mlx_reasoning_chunks_set_the_first_token_time() {
        let mut stats = StreamStats::default();
        let chunk = json!({
            "model": "default_model",
            "choices": [{ "index": 0, "delta": { "role": "assistant", "reasoning": "Okay" } }]
        });
        stats.observe(&SseEvent::json(&chunk), Instant::now());
        assert!(stats.ttft_ms.is_some());
    }

    #[test]
    fn audio_upload_routes_onnx_to_v1_and_whisper_to_inference() {
        let base = "http://127.0.0.1:41234";
        assert_eq!(
            local_upload_target(
                base,
                Endpoint::AudioTranscriptions,
                false,
                Some(enif_core::ModelEngine::Onnx)
            ),
            (
                "http://127.0.0.1:41234/v1/audio/transcriptions".to_string(),
                false
            )
        );
        assert_eq!(
            local_upload_target(
                base,
                Endpoint::AudioTranslations,
                false,
                Some(enif_core::ModelEngine::Onnx)
            ),
            (
                "http://127.0.0.1:41234/v1/audio/translations".to_string(),
                false
            )
        );
        assert_eq!(
            local_upload_target(
                base,
                Endpoint::AudioTranscriptions,
                false,
                Some(enif_core::ModelEngine::WhisperCpp)
            ),
            ("http://127.0.0.1:41234/inference".to_string(), true)
        );
        assert_eq!(
            local_upload_target(
                base,
                Endpoint::AudioTranscriptions,
                true,
                Some(enif_core::ModelEngine::WhisperCpp)
            ),
            (
                "http://127.0.0.1:41234/v1/audio/transcriptions".to_string(),
                false
            )
        );
    }

    #[test]
    fn parses_x_audio_duration_header_safely() {
        let mut h = HeaderMap::new();
        assert_eq!(parse_audio_duration_header(&h), None);
        h.insert("x-audio-duration", HeaderValue::from_static(" 12.34 "));
        assert_eq!(parse_audio_duration_header(&h), Some(12.34));
        for bad in ["0", "-3.5", "NaN", "inf", "abc", ""] {
            h.insert("x-audio-duration", HeaderValue::from_static(bad));
            assert_eq!(
                parse_audio_duration_header(&h),
                None,
                "expected None for {bad}"
            );
        }
    }

    #[tokio::test]
    async fn cluster_429_and_503_fail_over_to_another_worker() {
        use axum::routing::{get, post};
        use tokio::net::TcpListener;

        async fn spawn_mock_node(chat_status: StatusCode, body: &'static str) -> String {
            let app = axum::Router::new()
                .route(
                    "/enif/status",
                    get(|| async {
                        axum::Json(json!({
                            "running": true,
                            "host": "127.0.0.1",
                            "port": 0,
                            "cors_enabled": false,
                            "auth_enabled": false,
                            "jit_load": true,
                            "idle_ttl_secs": 300,
                            "local_models_count": 1,
                            "runtime": null,
                            "hardware": {
                                "os": "linux",
                                "arch": "x86_64",
                                "cpu_brand": "mock",
                                "cpu_physical_cores": 4,
                                "cpu_logical_cores": 8,
                                "cpu_usage_percent": 0.0,
                                "ram_total_bytes": 16_000_000_000u64,
                                "ram_used_bytes": 1_000_000_000u64,
                                "ram_available_bytes": 15_000_000_000u64,
                                "gpus": [],
                                "recommended_backend": "cpu"
                            },
                            "slots": [],
                            "scheduler": {
                                "models": [{
                                    "model_id": "m1",
                                    "phase": "ready",
                                    "in_flight": 0,
                                    "vram_bytes": 100
                                }],
                                "queue": [],
                                "vram_budget_bytes": null,
                                "max_loaded_models": 2
                            }
                        }))
                    }),
                )
                .route(
                    "/enif/models",
                    get(|| async {
                        axum::Json(json!([{
                            "id": "m1",
                            "display_name": "m1",
                            "total_bytes": 100,
                            "estimated_vram_bytes": 100
                        }]))
                    }),
                )
                .route(
                    "/v1/chat/completions",
                    post(move || async move {
                        (
                            chat_status,
                            [(header::CONTENT_TYPE, "application/json")],
                            body,
                        )
                    }),
                );
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            format!("http://{addr}")
        }

        let w1 = spawn_mock_node(
            StatusCode::TOO_MANY_REQUESTS,
            r#"{"error":{"message":"busy"}}"#,
        )
        .await;
        let w2 = spawn_mock_node(
            StatusCode::OK,
            r#"{"id":"ok","choices":[{"message":{"role":"assistant","content":"from-w2"}}]}"#,
        )
        .await;

        let mut cfg = AppConfig::default();
        cfg.cluster.enabled = true;
        cfg.cluster.serve_locally = false;
        cfg.cluster.nodes = vec![
            enif_core::ClusterNode {
                name: "w1".into(),
                url: w1,
                api_key: None,
                enabled: true,
                replicate: vec![],
            },
            enif_core::ClusterNode {
                name: "w2".into(),
                url: w2,
                api_key: None,
                enabled: true,
                replicate: vec![],
            },
        ];
        let dir = std::env::temp_dir().join(format!("enif-failover-{}", Uuid::new_v4()));
        let auth =
            std::sync::Arc::new(crate::auth::AuthService::open(dir.join("auth.json")).unwrap());
        let state = ServerState::new(
            cfg.clone(),
            vec![],
            enif_hw::detect_hardware(),
            enif_runtime::RuntimeManager::new(),
            auth,
        );
        // Trigger a direct poll by using node_target-less poller loop or spawning briefly.
        let handle = state
            .cluster
            .spawn_poller(std::sync::Arc::clone(&state.config));
        for _ in 0..40 {
            let view = state.cluster.view(&cfg).await;
            if view
                .nodes
                .iter()
                .filter(|n| n.health == cluster::NodeHealth::Online)
                .count()
                == 2
            {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
        handle.abort();

        let call = InferenceCall::openai(
            "/v1/chat/completions",
            Endpoint::Chat,
            json!({"model":"m1","messages":[{"role":"user","content":"hi"}]}),
            None,
        );
        let resp = run(&state, call).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let val: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(val["choices"][0]["message"]["content"], "from-w2");

        // All overloaded: original 429 is returned when no other node can serve it.
        let w1_only_503 = spawn_mock_node(
            StatusCode::SERVICE_UNAVAILABLE,
            r#"{"error":{"message":"overloaded"}}"#,
        )
        .await;
        let mut cfg2 = AppConfig::default();
        cfg2.cluster.enabled = true;
        cfg2.cluster.serve_locally = false;
        cfg2.cluster.nodes = vec![enif_core::ClusterNode {
            name: "only".into(),
            url: w1_only_503,
            api_key: None,
            enabled: true,
            replicate: vec![],
        }];
        let state2 = ServerState::new(
            cfg2.clone(),
            vec![],
            enif_hw::detect_hardware(),
            enif_runtime::RuntimeManager::new(),
            std::sync::Arc::new(crate::auth::AuthService::open(dir.join("auth2.json")).unwrap()),
        );
        let h2 = state2
            .cluster
            .spawn_poller(std::sync::Arc::clone(&state2.config));
        for _ in 0..40 {
            if state2
                .cluster
                .view(&cfg2)
                .await
                .nodes
                .iter()
                .any(|n| n.health == cluster::NodeHealth::Online)
            {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
        h2.abort();
        let call2 = InferenceCall::openai(
            "/v1/chat/completions",
            Endpoint::Chat,
            json!({"model":"m1","messages":[{"role":"user","content":"hi"}]}),
            None,
        );
        let resp2 = run(&state2, call2).await;
        assert_eq!(resp2.status(), StatusCode::SERVICE_UNAVAILABLE);
        let _ = std::fs::remove_dir_all(dir);
    }
}
