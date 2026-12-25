//! OpenAI `/v1/responses` API mapped onto Enif's canonical chat-completion pipeline.
//!
//! Supports:
//! - Non-streaming and SSE streaming (`stream: true`) with Responses API event translation.
//! - Stateful `previous_response_id` chaining with bounded LRU/TTL storage scoped per client.
//! - `GET /v1/responses/{id}` and `DELETE /v1/responses/{id}` scoped per client.
//! - Richer input and request mapping (`input_text`, `output_text`, `input_image`, `developer`
//!   role, `text.format` -> `response_format`, `top_p`, `tool_choice`).

use std::collections::HashMap;
use std::path::{Path as FsPath, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Extension;
use axum::Json;
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use chrono::Utc;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

use crate::forward::{self, Endpoint, InferenceCall};
use crate::gateway::{KeyPolicy, RequestClient, ResponseOwner, ServerState};
use crate::translate::{
    SseEvent, SseParser, UsageInfo, error_message, openai_error_body, reasoning_text,
};

const MAX_STORED_RESPONSES: usize = 512;
const MAX_STORED_RESPONSES_BYTES: usize = 64 * 1024 * 1024;
const MAX_CLIENT_RESPONSES: usize = 64;
const MAX_CLIENT_BYTES: usize = 16 * 1024 * 1024;
const MAX_RESPONSE_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_STORED_DATA_URL_BYTES: usize = 4 * 1024;
const RESPONSE_TTL: Duration = Duration::from_secs(60 * 60);
const STREAM_CHANNEL: usize = 32;

/// Bounded, TTL-expiring, LRU-evicting in-memory store for `/v1/responses` state.
///
/// Every entry is scoped to the owner key attached by the auth middleware so clients can
/// only chain, read, or delete their own responses, and per-client + global byte caps prevent
/// cross-tenant eviction or memory exhaustion.
#[derive(Clone)]
pub struct ResponsesStore {
    inner: Arc<Mutex<StoreInner>>,
    save_lock: Arc<Mutex<()>>,
    max_entries: usize,
    max_bytes: usize,
    max_client_entries: usize,
    max_client_bytes: usize,
    ttl: Duration,
}

struct StoreInner {
    entries: HashMap<String, StoredResponse>,
    total_bytes: usize,
    next_seq: u64,
    persist_path: Option<PathBuf>,
}

struct StoredResponse {
    client_id: Option<String>,
    messages: Vec<Value>,
    response: Value,
    size_bytes: usize,
    created_at: Instant,
    created_at_unix_ms: i64,
    last_used_seq: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedResponse {
    id: String,
    #[serde(default)]
    client_id: Option<String>,
    #[serde(default)]
    messages: Vec<Value>,
    response: Value,
    created_at_unix_ms: i64,
    #[serde(default)]
    last_used_seq: u64,
}

fn write_persisted(path: &FsPath, entries: &[PersistedResponse]) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let payload = serde_json::to_vec(entries)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("responses-store.json");
    let tmp = path.with_file_name(format!(".{file_name}.{}.tmp", Uuid::new_v4().simple()));
    let write_res = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp)?;
        file.write_all(&payload)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, path)?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    write_res
}

impl Default for ResponsesStore {
    fn default() -> Self {
        Self::new()
    }
}

fn estimate_json_bytes(value: &Value) -> usize {
    match value {
        Value::Null => 4,
        Value::Bool(_) => 5,
        Value::Number(_) => 16,
        Value::String(s) => s.len().saturating_add(2),
        Value::Array(items) => items.iter().fold(2usize, |acc, v| {
            acc.saturating_add(estimate_json_bytes(v)).saturating_add(1)
        }),
        Value::Object(map) => map.iter().fold(2usize, |acc, (k, v)| {
            acc.saturating_add(k.len())
                .saturating_add(estimate_json_bytes(v))
                .saturating_add(4)
        }),
    }
}

fn strip_large_data_urls(messages: &[Value]) -> Vec<Value> {
    messages
        .iter()
        .map(|msg| {
            let Some(Value::Array(parts)) = msg.get("content") else {
                return msg.clone();
            };
            let mut changed = false;
            let cleaned: Vec<Value> = parts
                .iter()
                .map(|part| {
                    let url = part
                        .pointer("/image_url/url")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    if url.starts_with("data:") && url.len() > MAX_STORED_DATA_URL_BYTES {
                        changed = true;
                        json!({
                            "type": "text",
                            "text": "[inline image omitted from stored response history]"
                        })
                    } else {
                        part.clone()
                    }
                })
                .collect();
            if changed {
                let mut cloned = msg.clone();
                cloned["content"] = Value::Array(cleaned);
                cloned
            } else {
                msg.clone()
            }
        })
        .collect()
}

impl ResponsesStore {
    pub fn new() -> Self {
        Self::with_budgets(
            MAX_STORED_RESPONSES,
            MAX_STORED_RESPONSES_BYTES,
            MAX_CLIENT_RESPONSES,
            MAX_CLIENT_BYTES,
            RESPONSE_TTL,
        )
    }

    pub fn with_limits(max_entries: usize, ttl: Duration) -> Self {
        Self::with_budgets(
            max_entries,
            MAX_STORED_RESPONSES_BYTES,
            MAX_CLIENT_RESPONSES,
            MAX_CLIENT_BYTES,
            ttl,
        )
    }

    pub fn with_budgets(
        max_entries: usize,
        max_bytes: usize,
        max_client_entries: usize,
        max_client_bytes: usize,
        ttl: Duration,
    ) -> Self {
        Self {
            inner: Arc::new(Mutex::new(StoreInner {
                entries: HashMap::new(),
                total_bytes: 0,
                next_seq: 1,
                persist_path: None,
            })),
            save_lock: Arc::new(Mutex::new(())),
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1),
            max_client_entries: max_client_entries.max(1),
            max_client_bytes: max_client_bytes.max(1),
            ttl,
        }
    }

    /// Enables disk persistence at `path` and reloads any non-expired entries while enforcing
    /// global and per-client entry and byte budgets.
    pub fn set_store_path(&self, path: PathBuf) {
        let loaded: Vec<PersistedResponse> = match std::fs::read(&path) {
            Ok(bytes) => match serde_json::from_slice(&bytes) {
                Ok(list) => list,
                Err(err) => {
                    tracing::warn!(
                        "Ignoring unreadable /v1/responses store {}: {err}",
                        path.display()
                    );
                    Vec::new()
                }
            },
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(err) => {
                tracing::warn!(
                    "Failed to read /v1/responses store {}: {err}",
                    path.display()
                );
                Vec::new()
            }
        };

        let now_instant = Instant::now();
        let now_unix_ms = Utc::now().timestamp_millis();
        let mut sorted = loaded;
        sorted.sort_by_key(|e| e.last_used_seq);

        if let Ok(mut inner) = self.inner.lock() {
            inner.persist_path = Some(path);
            for item in sorted {
                let age_ms = now_unix_ms.saturating_sub(item.created_at_unix_ms).max(0) as u64;
                let age = Duration::from_millis(age_ms);
                if age >= self.ttl {
                    continue;
                }
                let created_at = now_instant.checked_sub(age).unwrap_or(now_instant);
                self.insert_locked(
                    &mut inner,
                    item.id,
                    item.client_id,
                    item.messages,
                    item.response,
                    created_at,
                    item.created_at_unix_ms,
                    now_instant,
                );
            }
        }
    }

    fn schedule_save(&self) {
        let Some(path) = self.inner.lock().ok().and_then(|i| i.persist_path.clone()) else {
            return;
        };
        let inner = Arc::clone(&self.inner);
        let save_lock = Arc::clone(&self.save_lock);
        let ttl = self.ttl;
        let save_fn = move || {
            let _guard = save_lock.lock().unwrap_or_else(|p| p.into_inner());
            let entries: Vec<PersistedResponse> = {
                let mut st = inner.lock().unwrap_or_else(|p| p.into_inner());
                let now = Instant::now();
                let mut removed = 0usize;
                st.entries.retain(|_, e| {
                    let keep = now.saturating_duration_since(e.created_at) < ttl;
                    if !keep {
                        removed = removed.saturating_add(e.size_bytes);
                    }
                    keep
                });
                st.total_bytes = st.total_bytes.saturating_sub(removed);
                st.entries
                    .iter()
                    .map(|(id, e)| PersistedResponse {
                        id: id.clone(),
                        client_id: e.client_id.clone(),
                        messages: e.messages.clone(),
                        response: e.response.clone(),
                        created_at_unix_ms: e.created_at_unix_ms,
                        last_used_seq: e.last_used_seq,
                    })
                    .collect()
            };
            if let Err(err) = write_persisted(&path, &entries) {
                tracing::warn!(
                    "Failed to persist /v1/responses store {}: {err}",
                    path.display()
                );
            }
        };
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn_blocking(save_fn);
        } else {
            save_fn();
        }
    }

    fn purge_expired(&self, inner: &mut StoreInner, now: Instant) {
        let ttl = self.ttl;
        let mut removed_bytes = 0usize;
        inner.entries.retain(|_, entry| {
            let keep = now.saturating_duration_since(entry.created_at) < ttl;
            if !keep {
                removed_bytes = removed_bytes.saturating_add(entry.size_bytes);
            }
            keep
        });
        inner.total_bytes = inner.total_bytes.saturating_sub(removed_bytes);
    }

    fn remove_entry(inner: &mut StoreInner, key: &str) {
        if let Some(removed) = inner.entries.remove(key) {
            inner.total_bytes = inner.total_bytes.saturating_sub(removed.size_bytes);
        }
    }

    /// Saves a completed response and its normalized chat message history.
    /// Oversized inline `data:` image URLs are stripped from stored history, and entries that
    /// still exceed the per-client or global byte cap are skipped instead of evicting peers.
    pub fn insert(
        &self,
        id: String,
        client_id: Option<String>,
        messages: Vec<Value>,
        response: Value,
    ) {
        let now = Instant::now();
        let created_at_unix_ms = Utc::now().timestamp_millis();
        let stored = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            self.insert_locked(
                &mut inner,
                id,
                client_id,
                messages,
                response,
                now,
                created_at_unix_ms,
                now,
            )
        };
        if stored {
            self.schedule_save();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_locked(
        &self,
        inner: &mut StoreInner,
        id: String,
        client_id: Option<String>,
        messages: Vec<Value>,
        response: Value,
        created_at: Instant,
        created_at_unix_ms: i64,
        now: Instant,
    ) -> bool {
        let sanitized_messages = strip_large_data_urls(&messages);
        let size_bytes = sanitized_messages
            .iter()
            .fold(0usize, |acc, m| acc.saturating_add(estimate_json_bytes(m)))
            .saturating_add(estimate_json_bytes(&response));
        if size_bytes > self.max_client_bytes || size_bytes > self.max_bytes {
            tracing::debug!(
                response_id = %id,
                size_bytes,
                "skipping /v1/responses storage: entry exceeds byte budget"
            );
            return false;
        }

        self.purge_expired(inner, now);
        Self::remove_entry(inner, &id);

        // Enforce per-client entry and byte quotas first so one client cannot crowd out others.
        loop {
            let (client_count, client_bytes, client_lru) = inner
                .entries
                .iter()
                .filter(|(_, entry)| entry.client_id.as_deref() == client_id.as_deref())
                .fold(
                    (0usize, 0usize, None::<(u64, String)>),
                    |(cnt, bytes, lru), (k, entry)| {
                        let next_lru = match lru {
                            Some((seq, _)) if seq <= entry.last_used_seq => lru,
                            _ => Some((entry.last_used_seq, k.clone())),
                        };
                        (cnt + 1, bytes.saturating_add(entry.size_bytes), next_lru)
                    },
                );
            if client_count < self.max_client_entries
                && client_bytes.saturating_add(size_bytes) <= self.max_client_bytes
            {
                break;
            }
            if let Some((_, key)) = client_lru {
                Self::remove_entry(inner, &key);
            } else {
                break;
            }
        }

        // Enforce global entry and byte budgets by evicting globally least-recently-used entries.
        while inner.entries.len() >= self.max_entries
            || inner.total_bytes.saturating_add(size_bytes) > self.max_bytes
        {
            let lru_key = inner
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used_seq)
                .map(|(k, _)| k.clone());
            if let Some(key) = lru_key {
                Self::remove_entry(inner, &key);
            } else {
                break;
            }
        }

        let seq = inner.next_seq;
        inner.next_seq = inner.next_seq.wrapping_add(1);
        inner.total_bytes = inner.total_bytes.saturating_add(size_bytes);
        inner.entries.insert(
            id,
            StoredResponse {
                client_id,
                messages: sanitized_messages,
                response,
                size_bytes,
                created_at,
                created_at_unix_ms,
                last_used_seq: seq,
            },
        );
        true
    }

    /// Returns the stored response JSON if it exists, has not expired, and belongs to `client_id`.
    pub fn get(&self, id: &str, client_id: Option<&str>) -> Option<Value> {
        let now = Instant::now();
        let mut inner = self.inner.lock().ok()?;
        self.purge_expired(&mut inner, now);
        let seq = inner.next_seq;
        let entry = inner.entries.get_mut(id)?;
        if entry.client_id.as_deref() != client_id {
            return None;
        }
        entry.last_used_seq = seq;
        let response = entry.response.clone();
        inner.next_seq = inner.next_seq.wrapping_add(1);
        Some(response)
    }

    /// Returns the normalized chat message history for `previous_response_id` chaining.
    pub fn get_messages(&self, id: &str, client_id: Option<&str>) -> Option<Vec<Value>> {
        let now = Instant::now();
        let mut inner = self.inner.lock().ok()?;
        self.purge_expired(&mut inner, now);
        let seq = inner.next_seq;
        let entry = inner.entries.get_mut(id)?;
        if entry.client_id.as_deref() != client_id {
            return None;
        }
        entry.last_used_seq = seq;
        let messages = entry.messages.clone();
        inner.next_seq = inner.next_seq.wrapping_add(1);
        Some(messages)
    }

    /// Deletes a stored response owned by `client_id`. Returns `false` if missing, expired,
    /// or owned by another client.
    pub fn delete(&self, id: &str, client_id: Option<&str>) -> bool {
        let now = Instant::now();
        let removed = {
            let Ok(mut inner) = self.inner.lock() else {
                return false;
            };
            self.purge_expired(&mut inner, now);
            let matches = inner
                .entries
                .get(id)
                .is_some_and(|entry| entry.client_id.as_deref() == client_id);
            if matches {
                Self::remove_entry(&mut inner, id);
                true
            } else {
                false
            }
        };
        if removed {
            self.schedule_save();
        }
        removed
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner.lock().map(|i| i.entries.len()).unwrap_or(0)
    }

    #[cfg(test)]
    pub(crate) fn total_bytes(&self) -> usize {
        self.inner.lock().map(|i| i.total_bytes).unwrap_or(0)
    }
}

fn error_response(status: StatusCode, message: &str, err_type: &str) -> Response {
    (
        status,
        Json(openai_error_body(message, err_type, status.as_u16())),
    )
        .into_response()
}

/// `GET /v1/responses/{id}`
pub async fn handle_get(
    State(state): State<ServerState>,
    Extension(owner): Extension<ResponseOwner>,
    Path(id): Path<String>,
) -> Response {
    match state.responses.get(&id, owner.0.as_deref()) {
        Some(resp) => (StatusCode::OK, Json(resp)).into_response(),
        None => error_response(
            StatusCode::NOT_FOUND,
            &format!("Response '{id}' not found."),
            "invalid_request_error",
        ),
    }
}

/// `DELETE /v1/responses/{id}`
pub async fn handle_delete(
    State(state): State<ServerState>,
    Extension(owner): Extension<ResponseOwner>,
    Path(id): Path<String>,
) -> Response {
    if state.responses.delete(&id, owner.0.as_deref()) {
        (
            StatusCode::OK,
            Json(json!({
                "id": id,
                "object": "response",
                "deleted": true
            })),
        )
            .into_response()
    } else {
        error_response(
            StatusCode::NOT_FOUND,
            &format!("Response '{id}' not found."),
            "invalid_request_error",
        )
    }
}

/// `POST /v1/responses`
pub async fn handle_create(
    State(state): State<ServerState>,
    Extension(client): Extension<RequestClient>,
    Extension(owner): Extension<ResponseOwner>,
    Extension(key_policy): Extension<KeyPolicy>,
    Json(payload): Json<Value>,
) -> Response {
    let model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let stream = payload
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let store = payload
        .get("store")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let previous_response_id = payload
        .get("previous_response_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let mut messages = Vec::new();
    if let Some(prev_id) = &previous_response_id {
        let Some(prev_messages) = state.responses.get_messages(prev_id, owner.0.as_deref()) else {
            return error_response(
                StatusCode::NOT_FOUND,
                &format!("Previous response '{prev_id}' not found."),
                "invalid_request_error",
            );
        };
        messages.extend(prev_messages);
    }

    if let Some(inst) = payload.get("instructions").and_then(Value::as_str) {
        let sys = json!({ "role": "system", "content": inst });
        if messages
            .first()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            == Some("system")
        {
            messages[0] = sys;
        } else {
            messages.insert(0, sys);
        }
    }

    append_input_messages(&mut messages, payload.get("input"));

    let mut chat_body = json!({
        "model": model,
        "messages": messages,
        "stream": stream,
    });
    apply_request_options(&payload, &mut chat_body);

    let response_id = format!("resp_{}", Uuid::new_v4().simple());
    let created_at = Utc::now().timestamp();

    let call = InferenceCall::openai("/v1/responses", Endpoint::Chat, chat_body, client.0.clone())
        .with_key_policy(key_policy.0.clone());
    let resp = forward::run(&state, call).await;
    if !resp.status().is_success() {
        return resp;
    }

    if stream {
        return stream_responses(
            state,
            resp,
            response_id,
            model,
            created_at,
            previous_response_id,
            messages,
            owner.0,
            store,
        );
    }

    let status = resp.status();
    let bytes = match axum::body::to_bytes(resp.into_body(), MAX_RESPONSE_BODY_BYTES).await {
        Ok(b) => b,
        Err(err) => {
            return error_response(
                StatusCode::BAD_GATEWAY,
                &format!("Upstream response body exceeded limit or failed to read: {err}"),
                "server_error",
            );
        }
    };
    let body: Value = serde_json::from_slice(&bytes).unwrap_or_default();
    let response_model = body
        .get("model")
        .and_then(Value::as_str)
        .filter(|m| !m.is_empty())
        .map(str::to_string)
        .unwrap_or(model);
    let (out, assistant_message) = build_completed_response(
        &response_id,
        &response_model,
        created_at,
        previous_response_id.as_deref(),
        &body,
    );

    if store {
        messages.push(assistant_message);
        state
            .responses
            .insert(response_id, owner.0, messages, out.clone());
    }

    (status, Json(out)).into_response()
}

fn append_input_messages(messages: &mut Vec<Value>, input: Option<&Value>) {
    match input {
        Some(Value::String(s)) => {
            messages.push(json!({ "role": "user", "content": s }));
        }
        Some(Value::Array(items)) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    messages.push(json!({ "role": "user", "content": s }));
                    continue;
                }
                match item.get("type").and_then(Value::as_str) {
                    Some("function_call") => {
                        let args = match item.get("arguments") {
                            Some(Value::String(s)) => Value::String(s.clone()),
                            Some(v) => Value::String(v.to_string()),
                            None => Value::String(String::new()),
                        };
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .cloned()
                            .unwrap_or(Value::Null);
                        let tool = json!({
                            "type": "function",
                            "id": call_id,
                            "function": {
                                "name": item.get("name").cloned().unwrap_or(Value::Null),
                                "arguments": args,
                            }
                        });
                        if let Some(last) = messages.last_mut()
                            && last.get("role").and_then(Value::as_str) == Some("assistant")
                        {
                            if let Some(calls) =
                                last.get_mut("tool_calls").and_then(Value::as_array_mut)
                            {
                                calls.push(tool);
                            } else {
                                last["tool_calls"] = json!([tool]);
                            }
                        } else {
                            messages.push(json!({
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [tool],
                            }));
                        }
                    }
                    Some("function_call_output") => {
                        let output = match item.get("output") {
                            Some(Value::String(s)) => Value::String(s.clone()),
                            Some(Value::Null) | None => Value::String(String::new()),
                            Some(v) => Value::String(v.to_string()),
                        };
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": item.get("call_id").cloned().unwrap_or(Value::Null),
                            "content": output,
                        }));
                    }
                    Some("reasoning") => {}
                    _ => {
                        if let Some(role) = item.get("role").and_then(Value::as_str)
                            && let Some(content) = item.get("content")
                        {
                            messages.push(json!({
                                "role": role,
                                "content": normalize_content(content),
                            }));
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

fn normalize_content(content: &Value) -> Value {
    match content {
        Value::String(s) => Value::String(s.clone()),
        Value::Array(parts) => Value::Array(parts.iter().map(normalize_content_part).collect()),
        other => other.clone(),
    }
}

fn normalize_content_part(part: &Value) -> Value {
    match part.get("type").and_then(Value::as_str) {
        Some("input_text" | "output_text" | "text") => json!({
            "type": "text",
            "text": part.get("text").and_then(Value::as_str).unwrap_or_default(),
        }),
        Some("input_image") => {
            let mut img = match part.get("image_url") {
                Some(Value::String(url)) => json!({ "url": url }),
                Some(Value::Object(obj)) => Value::Object(obj.clone()),
                _ => json!({ "url": "" }),
            };
            if let Some(detail) = part.get("detail")
                && let Some(obj) = img.as_object_mut()
            {
                obj.entry("detail".to_string())
                    .or_insert_with(|| detail.clone());
            }
            json!({
                "type": "image_url",
                "image_url": img,
            })
        }
        _ => part.clone(),
    }
}

fn apply_request_options(payload: &Value, chat_body: &mut Value) {
    if let Some(effort) = payload
        .pointer("/reasoning/effort")
        .or_else(|| payload.get("reasoning_effort"))
    {
        chat_body["reasoning_effort"] = effort.clone();
    }
    if let Some(tools) = payload.get("tools").and_then(Value::as_array) {
        chat_body["tools"] = Value::Array(
            tools
                .iter()
                .map(|tool| {
                    if tool["type"] == "function" && tool.get("function").is_none() {
                        let mut function = tool.clone();
                        if let Some(obj) = function.as_object_mut() {
                            obj.remove("type");
                        }
                        json!({ "type": "function", "function": function })
                    } else {
                        tool.clone()
                    }
                })
                .collect(),
        );
    }
    if let Some(tool_choice) = payload.get("tool_choice") {
        chat_body["tool_choice"] = map_tool_choice(tool_choice);
    }
    if let Some(format) = payload.pointer("/text/format") {
        chat_body["response_format"] = map_text_format(format);
    }
    if let Some(t) = payload.get("temperature") {
        chat_body["temperature"] = t.clone();
    }
    if let Some(top_p) = payload.get("top_p") {
        chat_body["top_p"] = top_p.clone();
    }
    if let Some(m) = payload.get("max_output_tokens") {
        chat_body["max_tokens"] = m.clone();
    }
}

fn map_tool_choice(choice: &Value) -> Value {
    if choice.get("type").and_then(Value::as_str) == Some("function")
        && choice.get("function").is_none()
        && let Some(name) = choice.get("name").and_then(Value::as_str)
    {
        return json!({
            "type": "function",
            "function": { "name": name },
        });
    }
    choice.clone()
}

fn map_text_format(format: &Value) -> Value {
    match format.get("type").and_then(Value::as_str) {
        Some("json_object") => json!({ "type": "json_object" }),
        Some("json_schema") => {
            if format.get("json_schema").is_some() {
                format.clone()
            } else {
                let mut schema_obj = serde_json::Map::new();
                if let Some(obj) = format.as_object() {
                    for (k, v) in obj {
                        if k != "type" {
                            schema_obj.insert(k.clone(), v.clone());
                        }
                    }
                }
                json!({
                    "type": "json_schema",
                    "json_schema": Value::Object(schema_obj),
                })
            }
        }
        Some("text") => json!({ "type": "text" }),
        _ => format.clone(),
    }
}

fn build_usage_json(usage: &UsageInfo) -> Value {
    let input = usage.prompt_tokens.unwrap_or(0);
    let output = usage.completion_tokens.unwrap_or(0);
    let mut obj = json!({
        "input_tokens": input,
        "output_tokens": output,
        "total_tokens": input.saturating_add(output),
    });
    if let Some(cached) = usage.cached_tokens
        && cached > 0
    {
        obj["input_tokens_details"] = json!({ "cached_tokens": cached });
    }
    obj
}

#[allow(clippy::too_many_arguments)]
fn build_response_object(
    id: &str,
    model: &str,
    created_at: i64,
    status: &str,
    previous_response_id: Option<&str>,
    output: Vec<Value>,
    output_text: &str,
    usage: Option<&UsageInfo>,
    error: Option<Value>,
) -> Value {
    let mut obj = json!({
        "id": id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "model": model,
        "previous_response_id": previous_response_id,
        "output": output,
        "output_text": output_text,
    });
    if let Some(u) = usage {
        obj["usage"] = build_usage_json(u);
    }
    if let Some(err) = error {
        obj["error"] = err;
    }
    obj
}

fn build_completed_response(
    id: &str,
    model: &str,
    created_at: i64,
    previous_response_id: Option<&str>,
    chat_body: &Value,
) -> (Value, Value) {
    let message = chat_body.pointer("/choices/0/message");
    let text = message
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    let reasoning = message.and_then(reasoning_text).unwrap_or_default();
    let mut usage = UsageInfo::default();
    usage.absorb(chat_body);

    let mut items = Vec::new();
    let mut assistant_calls = Vec::new();
    if let Some(calls) = message
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
    {
        for call in calls {
            let call_id = call.get("id").cloned().unwrap_or(Value::Null);
            let name = call
                .pointer("/function/name")
                .cloned()
                .unwrap_or(Value::Null);
            let arguments = call
                .pointer("/function/arguments")
                .cloned()
                .unwrap_or_else(|| json!(""));
            items.push(json!({
                "id": format!("fc_{}", Uuid::new_v4().simple()),
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
            }));
            assistant_calls.push(json!({
                "type": "function",
                "id": call_id,
                "function": {
                    "name": name,
                    "arguments": arguments,
                }
            }));
        }
    }
    if !text.is_empty() || items.is_empty() {
        items.insert(
            0,
            json!({
                "id": format!("msg_{}", Uuid::new_v4().simple()),
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": text, "annotations": [] }],
            }),
        );
    }
    if !reasoning.is_empty() {
        items.insert(
            0,
            json!({
                "id": format!("rs_{}", Uuid::new_v4().simple()),
                "type": "reasoning",
                "status": "completed",
                "summary": [{ "type": "summary_text", "text": reasoning }],
            }),
        );
    }

    let assistant_message = if assistant_calls.is_empty() {
        json!({ "role": "assistant", "content": text })
    } else if text.is_empty() {
        json!({ "role": "assistant", "content": null, "tool_calls": assistant_calls })
    } else {
        json!({ "role": "assistant", "content": text, "tool_calls": assistant_calls })
    };

    let response = build_response_object(
        id,
        model,
        created_at,
        "completed",
        previous_response_id,
        items,
        text,
        Some(&usage),
        None,
    );
    (response, assistant_message)
}

#[allow(clippy::too_many_arguments)]
fn stream_responses(
    state: ServerState,
    upstream: Response,
    response_id: String,
    model: String,
    created_at: i64,
    previous_response_id: Option<String>,
    mut base_messages: Vec<Value>,
    client_id: Option<String>,
    store: bool,
) -> Response {
    let status = upstream.status();
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(STREAM_CHANNEL);
    tokio::spawn(async move {
        let mut translator = ResponsesStreamTranslator::new(
            response_id.clone(),
            model,
            created_at,
            previous_response_id,
        );
        let start_bytes: Vec<u8> = translator
            .start()
            .iter()
            .flat_map(SseEvent::to_bytes)
            .collect();
        if tx.send(Ok(Bytes::from(start_bytes))).await.is_err() {
            return;
        }

        let mut parser = SseParser::default();
        let mut body_stream = upstream.into_body().into_data_stream();
        let mut transport_err: Option<String> = None;
        let mut client_gone = false;

        loop {
            let next = tokio::select! {
                biased;
                _ = tx.closed() => {
                    client_gone = true;
                    break;
                }
                chunk = body_stream.next() => chunk,
            };
            let Some(chunk) = next else { break };
            match chunk {
                Ok(bytes) => {
                    let events = parser.feed(&bytes);
                    if events.is_empty() {
                        continue;
                    }
                    let mut out_bytes = Vec::new();
                    for ev in &events {
                        for translated in translator.on_event(ev) {
                            out_bytes.extend_from_slice(&translated.to_bytes());
                        }
                    }
                    if !out_bytes.is_empty() && tx.send(Ok(Bytes::from(out_bytes))).await.is_err() {
                        client_gone = true;
                        break;
                    }
                    if translator.has_failed() {
                        break;
                    }
                }
                Err(err) => {
                    transport_err = Some(err.to_string());
                    break;
                }
            }
        }
        drop(body_stream);

        if !client_gone {
            if !translator.has_failed() {
                let mut tail_bytes = Vec::new();
                for ev in parser.finish() {
                    for translated in translator.on_event(&ev) {
                        tail_bytes.extend_from_slice(&translated.to_bytes());
                    }
                }
                if !tail_bytes.is_empty() {
                    let _ = tx.send(Ok(Bytes::from(tail_bytes))).await;
                }
            }

            let (final_events, completed) = translator.finish(transport_err.as_deref());
            let final_bytes: Vec<u8> = final_events.iter().flat_map(SseEvent::to_bytes).collect();
            if !final_bytes.is_empty() {
                let _ = tx.send(Ok(Bytes::from(final_bytes))).await;
            }
            if store && let Some(completed) = completed {
                base_messages.push(completed.assistant_message);
                state
                    .responses
                    .insert(response_id, client_id, base_messages, completed.response);
            }
        }
    });

    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    (status, headers, Body::from_stream(ReceiverStream::new(rx))).into_response()
}

struct ReasoningItemState {
    id: String,
    output_index: usize,
    text: String,
}

struct MessageItemState {
    id: String,
    output_index: usize,
    text: String,
}

struct ToolCallItemState {
    id: String,
    output_index: usize,
    call_id: String,
    name: String,
    arguments: String,
}

struct CompletedStreamResponse {
    response: Value,
    assistant_message: Value,
}

/// Translates canonical OpenAI chat completion SSE events into OpenAI Responses API SSE events.
struct ResponsesStreamTranslator {
    response_id: String,
    model: String,
    created_at: i64,
    previous_response_id: Option<String>,
    sequence_number: u64,
    next_output_index: usize,
    reasoning: Option<ReasoningItemState>,
    message: Option<MessageItemState>,
    tool_calls: HashMap<usize, ToolCallItemState>,
    usage: UsageInfo,
    failed: Option<String>,
    finished: bool,
}

impl ResponsesStreamTranslator {
    fn new(
        response_id: String,
        model: String,
        created_at: i64,
        previous_response_id: Option<String>,
    ) -> Self {
        Self {
            response_id,
            model,
            created_at,
            previous_response_id,
            sequence_number: 0,
            next_output_index: 0,
            reasoning: None,
            message: None,
            tool_calls: HashMap::new(),
            usage: UsageInfo::default(),
            failed: None,
            finished: false,
        }
    }

    fn has_failed(&self) -> bool {
        self.failed.is_some()
    }

    fn next_event(&mut self, kind: &str, mut payload: Value) -> SseEvent {
        let seq = self.sequence_number;
        self.sequence_number += 1;
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("type".to_string(), Value::String(kind.to_string()));
            obj.insert("sequence_number".to_string(), json!(seq));
        }
        SseEvent::named(kind, &payload)
    }

    fn start(&mut self) -> Vec<SseEvent> {
        let initial = build_response_object(
            &self.response_id,
            &self.model,
            self.created_at,
            "in_progress",
            self.previous_response_id.as_deref(),
            Vec::new(),
            "",
            None,
            None,
        );
        vec![
            self.next_event("response.created", json!({ "response": initial })),
            self.next_event("response.in_progress", json!({ "response": initial })),
        ]
    }

    fn on_event(&mut self, event: &SseEvent) -> Vec<SseEvent> {
        if self.finished || self.failed.is_some() || event.is_done() {
            return Vec::new();
        }
        let Some(value) = event.parse_json() else {
            return Vec::new();
        };
        if value.get("error").is_some_and(|e| !e.is_null())
            || event.event.as_deref() == Some("error")
        {
            self.failed = Some(error_message(event.data.as_bytes()));
            return Vec::new();
        }
        if let Some(m) = value
            .get("model")
            .and_then(Value::as_str)
            .filter(|m| !m.is_empty())
        {
            self.model = m.to_string();
        }
        self.usage.absorb(&value);

        let mut out = Vec::new();
        let Some(delta) = value.pointer("/choices/0/delta") else {
            return out;
        };

        if let Some(reasoning_delta) = reasoning_text(delta) {
            if self.reasoning.is_none() {
                let output_index = self.next_output_index;
                self.next_output_index += 1;
                let item_id = format!("rs_{}", Uuid::new_v4().simple());
                out.push(self.next_event(
                    "response.output_item.added",
                    json!({
                        "output_index": output_index,
                        "item": {
                            "id": item_id,
                            "type": "reasoning",
                            "status": "in_progress",
                            "summary": [],
                        }
                    }),
                ));
                self.reasoning = Some(ReasoningItemState {
                    id: item_id,
                    output_index,
                    text: String::new(),
                });
            }
            let (item_id, output_index) = {
                let rs = self.reasoning.as_mut().expect("reasoning initialized");
                rs.text.push_str(reasoning_delta);
                (rs.id.clone(), rs.output_index)
            };
            out.push(self.next_event(
                "response.reasoning_text.delta",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "delta": reasoning_delta,
                }),
            ));
        }

        if let Some(text_delta) = delta
            .get("content")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            if self.message.is_none() {
                out.extend(self.open_message_item());
            }
            let (item_id, output_index) = {
                let msg = self.message.as_mut().expect("message initialized");
                msg.text.push_str(text_delta);
                (msg.id.clone(), msg.output_index)
            };
            out.push(self.next_event(
                "response.output_text.delta",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "delta": text_delta,
                }),
            ));
        }

        if let Some(tool_deltas) = delta.get("tool_calls").and_then(Value::as_array) {
            for tc in tool_deltas {
                let tc_index = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let added_payload = if let Some(existing) = self.tool_calls.get_mut(&tc_index) {
                    if let Some(call_id) = tc.get("id").and_then(Value::as_str)
                        && !call_id.is_empty()
                    {
                        existing.call_id = call_id.to_string();
                    }
                    if let Some(name) = tc.pointer("/function/name").and_then(Value::as_str)
                        && !name.is_empty()
                    {
                        existing.name = name.to_string();
                    }
                    None
                } else {
                    let output_index = self.next_output_index;
                    self.next_output_index += 1;
                    let item_id = format!("fc_{}", Uuid::new_v4().simple());
                    let call_id = tc
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let name = tc
                        .pointer("/function/name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let added = json!({
                        "output_index": output_index,
                        "item": {
                            "id": item_id,
                            "type": "function_call",
                            "status": "in_progress",
                            "call_id": call_id,
                            "name": name,
                            "arguments": "",
                        }
                    });
                    self.tool_calls.insert(
                        tc_index,
                        ToolCallItemState {
                            id: item_id,
                            output_index,
                            call_id,
                            name,
                            arguments: String::new(),
                        },
                    );
                    Some(added)
                };
                if let Some(added) = added_payload {
                    out.push(self.next_event("response.output_item.added", added));
                }
                if let Some(args_delta) = tc
                    .pointer("/function/arguments")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    let (item_id, output_index) = {
                        let existing = self.tool_calls.get_mut(&tc_index).expect("tool call");
                        existing.arguments.push_str(args_delta);
                        (existing.id.clone(), existing.output_index)
                    };
                    out.push(self.next_event(
                        "response.function_call_arguments.delta",
                        json!({
                            "item_id": item_id,
                            "output_index": output_index,
                            "delta": args_delta,
                        }),
                    ));
                }
            }
        }

        out
    }

    fn open_message_item(&mut self) -> Vec<SseEvent> {
        let output_index = self.next_output_index;
        self.next_output_index += 1;
        let item_id = format!("msg_{}", Uuid::new_v4().simple());
        self.message = Some(MessageItemState {
            id: item_id.clone(),
            output_index,
            text: String::new(),
        });
        vec![
            self.next_event(
                "response.output_item.added",
                json!({
                    "output_index": output_index,
                    "item": {
                        "id": item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    }
                }),
            ),
            self.next_event(
                "response.content_part.added",
                json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "part": {
                        "type": "output_text",
                        "text": "",
                        "annotations": [],
                    }
                }),
            ),
        ]
    }

    fn finish(
        &mut self,
        transport_err: Option<&str>,
    ) -> (Vec<SseEvent>, Option<CompletedStreamResponse>) {
        if self.finished {
            return (Vec::new(), None);
        }
        self.finished = true;

        if let Some(err_msg) = transport_err.or(self.failed.as_deref()) {
            let failed_resp = build_response_object(
                &self.response_id,
                &self.model,
                self.created_at,
                "failed",
                self.previous_response_id.as_deref(),
                Vec::new(),
                "",
                Some(&self.usage),
                Some(json!({
                    "code": "server_error",
                    "message": err_msg,
                })),
            );
            return (
                vec![self.next_event("response.failed", json!({ "response": failed_resp }))],
                None,
            );
        }

        let mut out = Vec::new();
        if self.reasoning.is_none() && self.message.is_none() && self.tool_calls.is_empty() {
            out.extend(self.open_message_item());
        }

        let mut indexed_items: Vec<(usize, Value)> = Vec::new();

        if let Some(rs) = self.reasoning.take() {
            let item = json!({
                "id": rs.id,
                "type": "reasoning",
                "status": "completed",
                "summary": [{ "type": "summary_text", "text": rs.text }],
            });
            out.push(self.next_event(
                "response.output_item.done",
                json!({
                    "output_index": rs.output_index,
                    "item": item,
                }),
            ));
            indexed_items.push((rs.output_index, item));
        }

        let output_text = if let Some(msg) = self.message.take() {
            let part = json!({
                "type": "output_text",
                "text": msg.text,
                "annotations": [],
            });
            let item = json!({
                "id": msg.id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [part],
            });
            out.push(self.next_event(
                "response.output_text.done",
                json!({
                    "item_id": msg.id,
                    "output_index": msg.output_index,
                    "content_index": 0,
                    "text": msg.text,
                }),
            ));
            out.push(self.next_event(
                "response.content_part.done",
                json!({
                    "item_id": msg.id,
                    "output_index": msg.output_index,
                    "content_index": 0,
                    "part": part,
                }),
            ));
            out.push(self.next_event(
                "response.output_item.done",
                json!({
                    "output_index": msg.output_index,
                    "item": item,
                }),
            ));
            indexed_items.push((msg.output_index, item));
            msg.text
        } else {
            String::new()
        };

        let mut tool_calls: Vec<ToolCallItemState> =
            self.tool_calls.drain().map(|(_, v)| v).collect();
        tool_calls.sort_by_key(|tc| tc.output_index);
        let mut assistant_calls = Vec::new();
        for tc in tool_calls {
            out.push(self.next_event(
                "response.function_call_arguments.done",
                json!({
                    "item_id": tc.id,
                    "output_index": tc.output_index,
                    "name": tc.name,
                    "arguments": tc.arguments,
                }),
            ));
            let item = json!({
                "id": tc.id,
                "type": "function_call",
                "status": "completed",
                "call_id": tc.call_id,
                "name": tc.name,
                "arguments": tc.arguments,
            });
            out.push(self.next_event(
                "response.output_item.done",
                json!({
                    "output_index": tc.output_index,
                    "item": item,
                }),
            ));
            assistant_calls.push(json!({
                "type": "function",
                "id": tc.call_id,
                "function": {
                    "name": tc.name,
                    "arguments": tc.arguments,
                }
            }));
            indexed_items.push((tc.output_index, item));
        }

        indexed_items.sort_by_key(|(idx, _)| *idx);
        let output: Vec<Value> = indexed_items.into_iter().map(|(_, item)| item).collect();
        let assistant_message = if assistant_calls.is_empty() {
            json!({ "role": "assistant", "content": output_text })
        } else if output_text.is_empty() {
            json!({ "role": "assistant", "content": null, "tool_calls": assistant_calls })
        } else {
            json!({ "role": "assistant", "content": output_text, "tool_calls": assistant_calls })
        };

        let response = build_response_object(
            &self.response_id,
            &self.model,
            self.created_at,
            "completed",
            self.previous_response_id.as_deref(),
            output,
            &output_text,
            Some(&self.usage),
            None,
        );
        out.push(self.next_event("response.completed", json!({ "response": response })));
        (
            out,
            Some(CompletedStreamResponse {
                response,
                assistant_message,
            }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn store_enforces_lru_eviction_ttl_and_client_scope() {
        let store = ResponsesStore::with_limits(2, Duration::from_secs(60));
        store.insert(
            "r1".into(),
            Some("alice".into()),
            vec![json!({"role":"user","content":"1"})],
            json!({"id":"r1"}),
        );
        store.insert(
            "r2".into(),
            Some("alice".into()),
            vec![json!({"role":"user","content":"2"})],
            json!({"id":"r2"}),
        );
        // Touch r1 so r2 becomes least recently used.
        assert!(store.get("r1", Some("alice")).is_some());
        assert!(store.get("r1", Some("bob")).is_none());
        assert!(!store.delete("r1", Some("bob")));
        assert_eq!(store.len(), 2);

        store.insert(
            "r3".into(),
            Some("bob".into()),
            vec![json!({"role":"user","content":"3"})],
            json!({"id":"r3"}),
        );
        assert_eq!(store.len(), 2);
        assert!(
            store.get("r2", Some("alice")).is_none(),
            "r2 should be evicted as LRU"
        );
        assert!(store.get("r1", Some("alice")).is_some());
        assert!(store.get("r3", Some("bob")).is_some());

        let expiring = ResponsesStore::with_limits(4, Duration::from_millis(15));
        expiring.insert(
            "e1".into(),
            Some("alice".into()),
            vec![],
            json!({"id":"e1"}),
        );
        std::thread::sleep(Duration::from_millis(25));
        assert!(expiring.get("e1", Some("alice")).is_none());
        assert!(expiring.get_messages("e1", Some("alice")).is_none());
        assert!(!expiring.delete("e1", Some("alice")));
    }

    #[test]
    fn translator_emits_text_reasoning_and_tool_events_and_utf8_safety() {
        let mut tr =
            ResponsesStreamTranslator::new("resp_1".into(), "m".into(), 100, Some("resp_0".into()));
        let mut events = tr.start();
        let mut parser = SseParser::default();
        let text = "Grüße 🚀";
        let frame = format!(
            "data: {}\n\n",
            json!({
                "choices": [{
                    "delta": {
                        "reasoning_content": "thinking...",
                        "content": text,
                        "tool_calls": [{ "index": 0, "id": "call_9", "function": { "name": "lookup", "arguments": "{\"q\":" } }]
                    }
                }]
            })
        );
        let bytes = frame.as_bytes();
        let cut = frame.find('🚀').unwrap() + 2;
        assert!(parser.feed(&bytes[..cut]).is_empty());
        for ev in parser.feed(&bytes[cut..]) {
            events.extend(tr.on_event(&ev));
        }
        events.extend(tr.on_event(&SseEvent::json(&json!({
            "choices": [{
                "delta": {
                    "tool_calls": [{ "index": 0, "function": { "arguments": "\"hi\"}" } }]
                }
            }]
        }))));
        events.extend(tr.on_event(&SseEvent::json(&json!({
            "choices": [],
            "usage": { "prompt_tokens": 5, "completion_tokens": 7 }
        }))));
        let (tail, completed) = tr.finish(None);
        events.extend(tail);

        let names: Vec<&str> = events.iter().filter_map(|e| e.event.as_deref()).collect();
        for required in [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.reasoning_text.delta",
            "response.content_part.added",
            "response.output_text.delta",
            "response.function_call_arguments.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed",
        ] {
            assert!(names.contains(&required), "missing {required} in {names:?}");
        }
        let completed = completed.expect("completed response");
        assert_eq!(completed.response["output_text"], text);
        assert_eq!(completed.response["previous_response_id"], "resp_0");
        assert_eq!(completed.response["usage"]["input_tokens"], 5);
        assert_eq!(completed.response["usage"]["output_tokens"], 7);
        assert_eq!(completed.response["usage"]["total_tokens"], 12);
        let output = completed.response["output"].as_array().unwrap();
        assert_eq!(output[0]["type"], "reasoning");
        assert_eq!(output[1]["type"], "message");
        assert_eq!(output[2]["type"], "function_call");
        assert_eq!(output[2]["arguments"], "{\"q\":\"hi\"}");
    }

    #[test]
    fn mlx_reasoning_field_reaches_the_responses_api() {
        let body = json!({
            "choices": [{ "message": { "content": "Hi", "reasoning": "hmm" }, "finish_reason": "stop" }]
        });
        let (response, _) = build_completed_response("resp_1", "m", 100, None, &body);
        assert_eq!(response["output"][0]["type"], "reasoning");

        let mut tr = ResponsesStreamTranslator::new("resp_1".into(), "m".into(), 100, None);
        let _ = tr.start();
        let events = tr.on_event(&SseEvent::json(&json!({
            "choices": [{ "delta": { "reasoning": "hmm" } }]
        })));
        assert!(
            events
                .iter()
                .any(|e| e.event.as_deref() == Some("response.reasoning_text.delta"))
        );
    }

    #[test]
    fn translator_emits_failed_on_error() {
        let mut tr = ResponsesStreamTranslator::new("resp_err".into(), "m".into(), 100, None);
        let _ = tr.start();
        tr.on_event(&SseEvent::json(&json!({ "error": { "message": "boom" } })));
        let (events, completed) = tr.finish(None);
        assert!(completed.is_none());
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].event.as_deref(), Some("response.failed"));
        let data = events[0].parse_json().unwrap();
        assert_eq!(data["response"]["status"], "failed");
        assert_eq!(data["response"]["error"]["message"], "boom");
    }

    #[test]
    fn input_and_request_mapping_supports_rich_types() {
        let mut messages = Vec::new();
        append_input_messages(
            &mut messages,
            Some(&json!([
                { "role": "developer", "content": [{ "type": "input_text", "text": "Be concise" }] },
                { "role": "user", "content": [
                    { "type": "input_text", "text": "What is this?" },
                    { "type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "high" }
                ]},
                { "role": "assistant", "content": [{ "type": "output_text", "text": "A dot." }] }
            ])),
        );
        assert_eq!(messages[0]["role"], "developer");
        assert_eq!(
            messages[0]["content"][0],
            json!({ "type": "text", "text": "Be concise" })
        );
        assert_eq!(
            messages[1]["content"][1],
            json!({
                "type": "image_url",
                "image_url": { "url": "data:image/png;base64,AAAA", "detail": "high" }
            })
        );
        assert_eq!(
            messages[2]["content"][0],
            json!({ "type": "text", "text": "A dot." })
        );

        let mut chat = json!({});
        apply_request_options(
            &json!({
                "top_p": 0.8,
                "tool_choice": { "type": "function", "name": "lookup" },
                "text": { "format": { "type": "json_schema", "name": "ans", "schema": { "type": "object" }, "strict": true } }
            }),
            &mut chat,
        );
        assert_eq!(chat["top_p"], 0.8);
        assert_eq!(
            chat["tool_choice"],
            json!({ "type": "function", "function": { "name": "lookup" } })
        );
        assert_eq!(
            chat["response_format"],
            json!({
                "type": "json_schema",
                "json_schema": { "name": "ans", "schema": { "type": "object" }, "strict": true }
            })
        );

        let mut obj_chat = json!({});
        apply_request_options(
            &json!({ "text": { "format": { "type": "json_object" } } }),
            &mut obj_chat,
        );
        assert_eq!(
            obj_chat["response_format"],
            json!({ "type": "json_object" })
        );
    }

    #[test]
    fn store_enforces_per_client_and_byte_budgets_and_strips_large_data_urls() {
        let store = ResponsesStore::with_budgets(10, 4096, 2, 2048, Duration::from_secs(60));
        store.insert(
            "a1".into(),
            Some("user:alice".into()),
            vec![json!({"role":"user","content":"one"})],
            json!({"id":"a1"}),
        );
        store.insert(
            "a2".into(),
            Some("user:alice".into()),
            vec![json!({"role":"user","content":"two"})],
            json!({"id":"a2"}),
        );
        // Bob inserting 2 entries must not evict Alice because per-client quota is 2 and global is 10.
        store.insert(
            "b1".into(),
            Some("user:bob".into()),
            vec![json!({"role":"user","content":"b1"})],
            json!({"id":"b1"}),
        );
        store.insert(
            "b2".into(),
            Some("user:bob".into()),
            vec![json!({"role":"user","content":"b2"})],
            json!({"id":"b2"}),
        );
        assert!(store.get("a1", Some("user:alice")).is_some());
        assert!(store.get("a2", Some("user:alice")).is_some());
        // Bob inserting a 3rd entry evicts Bob's own LRU entry, leaving Alice untouched.
        store.insert(
            "b3".into(),
            Some("user:bob".into()),
            vec![json!({"role":"user","content":"b3"})],
            json!({"id":"b3"}),
        );
        assert!(store.get("b1", Some("user:bob")).is_none());
        assert!(store.get("b2", Some("user:bob")).is_some());
        assert!(store.get("b3", Some("user:bob")).is_some());
        assert!(store.get("a1", Some("user:alice")).is_some());

        // Oversized single entry is skipped instead of evicting peers.
        let before = store.total_bytes();
        store.insert(
            "huge".into(),
            Some("user:bob".into()),
            vec![json!({"role":"user","content":"x".repeat(3000)})],
            json!({"id":"huge"}),
        );
        assert!(store.get("huge", Some("user:bob")).is_none());
        assert_eq!(store.total_bytes(), before);

        // Large inline data URLs are stripped from stored message history.
        let data_url = format!(
            "data:image/png;base64,{}",
            "A".repeat(MAX_STORED_DATA_URL_BYTES + 16)
        );
        store.insert(
            "img1".into(),
            Some("user:carol".into()),
            vec![json!({
                "role": "user",
                "content": [{ "type": "image_url", "image_url": { "url": data_url } }]
            })],
            json!({"id":"img1"}),
        );
        let msgs = store.get_messages("img1", Some("user:carol")).unwrap();
        assert_eq!(msgs[0]["content"][0]["type"], "text");
    }

    #[test]
    fn usage_total_tokens_saturates() {
        let usage = UsageInfo {
            prompt_tokens: Some(u64::MAX),
            completion_tokens: Some(10),
            ..UsageInfo::default()
        };
        assert_eq!(build_usage_json(&usage)["total_tokens"], u64::MAX);
    }

    #[test]
    fn persistent_store_reloads_non_expired_and_enforces_budgets() {
        let dir = std::env::temp_dir().join(format!("enif-resp-store-{}", Uuid::new_v4()));
        let path = dir.join("responses-store.json");

        let store = ResponsesStore::with_budgets(2, 4096, 2, 4096, Duration::from_secs(60));
        store.set_store_path(path.clone());
        store.insert(
            "r1".into(),
            Some("user:alice".into()),
            vec![json!({"role":"user","content":"hello"})],
            json!({"id":"r1","output_text":"world"}),
        );
        store.insert(
            "r2".into(),
            Some("user:bob".into()),
            vec![json!({"role":"user","content":"hi"})],
            json!({"id":"r2","output_text":"there"}),
        );
        assert!(path.exists(), "store file should be written");

        // Reload into a new store instance.
        let reloaded = ResponsesStore::with_budgets(2, 4096, 2, 4096, Duration::from_secs(60));
        reloaded.set_store_path(path.clone());
        assert_eq!(
            reloaded.get("r1", Some("user:alice")).unwrap()["output_text"],
            "world"
        );
        assert_eq!(
            reloaded.get("r2", Some("user:bob")).unwrap()["output_text"],
            "there"
        );

        // Delete persists removal.
        assert!(reloaded.delete("r1", Some("user:alice")));
        let after_delete = ResponsesStore::with_budgets(2, 4096, 2, 4096, Duration::from_secs(60));
        after_delete.set_store_path(path.clone());
        assert!(after_delete.get("r1", Some("user:alice")).is_none());
        assert!(after_delete.get("r2", Some("user:bob")).is_some());

        // Write file with an expired entry + 3 fresh entries; reload with max_entries=2 drops expired and oldest.
        let now_ms = Utc::now().timestamp_millis();
        let seeded = vec![
            PersistedResponse {
                id: "expired".into(),
                client_id: Some("user:alice".into()),
                messages: vec![],
                response: json!({"id":"expired"}),
                created_at_unix_ms: now_ms - 120_000,
                last_used_seq: 1,
            },
            PersistedResponse {
                id: "old".into(),
                client_id: Some("user:alice".into()),
                messages: vec![],
                response: json!({"id":"old"}),
                created_at_unix_ms: now_ms - 10_000,
                last_used_seq: 2,
            },
            PersistedResponse {
                id: "mid".into(),
                client_id: Some("user:alice".into()),
                messages: vec![],
                response: json!({"id":"mid"}),
                created_at_unix_ms: now_ms - 5_000,
                last_used_seq: 3,
            },
            PersistedResponse {
                id: "new".into(),
                client_id: Some("user:alice".into()),
                messages: vec![],
                response: json!({"id":"new"}),
                created_at_unix_ms: now_ms - 1_000,
                last_used_seq: 4,
            },
        ];
        write_persisted(&path, &seeded).unwrap();
        let bounded = ResponsesStore::with_budgets(2, 4096, 2, 4096, Duration::from_secs(60));
        bounded.set_store_path(path.clone());
        assert!(bounded.get("expired", Some("user:alice")).is_none());
        assert!(bounded.get("old", Some("user:alice")).is_none());
        assert!(bounded.get("mid", Some("user:alice")).is_some());
        assert!(bounded.get("new", Some("user:alice")).is_some());

        let _ = std::fs::remove_dir_all(dir);
    }
}
