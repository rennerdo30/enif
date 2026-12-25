//! OpenAI chat format ⇄ Anthropic Messages API.

use std::collections::HashMap;

use serde_json::{Map, Value, json};
use uuid::Uuid;

use super::{
    DEFAULT_MAX_TOKENS, SseEvent, StreamTranslator, UsageInfo, openai_chunk, openai_content_text,
    openai_usage, openai_usage_chunk, parse_data_url, reasoning_text,
};

/// Header carrying the Anthropic API version.
pub const VERSION_HEADER: &str = "anthropic-version";
pub const API_VERSION: &str = "2023-06-01";
pub const KEY_HEADER: &str = "x-api-key";

/// Thinking budgets for OpenAI `reasoning_effort` levels.
pub(crate) const BUDGET_LOW: u64 = 1_024;
pub(crate) const BUDGET_MEDIUM: u64 = 4_096;
pub(crate) const BUDGET_HIGH: u64 = 16_384;
/// Output tokens left for the answer when a thinking budget is added.
pub(crate) const ANSWER_HEADROOM: u64 = 1_024;

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

/// OpenAI chat request → Anthropic Messages request.
pub fn request_from_openai(body: &Value, model: &str) -> Value {
    let mut system = Vec::new();
    let mut messages: Vec<Value> = Vec::new();
    for msg in body
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        match role {
            "system" | "developer" => {
                let text = openai_content_text(msg.get("content"));
                if !text.is_empty() {
                    system.push(text);
                }
            }
            "assistant" => {
                let mut blocks = Vec::new();
                let text = openai_content_text(msg.get("content"));
                if !text.is_empty() {
                    blocks.push(json!({ "type": "text", "text": text }));
                }
                for call in msg
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let args = call
                        .pointer("/function/arguments")
                        .and_then(Value::as_str)
                        .and_then(|a| serde_json::from_str::<Value>(a).ok())
                        .filter(Value::is_object)
                        .unwrap_or_else(|| json!({}));
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": call.get("id").and_then(Value::as_str).unwrap_or_default(),
                        "name": call.pointer("/function/name").and_then(Value::as_str).unwrap_or_default(),
                        "input": args,
                    }));
                }
                push_merged(&mut messages, "assistant", blocks);
            }
            "tool" => {
                let block = json!({
                    "type": "tool_result",
                    "tool_use_id": msg.get("tool_call_id").and_then(Value::as_str).unwrap_or_default(),
                    "content": openai_content_text(msg.get("content")),
                });
                push_merged(&mut messages, "user", vec![block]);
            }
            _ => {
                let blocks = user_blocks(msg.get("content"));
                push_merged(&mut messages, "user", blocks);
            }
        }
    }

    let mut out = Map::new();
    out.insert("model".into(), json!(model));
    out.insert("messages".into(), Value::Array(messages));
    if !system.is_empty() {
        out.insert("system".into(), json!(system.join("\n\n")));
    }
    let mut max_tokens = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(DEFAULT_MAX_TOKENS);
    if let Some(budget) = body
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .and_then(|e| match e {
            "low" | "minimal" => Some(BUDGET_LOW),
            "medium" => Some(BUDGET_MEDIUM),
            "high" => Some(BUDGET_HIGH),
            _ => None,
        })
    {
        max_tokens = max_tokens.max(budget + ANSWER_HEADROOM);
        out.insert(
            "thinking".into(),
            json!({ "type": "enabled", "budget_tokens": budget }),
        );
    } else {
        for key in ["temperature", "top_p"] {
            if let Some(v) = body.get(key) {
                out.insert(key.into(), v.clone());
            }
        }
    }
    out.insert("max_tokens".into(), json!(max_tokens));
    match body.get("stop") {
        Some(Value::String(s)) => {
            out.insert("stop_sequences".into(), json!([s]));
        }
        Some(Value::Array(a)) => {
            out.insert("stop_sequences".into(), Value::Array(a.clone()));
        }
        _ => {}
    }
    if body.get("stream").and_then(Value::as_bool) == Some(true) {
        out.insert("stream".into(), json!(true));
    }
    if let Some(tools) = body.get("tools").and_then(Value::as_array) {
        let tools: Vec<Value> = tools
            .iter()
            .filter_map(|t| t.get("function"))
            .map(|f| {
                json!({
                    "name": f.get("name").cloned().unwrap_or_default(),
                    "description": f.get("description").cloned().unwrap_or_else(|| json!("")),
                    "input_schema": f.get("parameters").cloned().unwrap_or_else(|| json!({ "type": "object" })),
                })
            })
            .collect();
        if !tools.is_empty() {
            out.insert("tools".into(), Value::Array(tools));
        }
    }
    if let Some(choice) = body.get("tool_choice") {
        let mapped = match choice {
            Value::String(s) if s == "required" => Some(json!({ "type": "any" })),
            Value::String(s) if s == "none" => Some(json!({ "type": "none" })),
            Value::String(s) if s == "auto" => Some(json!({ "type": "auto" })),
            Value::Object(_) => choice
                .pointer("/function/name")
                .map(|n| json!({ "type": "tool", "name": n })),
            _ => None,
        };
        if let Some(m) = mapped {
            out.insert("tool_choice".into(), m);
        }
    }
    if let Some(user) = body.get("user").and_then(Value::as_str) {
        out.insert("metadata".into(), json!({ "user_id": user }));
    }
    Value::Object(out)
}

fn user_blocks(content: Option<&Value>) -> Vec<Value> {
    match content {
        Some(Value::String(s)) => vec![json!({ "type": "text", "text": s })],
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| match p.get("type").and_then(Value::as_str) {
                Some("text") => Some(
                    json!({ "type": "text", "text": p.get("text").cloned().unwrap_or_default() }),
                ),
                Some("image_url") => {
                    let url = p
                        .pointer("/image_url/url")
                        .or_else(|| p.get("image_url"))
                        .and_then(Value::as_str)?;
                    Some(match parse_data_url(url) {
                        Some((media, data)) => json!({
                            "type": "image",
                            "source": { "type": "base64", "media_type": media, "data": data },
                        }),
                        None => json!({ "type": "image", "source": { "type": "url", "url": url } }),
                    })
                }
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// Appends content blocks, merging into the previous message when the role repeats.
fn push_merged(messages: &mut Vec<Value>, role: &str, blocks: Vec<Value>) {
    if blocks.is_empty() {
        return;
    }
    if let Some(last) = messages.last_mut()
        && last.get("role").and_then(Value::as_str) == Some(role)
        && let Some(content) = last.get_mut("content").and_then(Value::as_array_mut)
    {
        content.extend(blocks);
        return;
    }
    messages.push(json!({ "role": role, "content": blocks }));
}

/// Anthropic Messages request → OpenAI chat request.
pub fn request_to_openai(body: &Value) -> Value {
    let mut messages = Vec::new();
    match body.get("system") {
        Some(Value::String(s)) if !s.is_empty() => {
            messages.push(json!({ "role": "system", "content": s }));
        }
        Some(Value::Array(blocks)) => {
            let text = blocks
                .iter()
                .filter_map(|b| b.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n\n");
            if !text.is_empty() {
                messages.push(json!({ "role": "system", "content": text }));
            }
        }
        _ => {}
    }
    for msg in body
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        let blocks: Vec<Value> = match msg.get("content") {
            Some(Value::String(s)) => vec![json!({ "type": "text", "text": s })],
            Some(Value::Array(b)) => b.clone(),
            _ => Vec::new(),
        };
        if role == "assistant" {
            let mut text = String::new();
            let mut reasoning = String::new();
            let mut calls = Vec::new();
            for b in &blocks {
                match b.get("type").and_then(Value::as_str) {
                    Some("text") => text.push_str(b.get("text").and_then(Value::as_str).unwrap_or_default()),
                    Some("thinking") => reasoning.push_str(b.get("thinking").and_then(Value::as_str).unwrap_or_default()),
                    Some("tool_use") => calls.push(json!({
                        "id": b.get("id").cloned().unwrap_or_default(),
                        "type": "function",
                        "function": {
                            "name": b.get("name").cloned().unwrap_or_default(),
                            "arguments": b.get("input").map_or_else(|| "{}".to_string(), Value::to_string),
                        },
                    })),
                    _ => {}
                }
            }
            let mut m = json!({ "role": "assistant", "content": if text.is_empty() && !calls.is_empty() { Value::Null } else { json!(text) } });
            if !calls.is_empty() {
                m["tool_calls"] = Value::Array(calls);
            }
            if !reasoning.is_empty() {
                m["reasoning_content"] = json!(reasoning);
            }
            messages.push(m);
            continue;
        }
        // User turn: tool results become `tool` messages, the rest one user message.
        let mut parts = Vec::new();
        for b in &blocks {
            match b.get("type").and_then(Value::as_str) {
                Some("tool_result") => {
                    let content = match b.get("content") {
                        Some(Value::String(s)) => s.clone(),
                        Some(Value::Array(items)) => items
                            .iter()
                            .filter_map(|i| i.get("text").and_then(Value::as_str))
                            .collect::<Vec<_>>()
                            .join("\n"),
                        _ => String::new(),
                    };
                    let content = if b.get("is_error").and_then(Value::as_bool) == Some(true) {
                        format!("Error: {content}")
                    } else {
                        content
                    };
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": b.get("tool_use_id").cloned().unwrap_or_default(),
                        "content": content,
                    }));
                }
                Some("text") => parts.push(
                    json!({ "type": "text", "text": b.get("text").cloned().unwrap_or_default() }),
                ),
                Some("image") => {
                    let src = b.get("source");
                    let url = match src.and_then(|s| s.get("type")).and_then(Value::as_str) {
                        Some("base64") => format!(
                            "data:{};base64,{}",
                            src.and_then(|s| s.get("media_type"))
                                .and_then(Value::as_str)
                                .unwrap_or("image/png"),
                            src.and_then(|s| s.get("data"))
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                        ),
                        _ => src
                            .and_then(|s| s.get("url"))
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                    };
                    parts.push(json!({ "type": "image_url", "image_url": { "url": url } }));
                }
                _ => {}
            }
        }
        if !parts.is_empty() {
            let only_text = parts.iter().all(|p| p["type"] == "text");
            let content = if only_text {
                json!(
                    parts
                        .iter()
                        .filter_map(|p| p["text"].as_str())
                        .collect::<Vec<_>>()
                        .join("\n")
                )
            } else {
                Value::Array(parts)
            };
            messages.push(json!({ "role": "user", "content": content }));
        }
    }

    let mut out = json!({
        "model": body.get("model").cloned().unwrap_or_default(),
        "messages": messages,
    });
    for (from, to) in [
        ("max_tokens", "max_tokens"),
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("stop_sequences", "stop"),
    ] {
        if let Some(v) = body.get(from) {
            out[to] = v.clone();
        }
    }
    if body.get("stream").and_then(Value::as_bool) == Some(true) {
        out["stream"] = json!(true);
        out["stream_options"] = json!({ "include_usage": true });
    }
    if let Some(tools) = body.get("tools").and_then(Value::as_array) {
        let tools: Vec<Value> = tools
            .iter()
            .filter(|t| t.get("input_schema").is_some())
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.get("name").cloned().unwrap_or_default(),
                        "description": t.get("description").cloned().unwrap_or_else(|| json!("")),
                        "parameters": t.get("input_schema").cloned().unwrap_or_else(|| json!({ "type": "object" })),
                    },
                })
            })
            .collect();
        if !tools.is_empty() {
            out["tools"] = Value::Array(tools);
        }
    }
    if let Some(choice) = body.get("tool_choice") {
        let mapped = match choice.get("type").and_then(Value::as_str) {
            Some("any") => Some(json!("required")),
            Some("none") => Some(json!("none")),
            Some("auto") => Some(json!("auto")),
            Some("tool") => choice
                .get("name")
                .map(|n| json!({ "type": "function", "function": { "name": n } })),
            _ => None,
        };
        if let Some(m) = mapped {
            out["tool_choice"] = m;
        }
    }
    if body.pointer("/thinking/type").and_then(Value::as_str) == Some("enabled") {
        let budget = body
            .pointer("/thinking/budget_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(BUDGET_MEDIUM);
        out["reasoning_effort"] = json!(if budget <= BUDGET_LOW {
            "low"
        } else if budget <= BUDGET_MEDIUM {
            "medium"
        } else {
            "high"
        });
    }
    if let Some(user) = body.pointer("/metadata/user_id") {
        out["user"] = user.clone();
    }
    out
}

// ---------------------------------------------------------------------------
// Responses
// ---------------------------------------------------------------------------

fn finish_from_stop(stop: Option<&str>) -> &'static str {
    match stop {
        Some("max_tokens") => "length",
        Some("tool_use") => "tool_calls",
        Some("refusal") => "content_filter",
        _ => "stop",
    }
}

fn stop_from_finish(finish: Option<&str>) -> &'static str {
    match finish {
        Some("length") => "max_tokens",
        Some("tool_calls" | "function_call") => "tool_use",
        Some("content_filter") => "refusal",
        _ => "end_turn",
    }
}

fn usage_from_anthropic(u: Option<&Value>) -> Value {
    let get = |k: &str| {
        u.and_then(|u| u.get(k))
            .and_then(Value::as_u64)
            .unwrap_or(0)
    };
    let cached = get("cache_read_input_tokens");
    let written = get("cache_creation_input_tokens");
    openai_usage(
        get("input_tokens") + cached + written,
        get("output_tokens"),
        cached,
        written,
    )
}

/// Anthropic Messages response → OpenAI chat completion.
pub fn response_to_openai(body: &Value, model: &str) -> Value {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    for b in body
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        match b.get("type").and_then(Value::as_str) {
            Some("text") => {
                text.push_str(b.get("text").and_then(Value::as_str).unwrap_or_default())
            }
            Some("thinking") => reasoning.push_str(
                b.get("thinking")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
            ),
            Some("tool_use") => calls.push(json!({
                "id": b.get("id").cloned().unwrap_or_default(),
                "type": "function",
                "function": {
                    "name": b.get("name").cloned().unwrap_or_default(),
                    "arguments": b.get("input").map_or_else(|| "{}".to_string(), Value::to_string),
                },
            })),
            _ => {}
        }
    }
    let mut message = json!({ "role": "assistant", "content": text });
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    if !reasoning.is_empty() {
        message["reasoning_content"] = json!(reasoning);
    }
    json!({
        "id": body.get("id").cloned().unwrap_or_else(|| json!(format!("chatcmpl-{}", Uuid::new_v4().simple()))),
        "object": "chat.completion",
        "created": chrono::Utc::now().timestamp(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_from_stop(body.get("stop_reason").and_then(Value::as_str)),
        }],
        "usage": usage_from_anthropic(body.get("usage")),
    })
}

/// OpenAI chat completion → Anthropic Messages response.
pub fn response_from_openai(body: &Value, model: &str) -> Value {
    let message = body.pointer("/choices/0/message");
    let mut content = Vec::new();
    if let Some(r) = message.and_then(reasoning_text) {
        content.push(json!({ "type": "thinking", "thinking": r, "signature": "" }));
    }
    let text = openai_content_text(message.and_then(|m| m.get("content")));
    if !text.is_empty() {
        content.push(json!({ "type": "text", "text": text }));
    }
    for call in message
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let input = call
            .pointer("/function/arguments")
            .and_then(Value::as_str)
            .and_then(|a| serde_json::from_str::<Value>(a).ok())
            .unwrap_or_else(|| json!({}));
        content.push(json!({
            "type": "tool_use",
            "id": call.get("id").cloned().unwrap_or_else(|| json!(format!("toolu_{}", Uuid::new_v4().simple()))),
            "name": call.pointer("/function/name").cloned().unwrap_or_default(),
            "input": input,
        }));
    }
    let mut usage = UsageInfo::default();
    usage.absorb(body);
    let cached = usage.cached_tokens.unwrap_or(0);
    json!({
        "id": format!("msg_{}", Uuid::new_v4().simple()),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_from_finish(body.pointer("/choices/0/finish_reason").and_then(Value::as_str)),
        "stop_sequence": null,
        "usage": {
            "input_tokens": usage.prompt_tokens.unwrap_or(0).saturating_sub(cached),
            "output_tokens": usage.completion_tokens.unwrap_or(0),
            "cache_read_input_tokens": cached,
        },
    })
}

/// Anthropic error body.
pub fn error_body(message: &str, status: u16) -> Value {
    let kind = match status {
        400 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        429 => "rate_limit_error",
        503 | 529 => "overloaded_error",
        _ => "api_error",
    };
    json!({ "type": "error", "error": { "type": kind, "message": message } })
}

// ---------------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------------

/// Anthropic Messages stream → OpenAI chat-completion chunks.
pub struct ToOpenAiStream {
    id: String,
    model: String,
    created: i64,
    /// Content block index → tool call index.
    tools: HashMap<u64, usize>,
    usage: Value,
    finish: Option<&'static str>,
    done: bool,
}

impl ToOpenAiStream {
    pub fn new(model: &str) -> Self {
        Self {
            id: format!("chatcmpl-{}", Uuid::new_v4().simple()),
            model: model.to_string(),
            created: chrono::Utc::now().timestamp(),
            tools: HashMap::new(),
            usage: json!({}),
            finish: None,
            done: false,
        }
    }

    fn chunk(&self, delta: Value, finish: Option<&str>) -> SseEvent {
        SseEvent::json(&openai_chunk(
            &self.id,
            &self.model,
            self.created,
            delta,
            finish,
        ))
    }
}

impl StreamTranslator for ToOpenAiStream {
    fn on_event(&mut self, event: &SseEvent) -> Vec<SseEvent> {
        let Some(v) = event.parse_json() else {
            return Vec::new();
        };
        let kind = v
            .get("type")
            .and_then(Value::as_str)
            .or(event.event.as_deref())
            .unwrap_or_default();
        match kind {
            "message_start" => {
                if let Some(u) = v.pointer("/message/usage").and_then(Value::as_object) {
                    for (k, val) in u {
                        self.usage[k] = val.clone();
                    }
                }
                vec![self.chunk(json!({ "role": "assistant", "content": "" }), None)]
            }
            "content_block_start" => {
                let block = v.get("content_block");
                if block.and_then(|b| b.get("type")).and_then(Value::as_str) == Some("tool_use") {
                    let index = v.get("index").and_then(Value::as_u64).unwrap_or(0);
                    let tool_index = self.tools.len();
                    self.tools.insert(index, tool_index);
                    return vec![self.chunk(
                        json!({ "tool_calls": [{
                            "index": tool_index,
                            "id": block.and_then(|b| b.get("id")).cloned().unwrap_or_default(),
                            "type": "function",
                            "function": { "name": block.and_then(|b| b.get("name")).cloned().unwrap_or_default(), "arguments": "" },
                        }] }),
                        None,
                    )];
                }
                Vec::new()
            }
            "content_block_delta" => {
                let delta = v.get("delta");
                match delta.and_then(|d| d.get("type")).and_then(Value::as_str) {
                    Some("text_delta") => vec![self.chunk(
                        json!({ "content": delta.and_then(|d| d.get("text")).cloned().unwrap_or_default() }),
                        None,
                    )],
                    Some("thinking_delta") => vec![self.chunk(
                        json!({ "reasoning_content": delta.and_then(|d| d.get("thinking")).cloned().unwrap_or_default() }),
                        None,
                    )],
                    Some("input_json_delta") => {
                        let index = v.get("index").and_then(Value::as_u64).unwrap_or(0);
                        let tool_index = self.tools.get(&index).copied().unwrap_or(0);
                        vec![self.chunk(
                            json!({ "tool_calls": [{
                                "index": tool_index,
                                "function": { "arguments": delta.and_then(|d| d.get("partial_json")).cloned().unwrap_or_default() },
                            }] }),
                            None,
                        )]
                    }
                    _ => Vec::new(),
                }
            }
            "message_delta" => {
                if let Some(u) = v.get("usage").and_then(Value::as_object) {
                    for (k, val) in u {
                        self.usage[k] = val.clone();
                    }
                }
                let finish =
                    finish_from_stop(v.pointer("/delta/stop_reason").and_then(Value::as_str));
                self.finish = Some(finish);
                vec![self.chunk(json!({}), Some(finish))]
            }
            "message_stop" => self.finish(),
            "error" => vec![SseEvent::json(
                &json!({ "error": v.get("error").cloned().unwrap_or(v.clone()) }),
            )],
            _ => Vec::new(),
        }
    }

    fn finish(&mut self) -> Vec<SseEvent> {
        if self.done {
            return Vec::new();
        }
        self.done = true;
        let usage = usage_from_anthropic(Some(&self.usage));
        vec![
            SseEvent::json(&openai_usage_chunk(
                &self.id,
                &self.model,
                self.created,
                usage,
            )),
            SseEvent::data("[DONE]"),
        ]
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Block {
    Thinking,
    Text,
    Tool,
}

/// OpenAI chat-completion chunks → Anthropic Messages stream.
pub struct FromOpenAiStream {
    model: String,
    started: bool,
    finished: bool,
    open: Option<Block>,
    index: u64,
    /// OpenAI tool call index → whether its block is open.
    tool_blocks: HashMap<u64, u64>,
    stop: &'static str,
    usage: UsageInfo,
}

impl FromOpenAiStream {
    pub fn new(model: &str) -> Self {
        Self {
            model: model.to_string(),
            started: false,
            finished: false,
            open: None,
            index: 0,
            tool_blocks: HashMap::new(),
            stop: "end_turn",
            usage: UsageInfo::default(),
        }
    }

    fn start(&mut self, out: &mut Vec<SseEvent>) {
        if self.started {
            return;
        }
        self.started = true;
        out.push(SseEvent::named(
            "message_start",
            &json!({
                "type": "message_start",
                "message": {
                    "id": format!("msg_{}", Uuid::new_v4().simple()),
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": { "input_tokens": 0, "output_tokens": 0 },
                },
            }),
        ));
    }

    fn close(&mut self, out: &mut Vec<SseEvent>) {
        if self.open.take().is_some() {
            out.push(SseEvent::named(
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": self.index }),
            ));
            self.index += 1;
        }
    }

    fn open_block(&mut self, kind: Block, block: Value, out: &mut Vec<SseEvent>) {
        self.close(out);
        out.push(SseEvent::named(
            "content_block_start",
            &json!({ "type": "content_block_start", "index": self.index, "content_block": block }),
        ));
        self.open = Some(kind);
    }

    fn delta(&self, delta: Value) -> SseEvent {
        SseEvent::named(
            "content_block_delta",
            &json!({ "type": "content_block_delta", "index": self.index, "delta": delta }),
        )
    }
}

impl StreamTranslator for FromOpenAiStream {
    fn on_event(&mut self, event: &SseEvent) -> Vec<SseEvent> {
        let mut out = Vec::new();
        if event.is_done() {
            return self.finish();
        }
        let Some(v) = event.parse_json() else {
            return out;
        };
        if let Some(err) = v.get("error") {
            let message = err
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("Upstream error");
            out.push(SseEvent::named("error", &error_body(message, 500)));
            return out;
        }
        self.start(&mut out);
        self.usage.absorb(&v);
        let delta = v.pointer("/choices/0/delta");
        if let Some(r) = delta.and_then(reasoning_text) {
            if self.open != Some(Block::Thinking) {
                self.open_block(
                    Block::Thinking,
                    json!({ "type": "thinking", "thinking": "" }),
                    &mut out,
                );
            }
            out.push(self.delta(json!({ "type": "thinking_delta", "thinking": r })));
        }
        if let Some(t) = delta
            .and_then(|d| d.get("content"))
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
        {
            if self.open != Some(Block::Text) {
                self.open_block(Block::Text, json!({ "type": "text", "text": "" }), &mut out);
            }
            out.push(self.delta(json!({ "type": "text_delta", "text": t })));
        }
        for call in delta
            .and_then(|d| d.get("tool_calls"))
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let tool_index = call.get("index").and_then(Value::as_u64).unwrap_or(0);
            let is_new = !self.tool_blocks.contains_key(&tool_index)
                && (call.get("id").is_some() || call.pointer("/function/name").is_some());
            if is_new {
                let id = call.get("id").and_then(Value::as_str).map_or_else(
                    || format!("toolu_{}", Uuid::new_v4().simple()),
                    str::to_string,
                );
                self.open_block(
                    Block::Tool,
                    json!({
                        "type": "tool_use",
                        "id": id,
                        "name": call.pointer("/function/name").cloned().unwrap_or_default(),
                        "input": {},
                    }),
                    &mut out,
                );
                self.tool_blocks.insert(tool_index, self.index);
            }
            if let Some(args) = call
                .pointer("/function/arguments")
                .and_then(Value::as_str)
                .filter(|a| !a.is_empty())
                && self.open == Some(Block::Tool)
            {
                out.push(self.delta(json!({ "type": "input_json_delta", "partial_json": args })));
            }
        }
        if let Some(f) = v
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str)
        {
            self.stop = stop_from_finish(Some(f));
        }
        out
    }

    fn finish(&mut self) -> Vec<SseEvent> {
        let mut out = Vec::new();
        if self.finished {
            return out;
        }
        self.finished = true;
        self.start(&mut out);
        self.close(&mut out);
        let cached = self.usage.cached_tokens.unwrap_or(0);
        out.push(SseEvent::named(
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": { "stop_reason": self.stop, "stop_sequence": null },
                "usage": {
                    "input_tokens": self.usage.prompt_tokens.unwrap_or(0).saturating_sub(cached),
                    "output_tokens": self.usage.completion_tokens.unwrap_or(0),
                    "cache_read_input_tokens": cached,
                },
            }),
        ));
        out.push(SseEvent::named(
            "message_stop",
            &json!({ "type": "message_stop" }),
        ));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openai_request_maps_system_tools_images_and_tool_results() {
        let body = json!({
            "model": "x",
            "max_tokens": 200,
            "temperature": 0.2,
            "stop": "END",
            "messages": [
                { "role": "system", "content": "Be brief." },
                { "role": "user", "content": [
                    { "type": "text", "text": "What is this?" },
                    { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } }
                ]},
                { "role": "assistant", "content": null, "tool_calls": [
                    { "id": "call_1", "type": "function", "function": { "name": "look", "arguments": "{\"q\":1}" } }
                ]},
                { "role": "tool", "tool_call_id": "call_1", "content": "a cat" },
                { "role": "user", "content": "thanks" }
            ],
            "tools": [{ "type": "function", "function": { "name": "look", "parameters": { "type": "object" } } }],
            "tool_choice": "required"
        });
        let a = request_from_openai(&body, "claude-x");
        assert_eq!(a["model"], "claude-x");
        assert_eq!(a["system"], "Be brief.");
        assert_eq!(a["max_tokens"], 200);
        assert_eq!(a["stop_sequences"], json!(["END"]));
        assert_eq!(a["tool_choice"], json!({ "type": "any" }));
        assert_eq!(a["tools"][0]["input_schema"]["type"], "object");
        let msgs = a["messages"].as_array().unwrap();
        assert_eq!(
            msgs.len(),
            3,
            "tool result and following user text merge into one user turn"
        );
        assert_eq!(msgs[0]["content"][1]["source"]["media_type"], "image/png");
        assert_eq!(msgs[1]["content"][0]["type"], "tool_use");
        assert_eq!(msgs[1]["content"][0]["input"]["q"], 1);
        assert_eq!(msgs[2]["content"][0]["type"], "tool_result");
        assert_eq!(msgs[2]["content"][1]["text"], "thanks");
    }

    #[test]
    fn anthropic_request_round_trips_to_openai() {
        let body = json!({
            "model": "coder",
            "system": [{ "type": "text", "text": "sys" }],
            "max_tokens": 100,
            "stream": true,
            "messages": [
                { "role": "user", "content": "hi" },
                { "role": "assistant", "content": [
                    { "type": "text", "text": "Let me check." },
                    { "type": "tool_use", "id": "t1", "name": "ls", "input": { "dir": "." } }
                ]},
                { "role": "user", "content": [
                    { "type": "tool_result", "tool_use_id": "t1", "content": [{ "type": "text", "text": "a.txt" }] }
                ]}
            ],
            "tools": [{ "name": "ls", "description": "list", "input_schema": { "type": "object" } }],
            "tool_choice": { "type": "tool", "name": "ls" }
        });
        let o = request_to_openai(&body);
        assert_eq!(o["model"], "coder");
        assert_eq!(o["stream_options"]["include_usage"], true);
        let msgs = o["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(
            msgs[2]["tool_calls"][0]["function"]["arguments"],
            "{\"dir\":\".\"}"
        );
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["content"], "a.txt");
        assert_eq!(o["tool_choice"]["function"]["name"], "ls");
    }

    #[test]
    fn responses_translate_both_ways() {
        let anth = json!({
            "id": "msg_1",
            "content": [
                { "type": "thinking", "thinking": "hmm" },
                { "type": "text", "text": "Hello" },
                { "type": "tool_use", "id": "t", "name": "f", "input": { "a": 1 } }
            ],
            "stop_reason": "tool_use",
            "usage": { "input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 90 }
        });
        let o = response_to_openai(&anth, "m");
        assert_eq!(o["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(o["choices"][0]["message"]["reasoning_content"], "hmm");
        assert_eq!(o["usage"]["prompt_tokens"], 100);
        assert_eq!(o["usage"]["prompt_tokens_details"]["cached_tokens"], 90);

        let back = response_from_openai(&o, "coder");
        assert_eq!(back["stop_reason"], "tool_use");
        assert_eq!(back["content"][1]["text"], "Hello");
        assert_eq!(back["content"][2]["input"]["a"], 1);
        assert_eq!(back["usage"]["input_tokens"], 10);
        assert_eq!(back["usage"]["cache_read_input_tokens"], 90);
    }

    fn run(t: &mut dyn StreamTranslator, events: &[SseEvent]) -> Vec<SseEvent> {
        let mut out: Vec<SseEvent> = events.iter().flat_map(|e| t.on_event(e)).collect();
        out.extend(t.finish());
        out
    }

    #[test]
    fn anthropic_stream_becomes_openai_chunks() {
        let ev = |name: &str, v: Value| SseEvent::named(name, &v);
        let events = vec![
            ev(
                "message_start",
                json!({ "type": "message_start", "message": { "usage": { "input_tokens": 7 } } }),
            ),
            ev(
                "content_block_start",
                json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "text", "text": "" } }),
            ),
            ev(
                "content_block_delta",
                json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "text_delta", "text": "Hi" } }),
            ),
            ev(
                "content_block_start",
                json!({ "type": "content_block_start", "index": 1, "content_block": { "type": "tool_use", "id": "t1", "name": "f" } }),
            ),
            ev(
                "content_block_delta",
                json!({ "type": "content_block_delta", "index": 1, "delta": { "type": "input_json_delta", "partial_json": "{\"a\":" } }),
            ),
            ev(
                "message_delta",
                json!({ "type": "message_delta", "delta": { "stop_reason": "tool_use" }, "usage": { "output_tokens": 3 } }),
            ),
            ev("message_stop", json!({ "type": "message_stop" })),
        ];
        let out = run(&mut ToOpenAiStream::new("m"), &events);
        let json: Vec<Value> = out.iter().filter_map(SseEvent::parse_json).collect();
        assert_eq!(json[1]["choices"][0]["delta"]["content"], "Hi");
        assert_eq!(json[2]["choices"][0]["delta"]["tool_calls"][0]["id"], "t1");
        assert_eq!(
            json[3]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"],
            "{\"a\":"
        );
        assert_eq!(json[4]["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(json[5]["usage"]["prompt_tokens"], 7);
        assert_eq!(json[5]["usage"]["completion_tokens"], 3);
        assert!(out.last().unwrap().is_done());
    }

    #[test]
    fn openai_stream_becomes_anthropic_events() {
        let c = |delta: Value, finish: Option<&str>| {
            SseEvent::json(&openai_chunk("i", "m", 0, delta, finish))
        };
        let events = vec![
            c(json!({ "role": "assistant", "content": "" }), None),
            c(json!({ "reasoning_content": "think" }), None),
            c(json!({ "content": "Hel" }), None),
            c(json!({ "content": "lo" }), None),
            c(
                json!({ "tool_calls": [{ "index": 0, "id": "c1", "function": { "name": "f", "arguments": "" } }] }),
                None,
            ),
            c(
                json!({ "tool_calls": [{ "index": 0, "function": { "arguments": "{}" } }] }),
                None,
            ),
            c(json!({}), Some("tool_calls")),
            SseEvent::json(&openai_usage_chunk("i", "m", 0, openai_usage(12, 4, 0, 0))),
            SseEvent::data("[DONE]"),
        ];
        let out = run(&mut FromOpenAiStream::new("coder"), &events);
        let names: Vec<&str> = out.iter().filter_map(|e| e.event.as_deref()).collect();
        assert_eq!(names.first(), Some(&"message_start"));
        assert_eq!(names.last(), Some(&"message_stop"));
        assert_eq!(
            names
                .iter()
                .filter(|n| **n == "content_block_start")
                .count(),
            3
        );
        assert_eq!(
            names
                .iter()
                .filter(|n| **n == "content_block_start")
                .count(),
            names.iter().filter(|n| **n == "content_block_stop").count()
        );
        let delta = out
            .iter()
            .find(|e| e.event.as_deref() == Some("message_delta"))
            .and_then(SseEvent::parse_json)
            .unwrap();
        assert_eq!(delta["delta"]["stop_reason"], "tool_use");
        assert_eq!(delta["usage"]["output_tokens"], 4);
    }

    #[test]
    fn mlx_reasoning_field_becomes_thinking() {
        let body = json!({
            "choices": [{
                "message": { "role": "assistant", "content": "Hi", "reasoning": "hmm" },
                "finish_reason": "stop"
            }]
        });
        let message = response_from_openai(&body, "m");
        assert_eq!(message["content"][0]["type"], "thinking");
        assert_eq!(message["content"][0]["thinking"], "hmm");
        assert_eq!(message["content"][1]["text"], "Hi");

        let chunk = openai_chunk("i", "m", 0, json!({ "reasoning": "hmm" }), None);
        let out = run(
            &mut FromOpenAiStream::new("m"),
            &[SseEvent::json(&chunk), SseEvent::data("[DONE]")],
        );
        assert!(out.iter().any(|e| e.data.contains("thinking_delta")));
    }
}
