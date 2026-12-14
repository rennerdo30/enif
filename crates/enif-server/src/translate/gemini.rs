//! OpenAI chat format → Gemini `generateContent` (and the response/stream back).

use std::collections::HashMap;

use serde_json::{Map, Value, json};
use uuid::Uuid;

use super::{
    SseEvent, StreamTranslator, openai_chunk, openai_content_text, openai_usage,
    openai_usage_chunk, parse_data_url,
};

pub const KEY_HEADER: &str = "x-goog-api-key";

/// Thinking budgets for OpenAI `reasoning_effort` levels.
const BUDGET_LOW: i64 = 1_024;
const BUDGET_MEDIUM: i64 = 8_192;
const BUDGET_HIGH: i64 = 24_576;

/// Path suffix for a model call (`streamGenerateContent` streams server-sent events).
pub fn call_path(model: &str, stream: bool) -> String {
    let model = model.strip_prefix("models/").unwrap_or(model);
    if stream {
        format!("/models/{model}:streamGenerateContent?alt=sse")
    } else {
        format!("/models/{model}:generateContent")
    }
}

/// OpenAI chat request → Gemini `generateContent` request.
pub fn request_from_openai(body: &Value) -> Value {
    let mut system = Vec::new();
    let mut contents: Vec<Value> = Vec::new();
    // Tool results reference calls by id; Gemini wants the function name.
    let mut call_names: HashMap<String, String> = HashMap::new();
    for msg in body
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        match msg.get("role").and_then(Value::as_str).unwrap_or("user") {
            "system" | "developer" => {
                let text = openai_content_text(msg.get("content"));
                if !text.is_empty() {
                    system.push(json!({ "text": text }));
                }
            }
            "assistant" => {
                let mut parts = Vec::new();
                let text = openai_content_text(msg.get("content"));
                if !text.is_empty() {
                    parts.push(json!({ "text": text }));
                }
                for call in msg
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let name = call
                        .pointer("/function/name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    if let Some(id) = call.get("id").and_then(Value::as_str) {
                        call_names.insert(id.to_string(), name.clone());
                    }
                    let args = call
                        .pointer("/function/arguments")
                        .and_then(Value::as_str)
                        .and_then(|a| serde_json::from_str::<Value>(a).ok())
                        .unwrap_or_else(|| json!({}));
                    parts.push(json!({ "functionCall": { "name": name, "args": args } }));
                }
                push_merged(&mut contents, "model", parts);
            }
            "tool" => {
                let id = msg
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let name = call_names
                    .get(id)
                    .cloned()
                    .unwrap_or_else(|| id.to_string());
                let text = openai_content_text(msg.get("content"));
                let response = serde_json::from_str::<Value>(&text)
                    .ok()
                    .filter(Value::is_object)
                    .unwrap_or_else(|| json!({ "content": text }));
                push_merged(
                    &mut contents,
                    "user",
                    vec![json!({ "functionResponse": { "name": name, "response": response } })],
                );
            }
            _ => push_merged(&mut contents, "user", user_parts(msg.get("content"))),
        }
    }

    let mut out = Map::new();
    out.insert("contents".into(), Value::Array(contents));
    if !system.is_empty() {
        out.insert("systemInstruction".into(), json!({ "parts": system }));
    }
    let mut generation = Map::new();
    for (from, to) in [
        ("temperature", "temperature"),
        ("top_p", "topP"),
        ("seed", "seed"),
    ] {
        if let Some(v) = body.get(from) {
            generation.insert(to.into(), v.clone());
        }
    }
    if let Some(v) = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
    {
        generation.insert("maxOutputTokens".into(), v.clone());
    }
    match body.get("stop") {
        Some(Value::String(s)) => {
            generation.insert("stopSequences".into(), json!([s]));
        }
        Some(Value::Array(a)) => {
            generation.insert("stopSequences".into(), Value::Array(a.clone()));
        }
        _ => {}
    }
    match body
        .pointer("/response_format/type")
        .and_then(Value::as_str)
    {
        Some("json_object") => {
            generation.insert("responseMimeType".into(), json!("application/json"));
        }
        Some("json_schema") => {
            generation.insert("responseMimeType".into(), json!("application/json"));
            if let Some(schema) = body.pointer("/response_format/json_schema/schema") {
                generation.insert("responseJsonSchema".into(), schema.clone());
            }
        }
        _ => {}
    }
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
        generation.insert(
            "thinkingConfig".into(),
            json!({ "thinkingBudget": budget, "includeThoughts": true }),
        );
    }
    if !generation.is_empty() {
        out.insert("generationConfig".into(), Value::Object(generation));
    }
    if let Some(tools) = body.get("tools").and_then(Value::as_array) {
        let declarations: Vec<Value> = tools
            .iter()
            .filter_map(|t| t.get("function"))
            .map(|f| {
                let mut d = json!({
                    "name": f.get("name").cloned().unwrap_or_default(),
                    "description": f.get("description").cloned().unwrap_or_else(|| json!("")),
                });
                if let Some(p) = f.get("parameters") {
                    // Full JSON Schema is accepted here (the older `parameters` field is a subset).
                    d["parametersJsonSchema"] = p.clone();
                }
                d
            })
            .collect();
        if !declarations.is_empty() {
            out.insert(
                "tools".into(),
                json!([{ "functionDeclarations": declarations }]),
            );
        }
    }
    if let Some(choice) = body.get("tool_choice") {
        let config = match choice {
            Value::String(s) if s == "none" => Some(json!({ "mode": "NONE" })),
            Value::String(s) if s == "required" => Some(json!({ "mode": "ANY" })),
            Value::String(s) if s == "auto" => Some(json!({ "mode": "AUTO" })),
            Value::Object(_) => choice
                .pointer("/function/name")
                .map(|n| json!({ "mode": "ANY", "allowedFunctionNames": [n] })),
            _ => None,
        };
        if let Some(c) = config {
            out.insert("toolConfig".into(), json!({ "functionCallingConfig": c }));
        }
    }
    Value::Object(out)
}

fn user_parts(content: Option<&Value>) -> Vec<Value> {
    match content {
        Some(Value::String(s)) => vec![json!({ "text": s })],
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| match p.get("type").and_then(Value::as_str) {
                Some("text") => Some(json!({ "text": p.get("text").cloned().unwrap_or_default() })),
                Some("image_url") => {
                    let url = p
                        .pointer("/image_url/url")
                        .or_else(|| p.get("image_url"))
                        .and_then(Value::as_str)?;
                    Some(match parse_data_url(url) {
                        Some((mime, data)) => {
                            json!({ "inlineData": { "mimeType": mime, "data": data } })
                        }
                        None => json!({ "fileData": { "fileUri": url } }),
                    })
                }
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn push_merged(contents: &mut Vec<Value>, role: &str, parts: Vec<Value>) {
    if parts.is_empty() {
        return;
    }
    if let Some(last) = contents.last_mut()
        && last.get("role").and_then(Value::as_str) == Some(role)
        && let Some(existing) = last.get_mut("parts").and_then(Value::as_array_mut)
    {
        existing.extend(parts);
        return;
    }
    contents.push(json!({ "role": role, "parts": parts }));
}

fn finish_reason(reason: Option<&str>, has_calls: bool) -> Option<&'static str> {
    Some(match reason? {
        _ if has_calls => "tool_calls",
        "STOP" | "FINISH_REASON_UNSPECIFIED" => "stop",
        "MAX_TOKENS" => "length",
        "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" | "IMAGE_SAFETY" => {
            "content_filter"
        }
        _ => "stop",
    })
}

fn usage(meta: Option<&Value>) -> Value {
    let get = |k: &str| {
        meta.and_then(|m| m.get(k))
            .and_then(Value::as_u64)
            .unwrap_or(0)
    };
    openai_usage(
        get("promptTokenCount"),
        get("candidatesTokenCount") + get("thoughtsTokenCount"),
        get("cachedContentTokenCount"),
        0,
    )
}

/// Text, reasoning and tool calls of the first candidate.
fn candidate_parts(body: &Value) -> (String, String, Vec<Value>) {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    for part in body
        .pointer("/candidates/0/content/parts")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if let Some(call) = part.get("functionCall") {
            calls.push(json!({
                "id": format!("call_{}", Uuid::new_v4().simple()),
                "type": "function",
                "function": {
                    "name": call.get("name").cloned().unwrap_or_default(),
                    "arguments": call.get("args").map_or_else(|| "{}".to_string(), Value::to_string),
                },
            }));
        } else if let Some(t) = part.get("text").and_then(Value::as_str) {
            if part.get("thought").and_then(Value::as_bool) == Some(true) {
                reasoning.push_str(t);
            } else {
                text.push_str(t);
            }
        }
    }
    (text, reasoning, calls)
}

/// Gemini response → OpenAI chat completion.
pub fn response_to_openai(body: &Value, model: &str) -> Value {
    let (text, reasoning, calls) = candidate_parts(body);
    let finish = finish_reason(
        body.pointer("/candidates/0/finishReason")
            .and_then(Value::as_str),
        !calls.is_empty(),
    )
    .unwrap_or("stop");
    let mut message = json!({ "role": "assistant", "content": text });
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    if !reasoning.is_empty() {
        message["reasoning_content"] = json!(reasoning);
    }
    json!({
        "id": format!("chatcmpl-{}", Uuid::new_v4().simple()),
        "object": "chat.completion",
        "created": chrono::Utc::now().timestamp(),
        "model": model,
        "choices": [{ "index": 0, "message": message, "finish_reason": finish }],
        "usage": usage(body.get("usageMetadata")),
    })
}

/// Gemini `streamGenerateContent?alt=sse` → OpenAI chat-completion chunks.
pub struct ToOpenAiStream {
    id: String,
    model: String,
    created: i64,
    started: bool,
    tool_index: usize,
    usage: Option<Value>,
    done: bool,
}

impl ToOpenAiStream {
    pub fn new(model: &str) -> Self {
        Self {
            id: format!("chatcmpl-{}", Uuid::new_v4().simple()),
            model: model.to_string(),
            created: chrono::Utc::now().timestamp(),
            started: false,
            tool_index: 0,
            usage: None,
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
        if let Some(err) = v.get("error") {
            return vec![SseEvent::json(&json!({ "error": err }))];
        }
        let mut out = Vec::new();
        if !self.started {
            self.started = true;
            out.push(self.chunk(json!({ "role": "assistant", "content": "" }), None));
        }
        let (text, reasoning, calls) = candidate_parts(&v);
        if !reasoning.is_empty() {
            out.push(self.chunk(json!({ "reasoning_content": reasoning }), None));
        }
        if !text.is_empty() {
            out.push(self.chunk(json!({ "content": text }), None));
        }
        let had_calls = !calls.is_empty() || self.tool_index > 0;
        for mut call in calls {
            call["index"] = json!(self.tool_index);
            self.tool_index += 1;
            out.push(self.chunk(json!({ "tool_calls": [call] }), None));
        }
        if let Some(meta) = v.get("usageMetadata") {
            self.usage = Some(usage(Some(meta)));
        }
        if let Some(finish) = finish_reason(
            v.pointer("/candidates/0/finishReason")
                .and_then(Value::as_str),
            had_calls,
        ) {
            out.push(self.chunk(json!({}), Some(finish)));
        }
        out
    }

    fn finish(&mut self) -> Vec<SseEvent> {
        if self.done {
            return Vec::new();
        }
        self.done = true;
        let mut out = Vec::new();
        if let Some(usage) = self.usage.take() {
            out.push(SseEvent::json(&openai_usage_chunk(
                &self.id,
                &self.model,
                self.created,
                usage,
            )));
        }
        out.push(SseEvent::data("[DONE]"));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_maps_roles_tools_images_and_config() {
        let body = json!({
            "model": "x",
            "max_tokens": 64,
            "temperature": 0.1,
            "response_format": { "type": "json_object" },
            "messages": [
                { "role": "system", "content": "sys" },
                { "role": "user", "content": [
                    { "type": "text", "text": "look" },
                    { "type": "image_url", "image_url": { "url": "data:image/jpeg;base64,BBBB" } }
                ]},
                { "role": "assistant", "content": null, "tool_calls": [
                    { "id": "c1", "type": "function", "function": { "name": "lookup", "arguments": "{\"q\":\"x\"}" } }
                ]},
                { "role": "tool", "tool_call_id": "c1", "content": "{\"ok\":true}" }
            ],
            "tools": [{ "type": "function", "function": { "name": "lookup", "parameters": { "type": "object" } } }],
            "tool_choice": { "type": "function", "function": { "name": "lookup" } }
        });
        let g = request_from_openai(&body);
        assert_eq!(g["systemInstruction"]["parts"][0]["text"], "sys");
        assert_eq!(g["generationConfig"]["maxOutputTokens"], 64);
        assert_eq!(
            g["generationConfig"]["responseMimeType"],
            "application/json"
        );
        let contents = g["contents"].as_array().unwrap();
        assert_eq!(
            contents[0]["parts"][1]["inlineData"]["mimeType"],
            "image/jpeg"
        );
        assert_eq!(contents[1]["role"], "model");
        assert_eq!(contents[1]["parts"][0]["functionCall"]["args"]["q"], "x");
        assert_eq!(
            contents[2]["parts"][0]["functionResponse"]["name"],
            "lookup"
        );
        assert_eq!(
            contents[2]["parts"][0]["functionResponse"]["response"]["ok"],
            true
        );
        assert_eq!(
            g["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"]["type"],
            "object"
        );
        assert_eq!(
            g["toolConfig"]["functionCallingConfig"]["allowedFunctionNames"][0],
            "lookup"
        );
        assert_eq!(
            call_path("models/gemini-x", true),
            "/models/gemini-x:streamGenerateContent?alt=sse"
        );
    }

    #[test]
    fn response_and_stream_translate_to_openai() {
        let body = json!({
            "candidates": [{
                "content": { "parts": [
                    { "text": "plan", "thought": true },
                    { "text": "Hi" },
                    { "functionCall": { "name": "f", "args": { "a": 1 } } }
                ]},
                "finishReason": "STOP"
            }],
            "usageMetadata": { "promptTokenCount": 10, "candidatesTokenCount": 4, "thoughtsTokenCount": 2, "cachedContentTokenCount": 6 }
        });
        let o = response_to_openai(&body, "gem");
        assert_eq!(o["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(o["choices"][0]["message"]["reasoning_content"], "plan");
        assert_eq!(o["usage"]["completion_tokens"], 6);
        assert_eq!(o["usage"]["prompt_tokens_details"]["cached_tokens"], 6);

        let mut t = ToOpenAiStream::new("gem");
        let mut out = t.on_event(&SseEvent::json(
            &json!({ "candidates": [{ "content": { "parts": [{ "text": "He" }] } }] }),
        ));
        out.extend(t.on_event(&SseEvent::json(&json!({
            "candidates": [{ "content": { "parts": [{ "text": "y" }] }, "finishReason": "MAX_TOKENS" }],
            "usageMetadata": { "promptTokenCount": 3, "candidatesTokenCount": 2 }
        }))));
        out.extend(t.finish());
        let json: Vec<Value> = out.iter().filter_map(SseEvent::parse_json).collect();
        assert_eq!(json[1]["choices"][0]["delta"]["content"], "He");
        assert_eq!(json[3]["choices"][0]["finish_reason"], "length");
        assert_eq!(json[4]["usage"]["prompt_tokens"], 3);
        assert!(out.last().unwrap().is_done());
    }
}
