//! Protocol translation between the OpenAI chat format (Enif's canonical format), the Anthropic
//! Messages API and the Gemini `generateContent` API, including server-sent event streams.

pub mod anthropic;
pub mod gemini;

use serde_json::{Value, json};

/// Default `max_tokens` when a protocol requires one and the client sent none.
pub const DEFAULT_MAX_TOKENS: u64 = 4_096;

/// One server-sent event.
#[derive(Debug, Clone, PartialEq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

impl SseEvent {
    pub fn data(data: impl Into<String>) -> Self {
        Self {
            event: None,
            data: data.into(),
        }
    }

    pub fn json(value: &Value) -> Self {
        Self::data(value.to_string())
    }

    pub fn named(event: &str, value: &Value) -> Self {
        Self {
            event: Some(event.to_string()),
            data: value.to_string(),
        }
    }

    pub fn is_done(&self) -> bool {
        self.data.trim() == "[DONE]"
    }

    pub fn parse_json(&self) -> Option<Value> {
        serde_json::from_str(&self.data).ok()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = String::new();
        if let Some(event) = &self.event {
            out.push_str("event: ");
            out.push_str(event);
            out.push('\n');
        }
        for line in self.data.split('\n') {
            out.push_str("data: ");
            out.push_str(line);
            out.push('\n');
        }
        out.push('\n');
        out.into_bytes()
    }
}

/// Incremental SSE parser (handles events split across network chunks and CRLF line endings).
///
/// Buffers raw bytes and decodes only complete lines, so a multi-byte UTF-8 character split
/// across two network chunks is not turned into replacement characters.
#[derive(Default)]
pub struct SseParser {
    buf: Vec<u8>,
    event: Option<String>,
    data: Vec<String>,
}

impl SseParser {
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<SseEvent> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line[..pos]);
            self.line(line.trim_end_matches('\r'), &mut out);
        }
        out
    }

    /// Emits a trailing event that was not terminated by a blank line.
    pub fn finish(&mut self) -> Vec<SseEvent> {
        let mut out = Vec::new();
        if !self.buf.is_empty() {
            let bytes = std::mem::take(&mut self.buf);
            let line = String::from_utf8_lossy(&bytes);
            self.line(line.trim_end_matches('\r'), &mut out);
        }
        self.dispatch(&mut out);
        out
    }

    fn line(&mut self, line: &str, out: &mut Vec<SseEvent>) {
        if line.is_empty() {
            self.dispatch(out);
        } else if let Some(rest) = line.strip_prefix("data:") {
            self.data
                .push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        } else if let Some(rest) = line.strip_prefix("event:") {
            self.event = Some(rest.trim().to_string());
        }
        // Comments (":") and other fields (id, retry) are ignored.
    }

    fn dispatch(&mut self, out: &mut Vec<SseEvent>) {
        if self.data.is_empty() {
            self.event = None;
            return;
        }
        out.push(SseEvent {
            event: self.event.take(),
            data: std::mem::take(&mut self.data).join("\n"),
        });
    }
}

/// Converts one stream's events into another protocol's events.
pub trait StreamTranslator: Send {
    fn on_event(&mut self, event: &SseEvent) -> Vec<SseEvent>;
    fn finish(&mut self) -> Vec<SseEvent>;
}

/// Text of an OpenAI message `content` (string or content-part array).
pub fn openai_content_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Reasoning text of an OpenAI-format message or stream delta. `llama-server` and most providers
/// call the field `reasoning_content`; `mlx_lm.server` and some others call it `reasoning`.
pub fn reasoning_text(message: &Value) -> Option<&str> {
    ["reasoning_content", "reasoning"]
        .into_iter()
        .find_map(|field| message.get(field)?.as_str().filter(|text| !text.is_empty()))
}

/// Splits a `data:` URL into (media type, base64 data).
pub fn parse_data_url(url: &str) -> Option<(String, String)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let media = meta.strip_suffix(";base64")?;
    Some((media.to_string(), data.to_string()))
}

/// OpenAI chat-completion chunk with one delta.
pub fn openai_chunk(
    id: &str,
    model: &str,
    created: i64,
    delta: Value,
    finish: Option<&str>,
) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }],
    })
}

/// Final OpenAI usage chunk (`stream_options.include_usage`).
pub fn openai_usage_chunk(id: &str, model: &str, created: i64, usage: Value) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": usage,
    })
}

/// OpenAI usage object; `cached` and `cache_write` go into the standard and an extension field.
pub fn openai_usage(prompt: u64, completion: u64, cached: u64, cache_write: u64) -> Value {
    let mut usage = json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    });
    if cached > 0 {
        usage["prompt_tokens_details"] = json!({ "cached_tokens": cached });
    }
    if cache_write > 0 {
        usage["cache_creation_input_tokens"] = json!(cache_write);
    }
    usage
}

/// Usage numbers from an OpenAI-format body or chunk (including llama.cpp `timings`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UsageInfo {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub cache_write_tokens: Option<u64>,
    pub prefill_tps: Option<f64>,
    pub decode_tps: Option<f64>,
}

impl UsageInfo {
    /// Merges whatever usage/timing fields `value` carries.
    pub fn absorb(&mut self, value: &Value) {
        if let Some(usage) = value.get("usage").filter(|u| u.is_object()) {
            if let Some(v) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                self.prompt_tokens = Some(v);
            }
            if let Some(v) = usage.get("completion_tokens").and_then(Value::as_u64) {
                self.completion_tokens = Some(v);
            }
            if let Some(v) = usage
                .pointer("/prompt_tokens_details/cached_tokens")
                .and_then(Value::as_u64)
            {
                self.cached_tokens = Some(v);
            }
            if let Some(v) = usage
                .get("cache_creation_input_tokens")
                .and_then(Value::as_u64)
            {
                self.cache_write_tokens = Some(v);
            }
        }
        // llama.cpp server timings: cache_n = prompt tokens reused from the KV cache.
        if let Some(t) = value.get("timings").filter(|t| t.is_object()) {
            let cache_n = t.get("cache_n").and_then(Value::as_u64);
            let prompt_n = t.get("prompt_n").and_then(Value::as_u64);
            if let Some(c) = cache_n {
                self.cached_tokens = Some(c);
                if self.prompt_tokens.is_none() {
                    self.prompt_tokens = prompt_n.map(|p| p + c);
                }
            }
            if let Some(v) = t.get("prompt_per_second").and_then(Value::as_f64) {
                self.prefill_tps = Some(v);
            }
            if let Some(v) = t.get("predicted_per_second").and_then(Value::as_f64) {
                self.decode_tps = Some(v);
            }
            if self.completion_tokens.is_none() {
                self.completion_tokens = t.get("predicted_n").and_then(Value::as_u64);
            }
        }
    }
}

/// Error body in OpenAI format.
pub fn openai_error_body(message: &str, kind: &str, code: u16) -> Value {
    json!({ "error": { "message": message, "type": kind, "code": code } })
}

/// Best-effort error message from any protocol's error body.
pub fn error_message(body: &[u8]) -> String {
    let parsed: Option<Value> = serde_json::from_slice(body).ok();
    let from_json = parsed.as_ref().and_then(|v| {
        v.pointer("/error/message")
            .or_else(|| v.pointer("/0/error/message"))
            .or_else(|| v.get("message"))
            .or_else(|| v.get("error").filter(|e| e.is_string()))
            .and_then(Value::as_str)
            .map(str::to_string)
    });
    from_json.unwrap_or_else(|| {
        let text = String::from_utf8_lossy(body);
        text.chars().take(300).collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_parser_handles_split_chunks_and_named_events() {
        let mut p = SseParser::default();
        let mut events = p.feed(b"event: message_start\r\ndata: {\"a\":");
        assert!(events.is_empty());
        events.extend(p.feed(b"1}\r\n\r\ndata: [DONE]\n\n: comment\n"));
        events.extend(p.finish());
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].event.as_deref(), Some("message_start"));
        assert_eq!(events[0].parse_json().unwrap()["a"], 1);
        assert!(events[1].is_done());
        assert_eq!(
            String::from_utf8(SseEvent::named("ping", &json!({})).to_bytes()).unwrap(),
            "event: ping\ndata: {}\n\n"
        );
    }

    #[test]
    fn sse_parser_keeps_utf8_split_across_chunks() {
        let text = "Grüße 🚀";
        let frame = format!("data: {}\n\n", json!({ "content": text }));
        let bytes = frame.as_bytes();
        // Split inside the four-byte emoji.
        let cut = frame.find('🚀').unwrap() + 2;
        let mut p = SseParser::default();
        let mut events = p.feed(&bytes[..cut]);
        events.extend(p.feed(&bytes[cut..]));
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].parse_json().unwrap()["content"], text);
    }

    #[test]
    fn usage_reads_openai_and_llama_timings() {
        let mut u = UsageInfo::default();
        u.absorb(&json!({
            "usage": { "prompt_tokens": 120, "completion_tokens": 30 },
            "timings": { "cache_n": 100, "prompt_n": 20, "predicted_n": 30,
                         "prompt_per_second": 850.5, "predicted_per_second": 61.2 }
        }));
        assert_eq!(u.prompt_tokens, Some(120));
        assert_eq!(u.cached_tokens, Some(100));
        assert_eq!(u.prefill_tps, Some(850.5));
        assert_eq!(u.decode_tps, Some(61.2));
    }

    #[test]
    fn data_urls_and_error_messages() {
        assert_eq!(
            parse_data_url("data:image/png;base64,AAAA"),
            Some(("image/png".into(), "AAAA".into()))
        );
        assert_eq!(parse_data_url("https://x/y.png"), None);
        assert_eq!(
            error_message(br#"{"error":{"message":"bad key"}}"#),
            "bad key"
        );
        assert_eq!(
            error_message(br#"[{"error":{"message":"quota"}}]"#),
            "quota"
        );
    }
}
