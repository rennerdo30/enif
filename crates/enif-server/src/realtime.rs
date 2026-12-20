//! OpenAI Realtime API (`GET /v1/realtime?model=<speech model>`, WebSocket) for voice calls.
//!
//! Enif has no speech-to-speech model, so it builds the voice model from parts it serves:
//! server-side voice activity detection, a speech-to-text model for each turn (the session's
//! input transcription model), the `generate_chat_completion` tool that voice clients such as
//! Open WebUI provide to hand every question to their chat model, and the text-to-speech model
//! named in the URL to speak the answer. Transcription and speech run through the normal
//! upload forwarder, so routing presets, providers, the request log and statistics apply.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::Extension;
use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use enif_core::ModelEngine;
use enif_onnx::vad::SileroVad;
use enif_runtime::{discover_runtime_for, discover_silero_vad};
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{Mutex, Notify, mpsc};
use tokio::task::JoinHandle;
use uuid::Uuid;

use crate::audio::{self, Pcm};
use crate::forward::{self, Endpoint, MultipartPart, UploadBody, UploadCall};
use crate::gateway::{RequestClient, ServerState, truncate_preview};

/// Sample rate of Realtime audio in both directions.
const WIRE_RATE: u32 = 24_000;
/// Speech-to-text models expect 16 kHz.
const TRANSCRIPTION_RATE: u32 = 16_000;
/// The tool voice clients offer for handing a question to their chat model.
const CHAT_TOOL: &str = "generate_chat_completion";
const FRAME_MS: u32 = 20;
/// Frame duration of Silero VAD (512 samples at 16 kHz = 32 ms).
const SILERO_FRAME_MS: u32 = 32;
const MS_PER_SEC: u32 = 1_000;
/// Frames above the speech level before a turn starts (filters clicks).
const START_FRAMES: u32 = 3;
/// Consecutive Silero frames (64 ms) above threshold before a turn starts.
const SILERO_START_FRAMES: u32 = 2;
/// Default OpenAI Realtime `turn_detection.threshold` for Silero VAD.
const DEFAULT_VAD_THRESHOLD: f32 = 0.5;
/// Hysteresis margin below `threshold` that keeps an active turn open across mid-word dips.
const VAD_HYSTERESIS: f32 = 0.15;
const MIN_CONTINUE_THRESHOLD: f32 = 0.1;
/// Shortest voiced part of a turn worth transcribing; shorter turns are noise.
const MIN_VOICED_MS: u32 = 250;
/// Turns end at this length even without a pause.
const MAX_TURN_MS: u32 = 30_000;
const DEFAULT_SILENCE_MS: u32 = 500;
const DEFAULT_PREFIX_MS: u32 = 300;
/// Limits for the client's `silence_duration_ms` and `prefix_padding_ms`.
const MAX_SILENCE_MS: u32 = 10_000;
const MAX_PREFIX_MS: u32 = 2_000;
/// Speech must be this loud (RMS of full scale, about -40 dBFS) ...
const MIN_SPEECH_RMS: f32 = 0.01;
/// ... and this many times louder than the background noise.
const NOISE_RATIO: f32 = 3.0;
const INITIAL_NOISE_RMS: f32 = 0.003;
const NOISE_ADAPT: f32 = 0.05;
/// Audio per `response.output_audio.delta` event.
const DELTA_SAMPLES: usize = (WIRE_RATE / 2) as usize;
/// Pieces of an answer shorter than this are spoken together with the next one.
const MIN_SENTENCE_CHARS: usize = 24;
/// Longer pieces are split at commas so the first audio arrives quickly.
const MAX_SENTENCE_CHARS: usize = 280;
const REQUEST_PREVIEW_CHARS: usize = 240;
const MAX_INPUT_BYTES: usize = 1024 * 1024;
/// Maximum conversation items retained per Realtime session before evicting the oldest non-active entries.
const MAX_SESSION_ITEMS: usize = 256;

/// Paired atomic flag + async notifier so active TTS synthesis and chunk loops abort immediately
/// on barge-in (`VadEvent::Started`) or `response.cancel`.
#[derive(Clone)]
struct CancelSignal {
    flag: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl CancelSignal {
    fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
            notify: Arc::new(Notify::new()),
        }
    }

    fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }

    fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }

    async fn cancelled(&self) {
        let notified = self.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self.is_cancelled() {
            return;
        }
        notified.await;
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct RealtimeQuery {
    #[serde(default)]
    model: String,
}

/// `GET /v1/realtime`: upgrades to a Realtime voice session.
pub(crate) async fn handle_realtime(
    State(state): State<ServerState>,
    Extension(client): Extension<RequestClient>,
    Extension(key_policy): Extension<crate::gateway::KeyPolicy>,
    Query(query): Query<RealtimeQuery>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    // Browsers send cookies with cross-site WebSocket handshakes and do not apply CORS to them,
    // so a page from another site could ride a signed-in web UI session. Servers (Open WebUI)
    // send no Origin; a browser page must come from Enif's own address.
    if let Some(origin) = headers.get(header::ORIGIN).and_then(|o| o.to_str().ok())
        && !same_origin(
            origin,
            headers.get(header::HOST).and_then(|h| h.to_str().ok()),
        )
    {
        return (
            StatusCode::FORBIDDEN,
            "Realtime connections from other web pages are not allowed.",
        )
            .into_response();
    }
    if let Some(policy) = &key_policy.0 {
        if !policy.allows_model(&query.model) {
            return (
                StatusCode::FORBIDDEN,
                axum::Json(crate::translate::openai_error_body(
                    &format!(
                        "This API key is not allowed to use model '{}'",
                        query.model.trim()
                    ),
                    "permission_error",
                    StatusCode::FORBIDDEN.as_u16(),
                )),
            )
                .into_response();
        }
        if let Err(retry_after) = state.rate_limiter.check_and_record_request(
            policy.id,
            policy.rate_limit_rpm,
            policy.rate_limit_tpm,
        ) {
            let mut resp = (
                StatusCode::TOO_MANY_REQUESTS,
                axum::Json(crate::translate::openai_error_body(
                    "Rate limit exceeded; retry later",
                    "rate_limit_error",
                    StatusCode::TOO_MANY_REQUESTS.as_u16(),
                )),
            )
                .into_response();
            if let Ok(val) = axum::http::HeaderValue::from_str(&retry_after.to_string()) {
                resp.headers_mut().insert(header::RETRY_AFTER, val);
            }
            return resp;
        }
    }
    ws.max_message_size(MAX_INPUT_BYTES)
        .on_upgrade(move |socket| run(socket, state, client.0, query.model))
}

/// Whether a browser `Origin` names the host the request was sent to.
fn same_origin(origin: &str, host: Option<&str>) -> bool {
    let authority = origin
        .split_once("://")
        .map_or(origin, |(_, rest)| rest)
        .trim_end_matches('/');
    host.is_some_and(|h| h.eq_ignore_ascii_case(authority))
}

/// Voice activity detection on 16-bit PCM: neural Silero VAD when available, or an adaptive
/// RMS energy gate fallback.
struct Vad {
    rate: u32,
    threshold: f32,
    silence_ms: u32,
    prefix_ms: u32,
    silero: Option<SileroVad>,
    last_prob: f32,
    partial: Vec<i16>,
    noise: f32,
    above: u32,
    voiced_frames: u32,
    silent_frames: u32,
    speaking: bool,
    prefix: VecDeque<i16>,
    turn: Vec<i16>,
    /// Level of each frame of the current turn (RMS mode only).
    loudness: Vec<f32>,
    /// Samples received so far, for the audio clock of the events.
    clock: u64,
    turn_start: u64,
}

#[derive(Debug, PartialEq)]
enum VadEvent {
    Started {
        start_ms: u64,
    },
    Stopped {
        end_ms: u64,
        audio: Vec<i16>,
        voiced_ms: u32,
    },
}

impl Vad {
    fn new(rate: u32) -> Self {
        Self {
            rate,
            threshold: DEFAULT_VAD_THRESHOLD,
            silence_ms: DEFAULT_SILENCE_MS,
            prefix_ms: DEFAULT_PREFIX_MS,
            silero: None,
            last_prob: 0.0,
            partial: Vec::new(),
            noise: INITIAL_NOISE_RMS,
            above: 0,
            voiced_frames: 0,
            silent_frames: 0,
            speaking: false,
            prefix: VecDeque::new(),
            turn: Vec::new(),
            loudness: Vec::new(),
            clock: 0,
            turn_start: 0,
        }
    }

    fn with_silero(rate: u32, vad: SileroVad) -> Self {
        Self {
            silero: Some(vad),
            ..Self::new(rate)
        }
    }

    fn frame_ms(&self) -> u32 {
        if self.silero.is_some() {
            SILERO_FRAME_MS
        } else {
            FRAME_MS
        }
    }

    fn start_frames(&self) -> u32 {
        if self.silero.is_some() {
            SILERO_START_FRAMES
        } else {
            START_FRAMES
        }
    }

    fn frame_len(&self) -> usize {
        (self.rate * self.frame_ms() / MS_PER_SEC) as usize
    }

    fn continue_threshold(&self) -> f32 {
        (self.threshold - VAD_HYSTERESIS)
            .max(MIN_CONTINUE_THRESHOLD)
            .min(self.threshold)
    }

    fn ms(&self, samples: u64) -> u64 {
        samples * u64::from(MS_PER_SEC) / u64::from(self.rate)
    }

    fn samples(&self, ms: u32) -> u64 {
        u64::from(self.rate) * u64::from(ms) / u64::from(MS_PER_SEC)
    }

    /// Sets the pause that ends a turn, the audio kept before it, and the speech threshold,
    /// within sane limits.
    fn configure(
        &mut self,
        silence_ms: Option<u64>,
        prefix_ms: Option<u64>,
        threshold: Option<f32>,
    ) {
        let clamp = |v: u64, max: u32| u32::try_from(v).unwrap_or(max).min(max);
        let min_silence = self.frame_ms();
        if let Some(ms) = silence_ms {
            self.silence_ms = clamp(ms, MAX_SILENCE_MS).max(min_silence);
        }
        if let Some(ms) = prefix_ms {
            self.prefix_ms = clamp(ms, MAX_PREFIX_MS);
        }
        if let Some(t) = threshold
            && t.is_finite()
        {
            self.threshold = t.clamp(0.0, 1.0);
        }
    }

    fn push(&mut self, samples: &[i16]) -> Vec<VadEvent> {
        self.partial.extend_from_slice(samples);
        let frame_len = self.frame_len();
        let mut events = Vec::new();
        while self.partial.len() >= frame_len {
            let frame: Vec<i16> = self.partial.drain(..frame_len).collect();
            if let Some(e) = self.frame(&frame) {
                events.push(e);
            }
        }
        events
    }

    fn rms_threshold(&self) -> f32 {
        // At default threshold 0.5, scale is 1.0 (preserving MIN_SPEECH_RMS and noise * NOISE_RATIO).
        // Lower thresholds increase sensitivity (down to 0.25x); higher thresholds require louder speech (up to 4.0x).
        let scale = 4.0_f32.powf((self.threshold - DEFAULT_VAD_THRESHOLD) * 2.0);
        (MIN_SPEECH_RMS * scale).max(self.noise * NOISE_RATIO * scale)
    }

    fn frame(&mut self, frame: &[i16]) -> Option<VadEvent> {
        let silero_prob = if let Some(silero) = self.silero.as_mut() {
            match silero.push_pcm16(frame, self.rate) {
                Ok(probs) if !probs.is_empty() => {
                    let p = probs.into_iter().fold(0.0f32, f32::max);
                    self.last_prob = p;
                    Some(p)
                }
                Ok(_) => Some(self.last_prob),
                Err(err) => {
                    tracing::warn!(
                        "silero vad inference failed ({err}); disabling Silero and falling back to RMS energy gate"
                    );
                    self.silero = None;
                    None
                }
            }
        } else {
            None
        };
        if let Some(prob) = silero_prob {
            return self.step_prob(frame, prob);
        }

        let rms = (frame
            .iter()
            .map(|&s| (f32::from(s) / 32_768.0).powi(2))
            .sum::<f32>()
            / frame.len() as f32)
            .sqrt();
        let loud = rms > self.rms_threshold();
        self.step(frame, loud, Some(rms))
    }

    /// Advances the VAD state machine using a Silero speech probability (`0.0..=1.0`) with
    /// start/continue hysteresis.
    fn step_prob(&mut self, frame: &[i16], prob: f32) -> Option<VadEvent> {
        let active_threshold = if self.speaking {
            self.continue_threshold()
        } else {
            self.threshold
        };
        self.step(frame, prob >= active_threshold, None)
    }

    fn step(&mut self, frame: &[i16], speech: bool, rms: Option<f32>) -> Option<VadEvent> {
        let frame_ms = self.frame_ms();
        let start_frames = self.start_frames();
        let frame_start = self.clock;
        self.clock += frame.len() as u64;
        if !self.speaking {
            if !speech && let Some(rms) = rms {
                self.noise += (rms - self.noise) * NOISE_ADAPT;
            }
            self.above = if speech { self.above + 1 } else { 0 };
            self.prefix.extend(frame.iter().copied());
            let keep = self.samples(self.prefix_ms + start_frames * frame_ms) as usize;
            while self.prefix.len() > keep {
                self.prefix.pop_front();
            }
            if self.above >= start_frames {
                self.speaking = true;
                self.voiced_frames = self.above;
                self.silent_frames = 0;
                self.loudness.clear();
                self.turn = self.prefix.drain(..).collect();
                let speech_start =
                    frame_start + frame.len() as u64 - u64::from(self.above) * frame.len() as u64;
                self.turn_start = speech_start.saturating_sub(self.samples(self.prefix_ms));
                return Some(VadEvent::Started {
                    start_ms: self.ms(self.turn_start),
                });
            }
            return None;
        }
        self.turn.extend_from_slice(frame);
        if let Some(rms) = rms {
            self.loudness.push(rms);
        }
        if speech {
            self.voiced_frames += 1;
            self.silent_frames = 0;
        } else {
            self.silent_frames += 1;
        }
        let long = self.ms(self.turn.len() as u64) >= u64::from(MAX_TURN_MS);
        if self.silent_frames * frame_ms >= self.silence_ms || long {
            self.speaking = false;
            self.above = 0;
            self.last_prob = 0.0;
            if let Some(silero) = self.silero.as_mut() {
                silero.reset();
            }
            let mut voiced_ms = self.voiced_frames * frame_ms;
            if rms.is_some() && long && self.silent_frames == 0 {
                // No pause in the longest turn (RMS mode): a louder background (a fan, a radio),
                // not a speaker. Its median level becomes the new noise floor and nothing is sent.
                self.loudness.sort_by(f32::total_cmp);
                if let Some(&median) = self.loudness.get(self.loudness.len() / 2) {
                    self.noise = median;
                }
                voiced_ms = 0;
            }
            return Some(VadEvent::Stopped {
                end_ms: self.ms(self.clock),
                audio: std::mem::take(&mut self.turn),
                voiced_ms,
            });
        }
        None
    }

    /// Audio for a manual commit (turn detection off), kept to the longest turn.
    fn append_manual(&mut self, samples: &[i16]) {
        let room = (self.samples(MAX_TURN_MS) as usize).saturating_sub(self.turn.len());
        self.turn
            .extend_from_slice(&samples[..samples.len().min(room)]);
    }

    /// Audio of the current turn (or the recent prefix), for a manual commit.
    fn take(&mut self) -> Vec<i16> {
        self.speaking = false;
        self.above = 0;
        self.last_prob = 0.0;
        self.partial.clear();
        if let Some(silero) = self.silero.as_mut() {
            silero.reset();
        }
        if self.turn.is_empty() {
            self.prefix.drain(..).collect()
        } else {
            std::mem::take(&mut self.turn)
        }
    }

    fn clear(&mut self) {
        self.take();
    }
}

/// Removes Markdown that would be read aloud and makes code, links and lists speakable.
fn speakable(markdown: &str) -> String {
    let mut out = String::new();
    let mut in_code = false;
    for line in markdown.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_code = !in_code;
            continue;
        }
        if in_code || trimmed.starts_with('|') && trimmed.chars().all(|c| "|-: ".contains(c)) {
            continue;
        }
        let mut text = trimmed
            .trim_start_matches('#')
            .trim_start_matches(['-', '*', '+', '>'])
            .trim()
            .replace('|', ", ");
        // Links and images: keep the visible text.
        while let (Some(open), Some(mid)) = (text.find('['), text.find("](")) {
            let Some(close) = text[mid..].find(')').map(|c| mid + c) else {
                break;
            };
            if open > mid {
                break;
            }
            let label = text[open + 1..mid].to_string();
            let start = if open > 0 && text.as_bytes()[open - 1] == b'!' {
                open - 1
            } else {
                open
            };
            text.replace_range(start..=close, &label);
        }
        let text: String = text.chars().filter(|c| !"*`~#".contains(*c)).collect();
        if !text.is_empty() {
            if !out.is_empty() {
                out.push(if out.ends_with(['.', '!', '?', '。', '！', '？', ':']) {
                    ' '
                } else {
                    '\n'
                });
            }
            out.push_str(&text);
        }
    }
    out
}

/// Splits text into short pieces at sentence ends (and at commas in long sentences), so speech
/// can start after the first piece.
fn sentences(text: &str) -> Vec<String> {
    let mut pieces: Vec<String> = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        current.push(c);
        let next_space = chars.get(i + 1).is_none_or(|n| n.is_whitespace());
        let end = matches!(c, '。' | '！' | '？' | '\n')
            || (matches!(c, '.' | '!' | '?' | ';') && next_space)
            || (matches!(c, ',' | '、' | '，')
                && current.chars().count() >= MAX_SENTENCE_CHARS / 2);
        if end || current.chars().count() >= MAX_SENTENCE_CHARS {
            let piece = current.trim().to_string();
            if !piece.is_empty() {
                pieces.push(piece);
            }
            current.clear();
        }
    }
    if !current.trim().is_empty() {
        pieces.push(current.trim().to_string());
    }
    let mut merged: Vec<String> = Vec::new();
    for piece in pieces {
        match merged.last_mut() {
            Some(last) if last.chars().count() < MIN_SENTENCE_CHARS => join(last, &piece),
            _ => merged.push(piece),
        }
    }
    // A short last piece ("Yes.") is spoken with the one before it.
    if merged.len() > 1
        && merged
            .last()
            .is_some_and(|l| l.chars().count() < MIN_SENTENCE_CHARS)
        && let Some(last) = merged.pop()
        && let Some(previous) = merged.last_mut()
    {
        join(previous, &last);
    }
    merged
}

/// Appends `next` to `text`, with a space except after Chinese or Japanese punctuation.
fn join(text: &mut String, next: &str) {
    if !text.ends_with(['。', '！', '？', '、', '，']) {
        text.push(' ');
    }
    text.push_str(next);
}

enum Item {
    /// A user turn and its transcript once known.
    User(Option<String>),
    /// The result of a tool call, by call id.
    ToolResult {
        call_id: String,
        output: String,
    },
    Other,
}

struct Session {
    speech_model: String,
    transcription_model: String,
    language: Option<String>,
    voice: Option<String>,
    turn_detection: bool,
    interrupt_response: bool,
    create_response: bool,
    tools: Vec<Value>,
    tool_choice: Value,
    instructions: String,
    vad: Vad,
    items: HashMap<String, Item>,
    item_order: VecDeque<String>,
    /// The newest conversation item, for `previous_item_id`.
    last_item: Option<String>,
    /// The user turn the voice detection is in, from `speech_started` to its commit.
    turn_item: Option<String>,
    /// Cancel signals of the responses that are queued or being generated.
    responses: HashMap<String, CancelSignal>,
    /// The newest response task; each one waits for the one before it.
    response_task: Option<JoinHandle<()>>,
}

impl Session {
    async fn new(speech_model: String, state: &ServerState) -> Self {
        let vad = init_session_vad(state).await;
        Self {
            speech_model,
            transcription_model: String::new(),
            language: None,
            voice: None,
            turn_detection: true,
            interrupt_response: true,
            create_response: false,
            tools: Vec::new(),
            tool_choice: json!("auto"),
            instructions: String::new(),
            vad,
            items: HashMap::new(),
            item_order: VecDeque::new(),
            last_item: None,
            turn_item: None,
            responses: HashMap::new(),
            response_task: None,
        }
    }

    fn insert_item(&mut self, id: String, item: Item) {
        if !self.items.contains_key(&id) {
            self.item_order.push_back(id.clone());
        }
        self.items.insert(id, item);
        self.evict_items();
    }

    fn evict_items(&mut self) {
        let mut attempts = self.item_order.len();
        while self.items.len() > MAX_SESSION_ITEMS && attempts > 0 {
            attempts -= 1;
            let Some(oldest) = self.item_order.pop_front() else {
                break;
            };
            if !self.items.contains_key(&oldest) {
                continue;
            }
            if self.turn_item.as_deref() == Some(oldest.as_str())
                || self.last_item.as_deref() == Some(oldest.as_str())
            {
                self.item_order.push_back(oldest);
                continue;
            }
            self.items.remove(&oldest);
        }
    }

    fn remove_item(&mut self, id: &str) {
        self.items.remove(id);
        self.item_order.retain(|existing| existing != id);
    }

    fn cancel_all_responses(&self) {
        for cancel in self.responses.values() {
            cancel.cancel();
        }
    }

    fn has_chat_tool(&self) -> bool {
        self.tool_choice != json!("none")
            && self
                .tools
                .iter()
                .any(|t| t["name"].as_str() == Some(CHAT_TOOL))
    }

    fn describe(&self, id: &str) -> Value {
        json!({
            "type": "realtime",
            "object": "realtime.session",
            "id": id,
            "model": self.speech_model,
            "output_modalities": ["audio"],
            "instructions": self.instructions,
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": WIRE_RATE},
                    "transcription": {"model": self.transcription_model, "language": self.language},
                    "turn_detection": if self.turn_detection {
                        json!({
                            "type": "server_vad",
                            "threshold": self.vad.threshold,
                            "silence_duration_ms": self.vad.silence_ms,
                            "prefix_padding_ms": self.vad.prefix_ms,
                            "create_response": self.create_response,
                            "interrupt_response": self.interrupt_response,
                        })
                    } else {
                        Value::Null
                    },
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": WIRE_RATE},
                    "voice": self.voice,
                },
            },
            "tools": self.tools,
            "tool_choice": self.tool_choice,
        })
    }

    /// Applies a `session.update`.
    fn update(&mut self, s: &Value) {
        if let Some(i) = s["instructions"].as_str() {
            self.instructions = i.to_string();
        }
        let input = &s["audio"]["input"];
        if let Some(m) = input["transcription"]["model"].as_str() {
            self.transcription_model = m.to_string();
        }
        if let Some(l) = input["transcription"]["language"].as_str() {
            self.language = Some(l.to_string()).filter(|l| !l.is_empty());
        }
        if let Some(td) = input.get("turn_detection") {
            self.turn_detection = !td.is_null();
            if self.turn_detection {
                self.interrupt_response = td
                    .get("interrupt_response")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                if let Some(cr) = td.get("create_response").and_then(Value::as_bool) {
                    self.create_response = cr;
                }
            } else {
                self.interrupt_response = false;
                self.create_response = false;
            }
            self.vad.configure(
                td["silence_duration_ms"].as_u64(),
                td["prefix_padding_ms"].as_u64(),
                td["threshold"].as_f64().map(|t| t as f32),
            );
        }
        if let Some(v) = s["audio"]["output"]["voice"].as_str() {
            self.voice = Some(v.to_string()).filter(|v| !v.is_empty());
        }
        if let Some(t) = s["tools"].as_array() {
            self.tools = t.clone();
        }
        if !s["tool_choice"].is_null() {
            self.tool_choice = s["tool_choice"].clone();
        }
    }
}

/// Initializes neural Silero VAD when both the ONNX Runtime library and managed Silero model are
/// present; otherwise falls back cleanly to the adaptive RMS energy gate.
async fn init_session_vad(state: &ServerState) -> Vad {
    let (ort_lib, model_path) = {
        let cfg = state.config.read().await;
        let hw = state.hardware.read().await;
        let ort = discover_runtime_for(ModelEngine::Onnx, &cfg, &hw).and_then(|rt| rt.library_path);
        let vad = discover_silero_vad(&cfg.runtime_dir);
        (ort, vad)
    };
    let (Some(ort_lib), Some(model_path)) = (ort_lib, model_path) else {
        tracing::debug!("realtime: Silero VAD not installed; using RMS energy gate");
        return Vad::new(WIRE_RATE);
    };
    match tokio::task::spawn_blocking(move || SileroVad::load(&ort_lib, &model_path)).await {
        Ok(Ok(silero)) => {
            tracing::info!("realtime: using Silero neural VAD");
            Vad::with_silero(WIRE_RATE, silero)
        }
        Ok(Err(err)) => {
            tracing::warn!(
                "realtime: failed to load Silero VAD ({err}); falling back to RMS energy gate"
            );
            Vad::new(WIRE_RATE)
        }
        Err(err) => {
            tracing::warn!(
                "realtime: Silero VAD loader task failed ({err}); falling back to RMS energy gate"
            );
            Vad::new(WIRE_RATE)
        }
    }
}

type Shared = Arc<Mutex<Session>>;
type Out = mpsc::UnboundedSender<Value>;

fn new_id(prefix: &str) -> String {
    format!("{prefix}_{}", Uuid::new_v4().simple())
}

fn emit(out: &Out, mut event: Value) {
    if let Some(obj) = event.as_object_mut() {
        obj.insert("event_id".into(), Value::String(new_id("event")));
    }
    let _ = out.send(event);
}

fn error_event(out: &Out, code: &str, message: &str) {
    emit(
        out,
        json!({"type": "error", "error": {"type": "invalid_request_error", "code": code, "message": message}}),
    );
}

async fn run(socket: WebSocket, state: ServerState, client: Option<String>, model: String) {
    let (mut sink, mut stream) = socket.split();
    let (out, mut rx) = mpsc::unbounded_channel::<Value>();
    let writer = tokio::spawn(async move {
        while let Some(event) = rx.recv().await {
            if sink
                .send(Message::Text(event.to_string().into()))
                .await
                .is_err()
            {
                break;
            }
        }
    });
    let session_id = new_id("sess");
    let session: Shared = Arc::new(Mutex::new(Session::new(model, &state).await));
    tracing::info!(
        client = client.as_deref().unwrap_or("-"),
        "realtime voice session opened"
    );
    emit(
        &out,
        json!({"type": "session.created", "session": session.lock().await.describe(&session_id)}),
    );
    while let Some(Ok(message)) = stream.next().await {
        let text = match message {
            Message::Text(t) => t.to_string(),
            Message::Binary(b) => String::from_utf8_lossy(&b).into_owned(),
            Message::Close(_) => break,
            _ => continue,
        };
        let Ok(event) = serde_json::from_str::<Value>(&text) else {
            error_event(&out, "invalid_json", "Events must be JSON objects.");
            continue;
        };
        handle(&state, &client, &session, &session_id, &out, event).await;
    }
    // Hung up: stop every queued or running response, not only the newest.
    let mut s = session.lock().await;
    s.cancel_all_responses();
    if let Some(task) = s.response_task.take() {
        task.abort();
    }
    drop(s);
    drop(out);
    let _ = writer.await;
    tracing::info!("realtime voice session closed");
}

async fn handle(
    state: &ServerState,
    client: &Option<String>,
    session: &Shared,
    session_id: &str,
    out: &Out,
    event: Value,
) {
    let kind = event["type"].as_str().unwrap_or_default();
    match kind {
        "session.update" => {
            let mut s = session.lock().await;
            s.update(&event["session"]);
            emit(
                out,
                json!({"type": "session.updated", "session": s.describe(session_id)}),
            );
        }
        "input_audio_buffer.append" => {
            let Some(pcm) = event["audio"]
                .as_str()
                .and_then(|a| B64.decode(a).ok())
                .filter(|b| b.len() % 2 == 0)
            else {
                error_event(out, "invalid_audio", "Audio must be base64 PCM16.");
                return;
            };
            let samples: Vec<i16> = pcm
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_le_bytes(*b))
                .collect();
            let mut s = session.lock().await;
            if !s.turn_detection {
                s.vad.append_manual(&samples);
                return;
            }
            let events = if s.vad.silero.is_some() && samples.len() > 2048 {
                tokio::task::block_in_place(|| s.vad.push(&samples))
            } else {
                s.vad.push(&samples)
            };
            for e in events {
                match e {
                    VadEvent::Started { start_ms } => {
                        if s.interrupt_response {
                            s.cancel_all_responses();
                        }
                        let item_id = new_id("item");
                        s.turn_item = Some(item_id.clone());
                        s.insert_item(item_id.clone(), Item::User(None));
                        emit(
                            out,
                            json!({"type": "input_audio_buffer.speech_started", "audio_start_ms": start_ms, "item_id": item_id}),
                        );
                    }
                    VadEvent::Stopped {
                        end_ms,
                        audio,
                        voiced_ms,
                    } => {
                        let item_id = s.turn_item.take().unwrap_or_else(|| new_id("item"));
                        s.last_item = Some(item_id.clone());
                        emit(
                            out,
                            json!({"type": "input_audio_buffer.speech_stopped", "audio_end_ms": end_ms, "item_id": item_id}),
                        );
                        let noise = voiced_ms < MIN_VOICED_MS;
                        commit(state, client, session, &s, out, &item_id, audio, noise);
                    }
                }
            }
        }
        "input_audio_buffer.commit" => {
            let mut s = session.lock().await;
            let audio = s.vad.take();
            if audio.is_empty() {
                error_event(
                    out,
                    "input_audio_buffer_commit_empty",
                    "The audio buffer is empty.",
                );
                return;
            }
            // A turn the voice detection already announced keeps its id.
            let item_id = s.turn_item.take().unwrap_or_else(|| new_id("item"));
            s.last_item = Some(item_id.clone());
            s.insert_item(item_id.clone(), Item::User(None));
            commit(state, client, session, &s, out, &item_id, audio, false);
        }
        "input_audio_buffer.clear" => {
            let mut s = session.lock().await;
            s.vad.clear();
            s.turn_item = None;
            emit(out, json!({"type": "input_audio_buffer.cleared"}));
        }
        "conversation.item.create" => {
            let mut item = event["item"].clone();
            let id = item["id"]
                .as_str()
                .map_or_else(|| new_id("item"), ToOwned::to_owned);
            item["id"] = json!(id);
            item["status"] = json!("completed");
            let stored = match item["type"].as_str() {
                Some("function_call_output") => Item::ToolResult {
                    call_id: item["call_id"].as_str().unwrap_or_default().to_string(),
                    output: item["output"].as_str().unwrap_or_default().to_string(),
                },
                _ => Item::Other,
            };
            let mut s = session.lock().await;
            let previous = s.last_item.clone();
            s.last_item = Some(id.clone());
            s.insert_item(id, stored);
            emit(
                out,
                json!({"type": "conversation.item.added", "previous_item_id": previous, "item": item}),
            );
            emit(
                out,
                json!({"type": "conversation.item.done", "previous_item_id": previous, "item": item}),
            );
        }
        "conversation.item.delete" => {
            let id = event["item_id"].as_str().unwrap_or_default().to_string();
            session.lock().await.remove_item(&id);
            emit(
                out,
                json!({"type": "conversation.item.deleted", "item_id": id}),
            );
        }
        "conversation.item.truncate" => emit(
            out,
            json!({"type": "conversation.item.truncated", "item_id": event["item_id"],
                   "content_index": event["content_index"], "audio_end_ms": event["audio_end_ms"]}),
        ),
        "response.create" => {
            let mut s = session.lock().await;
            let previous = s.response_task.take();
            let cancel = CancelSignal::new();
            let response_id = new_id("resp");
            s.responses.insert(response_id.clone(), cancel.clone());
            let plan = plan_response(&s, &event["response"]);
            let ctx = SpeakContext {
                state: state.clone(),
                client: client.clone(),
                model: s.speech_model.clone(),
                voice: s.voice.clone(),
            };
            let session = Arc::clone(session);
            let out = out.clone();
            let metadata = event["response"]["metadata"].clone();
            s.response_task = Some(tokio::spawn(async move {
                // One response at a time, in the order they were asked for.
                if let Some(p) = previous {
                    let _ = p.await;
                }
                respond(&ctx, &out, &response_id, metadata, plan, &cancel).await;
                session.lock().await.responses.remove(&response_id);
            }));
        }
        "response.cancel" => {
            let s = session.lock().await;
            // A named response, or without a name every response that has not finished.
            let targets: Vec<&CancelSignal> = match event["response_id"].as_str() {
                Some(id) => s.responses.get(id).into_iter().collect(),
                None => s.responses.values().collect(),
            };
            if targets.is_empty() {
                error_event(
                    out,
                    "response_cancel_not_active",
                    "There is no active response to cancel.",
                );
            }
            for cancel in targets {
                cancel.cancel();
            }
        }
        _ => error_event(
            out,
            "unsupported_event",
            &format!("Event '{kind}' is not supported by Enif."),
        ),
    }
}

/// Emits `committed` for a finished user turn and transcribes it in the background.
#[allow(clippy::too_many_arguments)]
fn commit(
    state: &ServerState,
    client: &Option<String>,
    session: &Shared,
    s: &Session,
    out: &Out,
    item_id: &str,
    audio: Vec<i16>,
    noise: bool,
) {
    emit(
        out,
        json!({"type": "input_audio_buffer.committed", "item_id": item_id, "previous_item_id": Value::Null}),
    );
    emit(
        out,
        json!({"type": "conversation.item.added", "item": {"id": item_id, "type": "message", "role": "user", "status": "completed",
               "content": [{"type": "input_audio", "transcript": Value::Null}]}}),
    );
    if noise {
        // Too little speech to be a request: an empty transcript resumes the call.
        emit(
            out,
            json!({"type": "conversation.item.input_audio_transcription.completed", "item_id": item_id, "content_index": 0, "transcript": ""}),
        );
        return;
    }
    let (state, client, out, item_id) = (
        state.clone(),
        client.clone(),
        out.clone(),
        item_id.to_string(),
    );
    let (model, language) = (s.transcription_model.clone(), s.language.clone());
    let pcm = Pcm {
        rate: s.vad.rate,
        samples: audio,
    };
    let session = Arc::clone(session);
    tokio::spawn(async move {
        match transcribe(&state, &client, &model, language.as_deref(), &pcm).await {
            Ok(transcript) => {
                // Stored before the client hears of it, so its `response.create` finds the words.
                session
                    .lock()
                    .await
                    .insert_item(item_id.clone(), Item::User(Some(transcript.clone())));
                emit(
                    &out,
                    json!({"type": "conversation.item.input_audio_transcription.completed", "item_id": item_id, "content_index": 0, "transcript": transcript}),
                );
            }
            Err(message) => {
                tracing::warn!("realtime transcription failed: {message}");
                emit(
                    &out,
                    json!({"type": "conversation.item.input_audio_transcription.failed", "item_id": item_id, "content_index": 0,
                           "error": {"type": "transcription_error", "message": message}}),
                );
            }
        }
    });
}

async fn transcribe(
    state: &ServerState,
    client: &Option<String>,
    model: &str,
    language: Option<&str>,
    pcm: &Pcm,
) -> Result<String, String> {
    // Resampling a long turn is real CPU work; keep it off the async workers.
    let pcm = pcm.clone();
    let wav = tokio::task::spawn_blocking(move || {
        audio::write_wav(&audio::resample(&pcm, TRANSCRIPTION_RATE))
    })
    .await
    .map_err(|e| e.to_string())?;
    let mut parts = vec![
        MultipartPart {
            name: "model".into(),
            file_name: None,
            content_type: None,
            bytes: Bytes::from(model.to_string()),
        },
        MultipartPart {
            name: "response_format".into(),
            file_name: None,
            content_type: None,
            bytes: Bytes::from_static(b"json"),
        },
        MultipartPart {
            name: "file".into(),
            file_name: Some("speech.wav".into()),
            content_type: Some("audio/wav".into()),
            bytes: Bytes::from(wav),
        },
    ];
    if let Some(lang) = language {
        parts.push(MultipartPart {
            name: "language".into(),
            file_name: None,
            content_type: None,
            bytes: Bytes::from(lang.to_string()),
        });
    }
    let response = forward::run_upload(
        state,
        UploadCall {
            path: "/v1/audio/transcriptions",
            endpoint: Endpoint::AudioTranscriptions,
            model: model.to_string(),
            preview: "voice call audio".into(),
            body: UploadBody::Multipart(parts),
            client: client.clone(),
        },
    )
    .await;
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), MAX_INPUT_BYTES)
        .await
        .map_err(|e| e.to_string())?;
    let value: Value = serde_json::from_slice(&body)
        .map_err(|_| String::from_utf8_lossy(&body).trim().to_string())?;
    if !status.is_success() {
        return Err(value["error"]["message"]
            .as_str()
            .unwrap_or("transcription failed")
            .to_string());
    }
    Ok(value["text"]
        .as_str()
        .unwrap_or_default()
        .trim()
        .to_string())
}

#[derive(Debug, PartialEq)]
enum Plan {
    /// Hand the user's words to the client's chat model.
    Delegate(String),
    /// Speak this answer.
    Speak(String),
    /// Nothing to say (status updates, gestures, failed tool calls).
    Nothing,
}

fn plan_response(s: &Session, response: &Value) -> Plan {
    let metadata = &response["metadata"];
    let chat_tool = s.has_chat_tool()
        && response["tools"]
            .as_array()
            .is_none_or(|t| t.iter().any(|t| t["name"].as_str() == Some(CHAT_TOOL)))
        && response["tool_choice"] != json!("none");
    if let Some(call_id) = metadata["call_id"].as_str() {
        let output = s.items.values().find_map(|i| match i {
            Item::ToolResult { call_id: c, output } if c == call_id => Some(output.clone()),
            _ => None,
        });
        let answer = output.map(|o| {
            serde_json::from_str::<Value>(&o)
                .ok()
                .filter(|v| v["status"] == "completed")
                .and_then(|v| v["answer"].as_str().map(ToOwned::to_owned))
                .unwrap_or_default()
        });
        return match answer {
            Some(a) if !a.trim().is_empty() => Plan::Speak(a),
            _ => Plan::Nothing,
        };
    }
    let transcript = metadata["input_item_id"]
        .as_str()
        .and_then(|id| match s.items.get(id) {
            Some(Item::User(t)) => t.clone(),
            _ => None,
        });
    match transcript {
        Some(t) if chat_tool && !t.is_empty() => Plan::Delegate(t),
        _ => Plan::Nothing,
    }
}

struct SpeakContext {
    state: ServerState,
    client: Option<String>,
    model: String,
    voice: Option<String>,
}

async fn respond(
    ctx: &SpeakContext,
    out: &Out,
    response_id: &str,
    metadata: Value,
    plan: Plan,
    cancel: &CancelSignal,
) {
    let response = |status: &str, output: Value| {
        json!({"object": "realtime.response", "id": response_id, "status": status, "output": output,
               "output_modalities": ["audio"], "metadata": metadata})
    };
    emit(
        out,
        json!({"type": "response.created", "response": response("in_progress", json!([]))}),
    );
    match plan {
        Plan::Nothing => emit(
            out,
            json!({"type": "response.done", "response": response("completed", json!([]))}),
        ),
        Plan::Delegate(_) if cancel.is_cancelled() => emit(
            out,
            json!({"type": "response.done", "response": response("cancelled", json!([]))}),
        ),
        Plan::Delegate(request) => {
            let item_id = new_id("item");
            let call_id = new_id("call");
            let arguments = json!({"request": request}).to_string();
            let item = |status: &str, args: &str| {
                json!({"id": item_id, "object": "realtime.item", "type": "function_call", "status": status,
                       "name": CHAT_TOOL, "call_id": call_id, "arguments": args})
            };
            emit(
                out,
                json!({"type": "response.output_item.added", "response_id": response_id, "output_index": 0, "item": item("in_progress", "")}),
            );
            emit(
                out,
                json!({"type": "response.function_call_arguments.done", "response_id": response_id, "item_id": item_id,
                       "output_index": 0, "call_id": call_id, "name": CHAT_TOOL, "arguments": arguments}),
            );
            let done = item("completed", &arguments);
            emit(
                out,
                json!({"type": "response.output_item.done", "response_id": response_id, "output_index": 0, "item": done}),
            );
            emit(
                out,
                json!({"type": "response.done", "response": response("completed", json!([done]))}),
            );
        }
        Plan::Speak(answer) => {
            let status = speak(ctx, out, response_id, &answer, cancel).await;
            emit(
                out,
                json!({"type": "response.done", "response": response(status.0, json!([status.1]))}),
            );
        }
    }
}

/// Speaks `answer` piece by piece; returns the response status and the finished item.
async fn speak(
    ctx: &SpeakContext,
    out: &Out,
    response_id: &str,
    answer: &str,
    cancel: &CancelSignal,
) -> (&'static str, Value) {
    let item_id = new_id("item");
    let at = |extra: Value| {
        let mut e = json!({"response_id": response_id, "item_id": item_id, "output_index": 0, "content_index": 0});
        if let (Some(e), Some(x)) = (e.as_object_mut(), extra.as_object()) {
            e.extend(x.clone());
        }
        e
    };
    emit(
        out,
        json!({"type": "response.output_item.added", "response_id": response_id, "output_index": 0,
               "item": {"id": item_id, "object": "realtime.item", "type": "message", "role": "assistant", "status": "in_progress", "content": []}}),
    );
    let mut e = at(json!({"part": {"type": "output_audio", "transcript": ""}}));
    e["type"] = json!("response.content_part.added");
    emit(out, e);
    let mut spoken = String::new();
    let mut status = "completed";
    for piece in sentences(&speakable(answer)) {
        if cancel.is_cancelled() {
            status = "cancelled";
            break;
        }
        let pcm = tokio::select! {
            biased;
            () = cancel.cancelled() => {
                status = "cancelled";
                break;
            }
            res = synthesize(ctx, &piece) => match res {
                Ok(pcm) => pcm,
                Err(message) => {
                    tracing::warn!("realtime speech failed: {message}");
                    status = "failed";
                    break;
                }
            }
        };
        if cancel.is_cancelled() {
            status = "cancelled";
            break;
        }
        if !spoken.is_empty() {
            spoken.push(' ');
        }
        spoken.push_str(&piece);
        let mut e = at(
            json!({"delta": if spoken.len() == piece.len() { piece.clone() } else { format!(" {piece}") }}),
        );
        e["type"] = json!("response.output_audio_transcript.delta");
        emit(out, e);
        let mut cancelled = false;
        for chunk in pcm.samples.chunks(DELTA_SAMPLES) {
            if cancel.is_cancelled() {
                status = "cancelled";
                cancelled = true;
                break;
            }
            let bytes: Vec<u8> = chunk.iter().flat_map(|s| s.to_le_bytes()).collect();
            let mut e = at(json!({"delta": B64.encode(bytes)}));
            e["type"] = json!("response.output_audio.delta");
            emit(out, e);
        }
        if cancelled {
            break;
        }
    }
    let mut e = at(json!({}));
    e["type"] = json!("response.output_audio.done");
    emit(out, e);
    let mut e = at(json!({"transcript": spoken}));
    e["type"] = json!("response.output_audio_transcript.done");
    emit(out, e);
    let part = json!({"type": "output_audio", "transcript": spoken});
    let mut e = at(json!({"part": part}));
    e["type"] = json!("response.content_part.done");
    emit(out, e);
    let item = json!({"id": item_id, "object": "realtime.item", "type": "message", "role": "assistant",
                      "status": if status == "completed" { "completed" } else { "incomplete" }, "content": [part]});
    emit(
        out,
        json!({"type": "response.output_item.done", "response_id": response_id, "output_index": 0, "item": item}),
    );
    (status, item)
}

/// One piece of speech from the session's speech model, at the wire rate.
async fn synthesize(ctx: &SpeakContext, text: &str) -> Result<Pcm, String> {
    let mut body = json!({"model": ctx.model, "input": text, "response_format": "wav"});
    if let Some(v) = &ctx.voice {
        body["voice"] = json!(v);
    }
    let response = forward::run_upload(
        &ctx.state,
        UploadCall {
            path: "/v1/audio/speech",
            endpoint: Endpoint::AudioSpeech,
            model: ctx.model.clone(),
            preview: truncate_preview(text, REQUEST_PREVIEW_CHARS),
            body: UploadBody::Json(body),
            client: ctx.client.clone(),
        },
    )
    .await;
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .map_err(|e| e.to_string())?;
    if !status.is_success() {
        let v: Value = serde_json::from_slice(&bytes).unwrap_or_default();
        return Err(v["error"]["message"].as_str().map_or_else(
            || format!("speech model answered {status}"),
            ToOwned::to_owned,
        ));
    }
    let pcm = audio::read_wav(&bytes).ok_or("the speech model did not return a WAV file")?;
    tokio::task::spawn_blocking(move || audio::resample(&pcm, WIRE_RATE))
        .await
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn burst(rate: u32, ms: u32, amplitude: f64) -> Vec<i16> {
        let n = (rate * ms / MS_PER_SEC) as usize;
        (0..n)
            .map(|i| ((i as f64 * 0.21).sin() * amplitude) as i16)
            .collect()
    }

    #[test]
    fn vad_finds_a_turn_between_pauses() {
        let mut vad = Vad::new(WIRE_RATE);
        let mut events = vad.push(&burst(WIRE_RATE, 1_000, 30.0));
        assert!(events.is_empty(), "background noise is not speech");
        events.extend(vad.push(&burst(WIRE_RATE, 800, 8_000.0)));
        events.extend(vad.push(&burst(WIRE_RATE, 700, 30.0)));
        assert_eq!(events.len(), 2, "{events:?}");
        let VadEvent::Started { start_ms } = events[0] else {
            panic!("speech must start first")
        };
        assert!((650..=1_000).contains(&start_ms), "start {start_ms}");
        let VadEvent::Stopped {
            end_ms,
            ref audio,
            voiced_ms,
        } = events[1]
        else {
            panic!("speech must stop after the pause")
        };
        assert!((2_250..=2_400).contains(&end_ms), "end {end_ms}");
        assert!((780..=820).contains(&voiced_ms), "voiced {voiced_ms}");
        // Prefix padding, the speech and the pause.
        assert!(audio.len() > (WIRE_RATE as usize * 13 / 10));
    }

    #[test]
    fn vad_ignores_clicks_and_respects_the_session_pause() {
        let mut vad = Vad::new(WIRE_RATE);
        assert!(vad.push(&burst(WIRE_RATE, 40, 8_000.0)).is_empty());
        assert!(vad.push(&burst(WIRE_RATE, 500, 30.0)).is_empty());
        vad.silence_ms = 1_000;
        assert_eq!(vad.push(&burst(WIRE_RATE, 400, 8_000.0)).len(), 1);
        assert!(vad.push(&burst(WIRE_RATE, 600, 30.0)).is_empty());
        assert_eq!(vad.push(&burst(WIRE_RATE, 500, 30.0)).len(), 1);
    }

    #[test]
    fn a_louder_background_becomes_the_new_noise_floor() {
        let mut vad = Vad::new(WIRE_RATE);
        // A fan switches on: loud, without a single pause, for longer than any turn.
        let fan = vad.push(&burst(WIRE_RATE, MAX_TURN_MS + 1_000, 2_000.0));
        assert_eq!(fan.len(), 2, "{fan:?}");
        assert!(
            matches!(fan[1], VadEvent::Stopped { voiced_ms: 0, .. }),
            "a turn without a pause is noise, not speech"
        );
        // Afterwards the fan alone is quiet, and speech over it is still found.
        assert!(vad.push(&burst(WIRE_RATE, 2_000, 2_000.0)).is_empty());
        let speech = vad.push(&burst(WIRE_RATE, 600, 12_000.0));
        assert!(
            matches!(speech[..], [VadEvent::Started { .. }]),
            "{speech:?}"
        );
    }

    #[test]
    fn client_limits_are_clamped() {
        let mut vad = Vad::new(WIRE_RATE);
        vad.configure(Some(u64::MAX), Some(u64::from(u32::MAX)), Some(2.5));
        assert_eq!(
            (vad.silence_ms, vad.prefix_ms),
            (MAX_SILENCE_MS, MAX_PREFIX_MS)
        );
        assert_eq!(vad.threshold, 1.0);
        vad.configure(Some(0), None, Some(-0.5));
        assert_eq!(vad.silence_ms, FRAME_MS);
        assert_eq!(vad.threshold, 0.0);
        // NaN threshold is ignored.
        vad.configure(None, None, Some(0.6));
        vad.configure(None, None, Some(f32::NAN));
        assert!((vad.threshold - 0.6).abs() < 1e-6);
        // A huge manual turn is cut at the longest turn.
        vad.append_manual(&vec![0; WIRE_RATE as usize * 40]);
        assert_eq!(vad.take().len(), WIRE_RATE as usize * 30);
    }

    #[test]
    fn vad_probability_hysteresis_keeps_mid_word_dips_alive() {
        let mut vad = Vad::new(WIRE_RATE);
        vad.configure(Some(100), Some(40), Some(0.5));
        assert!((vad.continue_threshold() - 0.35).abs() < 1e-6);

        let frame = vec![1_000i16; vad.frame_len()];
        // Below threshold (even above continue threshold) does not start speech.
        for _ in 0..5 {
            assert!(vad.step_prob(&frame, 0.40).is_none());
        }
        // Single spike (keyboard click) does not start speech.
        assert!(vad.step_prob(&frame, 0.90).is_none());
        assert!(vad.step_prob(&frame, 0.10).is_none());

        // Consecutive frames >= threshold start a turn.
        let mut started = false;
        for _ in 0..START_FRAMES {
            if matches!(vad.step_prob(&frame, 0.75), Some(VadEvent::Started { .. })) {
                started = true;
            }
        }
        assert!(started, "turn must start once threshold is met");

        // Mid-word dip to 0.40 (>= continue_threshold 0.35, < threshold 0.50) must NOT end turn.
        for _ in 0..10 {
            assert!(vad.step_prob(&frame, 0.40).is_none());
        }
        assert!(vad.speaking);

        // Dropping below continue_threshold for silence_ms ends the turn.
        let mut stopped = None;
        for _ in 0..10 {
            if let Some(ev) = vad.step_prob(&frame, 0.10) {
                stopped = Some(ev);
                break;
            }
        }
        assert!(matches!(stopped, Some(VadEvent::Stopped { voiced_ms, .. }) if voiced_ms > 0));
    }

    #[test]
    fn session_update_configures_turn_detection_threshold() {
        let mut s = session();
        assert!((s.vad.threshold - DEFAULT_VAD_THRESHOLD).abs() < 1e-6);
        s.update(&json!({
            "audio": {
                "input": {
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.72,
                        "silence_duration_ms": 800,
                        "prefix_padding_ms": 250
                    }
                }
            }
        }));
        assert!((s.vad.threshold - 0.72).abs() < 1e-5);
        assert_eq!(s.vad.silence_ms, 800);
        assert_eq!(s.vad.prefix_ms, 250);
        let desc = s.describe("sess_test");
        let td = &desc["audio"]["input"]["turn_detection"];
        assert!((td["threshold"].as_f64().unwrap() - 0.72).abs() < 1e-4);
        assert_eq!(td["silence_duration_ms"], 800);
        assert_eq!(td["prefix_padding_ms"], 250);
    }

    #[test]
    fn live_realtime_vad_with_silero_rejects_noise_and_segments_speech() {
        let (Ok(ort_lib), Ok(model_path)) = (
            std::env::var("ENIF_ORT_LIB"),
            std::env::var("ENIF_SILERO_VAD_MODEL"),
        ) else {
            return;
        };
        let silero = SileroVad::load(
            std::path::Path::new(&ort_lib),
            std::path::Path::new(&model_path),
        )
        .expect("load Silero VAD");
        let mut vad = Vad::with_silero(WIRE_RATE, silero);

        // (a) Pure silence and white noise must trigger 0 events.
        let silence = vec![0i16; WIRE_RATE as usize * 2];
        assert!(vad.push(&silence).is_empty(), "silence must not trigger");

        let mut seed: u64 = 0xD1B5_4A32_D192_ED03;
        let noise: Vec<i16> = (0..WIRE_RATE as usize * 2)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed as i64 % 3200) - 1600) as i16
            })
            .collect();
        assert!(vad.push(&noise).is_empty(), "white noise must not trigger");

        // (b) Real speech WAV surrounded by silence emits Started + Stopped with speech audio.
        if let Ok(wav_path) = std::env::var("ENIF_SILERO_TEST_WAV") {
            let wav_bytes = std::fs::read(&wav_path).expect("read test wav");
            let pcm = audio::read_wav(&wav_bytes).expect("parse test wav");
            let pcm_wire = audio::resample(&pcm, WIRE_RATE);

            let mut events = Vec::new();
            events.extend(vad.push(&vec![0i16; WIRE_RATE as usize / 2]));
            for chunk in pcm_wire.samples.chunks(480) {
                events.extend(vad.push(chunk));
            }
            events.extend(vad.push(&vec![0i16; WIRE_RATE as usize]));

            assert!(
                events.iter().any(|e| matches!(e, VadEvent::Started { .. })),
                "expected SpeechStarted in {events:?}"
            );
            let stopped = events.iter().find_map(|e| match e {
                VadEvent::Stopped {
                    audio, voiced_ms, ..
                } => Some((audio.len(), *voiced_ms)),
                _ => None,
            });
            let (audio_len, voiced_ms) = stopped.expect("expected SpeechStopped");
            assert!(
                voiced_ms >= MIN_VOICED_MS,
                "voiced_ms too short: {voiced_ms}"
            );
            assert!(
                audio_len >= WIRE_RATE as usize,
                "captured audio too short: {audio_len} samples"
            );
            eprintln!(
                "realtime Silero VAD: {} events, captured {} samples ({:.2}s), voiced_ms={voiced_ms}",
                events.len(),
                audio_len,
                audio_len as f64 / f64::from(WIRE_RATE)
            );
        }
    }

    #[test]
    fn only_same_origin_browsers_may_connect() {
        assert!(same_origin("http://gpu-box:1234", Some("gpu-box:1234")));
        assert!(same_origin("https://Enif.example/", Some("enif.example")));
        assert!(!same_origin("https://evil.example", Some("gpu-box:1234")));
        assert!(!same_origin("http://gpu-box:1234", None));
    }

    #[test]
    fn markdown_becomes_speakable_text() {
        let md = "## Steps\n\n1. **Open** the [settings](https://x.test/a).\n- Use `enif serve`\n\n```bash\nrm -rf /\n```\n| a | b |\n|---|---|\n| 1 | 2 |";
        let text = speakable(md);
        assert!(!text.contains(['*', '`', '#', '[', ']']), "{text}");
        assert!(!text.contains("rm -rf"), "{text}");
        assert!(text.contains("Open the settings."), "{text}");
        assert!(text.contains("Use enif serve"), "{text}");
    }

    #[test]
    fn answers_split_into_short_pieces() {
        let s = sentences(
            "Hello! This is the first full sentence of the answer. And here is the second one? Yes.",
        );
        assert_eq!(
            s,
            vec![
                "Hello! This is the first full sentence of the answer.",
                "And here is the second one? Yes."
            ]
        );
        assert_eq!(
            sentences("東京は今日晴れです。明日は雨が降るでしょう。"),
            vec!["東京は今日晴れです。明日は雨が降るでしょう。"]
        );
        assert_eq!(
            sentences("Version 1.2 is out."),
            vec!["Version 1.2 is out."]
        );
        let long = "word, ".repeat(80);
        assert!(
            sentences(&long)
                .iter()
                .all(|p| p.chars().count() <= MAX_SENTENCE_CHARS)
        );
    }

    fn session() -> Session {
        Session {
            speech_model: "tts".into(),
            transcription_model: "stt".into(),
            language: None,
            voice: None,
            turn_detection: true,
            interrupt_response: true,
            create_response: false,
            tools: vec![json!({"type": "function", "name": CHAT_TOOL})],
            tool_choice: json!("auto"),
            instructions: String::new(),
            vad: Vad::new(WIRE_RATE),
            items: HashMap::new(),
            item_order: VecDeque::new(),
            last_item: None,
            turn_item: None,
            responses: HashMap::new(),
            response_task: None,
        }
    }

    #[test]
    fn plans_follow_the_voice_client_bridge() {
        let mut s = session();
        s.items
            .insert("u1".into(), Item::User(Some("Wie spät ist es?".into())));
        s.items.insert(
            "o1".into(),
            Item::ToolResult {
                call_id: "c1".into(),
                output: json!({"status": "completed", "answer": "Es ist **zehn** Uhr."})
                    .to_string(),
            },
        );
        s.items.insert(
            "o2".into(),
            Item::ToolResult {
                call_id: "c2".into(),
                output: json!({"status": "failed", "answer": ""}).to_string(),
            },
        );
        let plan = |r: Value| plan_response(&s, &r);
        assert_eq!(
            plan(json!({"metadata": {"input_item_id": "u1"}})),
            Plan::Delegate("Wie spät ist es?".into())
        );
        assert_eq!(
            plan(json!({"metadata": {"call_id": "c1"}})),
            Plan::Speak("Es ist **zehn** Uhr.".into())
        );
        assert_eq!(plan(json!({"metadata": {"call_id": "c2"}})), Plan::Nothing);
        assert_eq!(
            plan(json!({"metadata": {"input_item_id": "u1"}, "tools": []})),
            Plan::Nothing,
            "status replies come without tools"
        );
        assert_eq!(plan(json!({})), Plan::Nothing);
    }

    #[test]
    fn session_update_parses_interrupt_and_create_response() {
        let mut s = session();
        assert!(s.interrupt_response);
        assert!(!s.create_response);

        // Omitting interrupt_response while enabling server_vad keeps it defaulting to true.
        s.update(&json!({
            "audio": { "input": { "turn_detection": { "type": "server_vad", "create_response": true } } }
        }));
        assert!(s.turn_detection);
        assert!(s.interrupt_response);
        assert!(s.create_response);
        let td = s.describe("s1")["audio"]["input"]["turn_detection"].clone();
        assert_eq!(td["interrupt_response"], true);
        assert_eq!(td["create_response"], true);

        // Explicit false disables barge-in interruption.
        s.update(&json!({
            "audio": { "input": { "turn_detection": { "type": "server_vad", "interrupt_response": false, "create_response": false } } }
        }));
        assert!(!s.interrupt_response);
        assert!(!s.create_response);

        // Setting turn_detection to null disables both.
        s.update(&json!({
            "audio": { "input": { "turn_detection": null } }
        }));
        assert!(!s.turn_detection);
        assert!(!s.interrupt_response);
        assert!(!s.create_response);
    }

    #[test]
    fn rms_threshold_scales_with_vad_threshold() {
        let mut vad = Vad::new(WIRE_RATE);
        vad.configure(None, None, Some(0.5));
        let mid = vad.rms_threshold();
        assert!((mid - MIN_SPEECH_RMS).abs() < 1e-6);

        vad.configure(None, None, Some(0.0));
        let low = vad.rms_threshold();
        assert!(
            low < mid,
            "lower threshold must be more sensitive: {low} vs {mid}"
        );

        vad.configure(None, None, Some(1.0));
        let high = vad.rms_threshold();
        assert!(
            high > mid,
            "higher threshold must require louder speech: {high} vs {mid}"
        );
    }

    #[test]
    fn session_items_bounded_evicts_oldest_non_active() {
        let mut s = session();
        let active_id = "item_active".to_string();
        s.turn_item = Some(active_id.clone());
        s.insert_item(active_id.clone(), Item::User(Some("active".into())));

        for i in 0..(MAX_SESSION_ITEMS + 20) {
            let id = format!("item_{i}");
            s.last_item = Some(id.clone());
            s.insert_item(id, Item::Other);
        }

        assert_eq!(s.items.len(), MAX_SESSION_ITEMS);
        assert!(
            s.items.contains_key(&active_id),
            "active turn item must be retained"
        );
        assert!(
            s.items
                .contains_key(&format!("item_{}", MAX_SESSION_ITEMS + 19)),
            "newest item must be retained"
        );
        assert!(
            !s.items.contains_key("item_0"),
            "oldest inactive item must be evicted"
        );
    }

    #[tokio::test]
    async fn cancel_signal_aborts_pending_select_immediately() {
        let signal = CancelSignal::new();
        let canceller = signal.clone();
        let handle = tokio::spawn(async move {
            tokio::select! {
                biased;
                () = signal.cancelled() => "cancelled",
                () = tokio::time::sleep(std::time::Duration::from_secs(10)) => "timeout",
            }
        });
        tokio::task::yield_now().await;
        canceller.cancel();
        assert_eq!(handle.await.unwrap(), "cancelled");
    }
}
