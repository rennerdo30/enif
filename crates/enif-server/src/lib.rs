//! Enif HTTP server: OpenAI-compatible gateway, management API, web UI and authentication.

mod api;
pub use api::{preview_route, validate_routes};
pub use providers::{valid_base_url, valid_name};
mod audio;
mod audio_encode;
pub mod auth;
mod checks;
pub mod cluster;
pub mod control;
pub mod converter;
mod forward;
pub mod metrics;
mod realtime;
mod replication;
mod responses;
mod speech;
pub use checks::silent_wav;
pub use speech::wav_seconds;
mod gateway;
mod providers;
mod translate;
pub mod tuner;
pub mod usage;
mod web;

use std::net::SocketAddr;

use axum::Router;
use axum::http::Method;
use thiserror::Error;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tower_http::cors::{Any, CorsLayer};

pub use control::{
    ControlEvent, ControlSnapshot, Controller, ControllerOptions, GatewayStatus,
    RuntimeInstallStatus,
};
pub use gateway::{
    EnifStatusResponse, LoadModelRequest, RequestLogEntry, ServerState, UnloadModelRequest,
    health_routes,
};

#[derive(Debug, Error)]
pub enum ServerError {
    #[error("Failed to bind {addr}: {source}")]
    Bind {
        addr: String,
        source: std::io::Error,
    },
}

/// Running HTTP listener; dropping or stopping it shuts the listener down gracefully.
pub struct ServerHandle {
    pub bound_addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
}

impl ServerHandle {
    pub fn stop(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

/// Web UI and `/api` routes for a controller.
pub fn management_routes(controller: Controller) -> Router {
    api::routes(controller).merge(web::routes())
}

/// Gateway routes (CORS-enabled when requested) merged with optional management routes.
pub fn build_router(state: ServerState, cors_enabled: bool, management: Option<Router>) -> Router {
    let mut inference = gateway::inference_routes(state.clone());
    if cors_enabled {
        inference = inference.layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods([Method::GET, Method::POST, Method::OPTIONS, Method::DELETE])
                .allow_headers(Any),
        );
    }
    let router = inference.merge(gateway::control_routes(state));
    match management {
        Some(m) => router.merge(m),
        None => router,
    }
}

pub async fn start_server(
    state: ServerState,
    host: &str,
    port: u16,
    cors_enabled: bool,
    management: Option<Router>,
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

    let app = build_router(state, cors_enabled, management);
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let server = axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .with_graceful_shutdown(async {
            let _ = shutdown_rx.await;
        });
        if let Err(err) = server.await {
            tracing::error!("Enif HTTP server exited with error: {err}");
        }
    });

    tracing::info!("Enif listening on http://{bound_addr} (OpenAI-compatible API at /v1)");
    Ok(ServerHandle {
        bound_addr,
        shutdown_tx: Some(shutdown_tx),
    })
}

/// Starts a companion unauthenticated health listener serving only `/ping` and `/health`.
pub async fn start_health_server(
    state: ServerState,
    host: &str,
    port: u16,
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

    let app = health_routes(state);
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let server = axum::serve(listener, app).with_graceful_shutdown(async {
            let _ = shutdown_rx.await;
        });
        if let Err(err) = server.await {
            tracing::error!("Enif health server exited with error: {err}");
        }
    });

    tracing::info!("Enif health listener on http://{bound_addr} (/ping, /health)");
    Ok(ServerHandle {
        bound_addr,
        shutdown_tx: Some(shutdown_tx),
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use enif_core::AppConfig;
    use serde_json::Value;

    use super::*;
    use crate::auth::AuthService;

    fn temp_auth() -> (Arc<AuthService>, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("enif-server-test-{}", uuid::Uuid::new_v4()));
        let auth = AuthService::open(dir.join("auth.json")).expect("auth store");
        (Arc::new(auth), dir)
    }

    #[tokio::test]
    async fn open_v1_accepts_placeholder_keys_and_protected_v1_does_not() {
        let mut cfg = AppConfig::default();
        cfg.server.port = 0;
        let (auth, dir) = temp_auth();
        let controller = Controller::new(
            cfg,
            auth,
            ControllerOptions {
                persist_config: false,
            },
        );
        let endpoint = controller
            .start_gateway(None)
            .await
            .expect("bind ephemeral server");
        let client = reqwest::Client::new();
        let placeholder = client
            .get(format!("{endpoint}/models"))
            .bearer_auth("not-needed")
            .send()
            .await
            .expect("models");
        assert_eq!(placeholder.status(), 200, "open /v1 ignores unknown keys");

        let mut protected = controller.config().await;
        protected.auth.require_api_key = true;
        controller.update_config(protected).await.expect("config");
        let rejected = client
            .get(format!("{endpoint}/models"))
            .bearer_auth("not-needed")
            .send()
            .await
            .expect("models");
        assert_eq!(rejected.status(), 401, "protected /v1 rejects unknown keys");

        controller.shutdown().await;
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn gateway_auth_and_management_api_work_end_to_end() {
        let mut cfg = AppConfig::default();
        cfg.server.api_key = Some("secret-test-key".into());
        cfg.server.port = 0;
        let (auth, dir) = temp_auth();
        let controller = Controller::new(
            cfg,
            auth,
            ControllerOptions {
                persist_config: false,
            },
        );
        let endpoint = controller
            .start_gateway(None)
            .await
            .expect("bind ephemeral server");
        let base = endpoint.trim_end_matches("/v1").to_string();
        let client = reqwest::Client::new();

        let health = client
            .get(format!("{base}/health"))
            .send()
            .await
            .expect("health");
        assert_eq!(health.status(), 200);

        let unauth = client
            .get(format!("{base}/v1/models"))
            .send()
            .await
            .expect("models");
        assert_eq!(unauth.status(), 401, "legacy key protects /v1");
        let models = client
            .get(format!("{base}/v1/models"))
            .bearer_auth("secret-test-key")
            .send()
            .await
            .expect("models");
        assert_eq!(models.status(), 200);
        let body: Value = models.json().await.expect("json");
        assert_eq!(body["object"], "list");

        // Before the first account, loopback clients manage the server; status reports setup.
        let status: Value = client
            .get(format!("{base}/api/auth/status"))
            .send()
            .await
            .expect("auth status")
            .json()
            .await
            .expect("json");
        assert_eq!(status["setup_required"], true);
        let state = client
            .get(format!("{base}/api/state"))
            .send()
            .await
            .expect("state");
        assert_eq!(state.status(), 200);

        // Creating the first admin ends loopback trust.
        let setup = client
            .post(format!("{base}/api/auth/setup"))
            .json(&serde_json::json!({ "username": "admin", "password": "password123" }))
            .send()
            .await
            .expect("setup");
        assert_eq!(setup.status(), 200);
        let cookie = setup
            .headers()
            .get("set-cookie")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(';').next())
            .expect("session cookie")
            .to_string();
        let me: Value = setup.json().await.expect("json");
        let csrf = me["csrf_token"].as_str().expect("csrf").to_string();

        let anon = client
            .get(format!("{base}/api/state"))
            .send()
            .await
            .expect("state");
        assert_eq!(anon.status(), 401);
        let control = client
            .get(format!("{base}/enif/status"))
            .send()
            .await
            .expect("status");
        assert_eq!(
            control.status(),
            401,
            "CLI control routes need credentials too"
        );

        let authed = client
            .get(format!("{base}/api/state"))
            .header("cookie", &cookie)
            .send()
            .await
            .expect("state");
        assert_eq!(authed.status(), 200);

        let no_csrf = client
            .post(format!("{base}/api/keys"))
            .header("cookie", &cookie)
            .json(&serde_json::json!({ "name": "cli", "scope": "operator" }))
            .send()
            .await
            .expect("keys");
        assert_eq!(no_csrf.status(), 403);
        let key: Value = client
            .post(format!("{base}/api/keys"))
            .header("cookie", &cookie)
            .header(auth::CSRF_HEADER, &csrf)
            .json(&serde_json::json!({ "name": "cli", "scope": "operator" }))
            .send()
            .await
            .expect("keys")
            .json()
            .await
            .expect("json");
        let secret = key["secret"].as_str().expect("secret");
        let with_key = client
            .get(format!("{base}/enif/status"))
            .bearer_auth(secret)
            .send()
            .await
            .expect("status");
        assert_eq!(with_key.status(), 200);

        controller.shutdown().await;
        let _ = std::fs::remove_dir_all(dir);
    }

    #[derive(Default)]
    struct ProviderSeen {
        openai_model: Option<String>,
        openai_auth: Option<String>,
        anthropic_key: Option<String>,
        gemini_key: Option<String>,
        speech: Option<Value>,
        /// Model and audio size of the last transcription request.
        transcription: Option<(String, usize)>,
    }

    /// What the mock speech-to-text provider hears.
    const MOCK_TRANSCRIPT: &str = "Wie spät ist es?";

    /// Start of an MP3 frame, as a provider's speech response.
    const MOCK_MP3: [u8; 5] = [0xFF, 0xFB, 0x90, 0x64, 0x00];

    /// One server speaking all three provider protocols under different base paths.
    async fn spawn_mock_providers(seen: Arc<std::sync::Mutex<ProviderSeen>>) -> String {
        use axum::extract::State;
        use axum::http::HeaderMap;
        use axum::response::IntoResponse;
        use axum::routing::post;

        fn header(h: &HeaderMap, name: &str) -> Option<String> {
            h.get(name)
                .and_then(|v| v.to_str().ok())
                .map(str::to_string)
        }
        fn sse(lines: &[Value]) -> axum::response::Response {
            let mut body = String::new();
            for l in lines {
                body.push_str(&format!("data: {l}\n\n"));
            }
            ([("content-type", "text/event-stream")], body).into_response()
        }

        let app = axum::Router::new()
            .route(
                "/v1/chat/completions",
                post(
                    |State(seen): State<Arc<std::sync::Mutex<ProviderSeen>>>, h: HeaderMap, axum::Json(b): axum::Json<Value>| async move {
                        {
                            let mut s = seen.lock().expect("seen");
                            s.openai_model = b["model"].as_str().map(str::to_string);
                            s.openai_auth = header(&h, "authorization");
                        }
                        if b.pointer("/tools/0/function/name").and_then(Value::as_str)==Some("lookup"){
                            return axum::Json(serde_json::json!({"choices":[{"message":{"role":"assistant","content":null,
                                "tool_calls":[{"type":"function","id":"call_1","function":{"name":"lookup","arguments":"{}"}}]}}]})).into_response();
                        }
                        if b.pointer("/messages/0/content").and_then(Value::as_str)==Some("test tool replay"){
                            assert_eq!(b["messages"][1]["tool_calls"][0]["id"],"call_1");
                            assert_eq!(b["messages"][2],serde_json::json!({"role":"tool","tool_call_id":"call_1","content":"found"}));
                        }
                        if b["stream"] == true {
                            let chunk = |d: Value| serde_json::json!({ "id": "c", "object": "chat.completion.chunk", "choices": [{ "index": 0, "delta": d, "finish_reason": null }] });
                            let mut lines = vec![chunk(serde_json::json!({ "content": "Hel" })), chunk(serde_json::json!({ "content": "lo" }))];
                            lines.push(serde_json::json!({ "id": "c", "choices": [], "usage": { "prompt_tokens": 9, "completion_tokens": 2 } }));
                            let body = format!(
                                "{}data: [DONE]\n\n",
                                lines.iter().map(|l| format!("data: {l}\n\n")).collect::<String>()
                            );
                            return ([("content-type", "text/event-stream")], body).into_response();
                        }
                        axum::Json(serde_json::json!({
                            "id": "x", "object": "chat.completion", "model": b["model"],
                            "choices": [{ "index": 0, "finish_reason": "stop", "message": { "role": "assistant", "content": "Hello" } }],
                            "usage": { "prompt_tokens": 10, "completion_tokens": 2, "prompt_tokens_details": { "cached_tokens": 4 } }
                        }))
                        .into_response()
                    },
                ),
            )
            .route(
                "/v1/audio/speech",
                post(
                    |State(seen): State<Arc<std::sync::Mutex<ProviderSeen>>>, axum::Json(b): axum::Json<Value>| async move {
                        let wav = b["response_format"] == "wav";
                        seen.lock().expect("seen").speech = Some(b);
                        if wav {
                            // One second at 16 kHz.
                            return ([("content-type", "audio/wav")], checks::silent_wav()).into_response();
                        }
                        ([("content-type", "audio/mpeg")], MOCK_MP3.to_vec()).into_response()
                    },
                ),
            )
            .route(
                "/v1/audio/transcriptions",
                post(
                    |State(seen): State<Arc<std::sync::Mutex<ProviderSeen>>>, mut form: axum::extract::Multipart| async move {
                        let (mut model, mut size) = (String::new(), 0);
                        while let Ok(Some(field)) = form.next_field().await {
                            let name = field.name().unwrap_or_default().to_string();
                            let bytes = field.bytes().await.unwrap_or_default();
                            match name.as_str() {
                                "model" => model = String::from_utf8_lossy(&bytes).into_owned(),
                                "file" => size = bytes.len(),
                                _ => {}
                            }
                        }
                        seen.lock().expect("seen").transcription = Some((model, size));
                        axum::Json(serde_json::json!({"text": MOCK_TRANSCRIPT}))
                    },
                ),
            )
            .route(
                "/anthropic/messages",
                post(
                    |State(seen): State<Arc<std::sync::Mutex<ProviderSeen>>>, h: HeaderMap, axum::Json(b): axum::Json<Value>| async move {
                        seen.lock().expect("seen").anthropic_key = header(&h, "x-api-key");
                        assert_eq!(header(&h, "anthropic-version").as_deref(), Some("2023-06-01"));
                        assert!(b["max_tokens"].is_u64(), "Anthropic requires max_tokens");
                        axum::Json(serde_json::json!({
                            "id": "msg_1", "type": "message", "role": "assistant", "model": b["model"],
                            "content": [{ "type": "text", "text": "from claude" }],
                            "stop_reason": "end_turn",
                            "usage": { "input_tokens": 7, "output_tokens": 3 }
                        }))
                    },
                ),
            )
            .route(
                "/gemini/models/{*call}",
                post(
                    |State(seen): State<Arc<std::sync::Mutex<ProviderSeen>>>, h: HeaderMap| async move {
                        seen.lock().expect("seen").gemini_key = header(&h, "x-goog-api-key");
                        sse(&[
                            serde_json::json!({ "candidates": [{ "content": { "role": "model", "parts": [{ "text": "ge" }] } }] }),
                            serde_json::json!({
                                "candidates": [{ "content": { "role": "model", "parts": [{ "text": "m" }] }, "finishReason": "STOP" }],
                                "usageMetadata": { "promptTokenCount": 5, "candidatesTokenCount": 2 }
                            }),
                        ])
                    },
                ),
            )
            .with_state(seen);
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind providers");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn presets_and_providers_route_translate_and_fall_back() {
        use enif_core::{ProviderConfig, ProviderKind, ProviderModel, RoutePreset};

        let seen = Arc::new(std::sync::Mutex::new(ProviderSeen::default()));
        let mock = spawn_mock_providers(Arc::clone(&seen)).await;
        let provider = |name: &str,
                        kind: ProviderKind,
                        base: String,
                        key: &str,
                        models: Vec<ProviderModel>| ProviderConfig {
            name: name.into(),
            kind,
            base_url: base,
            api_key: Some(key.into()),
            models,
            ..ProviderConfig::default()
        };
        let mut cfg = AppConfig::default();
        cfg.server.port = 0;
        cfg.providers = vec![
            // Nothing listens on port 1: the preset must fall back to the next target.
            provider(
                "dead",
                ProviderKind::OpenAi,
                "http://127.0.0.1:1/v1".into(),
                "x",
                vec![],
            ),
            provider(
                "oai",
                ProviderKind::OpenAi,
                format!("{mock}/v1"),
                "pk",
                vec![ProviderModel {
                    id: "model-a".into(),
                    input_price_per_mtok: Some(2.0),
                    output_price_per_mtok: Some(8.0),
                    ..ProviderModel::default()
                }],
            ),
            provider(
                "anth",
                ProviderKind::Anthropic,
                format!("{mock}/anthropic"),
                "ak",
                vec![],
            ),
            provider(
                "gem",
                ProviderKind::Gemini,
                format!("{mock}/gemini"),
                "gk",
                vec![],
            ),
        ];
        cfg.presets = vec![RoutePreset {
            name: "coder".into(),
            aliases: vec!["claude-*-haiku*".into()],
            targets: vec!["dead/x".into(), "oai/model-a".into()],
            ..RoutePreset::default()
        }];
        let (auth, dir) = temp_auth();
        let controller = Controller::new(
            cfg,
            auth,
            ControllerOptions {
                persist_config: false,
            },
        );
        let endpoint = controller.start_gateway(None).await.expect("gateway");
        let base = endpoint.trim_end_matches("/v1").to_string();
        let client = reqwest::Client::new();
        let post =
            |path: &str, body: Value| client.post(format!("{base}{path}")).json(&body).send();

        // 1. Preset with fallback past an unreachable provider.
        let r: Value = post("/v1/chat/completions", serde_json::json!({ "model": "coder", "messages": [{ "role": "user", "content": "hi" }] }))
            .await
            .expect("chat")
            .json()
            .await
            .expect("json");
        assert_eq!(r["choices"][0]["message"]["content"], "Hello");
        {
            let s = seen.lock().expect("seen");
            assert_eq!(s.openai_model.as_deref(), Some("model-a"));
            assert_eq!(s.openai_auth.as_deref(), Some("Bearer pk"));
        }
        let log = controller
            .state()
            .recent_logs()
            .into_iter()
            .next()
            .expect("log");
        assert_eq!(log.provider.as_deref(), Some("oai"));
        assert_eq!(log.preset.as_deref(), Some("coder"));
        assert_eq!(log.model, "oai/model-a");
        assert_eq!(log.cached_tokens, Some(4));
        let expected_cost = (6.0 * 2.0 + 4.0 * 2.0 + 2.0 * 8.0) / 1_000_000.0;
        assert!((log.cost_usd.expect("cost") - expected_cost).abs() < 1e-12);

        // 2. Anthropic client, streaming, alias → preset → OpenAI provider: Anthropic events back.
        let text = post(
            "/v1/messages",
            serde_json::json!({ "model": "claude-3-5-haiku-latest", "max_tokens": 50, "stream": true,
                                 "messages": [{ "role": "user", "content": "hi" }] }),
        )
        .await
        .expect("messages")
        .text()
        .await
        .expect("text");
        assert!(text.contains("event: message_start"), "{text}");
        assert!(text.contains("\"text_delta\""), "{text}");
        assert!(text.contains("Hel"), "{text}");
        assert!(text.contains("event: message_stop"), "{text}");

        // 3. OpenAI client → native Anthropic provider.
        let r: Value = post("/v1/chat/completions", serde_json::json!({ "model": "anth/claude-x", "messages": [{ "role": "user", "content": "hi" }] }))
            .await
            .expect("anthropic")
            .json()
            .await
            .expect("json");
        assert_eq!(r["choices"][0]["message"]["content"], "from claude");
        assert_eq!(r["usage"]["prompt_tokens"], 7);
        assert_eq!(
            seen.lock().expect("seen").anthropic_key.as_deref(),
            Some("ak")
        );

        // 4. OpenAI client, streaming → Gemini provider.
        let text = post(
            "/v1/chat/completions",
            serde_json::json!({ "model": "gem/gem-1", "stream": true, "messages": [{ "role": "user", "content": "hi" }] }),
        )
        .await
        .expect("gemini")
        .text()
        .await
        .expect("text");
        assert!(text.contains("\"ge\"") && text.contains("[DONE]"), "{text}");
        assert_eq!(seen.lock().expect("seen").gemini_key.as_deref(), Some("gk"));

        // 5. Presets and provider models are advertised.
        let models: Value = client
            .get(format!("{base}/v1/models"))
            .send()
            .await
            .expect("models")
            .json()
            .await
            .expect("json");
        let ids: Vec<&str> = models["data"]
            .as_array()
            .expect("data")
            .iter()
            .filter_map(|m| m["id"].as_str())
            .collect();
        assert!(
            ids.contains(&"coder") && ids.contains(&"oai/model-a"),
            "{ids:?}"
        );

        let stats = controller.state().usage.report(usage::StatsRange::Day);
        assert_eq!(stats.totals.requests, 4);
        assert!(
            stats
                .by_preset
                .iter()
                .any(|b| b.key == "coder" && b.totals.requests == 2)
        );

        let r:Value=post("/v1/responses",serde_json::json!({"model":"oai/model-a","input":"search","tools":[{"type":"function","name":"lookup"}]})).await.unwrap().json().await.unwrap();
        let call = &r["output"][0];
        assert_eq!(call["type"], "function_call");
        assert_eq!(call["call_id"], "call_1");
        assert_eq!(call["name"], "lookup");
        assert_eq!(call["arguments"], "{}");
        let reply:Value=post("/v1/responses",serde_json::json!({"model":"oai/model-a","input":[
            {"role":"user","content":"test tool replay"},call,{"type":"function_call_output","call_id":"call_1","output":"found"}
        ]})).await.unwrap().json().await.unwrap();
        assert_eq!(reply["output_text"], "Hello");

        // 6. Speech through a preset with fallback: the provider gets the OpenAI request as sent
        //    and its audio comes back unchanged.
        let speech = post("/v1/audio/speech", serde_json::json!({"model":"coder","input":"Hello there.","voice":"alloy","response_format":"mp3"}))
            .await
            .expect("speech");
        assert_eq!(speech.status(), reqwest::StatusCode::OK);
        assert_eq!(
            speech
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok()),
            Some("audio/mpeg")
        );
        assert_eq!(speech.bytes().await.expect("audio").as_ref(), MOCK_MP3);
        {
            let s = seen.lock().expect("seen");
            let sent = s.speech.as_ref().expect("provider saw speech");
            assert_eq!(sent["model"], "model-a");
            assert_eq!(sent["voice"], "alloy");
            assert_eq!(sent["response_format"], "mp3");
        }
        let log = controller
            .state()
            .recent_logs()
            .into_iter()
            .next()
            .expect("log");
        assert_eq!(log.path, "/v1/audio/speech");
        assert_eq!(log.request_preview, "Hello there.");
        assert!(
            log.response_preview.starts_with("binary response"),
            "{}",
            log.response_preview
        );
        let empty = post(
            "/v1/audio/speech",
            serde_json::json!({"model":"coder","input":"  "}),
        )
        .await
        .expect("empty speech");
        assert_eq!(empty.status(), reqwest::StatusCode::BAD_REQUEST);

        controller.shutdown().await;
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A voice call as Open WebUI's server drives it: session setup, a spoken turn found by
    /// server VAD and transcribed, the hand-off to the chat model through the client's tool, and
    /// the answer spoken back as 24 kHz audio.
    #[tokio::test]
    async fn realtime_voice_call_follows_the_voice_client_bridge() {
        use base64::Engine;
        use enif_core::{ProviderConfig, ProviderKind};
        use futures_util::{SinkExt, StreamExt};
        use tokio_tungstenite::tungstenite::Message;

        const RATE: usize = 24_000;
        const CHUNK: usize = RATE / 10;
        let seen = Arc::new(std::sync::Mutex::new(ProviderSeen::default()));
        let mock = spawn_mock_providers(Arc::clone(&seen)).await;
        let mut cfg = AppConfig::default();
        cfg.server.port = 0;
        cfg.providers = vec![ProviderConfig {
            name: "oai".into(),
            kind: ProviderKind::OpenAi,
            base_url: format!("{mock}/v1"),
            api_key: Some("pk".into()),
            ..ProviderConfig::default()
        }];
        let (auth, dir) = temp_auth();
        let controller = Controller::new(
            cfg,
            auth,
            ControllerOptions {
                persist_config: false,
            },
        );
        let endpoint = controller.start_gateway(None).await.expect("gateway");
        let url = format!(
            "{}/realtime?model=oai/tts-1",
            endpoint.replace("http://", "ws://")
        );
        type Ws = tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >;
        async fn send(ws: &mut Ws, v: Value) {
            ws.send(Message::Text(v.to_string().into()))
                .await
                .expect("send");
        }
        /// Events up to and including the first of type `kind`; an error event fails the test.
        async fn recv_until(ws: &mut Ws, kind: &str) -> Vec<Value> {
            let mut events = Vec::new();
            loop {
                let msg = tokio::time::timeout(std::time::Duration::from_secs(10), ws.next())
                    .await
                    .expect("event in time")
                    .expect("open")
                    .expect("frame");
                let Message::Text(t) = msg else { continue };
                let v: Value = serde_json::from_str(&t).expect("json");
                assert_ne!(v["type"], "error", "{v}");
                let done = v["type"] == kind;
                events.push(v);
                if done {
                    return events;
                }
            }
        }
        let (mut ws, _) = tokio_tungstenite::connect_async(url)
            .await
            .expect("connect");
        assert_eq!(recv_until(&mut ws, "session.created").await.len(), 1);
        send(&mut ws, serde_json::json!({"type": "session.update", "session": {
            "type": "realtime", "output_modalities": ["audio"],
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000},
                                "transcription": {"model": "oai/whisper-1"},
                                "turn_detection": {"type": "server_vad", "interrupt_response": false, "create_response": false}},
                      "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "marin"}},
            "tools": [{"type": "function", "name": "generate_chat_completion", "parameters": {}}],
            "tool_choice": "auto"}})).await;
        let updated = recv_until(&mut ws, "session.updated").await;
        assert_eq!(updated[0]["session"]["audio"]["output"]["voice"], "marin");

        // Quiet room, one second of speech, then a pause.
        let tone = |amp: f64, ms: usize| -> Vec<i16> {
            (0..RATE * ms / 1000)
                .map(|i| ((i as f64 * 0.21).sin() * amp) as i16)
                .collect()
        };
        let audio = [tone(30.0, 600), tone(9_000.0, 1_000), tone(30.0, 900)].concat();
        let append = |chunk: &[i16]| {
            let bytes: Vec<u8> = chunk.iter().flat_map(|s| s.to_le_bytes()).collect();
            serde_json::json!({"type": "input_audio_buffer.append",
                "audio": base64::engine::general_purpose::STANDARD.encode(bytes)})
        };
        // The first second holds the start of the speech.
        let (first, rest) = audio.split_at(RATE);
        for chunk in first.chunks(CHUNK) {
            send(&mut ws, append(chunk)).await;
        }
        let started = recv_until(&mut ws, "input_audio_buffer.speech_started").await;
        let turn_id = started.last().expect("started")["item_id"].clone();
        // The client adds a context item while the user is still talking; the turn keeps its id.
        send(&mut ws, serde_json::json!({"type": "conversation.item.create", "item": {"type": "message", "role": "system",
            "content": [{"type": "input_text", "text": "context"}]}})).await;
        for chunk in rest.chunks(CHUNK) {
            send(&mut ws, append(chunk)).await;
        }
        let turn = recv_until(
            &mut ws,
            "conversation.item.input_audio_transcription.completed",
        )
        .await;
        let types: Vec<&str> = turn
            .iter()
            .filter_map(|e| e["type"].as_str())
            .filter(|t| t.starts_with("input_audio_buffer."))
            .collect();
        assert_eq!(
            types,
            [
                "input_audio_buffer.speech_stopped",
                "input_audio_buffer.committed"
            ]
        );
        let done = turn.last().expect("transcript");
        assert_eq!(done["transcript"], MOCK_TRANSCRIPT);
        assert_eq!(
            done["item_id"], turn_id,
            "the transcript belongs to the started turn"
        );
        let item_id = done["item_id"].as_str().expect("item").to_string();
        {
            let (model, size) = seen
                .lock()
                .expect("seen")
                .transcription
                .clone()
                .expect("transcribed");
            assert_eq!(model, "whisper-1");
            // 16 kHz WAV of the turn: prefix, speech and the closing pause.
            assert!(size > 16_000 * 2, "{size} bytes");
        }

        // The client asks for a reply: Enif hands the words to the client's chat model.
        send(&mut ws, serde_json::json!({"type": "response.create", "response": {"metadata": {"input_item_id": item_id}}})).await;
        let call = recv_until(&mut ws, "response.done").await;
        let item = call
            .iter()
            .find(|e| e["type"] == "response.output_item.done")
            .map(|e| e["item"].clone())
            .expect("function call");
        assert_eq!(item["name"], "generate_chat_completion");
        let args: Value =
            serde_json::from_str(item["arguments"].as_str().expect("args")).expect("json args");
        assert_eq!(args, serde_json::json!({"request": MOCK_TRANSCRIPT}));
        let call_id = item["call_id"].as_str().expect("call id").to_string();

        // The chat model's answer comes back and is spoken.
        send(&mut ws, serde_json::json!({"type": "conversation.item.create", "item": {"type": "function_call_output", "call_id": call_id,
            "output": serde_json::json!({"status": "completed", "answer": "Es ist **zehn** Uhr."}).to_string()}})).await;
        recv_until(&mut ws, "conversation.item.done").await;
        send(&mut ws, serde_json::json!({"type": "response.create", "response": {"metadata": {"call_id": call_id}}})).await;
        let spoken = recv_until(&mut ws, "response.done").await;
        let samples: usize = spoken
            .iter()
            .filter(|e| e["type"] == "response.output_audio.delta")
            .map(|e| {
                base64::engine::general_purpose::STANDARD
                    .decode(e["delta"].as_str().expect("delta"))
                    .expect("base64")
                    .len()
                    / 2
            })
            .sum();
        assert_eq!(samples, RATE, "one second of speech, resampled to 24 kHz");
        let transcript = spoken
            .iter()
            .find(|e| e["type"] == "response.output_audio_transcript.done")
            .expect("transcript");
        assert_eq!(transcript["transcript"], "Es ist zehn Uhr.");
        assert_eq!(
            spoken.last().expect("done")["response"]["status"],
            "completed"
        );
        {
            let s = seen.lock().expect("seen");
            let speech = s.speech.as_ref().expect("speech requested");
            assert_eq!(speech["model"], "tts-1");
            assert_eq!(speech["voice"], "marin");
            assert_eq!(speech["input"], "Es ist zehn Uhr.");
        }

        // A cancel with nothing running is the harmless error Open WebUI ignores.
        send(&mut ws, serde_json::json!({"type": "response.cancel"})).await;
        let msg = ws.next().await.expect("open").expect("frame");
        let Message::Text(t) = msg else {
            panic!("text event")
        };
        assert!(t.contains("response_cancel_not_active"), "{t}");

        let _ = ws.close(None).await;
        controller.shutdown().await;
        let _ = std::fs::remove_dir_all(dir);
    }

    const WORKER_MODEL: &str = "org/Worker-Model-Q4_K_M";
    const WORKER_KEY: &str = "worker-operator-key";
    const GIB: u64 = 1024 * 1024 * 1024;
    const POLL_ATTEMPTS: usize = 50;
    const POLL_STEP: std::time::Duration = std::time::Duration::from_millis(200);

    #[derive(Default)]
    struct WorkerSeen {
        model: Option<String>,
        bearer: Option<String>,
        requests: usize,
    }

    /// A stand-in Enif worker: reports one loaded model on a 24 GiB GPU and answers chats.
    async fn spawn_mock_worker(seen: Arc<std::sync::Mutex<WorkerSeen>>) -> String {
        use axum::extract::State;
        use axum::http::{HeaderMap, StatusCode};
        use axum::routing::{get, post};
        use enif_hw::{GpuInfo, GpuVendor, HardwareSnapshot};
        use enif_runtime::{ModelPhase, ScheduledModel, SchedulerSnapshot};

        fn authorized(headers: &HeaderMap) -> bool {
            headers
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v == format!("Bearer {WORKER_KEY}"))
        }

        let status = EnifStatusResponse {
            running: true,
            host: "127.0.0.1".into(),
            port: 0,
            cors_enabled: false,
            auth_enabled: true,
            jit_load: true,
            idle_ttl_secs: 0,
            local_models_count: 1,
            runtime: None,
            hardware: HardwareSnapshot {
                os: "linux".into(),
                arch: "x86_64".into(),
                cpu_brand: "Test CPU".into(),
                cpu_physical_cores: 8,
                cpu_logical_cores: 16,
                cpu_usage_percent: 1.0,
                cpu_details: Default::default(),
                ram_total_bytes: 64 * GIB,
                ram_used_bytes: 8 * GIB,
                ram_available_bytes: 56 * GIB,
                gpus: vec![GpuInfo {
                    index: 0,
                    name: "Test GPU 24G".into(),
                    vendor: GpuVendor::Nvidia,
                    vram_total_bytes: 24 * GIB,
                    vram_used_bytes: 6 * GIB,
                    vram_free_bytes: 18 * GIB,
                    vram_budget_bytes: 23 * GIB,
                    is_integrated: false,
                    is_unified_memory: false,
                    supported_backends: vec![enif_core::BackendPreference::Cuda],
                    details: Default::default(),
                }],
                recommended_backend: enif_core::BackendPreference::Cuda,
            },
            slots: Vec::new(),
            scheduler: SchedulerSnapshot {
                models: vec![ScheduledModel {
                    placement: Default::default(),
                    model_id: WORKER_MODEL.into(),
                    phase: ModelPhase::Ready,
                    in_flight: 0,
                    vram_bytes: 6 * GIB,
                    pinned: false,
                    cpu_only: false,
                }],
                queue: Vec::new(),
                vram_budget_bytes: Some(22 * GIB),
                max_loaded_models: 2,
            },
            converter_tools: None,
        };
        let status = Arc::new(status);
        let app = axum::Router::new()
            .route(
                "/enif/status",
                get({
                    let status = Arc::clone(&status);
                    move |headers: HeaderMap| async move {
                        if !authorized(&headers) {
                            return Err(StatusCode::UNAUTHORIZED);
                        }
                        Ok(axum::Json((*status).clone()))
                    }
                }),
            )
            .route(
                "/enif/models",
                get(|headers: HeaderMap| async move {
                    if !authorized(&headers) {
                        return Err(StatusCode::UNAUTHORIZED);
                    }
                    Ok(axum::Json(serde_json::json!([{
                        "id": WORKER_MODEL,
                        "display_name": "Worker Model",
                        "total_bytes": 5 * GIB,
                        "estimated_vram_bytes": 6 * GIB,
                    }])))
                }),
            )
            .route(
                "/v1/chat/completions",
                post(
                    |State(seen): State<Arc<std::sync::Mutex<WorkerSeen>>>,
                     headers: HeaderMap,
                     axum::Json(body): axum::Json<Value>| async move {
                        let mut s = seen.lock().expect("seen");
                        s.requests += 1;
                        s.model = body["model"].as_str().map(str::to_string);
                        s.bearer = headers
                            .get("authorization")
                            .and_then(|v| v.to_str().ok())
                            .map(str::to_string);
                        axum::Json(serde_json::json!({
                            "id": "chatcmpl-test",
                            "object": "chat.completion",
                            "model": body["model"],
                            "choices": [{ "index": 0, "finish_reason": "stop",
                                "message": { "role": "assistant", "content": "hello from the worker" } }],
                            "usage": { "prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9 }
                        }))
                    },
                ),
            )
            .with_state(seen);
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind worker");
        let addr = listener.local_addr().expect("worker addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn cluster_master_routes_requests_to_a_worker() {
        let seen = Arc::new(std::sync::Mutex::new(WorkerSeen::default()));
        let worker_url = spawn_mock_worker(Arc::clone(&seen)).await;

        let mut cfg = AppConfig::default();
        cfg.server.api_key = Some("master-key".into());
        cfg.server.port = 0;
        cfg.cluster.enabled = true;
        cfg.cluster.serve_locally = true;
        cfg.cluster.nodes.push(enif_core::ClusterNode {
            replicate: Vec::new(),
            name: "gpu-2".into(),
            url: worker_url,
            api_key: Some(WORKER_KEY.into()),
            enabled: true,
        });
        let (auth, dir) = temp_auth();
        let controller = Controller::new(
            cfg,
            auth,
            ControllerOptions {
                persist_config: false,
            },
        );
        let state = controller.state();
        state.cluster.spawn_poller(Arc::clone(&state.config));
        let endpoint = controller
            .start_gateway(None)
            .await
            .expect("bind ephemeral server");
        let base = endpoint.trim_end_matches("/v1").to_string();
        let client = reqwest::Client::new();

        // The worker's model shows up in the master's model list once the node is polled.
        let mut listed = false;
        for _ in 0..POLL_ATTEMPTS {
            let models: Value = client
                .get(format!("{base}/v1/models"))
                .bearer_auth("master-key")
                .send()
                .await
                .expect("models")
                .json()
                .await
                .expect("json");
            listed = models["data"]
                .as_array()
                .is_some_and(|d| d.iter().any(|m| m["id"] == WORKER_MODEL));
            if listed {
                break;
            }
            tokio::time::sleep(POLL_STEP).await;
        }
        assert!(listed, "worker model is advertised by the master");

        // Display-name matching resolves to the worker's exact model id.
        let resp = client
            .post(format!("{base}/v1/chat/completions"))
            .bearer_auth("master-key")
            .json(&serde_json::json!({
                "model": "worker model",
                "messages": [{ "role": "user", "content": "hi" }]
            }))
            .send()
            .await
            .expect("chat");
        assert_eq!(resp.status(), 200);
        let body: Value = resp.json().await.expect("json");
        assert_eq!(
            body["choices"][0]["message"]["content"],
            "hello from the worker"
        );
        {
            let s = seen.lock().expect("seen");
            assert_eq!(s.requests, 1);
            assert_eq!(s.model.as_deref(), Some(WORKER_MODEL));
            assert_eq!(
                s.bearer.as_deref(),
                Some(format!("Bearer {WORKER_KEY}").as_str()),
                "the worker key is sent, not the client's"
            );
        }

        let logs = state.recent_logs();
        let entry = logs.first().expect("logged request");
        assert_eq!(entry.node.as_deref(), Some("gpu-2"));
        assert_eq!(entry.status, 200);
        assert!(entry.client.is_some(), "the caller is recorded");

        let stats = state.usage.report(usage::StatsRange::Day);
        assert_eq!(stats.totals.requests, 1);
        assert_eq!(stats.totals.prompt_tokens, 5);
        assert_eq!(stats.by_route[0].key, "gpu-2");
        assert_eq!(stats.by_model[0].key, WORKER_MODEL);

        let view = state.cluster.view(&controller.config().await).await;
        assert_eq!(view.nodes.len(), 1);
        assert_eq!(view.nodes[0].health, cluster::NodeHealth::Online);
        assert_eq!(view.nodes[0].forwarding, 0, "forwarding guard released");

        controller.shutdown().await;
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn convert_api_tools_rbac_and_plan_errors() {
        let mut cfg = AppConfig::default();
        cfg.server.port = 0;
        let (auth, dir) = temp_auth();
        cfg.runtime_dir = dir.join("runtime");
        cfg.models_dir = dir.join("models");
        std::fs::create_dir_all(&cfg.models_dir).expect("models dir");
        let controller = Controller::new(
            cfg,
            auth,
            ControllerOptions {
                persist_config: false,
            },
        );
        let endpoint = controller
            .start_gateway(None)
            .await
            .expect("bind ephemeral server");
        let base = endpoint.trim_end_matches("/v1").to_string();
        let client = reqwest::Client::new();

        // Create an admin user to end loopback trust, then mint an operator API key.
        let setup = client
            .post(format!("{base}/api/auth/setup"))
            .json(&serde_json::json!({ "username": "admin", "password": "password123" }))
            .send()
            .await
            .expect("setup");
        assert_eq!(setup.status(), 200);
        let cookie = setup
            .headers()
            .get("set-cookie")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(';').next())
            .expect("session cookie")
            .to_string();
        let me: Value = setup.json().await.expect("me");
        let csrf = me["csrf_token"].as_str().expect("csrf").to_string();

        let key: Value = client
            .post(format!("{base}/api/keys"))
            .header("cookie", &cookie)
            .header(auth::CSRF_HEADER, &csrf)
            .json(&serde_json::json!({ "name": "op", "scope": "operator" }))
            .send()
            .await
            .expect("create key")
            .json()
            .await
            .expect("key json");
        let op_key = key["secret"].as_str().expect("operator secret").to_string();

        // 1. GET /api/convert/tools returns all four tool entries.
        let tools: Value = client
            .get(format!("{base}/api/convert/tools"))
            .bearer_auth(&op_key)
            .send()
            .await
            .expect("tools")
            .json()
            .await
            .expect("tools json");
        assert!(tools.get("llama_quantize").is_some(), "{tools}");
        assert!(tools.get("llama_imatrix").is_some(), "{tools}");
        assert!(tools.get("gguf_converter").is_some(), "{tools}");
        assert!(tools.get("mlx_converter").is_some(), "{tools}");

        // 2. GET /api/convert returns null initially.
        let status: Value = client
            .get(format!("{base}/api/convert"))
            .bearer_auth(&op_key)
            .send()
            .await
            .expect("status")
            .json()
            .await
            .expect("status json");
        assert!(status.is_null(), "expected null initially, got {status}");

        // 3. POST /api/convert/tools/install with mlx_converter returns 400 off Apple Silicon.
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let install = client
                .post(format!("{base}/api/convert/tools/install"))
                .header("cookie", &cookie)
                .header(auth::CSRF_HEADER, &csrf)
                .json(&serde_json::json!({ "kind": "mlx_converter" }))
                .send()
                .await
                .expect("mlx install");
            assert_eq!(install.status(), 400);
        }

        // 4. Operator role gets 403 Forbidden for admin-only convert & plan request flags.
        let plan_local_dir = client
            .post(format!("{base}/api/convert/plan"))
            .bearer_auth(&op_key)
            .json(&serde_json::json!({
                "kind": "safetensors_to_gguf",
                "source": { "type": "local_dir", "path": dir.join("models") }
            }))
            .send()
            .await
            .expect("local_dir plan");
        assert_eq!(plan_local_dir.status(), 403);

        let plan_calib = client
            .post(format!("{base}/api/convert/plan"))
            .bearer_auth(&op_key)
            .json(&serde_json::json!({
                "kind": "quantize_gguf",
                "model_id": "missing-model",
                "imatrix": { "enabled": true, "calibration_file": dir.join("calib.txt") }
            }))
            .send()
            .await
            .expect("calib plan");
        assert_eq!(plan_calib.status(), 403);

        let local_dir_resp = client
            .post(format!("{base}/api/convert"))
            .bearer_auth(&op_key)
            .json(&serde_json::json!({
                "kind": "safetensors_to_gguf",
                "source": { "type": "local_dir", "path": dir.join("models") }
            }))
            .send()
            .await
            .expect("local_dir convert");
        assert_eq!(local_dir_resp.status(), 403);

        let calib_resp = client
            .post(format!("{base}/api/convert"))
            .bearer_auth(&op_key)
            .json(&serde_json::json!({
                "kind": "quantize_gguf",
                "model_id": "missing-model",
                "imatrix": { "enabled": true, "calibration_file": dir.join("calib.txt") }
            }))
            .send()
            .await
            .expect("calib convert");
        assert_eq!(calib_resp.status(), 403);

        let delete_src_resp = client
            .post(format!("{base}/api/convert"))
            .bearer_auth(&op_key)
            .json(&serde_json::json!({
                "kind": "quantize_gguf",
                "model_id": "missing-model",
                "delete_source": true
            }))
            .send()
            .await
            .expect("delete_source convert");
        assert_eq!(delete_src_resp.status(), 403);

        // 5. POST /api/convert/plan returns clean 404/400 on unknown model or invalid input.
        let plan_missing = client
            .post(format!("{base}/api/convert/plan"))
            .bearer_auth(&op_key)
            .json(&serde_json::json!({
                "kind": "quantize_gguf",
                "model_id": "does-not-exist"
            }))
            .send()
            .await
            .expect("plan missing");
        assert_eq!(plan_missing.status(), 404);

        let plan_bad = client
            .post(format!("{base}/api/convert/plan"))
            .bearer_auth(&op_key)
            .json(&serde_json::json!({
                "kind": "quantize_gguf",
                "model_id": "does-not-exist",
                "quant": "NOT_A_QUANT"
            }))
            .send()
            .await
            .expect("plan bad");
        assert_eq!(plan_bad.status(), 400);

        controller.shutdown().await;
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn extra_args_allowed_guards_rpc_and_mlx_distributed_for_non_admins() {
        use enif_core::{
            LoadPreset, MlxDistributedBackend, MlxDistributedConfig, MlxParallelStrategy, Role,
        };
        let saved = LoadPreset::default();
        let mut with_rpc = saved.clone();
        with_rpc.rpc_servers = vec!["10.0.0.2:50052".into()];
        assert!(!gateway::extra_args_allowed(
            Some(Role::Operator),
            &saved,
            &with_rpc
        ));
        assert!(!gateway::extra_args_allowed(None, &saved, &with_rpc));
        assert!(gateway::extra_args_allowed(
            Some(Role::Admin),
            &saved,
            &with_rpc
        ));
        // Operator may reuse already-saved rpc_servers.
        assert!(gateway::extra_args_allowed(
            Some(Role::Operator),
            &with_rpc,
            &with_rpc
        ));

        let mut with_mlx = saved.clone();
        with_mlx.mlx_distributed = Some(MlxDistributedConfig {
            enabled: true,
            backend: MlxDistributedBackend::Jaccl,
            strategy: MlxParallelStrategy::Tensor,
            hosts: Vec::new(),
            hostfile: Some("/etc/enif/hosts.json".into()),
        });
        assert!(!gateway::extra_args_allowed(
            Some(Role::Operator),
            &saved,
            &with_mlx
        ));
        assert!(gateway::extra_args_allowed(
            Some(Role::Admin),
            &saved,
            &with_mlx
        ));
        assert!(gateway::extra_args_allowed(
            Some(Role::Operator),
            &with_mlx,
            &with_mlx
        ));
    }

    #[tokio::test]
    async fn conversion_endpoints_forward_to_node_and_strip_node_field() {
        use axum::extract::State as AxumState;
        use axum::http::HeaderMap;
        use axum::routing::{get, post};
        use axum::{Json, Router};
        use enif_core::ClusterNode;
        use enif_hw::{GpuInfo, GpuVendor, HardwareSnapshot};
        use enif_runtime::{ModelPhase, ScheduledModel, SchedulerSnapshot};
        use std::sync::{Arc, Mutex};

        type MockState = (
            Arc<Mutex<Vec<serde_json::Value>>>,
            Arc<Mutex<Vec<Option<String>>>>,
        );
        let received_bodies: Arc<Mutex<Vec<serde_json::Value>>> = Arc::default();
        let received_auth: Arc<Mutex<Vec<Option<String>>>> = Arc::default();
        let worker_status = EnifStatusResponse {
            running: true,
            host: "127.0.0.1".into(),
            port: 0,
            cors_enabled: false,
            auth_enabled: true,
            jit_load: true,
            idle_ttl_secs: 0,
            local_models_count: 0,
            runtime: None,
            hardware: HardwareSnapshot {
                os: "macos".into(),
                arch: "aarch64".into(),
                cpu_brand: "Apple M6".into(),
                cpu_physical_cores: 12,
                cpu_logical_cores: 12,
                cpu_usage_percent: 0.0,
                cpu_details: Default::default(),
                ram_total_bytes: 32 * 1024 * 1024 * 1024,
                ram_used_bytes: 0,
                ram_available_bytes: 32 * 1024 * 1024 * 1024,
                gpus: vec![GpuInfo {
                    index: 0,
                    name: "Apple M6".into(),
                    vendor: GpuVendor::Apple,
                    vram_total_bytes: 32 * 1024 * 1024 * 1024,
                    vram_used_bytes: 0,
                    vram_free_bytes: 24 * 1024 * 1024 * 1024,
                    vram_budget_bytes: 24 * 1024 * 1024 * 1024,
                    is_integrated: true,
                    is_unified_memory: true,
                    supported_backends: vec![enif_core::BackendPreference::Metal],
                    details: Default::default(),
                }],
                recommended_backend: enif_core::BackendPreference::Metal,
            },
            slots: Vec::new(),
            scheduler: SchedulerSnapshot {
                models: vec![ScheduledModel {
                    placement: Default::default(),
                    model_id: "m".into(),
                    phase: ModelPhase::Ready,
                    in_flight: 0,
                    vram_bytes: 1,
                    pinned: false,
                    cpu_only: false,
                }],
                queue: Vec::new(),
                vram_budget_bytes: Some(24 * 1024 * 1024 * 1024),
                max_loaded_models: 1,
            },
            converter_tools: None,
        };
        let worker_app = Router::new()
            .route(
                "/enif/status",
                get({
                    let st = worker_status.clone();
                    move || async move { Json(st.clone()) }
                }),
            )
            .route("/enif/models", get(|| async { Json(serde_json::json!([])) }))
            .route(
                "/api/convert/tools",
                get({
                    let auth_log = received_auth.clone();
                    move |headers: HeaderMap| async move {
                        auth_log.lock().unwrap().push(
                            headers
                                .get("authorization")
                                .and_then(|v| v.to_str().ok())
                                .map(str::to_string),
                        );
                        Json(serde_json::json!({ "worker": true }))
                    }
                }),
            )
            .route(
                "/api/convert/plan",
                post(
                    |AxumState((bodies, auth_log)): AxumState<MockState>,
                     headers: HeaderMap,
                     Json(body): Json<serde_json::Value>| async move {
                        auth_log.lock().unwrap().push(
                            headers
                                .get("authorization")
                                .and_then(|v| v.to_str().ok())
                                .map(str::to_string),
                        );
                        bodies.lock().unwrap().push(body.clone());
                        Json(serde_json::json!({ "forwarded": true, "has_node": body.get("node").is_some() }))
                    },
                ),
            )
            .with_state((received_bodies.clone(), received_auth.clone()));

        let worker_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker_addr = worker_listener.local_addr().unwrap();
        let worker_task = tokio::spawn(async move {
            let _ = axum::serve(worker_listener, worker_app).await;
        });

        let (auth, dir) = temp_auth();
        let mut cfg = AppConfig {
            models_dir: dir.join("models"),
            runtime_dir: dir.join("runtime"),
            ..AppConfig::default()
        };
        cfg.server.port = 0;
        cfg.cluster.enabled = true;
        cfg.cluster.nodes = vec![
            ClusterNode {
                name: "mac-worker".into(),
                url: format!("http://{worker_addr}"),
                api_key: Some("worker-secret".into()),
                enabled: true,
                replicate: Vec::new(),
            },
            ClusterNode {
                name: "offline-worker".into(),
                url: "http://127.0.0.1:1".into(),
                api_key: None,
                enabled: false,
                replicate: Vec::new(),
            },
        ];
        std::fs::create_dir_all(&cfg.models_dir).unwrap();
        let controller = Controller::new(
            cfg,
            auth,
            ControllerOptions {
                persist_config: false,
            },
        );
        let state = controller.state();
        let poller = state.cluster.spawn_poller(Arc::clone(&state.config));
        let endpoint = controller
            .start_gateway(None)
            .await
            .expect("bind ephemeral server");
        let base = endpoint.trim_end_matches("/v1").to_string();
        let client = reqwest::Client::new();

        // Setup admin + operator key.
        let setup = client
            .post(format!("{base}/api/auth/setup"))
            .json(&serde_json::json!({ "username": "admin", "password": "test-password-123" }))
            .send()
            .await
            .unwrap();
        assert_eq!(setup.status(), 200);
        let cookie = setup
            .headers()
            .get("set-cookie")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(';').next())
            .expect("session cookie")
            .to_string();
        let body: serde_json::Value = setup.json().await.unwrap();
        let csrf = body["csrf_token"].as_str().unwrap().to_string();
        let key: serde_json::Value = client
            .post(format!("{base}/api/keys"))
            .header("cookie", &cookie)
            .header(auth::CSRF_HEADER, &csrf)
            .json(&serde_json::json!({ "name": "op", "scope": "operator" }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let op_key = key["secret"].as_str().unwrap().to_string();

        // Unknown node -> 404.
        let unknown = client
            .get(format!("{base}/api/convert/tools?node=no-such-node"))
            .bearer_auth(&op_key)
            .send()
            .await
            .unwrap();
        assert_eq!(unknown.status(), 404);

        // Disabled/offline node -> 503.
        let offline = client
            .get(format!("{base}/api/convert/tools?node=offline-worker"))
            .bearer_auth(&op_key)
            .send()
            .await
            .unwrap();
        assert_eq!(offline.status(), 503);

        // Operator cannot forward admin-only local_dir plan (blocked on master before forwarding).
        let blocked = client
            .post(format!("{base}/api/convert/plan"))
            .bearer_auth(&op_key)
            .json(&serde_json::json!({
                "node": "mac-worker",
                "kind": "safetensors_to_mlx",
                "source": { "type": "local_dir", "path": "/tmp/foo" }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(blocked.status(), 403);
        assert!(received_bodies.lock().unwrap().is_empty());

        // Bring mac-worker online by polling via ClusterManager's sync/poll loop.
        let mut online = false;
        for _ in 0..40 {
            if controller
                .state()
                .cluster
                .node_target("mac-worker")
                .await
                .is_some()
            {
                online = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        }
        assert!(online, "mac-worker did not come online in time");

        // Forwarded GET /api/convert/tools?node=mac-worker hits worker with Bearer token.
        let tools_http = client
            .get(format!("{base}/api/convert/tools?node=mac-worker"))
            .bearer_auth(&op_key)
            .send()
            .await
            .unwrap();
        assert_eq!(tools_http.status(), 200);
        let tools_resp: serde_json::Value = tools_http.json().await.unwrap();
        assert_eq!(tools_resp["worker"], true);

        // Forwarded POST /api/convert/plan strips `"node"` before sending to worker.
        let plan_http = client
            .post(format!("{base}/api/convert/plan"))
            .bearer_auth(&op_key)
            .json(&serde_json::json!({
                "node": "mac-worker",
                "kind": "safetensors_to_mlx",
                "source": { "type": "hugging_face", "repo_id": "Qwen/Qwen3-8B" }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(plan_http.status(), 200);
        let plan_resp: serde_json::Value = plan_http.json().await.unwrap();
        assert_eq!(plan_resp["forwarded"], true);
        assert_eq!(plan_resp["has_node"], false);
        assert_eq!(received_bodies.lock().unwrap().len(), 1);
        assert!(received_bodies.lock().unwrap()[0].get("node").is_none());
        assert!(
            received_auth
                .lock()
                .unwrap()
                .iter()
                .all(|a| a.as_deref() == Some("Bearer worker-secret"))
        );

        poller.abort();
        worker_task.abort();
        controller.shutdown().await;
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn ping_reflects_startup_state_on_main_and_health_listener() {
        let mut cfg = AppConfig::default();
        cfg.server.port = 0;
        let (auth, dir) = temp_auth();
        let controller = Controller::new(
            cfg,
            auth,
            ControllerOptions {
                persist_config: false,
            },
        );
        controller.state().set_startup_ready(false);
        let endpoint = controller.start_gateway(None).await.expect("gateway");
        let base = endpoint.trim_end_matches("/v1").to_string();
        let health_handle = start_health_server(controller.state().clone(), "127.0.0.1", 0)
            .await
            .expect("health listener");
        let health_base = format!("http://{}", health_handle.bound_addr);
        let client = reqwest::Client::new();

        for target in [&base, &health_base] {
            let initializing = client
                .get(format!("{target}/ping"))
                .send()
                .await
                .expect("ping init");
            assert_eq!(initializing.status(), 204);
            assert!(initializing.bytes().await.expect("body").is_empty());

            let health = client
                .get(format!("{target}/health"))
                .send()
                .await
                .expect("health");
            assert_eq!(health.status(), 200);
        }

        controller.state().set_startup_ready(true);
        for target in [&base, &health_base] {
            let ready = client
                .get(format!("{target}/ping"))
                .send()
                .await
                .expect("ping ready");
            assert_eq!(ready.status(), 200);
            let body: Value = ready.json().await.expect("json");
            assert_eq!(body["status"], "healthy");
        }

        controller.state().set_startup_failed(true);
        for target in [&base, &health_base] {
            let failed = client
                .get(format!("{target}/ping"))
                .send()
                .await
                .expect("ping failed");
            assert_eq!(failed.status(), 503);
            let body: Value = failed.json().await.expect("json");
            assert_eq!(body["status"], "error");
        }

        health_handle.stop();
        controller.shutdown().await;
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn cluster_register_enforces_flag_role_validation_and_idempotent_upsert() {
        let mut cfg = AppConfig::default();
        cfg.server.port = 0;
        let (auth, dir) = temp_auth();
        let (_, viewer_key) = auth
            .write(|d| Ok(d.create_api_key("viewer", auth::store::KeyScope::Viewer, None, None)))
            .expect("viewer key");
        let (_, operator_key) = auth
            .write(|d| {
                Ok(d.create_api_key("operator", auth::store::KeyScope::Operator, None, None))
            })
            .expect("operator key");
        let controller = Controller::new(
            cfg,
            auth,
            ControllerOptions {
                persist_config: false,
            },
        );
        let endpoint = controller.start_gateway(None).await.expect("gateway");
        let base = endpoint.trim_end_matches("/v1").to_string();
        let client = reqwest::Client::new();

        // Disabled by default -> 403 for operator.
        let disabled = client
            .post(format!("{base}/api/cluster/register"))
            .bearer_auth(&operator_key)
            .json(&serde_json::json!({ "name": "worker-1", "url": "http://10.0.0.2:1234" }))
            .send()
            .await
            .expect("disabled");
        assert_eq!(disabled.status(), 403);

        // Enable registration and seed a node with replicate entries.
        let mut cfg = controller.config().await;
        cfg.cluster.allow_worker_registration = true;
        cfg.cluster.nodes.push(enif_core::ClusterNode {
            replicate: vec!["model-a".into()],
            name: "worker-1".into(),
            url: "http://10.0.0.2:1234".into(),
            api_key: Some("existing-secret".into()),
            enabled: false,
        });
        controller.update_config(cfg).await.expect("config");

        // Viewer -> 403.
        let viewer = client
            .post(format!("{base}/api/cluster/register"))
            .bearer_auth(&viewer_key)
            .json(&serde_json::json!({ "name": "worker-2", "url": "http://10.0.0.3:1234" }))
            .send()
            .await
            .expect("viewer");
        assert_eq!(viewer.status(), 403);

        // Invalid name / URL -> 400.
        let bad_name = client
            .post(format!("{base}/api/cluster/register"))
            .bearer_auth(&operator_key)
            .json(&serde_json::json!({ "name": "bad name!", "url": "http://10.0.0.3:1234" }))
            .send()
            .await
            .expect("bad name");
        assert_eq!(bad_name.status(), 400);

        let bad_url = client
            .post(format!("{base}/api/cluster/register"))
            .bearer_auth(&operator_key)
            .json(&serde_json::json!({ "name": "worker-2", "url": "ftp://10.0.0.3:1234" }))
            .send()
            .await
            .expect("bad url");
        assert_eq!(bad_url.status(), 400);

        // Operator cannot redirect an existing node URL without providing a new api_key
        // (prevents leaking existing.api_key to an attacker-controlled host).
        let redirect_denied = client
            .post(format!("{base}/api/cluster/register"))
            .bearer_auth(&operator_key)
            .json(&serde_json::json!({ "name": "worker-1", "url": "http://10.0.0.9:1234/" }))
            .send()
            .await
            .expect("redirect denied");
        assert_eq!(redirect_denied.status(), 403);

        // Idempotent same-URL upsert preserves replicate and existing api_key when omitted.
        let upsert = client
            .post(format!("{base}/api/cluster/register"))
            .bearer_auth(&operator_key)
            .json(&serde_json::json!({ "name": "worker-1", "url": "http://10.0.0.2:1234/" }))
            .send()
            .await
            .expect("upsert");
        assert_eq!(upsert.status(), 200);
        let body: Value = upsert.json().await.expect("json");
        assert_eq!(body["ok"], true);
        assert_eq!(body["name"], "worker-1");
        assert_eq!(body["url"], "http://10.0.0.2:1234");
        assert!(body.get("api_key").is_none());

        // New worker registration with api_key stores it without echoing it.
        let added = client
            .post(format!("{base}/api/cluster/register"))
            .bearer_auth(&operator_key)
            .json(&serde_json::json!({
                "name": "worker-2",
                "url": "http://10.0.0.3:1234/",
                "api_key": "worker-gen-key"
            }))
            .send()
            .await
            .expect("added");
        assert_eq!(added.status(), 200);
        let body: Value = added.json().await.expect("json");
        assert!(body.get("api_key").is_none());

        let updated_cfg = controller.config().await;
        assert_eq!(updated_cfg.cluster.nodes.len(), 2);
        let w1 = updated_cfg
            .cluster
            .nodes
            .iter()
            .find(|n| n.name == "worker-1")
            .unwrap();
        assert!(w1.enabled);
        assert_eq!(w1.url, "http://10.0.0.2:1234");
        assert_eq!(w1.replicate, vec!["model-a"]);
        assert_eq!(w1.api_key.as_deref(), Some("existing-secret"));

        let w2 = updated_cfg
            .cluster
            .nodes
            .iter()
            .find(|n| n.name == "worker-2")
            .unwrap();
        assert!(w2.enabled);
        assert_eq!(w2.api_key.as_deref(), Some("worker-gen-key"));

        controller.shutdown().await;
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn responses_api_streaming_stateful_chaining_and_client_isolation() {
        use axum::extract::State;
        use axum::response::IntoResponse;
        use axum::routing::post;
        use enif_core::{ProviderConfig, ProviderKind};

        let seen_bodies: Arc<std::sync::Mutex<Vec<Value>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let mock_app = axum::Router::new()
            .route(
                "/v1/chat/completions",
                post(
                    |State(seen): State<Arc<std::sync::Mutex<Vec<Value>>>>,
                     axum::Json(b): axum::Json<Value>| async move {
                        seen.lock().expect("seen").push(b.clone());
                        let last = b["messages"]
                            .as_array()
                            .and_then(|m| m.last())
                            .and_then(|m| m.get("content"))
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        let stream = b["stream"].as_bool().unwrap_or(false);
                        if last == "fail-stream" {
                            let body = format!(
                                "data: {}\n\ndata: [DONE]\n\n",
                                serde_json::json!({ "error": { "message": "upstream blew up" } })
                            );
                            return ([("content-type", "text/event-stream")], body).into_response();
                        }
                        if last == "call-tool" && stream {
                            let chunks = [
                                serde_json::json!({ "id": "c", "model": b["model"], "choices": [{ "index": 0, "delta": { "tool_calls": [{ "index": 0, "id": "call_42", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\":" } }] } }] }),
                                serde_json::json!({ "id": "c", "model": b["model"], "choices": [{ "index": 0, "delta": { "tool_calls": [{ "index": 0, "function": { "arguments": "\"Tokyo\"}" } }] } }] }),
                                serde_json::json!({ "id": "c", "model": b["model"], "choices": [], "usage": { "prompt_tokens": 11, "completion_tokens": 6 } }),
                            ];
                            let body = format!(
                                "{}data: [DONE]\n\n",
                                chunks
                                    .iter()
                                    .map(|c| format!("data: {c}\n\n"))
                                    .collect::<String>()
                            );
                            return ([("content-type", "text/event-stream")], body).into_response();
                        }
                        if stream {
                            let chunks = [
                                serde_json::json!({ "id": "c", "model": b["model"], "choices": [{ "index": 0, "delta": { "reasoning_content": "plan." } }] }),
                                serde_json::json!({ "id": "c", "model": b["model"], "choices": [{ "index": 0, "delta": { "content": "Hel" } }] }),
                                serde_json::json!({ "id": "c", "model": b["model"], "choices": [{ "index": 0, "delta": { "content": "lo 🚀" } }] }),
                                serde_json::json!({ "id": "c", "model": b["model"], "choices": [], "usage": { "prompt_tokens": 8, "completion_tokens": 4 } }),
                            ];
                            let body = format!(
                                "{}data: [DONE]\n\n",
                                chunks
                                    .iter()
                                    .map(|c| format!("data: {c}\n\n"))
                                    .collect::<String>()
                            );
                            return ([("content-type", "text/event-stream")], body).into_response();
                        }
                        axum::Json(serde_json::json!({
                            "id": "chat_1",
                            "object": "chat.completion",
                            "model": b["model"],
                            "choices": [{
                                "index": 0,
                                "finish_reason": "stop",
                                "message": { "role": "assistant", "content": format!("echo:{last}") }
                            }],
                            "usage": { "prompt_tokens": 6, "completion_tokens": 3 }
                        }))
                        .into_response()
                    },
                ),
            )
            .with_state(Arc::clone(&seen_bodies));
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
        let mock_url = format!("http://{}/v1", listener.local_addr().expect("addr"));
        let mock_task = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        let mut cfg = AppConfig::default();
        cfg.server.port = 0;
        cfg.auth.require_api_key = true;
        cfg.providers = vec![ProviderConfig {
            name: "oai".into(),
            kind: ProviderKind::OpenAi,
            base_url: mock_url,
            api_key: Some("pk".into()),
            ..ProviderConfig::default()
        }];
        let (auth, dir) = temp_auth();
        let (_, key_alice) = auth
            .write(|d| Ok(d.create_api_key("alice", auth::store::KeyScope::Inference, None, None)))
            .expect("alice key");
        let (_, key_bob) = auth
            .write(|d| Ok(d.create_api_key("bob", auth::store::KeyScope::Inference, None, None)))
            .expect("bob key");
        let controller = Controller::new(
            cfg,
            auth,
            ControllerOptions {
                persist_config: false,
            },
        );
        let endpoint = controller.start_gateway(None).await.expect("gateway");
        let client = reqwest::Client::new();

        // 1. Streaming text + reasoning response (stored by default).
        let sse_text = client
            .post(format!("{endpoint}/responses"))
            .bearer_auth(&key_alice)
            .json(&serde_json::json!({
                "model": "oai/m",
                "instructions": "Be brief",
                "input": "turn one",
                "stream": true
            }))
            .send()
            .await
            .expect("stream text")
            .text()
            .await
            .expect("body");
        let mut parser = translate::SseParser::default();
        let mut events = parser.feed(sse_text.as_bytes());
        events.extend(parser.finish());
        let event_names: Vec<&str> = events.iter().filter_map(|e| e.event.as_deref()).collect();
        for required in [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.reasoning_text.delta",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ] {
            assert!(
                event_names.contains(&required),
                "missing {required}: {event_names:?}"
            );
        }
        let completed = events
            .iter()
            .find(|e| e.event.as_deref() == Some("response.completed"))
            .unwrap()
            .parse_json()
            .unwrap();
        let r1_id = completed["response"]["id"].as_str().unwrap().to_string();
        assert_eq!(completed["response"]["output_text"], "Hello 🚀");
        assert_eq!(completed["response"]["usage"]["input_tokens"], 8);
        assert_eq!(completed["response"]["usage"]["output_tokens"], 4);

        // 2. Streaming function_call tool deltas.
        let tool_sse = client
            .post(format!("{endpoint}/responses"))
            .bearer_auth(&key_alice)
            .json(&serde_json::json!({
                "model": "oai/m",
                "input": "call-tool",
                "stream": true
            }))
            .send()
            .await
            .expect("stream tool")
            .text()
            .await
            .expect("body");
        let mut parser = translate::SseParser::default();
        let mut tool_events = parser.feed(tool_sse.as_bytes());
        tool_events.extend(parser.finish());
        assert!(
            tool_events
                .iter()
                .any(|e| e.event.as_deref() == Some("response.function_call_arguments.delta"))
        );
        let args_done = tool_events
            .iter()
            .find(|e| e.event.as_deref() == Some("response.function_call_arguments.done"))
            .unwrap()
            .parse_json()
            .unwrap();
        assert_eq!(args_done["name"], "get_weather");
        assert_eq!(args_done["arguments"], "{\"city\":\"Tokyo\"}");

        // 3. Streaming error emits response.failed and does not store.
        let err_sse = client
            .post(format!("{endpoint}/responses"))
            .bearer_auth(&key_alice)
            .json(&serde_json::json!({
                "model": "oai/m",
                "input": "fail-stream",
                "stream": true
            }))
            .send()
            .await
            .expect("stream err")
            .text()
            .await
            .expect("body");
        assert!(err_sse.contains("event: response.failed"), "{err_sse}");
        assert!(err_sse.contains("upstream blew up"), "{err_sse}");
        assert!(!err_sse.contains("event: response.completed"), "{err_sse}");

        // 4. Multi-turn chaining via previous_response_id.
        let r2_resp: Value = client
            .post(format!("{endpoint}/responses"))
            .bearer_auth(&key_alice)
            .json(&serde_json::json!({
                "model": "oai/m",
                "previous_response_id": r1_id,
                "input": "turn two"
            }))
            .send()
            .await
            .expect("turn 2")
            .json()
            .await
            .expect("json");
        let r2_id = r2_resp["id"].as_str().unwrap().to_string();
        assert_eq!(r2_resp["previous_response_id"], r1_id);
        assert_eq!(r2_resp["output_text"], "echo:turn two");
        {
            let seen = seen_bodies.lock().expect("seen");
            let turn2_sent = seen.last().unwrap();
            let msgs = turn2_sent["messages"].as_array().unwrap();
            assert_eq!(
                msgs[0],
                serde_json::json!({ "role": "system", "content": "Be brief" })
            );
            assert_eq!(
                msgs[1],
                serde_json::json!({ "role": "user", "content": "turn one" })
            );
            assert_eq!(
                msgs[2],
                serde_json::json!({ "role": "assistant", "content": "Hello 🚀" })
            );
            assert_eq!(
                msgs[3],
                serde_json::json!({ "role": "user", "content": "turn two" })
            );
        }

        // 5. Client isolation: bob gets 404 on alice's response for GET, chaining, and DELETE.
        let bob_get = client
            .get(format!("{endpoint}/responses/{r1_id}"))
            .bearer_auth(&key_bob)
            .send()
            .await
            .expect("bob get");
        assert_eq!(bob_get.status(), 404);
        let bob_chain = client
            .post(format!("{endpoint}/responses"))
            .bearer_auth(&key_bob)
            .json(&serde_json::json!({
                "model": "oai/m",
                "previous_response_id": r1_id,
                "input": "hijack"
            }))
            .send()
            .await
            .expect("bob chain");
        assert_eq!(bob_chain.status(), 404);
        let bob_del = client
            .delete(format!("{endpoint}/responses/{r1_id}"))
            .bearer_auth(&key_bob)
            .send()
            .await
            .expect("bob del");
        assert_eq!(bob_del.status(), 404);

        // 6. store: false is not persisted.
        let ephemeral: Value = client
            .post(format!("{endpoint}/responses"))
            .bearer_auth(&key_alice)
            .json(&serde_json::json!({
                "model": "oai/m",
                "input": "forget me",
                "store": false
            }))
            .send()
            .await
            .expect("ephemeral")
            .json()
            .await
            .expect("json");
        let eph_id = ephemeral["id"].as_str().unwrap();
        let eph_get = client
            .get(format!("{endpoint}/responses/{eph_id}"))
            .bearer_auth(&key_alice)
            .send()
            .await
            .expect("eph get");
        assert_eq!(eph_get.status(), 404);

        // 7. GET and DELETE by owner succeed; subsequent GET returns 404.
        let alice_get = client
            .get(format!("{endpoint}/responses/{r2_id}"))
            .bearer_auth(&key_alice)
            .send()
            .await
            .expect("alice get");
        assert_eq!(alice_get.status(), 200);
        let fetched: Value = alice_get.json().await.expect("json");
        assert_eq!(fetched["id"], r2_id);
        assert_eq!(fetched["output_text"], "echo:turn two");

        let alice_del = client
            .delete(format!("{endpoint}/responses/{r2_id}"))
            .bearer_auth(&key_alice)
            .send()
            .await
            .expect("alice del");
        assert_eq!(alice_del.status(), 200);
        let del_body: Value = alice_del.json().await.expect("json");
        assert_eq!(del_body["deleted"], true);
        let after_del = client
            .get(format!("{endpoint}/responses/{r2_id}"))
            .bearer_auth(&key_alice)
            .send()
            .await
            .expect("after del");
        assert_eq!(after_del.status(), 404);

        // 8. Richer request mapping reaches upstream chat completion body.
        let rich = client
            .post(format!("{endpoint}/responses"))
            .bearer_auth(&key_alice)
            .json(&serde_json::json!({
                "model": "oai/m",
                "input": [
                    { "role": "developer", "content": [{ "type": "input_text", "text": "Dev rule" }] },
                    { "role": "user", "content": [
                        { "type": "input_text", "text": "Describe" },
                        { "type": "input_image", "image_url": "https://example.com/a.png" }
                    ]},
                    { "role": "assistant", "content": [{ "type": "output_text", "text": "Prev" }] },
                    { "role": "user", "content": "Next" }
                ],
                "top_p": 0.75,
                "tool_choice": { "type": "function", "name": "lookup" },
                "text": { "format": { "type": "json_object" } }
            }))
            .send()
            .await
            .expect("rich");
        assert_eq!(rich.status(), 200);
        {
            let seen = seen_bodies.lock().expect("seen");
            let sent = seen.last().unwrap();
            assert_eq!(sent["top_p"], 0.75);
            assert_eq!(
                sent["response_format"],
                serde_json::json!({ "type": "json_object" })
            );
            assert_eq!(
                sent["tool_choice"],
                serde_json::json!({ "type": "function", "function": { "name": "lookup" } })
            );
            assert_eq!(sent["messages"][0]["role"], "developer");
            assert_eq!(sent["messages"][1]["content"][1]["type"], "image_url");
            assert_eq!(
                sent["messages"][1]["content"][1]["image_url"]["url"],
                "https://example.com/a.png"
            );
            assert_eq!(
                sent["messages"][2]["content"][0],
                serde_json::json!({ "type": "text", "text": "Prev" })
            );
        }

        mock_task.abort();
        controller.shutdown().await;
        let _ = std::fs::remove_dir_all(dir);
    }
}
