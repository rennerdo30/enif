//! Enif HTTP server: OpenAI-compatible gateway, management API, web UI and authentication.

mod api;
pub mod auth;
pub mod cluster;
pub mod control;
mod gateway;
// Protocol translators; the Anthropic and Gemini parts are wired up by the provider layer.
#[allow(dead_code)]
mod translate;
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
                }],
                recommended_backend: enif_core::BackendPreference::Cuda,
            },
            slots: Vec::new(),
            scheduler: SchedulerSnapshot {
                models: vec![ScheduledModel {
                    model_id: WORKER_MODEL.into(),
                    phase: ModelPhase::Ready,
                    in_flight: 0,
                    vram_bytes: 6 * GIB,
                }],
                queue: Vec::new(),
                vram_budget_bytes: Some(22 * GIB),
                max_loaded_models: 2,
            },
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
}
