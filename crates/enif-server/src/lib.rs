//! Enif HTTP server: OpenAI-compatible gateway, management API, web UI and authentication.

mod api;
pub mod auth;
pub mod control;
mod gateway;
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
}
