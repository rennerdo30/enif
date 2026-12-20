//! Management REST API (`/api/*`) and server-sent event stream for the web UI.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use axum::extract::{ConnectInfo, FromRequestParts, Path, Query, State};
use axum::http::request::Parts;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Redirect, Response};
use axum::routing::{delete, get, patch, post};
use axum::{Json, Router};
use chrono::{Duration as ChronoDuration, Utc};
use enif_core::{
    AppConfig, BackendPreference, LoadPreset, QuantPlanEstimate, Role, SafetensorsSource,
    VramEstimate, estimate_model_vram,
};
use enif_hf::{
    HfGgufOption, HfSafetensorsRepoInfo, HfSearchDirection, HfSearchFormat, HfSearchSort,
};
use enif_runtime::ConverterToolKind;
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::auth::store::{ApiKey, KeyScope, StoreError, normalize_allowed_models};
use crate::auth::{
    AuthError, ClientInfo, NewSession, OIDC_STATE_COOKIE, Principal, PublicUser, SESSION_COOKIE,
    cookie_value, set_cookie,
};
use crate::control::{ControlEvent, Controller};
use crate::converter::{ConvertError, ConvertJobStatus, ConvertPlanRequest, ConvertRequest};
use crate::gateway::extra_args_allowed;
use crate::tuner::{TuneError, TuneStatus};
use crate::usage::{StatsRange, StatsReport};

/// Signed-in event streams re-check their credentials this often.
const SSE_REAUTH_INTERVAL: Duration = Duration::from_secs(30);
const SSE_KEEPALIVE: Duration = Duration::from_secs(15);
const OIDC_STATE_COOKIE_MAX_AGE_SECS: i64 = 600;
const OIDC_CALLBACK_PATH: &str = "/api/auth/oidc/callback";
const MAX_KEY_EXPIRY_DAYS: i64 = 3650;

pub fn routes(controller: Controller) -> Router {
    Router::new()
        .route("/api/auth/status", get(auth_status))
        .route("/api/auth/setup", post(auth_setup))
        .route("/api/auth/login", post(auth_login))
        .route("/api/auth/logout", post(auth_logout))
        .route("/api/auth/me", get(auth_me))
        .route("/api/auth/password", post(auth_password))
        .route("/api/auth/oidc/login", get(oidc_login))
        .route(OIDC_CALLBACK_PATH, get(oidc_callback))
        .route("/api/state", get(state_snapshot))
        .route("/api/events", get(events))
        .route("/api/config", get(get_config).put(put_config))
        .route("/api/gateway/restart", post(restart_gateway))
        .route("/api/models/rescan", post(rescan_models))
        .route("/api/models/import", post(import_model))
        .route("/api/models/load", post(load_model))
        .route("/api/models/unload", post(unload_model))
        .route("/api/presets", post(save_preset))
        .route("/api/presets/estimate", post(estimate_preset))
        .route(
            "/api/tune",
            get(tune_status).post(start_tune).delete(stop_tune),
        )
        .route("/api/tune/apply", post(apply_tune))
        .route("/api/logs", delete(clear_logs))
        .route("/api/stats.csv", get(usage_csv))
        .route("/api/stats", get(usage_stats).delete(clear_usage_stats))
        .route("/api/hf/search", get(hf_search))
        .route("/api/hf/files", get(hf_files))
        .route(
            "/api/downloads",
            get(list_downloads)
                .post(start_download)
                .delete(clear_downloads),
        )
        .route("/api/downloads/{id}/{action}", post(download_action))
        .route("/api/runtime/install", post(install_runtime))
        .route("/api/runtime/rollback", post(rollback_runtime))
        .route("/api/convert/tools", get(convert_tools))
        .route("/api/convert/tools/install", post(install_convert_tool))
        .route("/api/convert/plan", post(plan_convert))
        .route("/api/convert/hf", get(convert_hf_info))
        .route(
            "/api/convert",
            get(convert_status)
                .post(start_convert)
                .delete(cancel_convert),
        )
        .route("/api/users", get(list_users).post(create_user))
        .route("/api/users/{id}", patch(update_user).delete(delete_user))
        .route("/api/keys", get(list_keys).post(create_key))
        .route("/api/keys/{id}", patch(update_key).delete(revoke_key))
        .route("/api/cluster", get(cluster_view).put(cluster_settings))
        .route("/api/providers", get(list_providers).post(add_provider))
        .route("/api/providers/discover", post(discover_provider_models))
        .route(
            "/api/providers/{name}",
            patch(update_provider).delete(remove_provider),
        )
        .route("/api/scheduler/history", get(scheduler_history))
        .route("/api/routing/simulate", post(simulate_route))
        .route("/api/routing/presets", get(list_presets).put(save_presets))
        .route("/api/variants", post(add_variant))
        .route("/api/variants/{*id}", delete(remove_variant))
        .route("/api/cluster/replicas", post(receive_replica))
        .route("/api/cluster/register", post(register_worker))
        .route("/api/cluster/nodes", post(add_node))
        .route(
            "/api/cluster/nodes/{name}",
            patch(update_node).delete(remove_node),
        )
        .route("/api/cluster/test", post(test_node))
        .with_state(controller)
}

// ---------------------------------------------------------------------------
// Errors and extractors
// ---------------------------------------------------------------------------

pub struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, message)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({ "error": self.message }))).into_response()
    }
}

impl From<AuthError> for ApiError {
    fn from(err: AuthError) -> Self {
        let status = match &err {
            AuthError::Unauthenticated | AuthError::InvalidApiKey | AuthError::BadCredentials => {
                StatusCode::UNAUTHORIZED
            }
            AuthError::Forbidden
            | AuthError::Csrf
            | AuthError::LocalLoginDisabled
            | AuthError::BadSetupToken => StatusCode::FORBIDDEN,
            AuthError::RateLimited => StatusCode::TOO_MANY_REQUESTS,
            AuthError::SetupComplete => StatusCode::CONFLICT,
            AuthError::Store(e) => return Self::from(StoreErrorRef(e)),
            AuthError::Oidc(_) => StatusCode::BAD_GATEWAY,
        };
        Self::new(status, err.to_string())
    }
}

struct StoreErrorRef<'a>(&'a StoreError);

impl From<StoreErrorRef<'_>> for ApiError {
    fn from(StoreErrorRef(err): StoreErrorRef<'_>) -> Self {
        let status = match err {
            StoreError::UserExists(_) => StatusCode::CONFLICT,
            StoreError::UserNotFound | StoreError::KeyNotFound => StatusCode::NOT_FOUND,
            StoreError::InvalidUsername
            | StoreError::WeakPassword
            | StoreError::LastAdmin
            | StoreError::InvalidModelPattern => StatusCode::BAD_REQUEST,
            StoreError::Locked => StatusCode::SERVICE_UNAVAILABLE,
            StoreError::Io(_) | StoreError::Parse(_) | StoreError::Hash => {
                tracing::error!("Auth store error: {err}");
                StatusCode::INTERNAL_SERVER_ERROR
            }
        };
        Self::new(status, err.to_string())
    }
}

impl From<StoreError> for ApiError {
    fn from(err: StoreError) -> Self {
        Self::from(StoreErrorRef(&err))
    }
}

impl From<ConvertError> for ApiError {
    fn from(err: ConvertError) -> Self {
        let status = match &err {
            ConvertError::AlreadyRunning | ConvertError::ServerBusy => StatusCode::CONFLICT,
            ConvertError::NotFound(_) => StatusCode::NOT_FOUND,
            ConvertError::BadRequest(_)
            | ConvertError::ToolMissing(_)
            | ConvertError::Unsupported(_)
            | ConvertError::InsufficientDiskSpace { .. } => StatusCode::BAD_REQUEST,
            ConvertError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        Self::new(status, err.to_string())
    }
}

type ApiResult<T> = Result<T, ApiError>;

/// Network facts of the caller (no authentication).
struct Client(ClientInfo);

impl FromRequestParts<Controller> for Client {
    type Rejection = ApiError;

    async fn from_request_parts(parts: &mut Parts, state: &Controller) -> Result<Self, ApiError> {
        let peer = peer_addr(parts)?;
        let cfg = state.state().config.read().await;
        Ok(Self(ClientInfo::from_request(
            peer,
            &parts.headers,
            &cfg.web,
        )))
    }
}

/// Authenticated caller (session, API key, proxy identity or first-run loopback trust).
struct Authed(Principal);

impl FromRequestParts<Controller> for Authed {
    type Rejection = ApiError;

    async fn from_request_parts(parts: &mut Parts, state: &Controller) -> Result<Self, ApiError> {
        let peer = peer_addr(parts)?;
        let (principal, _) = state
            .state()
            .principal(&parts.method, &parts.headers, peer)
            .await?;
        Ok(Self(principal))
    }
}

fn peer_addr(parts: &Parts) -> Result<SocketAddr, ApiError> {
    parts
        .extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|c| c.0)
        .ok_or_else(|| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "missing peer address"))
}

fn ok() -> Json<Value> {
    Json(json!({ "ok": true }))
}

// ---------------------------------------------------------------------------
// Authentication
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct Me {
    user: Option<PublicUser>,
    username: String,
    role: Option<Role>,
    source: crate::auth::AuthSource,
    csrf_token: Option<String>,
}

fn me_from(controller: &Controller, principal: &Principal) -> Me {
    let user = principal
        .user_id
        .and_then(|id| controller.auth().read(|d| d.user(id).map(PublicUser::from)));
    Me {
        user,
        username: principal.username.clone(),
        role: principal.role,
        source: principal.source,
        csrf_token: principal.csrf_token.clone(),
    }
}

/// JSON body plus `Set-Cookie` for a freshly created session.
fn session_response(user: &PublicUser, session: NewSession, client: &ClientInfo) -> Response {
    let cookie = set_cookie(
        SESSION_COOKIE,
        &session.token,
        session.max_age_secs,
        client.https,
    );
    let body = Json(Me {
        user: Some(user.clone()),
        username: user.username.clone(),
        role: Some(user.role),
        source: crate::auth::AuthSource::Session,
        csrf_token: Some(session.csrf_token),
    });
    let mut resp = body.into_response();
    if let Ok(value) = HeaderValue::from_str(&cookie) {
        resp.headers_mut().append(header::SET_COOKIE, value);
    }
    resp
}

async fn auth_status(
    State(c): State<Controller>,
    Client(client): Client,
    method: axum::http::Method,
    headers: HeaderMap,
) -> Json<Value> {
    let cfg = c.config().await;
    let setup_required = !c.auth().has_users();
    let me = c
        .auth()
        .authenticate(&method, &headers, &client, &cfg)
        .ok()
        .flatten()
        .map(|p| me_from(&c, &p));
    Json(json!({
        "setup_required": setup_required,
        "setup_requires_token": setup_required && !client.direct_loopback,
        "local_login": cfg.auth.local_login,
        "oidc": cfg.auth.oidc.enabled.then(|| json!({ "name": cfg.auth.oidc.display_name })),
        "proxy": cfg.auth.proxy.enabled,
        "me": me,
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

#[derive(Deserialize)]
struct SetupRequest {
    username: String,
    password: String,
    #[serde(default)]
    token: Option<String>,
}

async fn auth_setup(
    State(c): State<Controller>,
    Client(client): Client,
    Json(req): Json<SetupRequest>,
) -> ApiResult<Response> {
    let cfg = c.config().await;
    let (user, session) = c.auth().complete_setup(
        &req.username,
        &req.password,
        req.token.as_deref(),
        &client,
        &cfg,
    )?;
    Ok(session_response(&user, session, &client))
}

#[derive(Deserialize)]
struct LoginRequest {
    username: String,
    password: String,
}

async fn auth_login(
    State(c): State<Controller>,
    Client(client): Client,
    Json(req): Json<LoginRequest>,
) -> ApiResult<Response> {
    let cfg = c.config().await;
    let (user, session) = c
        .auth()
        .login_password(&req.username, &req.password, &client, &cfg)?;
    Ok(session_response(&user, session, &client))
}

async fn auth_logout(
    State(c): State<Controller>,
    Client(client): Client,
    headers: HeaderMap,
) -> Response {
    c.auth().end_session(&headers);
    let mut resp = ok().into_response();
    if let Ok(v) = HeaderValue::from_str(&set_cookie(SESSION_COOKIE, "", 0, client.https)) {
        resp.headers_mut().append(header::SET_COOKIE, v);
    }
    resp
}

async fn auth_me(State(c): State<Controller>, Authed(p): Authed) -> Json<Me> {
    Json(me_from(&c, &p))
}

#[derive(Deserialize)]
struct PasswordRequest {
    #[serde(default)]
    current: String,
    new: String,
}

async fn auth_password(
    State(c): State<Controller>,
    Authed(p): Authed,
    Client(client): Client,
    Json(req): Json<PasswordRequest>,
) -> ApiResult<Response> {
    let user_id = p
        .user_id
        .filter(|_| p.source == crate::auth::AuthSource::Session)
        .ok_or_else(|| {
            ApiError::bad_request("Only signed-in accounts can change their password")
        })?;
    let cfg = c.config().await;
    let session = c
        .auth()
        .change_own_password(user_id, &req.current, &req.new, &cfg)?;
    let user = c
        .auth()
        .read(|d| d.user(user_id).map(PublicUser::from))
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "User not found"))?;
    Ok(session_response(&user, session, &client))
}

/// Only same-site relative paths are allowed as post-login destinations.
/// Allows only plain same-site paths: a leading single `/` and URL-safe characters. Control
/// characters (which browsers strip, turning `/\t/evil` into `//evil`) and backslashes are refused.
fn safe_next(next: Option<String>) -> Option<String> {
    next.filter(|n| {
        n.starts_with('/')
            && !n.starts_with("//")
            && n.chars().all(|c| {
                c.is_ascii_alphanumeric()
                    || matches!(c, '/' | '-' | '_' | '.' | '~' | '?' | '=' | '&' | '#' | '%')
            })
    })
}

fn external_base_url(cfg: &AppConfig, headers: &HeaderMap, client: &ClientInfo) -> String {
    if let Some(url) = cfg
        .web
        .public_url
        .as_deref()
        .map(str::trim)
        .filter(|u| !u.is_empty())
    {
        return url.trim_end_matches('/').to_string();
    }
    let host = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("localhost");
    let scheme = if client.https { "https" } else { "http" };
    format!("{scheme}://{host}")
}

#[derive(Deserialize)]
struct OidcLoginQuery {
    next: Option<String>,
}

async fn oidc_login(
    State(c): State<Controller>,
    Client(client): Client,
    headers: HeaderMap,
    Query(q): Query<OidcLoginQuery>,
) -> Response {
    let cfg = c.config().await;
    let redirect_uri = format!(
        "{}{OIDC_CALLBACK_PATH}",
        external_base_url(&cfg, &headers, &client)
    );
    match c
        .auth()
        .oidc_begin(&cfg, &redirect_uri, safe_next(q.next))
        .await
    {
        Ok((url, state)) => {
            let mut resp = Redirect::to(&url).into_response();
            let cookie = set_cookie(
                OIDC_STATE_COOKIE,
                &state,
                OIDC_STATE_COOKIE_MAX_AGE_SECS,
                client.https,
            );
            if let Ok(v) = HeaderValue::from_str(&cookie) {
                resp.headers_mut().append(header::SET_COOKIE, v);
            }
            resp
        }
        Err(err) => login_error_redirect(&err.to_string()),
    }
}

#[derive(Deserialize)]
struct OidcCallbackQuery {
    code: Option<String>,
    state: Option<String>,
    error: Option<String>,
    error_description: Option<String>,
}

fn login_error_redirect(message: &str) -> Response {
    let mut url = reqwest::Url::parse("http://enif.invalid/login").expect("static URL parses");
    url.query_pairs_mut().append_pair("error", message);
    let relative = format!("/login?{}", url.query().unwrap_or_default());
    Redirect::to(&relative).into_response()
}

async fn oidc_callback(
    State(c): State<Controller>,
    Client(client): Client,
    headers: HeaderMap,
    Query(q): Query<OidcCallbackQuery>,
) -> Response {
    if let Some(err) = q.error {
        return login_error_redirect(&q.error_description.unwrap_or(err));
    }
    let (Some(code), Some(state)) = (q.code, q.state) else {
        return login_error_redirect("The identity provider returned no authorization code");
    };
    let cfg = c.config().await;
    let browser_state = cookie_value(&headers, OIDC_STATE_COOKIE);
    match c
        .auth()
        .oidc_complete(&cfg, &code, &state, browser_state.as_deref())
        .await
    {
        Ok((_, session, next)) => {
            let mut resp = Redirect::to(&next.unwrap_or_else(|| "/".to_string())).into_response();
            for cookie in [
                set_cookie(
                    SESSION_COOKIE,
                    &session.token,
                    session.max_age_secs,
                    client.https,
                ),
                set_cookie(OIDC_STATE_COOKIE, "", 0, client.https),
            ] {
                if let Ok(v) = HeaderValue::from_str(&cookie) {
                    resp.headers_mut().append(header::SET_COOKIE, v);
                }
            }
            resp
        }
        Err(err) => {
            tracing::warn!("Single sign-on failed: {err}");
            login_error_redirect(&err.to_string())
        }
    }
}

// ---------------------------------------------------------------------------
// State and events
// ---------------------------------------------------------------------------

async fn state_snapshot(State(c): State<Controller>, Authed(p): Authed) -> ApiResult<Json<Value>> {
    p.require(Role::Viewer)?;
    let snapshot = c.snapshot().await;
    let cfg = c.config().await;
    Ok(Json(json!({
        "snapshot": snapshot,
        "config": redacted_config(&cfg, &c),
        "me": me_from(&c, &p),
    })))
}

async fn events(
    State(c): State<Controller>,
    Authed(p): Authed,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    method: axum::http::Method,
    headers: HeaderMap,
) -> ApiResult<Sse<impl Stream<Item = Result<Event, Infallible>>>> {
    p.require(Role::Viewer)?;
    struct StreamState {
        controller: Controller,
        rx: tokio::sync::broadcast::Receiver<ControlEvent>,
        method: axum::http::Method,
        headers: HeaderMap,
        peer: SocketAddr,
        checked: Instant,
    }
    let initial = StreamState {
        rx: c.subscribe(),
        controller: c,
        method,
        headers,
        peer,
        checked: Instant::now(),
    };
    let stream = futures_util::stream::unfold(initial, |mut st| async move {
        loop {
            let event = match st.rx.recv().await {
                Ok(e) => e,
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
            };
            if st.checked.elapsed() >= SSE_REAUTH_INTERVAL {
                let still_valid = st
                    .controller
                    .state()
                    .principal(&st.method, &st.headers, st.peer)
                    .await
                    .is_ok_and(|(p, _)| p.require(Role::Viewer).is_ok());
                if !still_valid {
                    return None;
                }
                st.checked = Instant::now();
            }
            let data = serde_json::to_string(&event).unwrap_or_else(|_| "{}".to_string());
            return Some((Ok(Event::default().data(data)), st));
        }
    });
    Ok(Sse::new(stream).keep_alive(KeepAlive::new().interval(SSE_KEEPALIVE)))
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct SecretFlags {
    hf_token: bool,
    api_key: bool,
    oidc_client_secret: bool,
}

/// Configuration with secrets removed, plus which secrets are set.
fn redacted_config(cfg: &AppConfig, c: &Controller) -> Value {
    let mut clean = cfg.clone();
    let flags = SecretFlags {
        hf_token: clean.hf_token.take().is_some_and(|s| !s.is_empty()),
        api_key: clean.server.api_key.take().is_some_and(|s| !s.is_empty()),
        oidc_client_secret: clean.auth.oidc.effective_client_secret().is_some(),
    };
    clean.auth.oidc.client_secret = None;
    for provider in &mut clean.providers {
        provider.api_key = None;
    }
    for node in &mut clean.cluster.nodes {
        node.api_key = None;
    }
    json!({
        "config": clean,
        "secrets": flags,
        "inference_auth_required": c.auth().inference_auth_required(cfg),
    })
}

async fn get_config(State(c): State<Controller>, Authed(p): Authed) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    Ok(Json(redacted_config(&c.config().await, &c)))
}

/// `None` keeps the stored secret, `""` clears it, anything else replaces it.
#[derive(Deserialize, Default)]
struct SecretUpdates {
    hf_token: Option<String>,
    api_key: Option<String>,
    oidc_client_secret: Option<String>,
}

#[derive(Deserialize)]
struct ConfigUpdate {
    config: AppConfig,
    #[serde(default)]
    secrets: SecretUpdates,
}

fn merge_secret(update: Option<String>, current: Option<String>) -> Option<String> {
    match update {
        None => current,
        Some(v) if v.trim().is_empty() => None,
        Some(v) => Some(v.trim().to_string()),
    }
}

async fn put_config(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(update): Json<ConfigUpdate>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let current = c.config().await;
    let mut cfg = update.config;
    cfg.hf_token = merge_secret(update.secrets.hf_token, current.hf_token.clone());
    cfg.server.api_key = merge_secret(update.secrets.api_key, current.server.api_key.clone());
    cfg.auth.oidc.client_secret = merge_secret(
        update.secrets.oidc_client_secret,
        current.auth.oidc.client_secret.clone(),
    );
    // Nodes (and their keys) are managed through /api/cluster, never through the settings form.
    cfg.cluster = current.cluster.clone();
    // Providers (with their keys) and presets have their own endpoints.
    cfg.providers = current.providers.clone();
    cfg.presets = current.presets.clone();
    if !cfg.auth.local_login && !cfg.auth.oidc.enabled && !cfg.auth.proxy.enabled {
        return Err(ApiError::bad_request(
            "Enable at least one sign-in method (local accounts, single sign-on or proxy)",
        ));
    }
    let restart_required = cfg.server.host != current.server.host
        || cfg.server.port != current.server.port
        || cfg.server.cors_enabled != current.server.cors_enabled
        || cfg.web.enabled != current.web.enabled;
    c.update_config(cfg)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    tracing::info!("Configuration updated by '{}'", p.username);
    Ok(Json(json!({ "restart_required": restart_required })))
}

async fn restart_gateway(State(c): State<Controller>, Authed(p): Authed) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let cfg = c.config().await;
    c.restart_gateway_soon();
    Ok(Json(
        json!({ "host": cfg.server.host, "port": cfg.server.port }),
    ))
}

// ---------------------------------------------------------------------------
// Models, presets, logs
// ---------------------------------------------------------------------------

async fn rescan_models(State(c): State<Controller>, Authed(p): Authed) -> ApiResult<Json<Value>> {
    p.require(Role::Operator)?;
    let models = c.rescan_models().await;
    Ok(Json(json!({ "count": models.len() })))
}

#[derive(Deserialize)]
struct ImportRequest {
    path: PathBuf,
    #[serde(default)]
    copy: bool,
}

async fn import_model(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<ImportRequest>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let model = c
        .import_model(req.path, req.copy)
        .await
        .map_err(ApiError::bad_request)?;
    Ok(Json(json!({ "model": model })))
}

#[derive(Deserialize)]
struct LoadRequest {
    model_id: String,
    #[serde(default)]
    preset: Option<LoadPreset>,
}

/// Starts loading in the background; completion arrives as a `model_load_finished` event.
async fn load_model(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<LoadRequest>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    p.require(Role::Operator)?;
    let exists = c
        .state()
        .models
        .read()
        .await
        .iter()
        .any(|m| m.id == req.model_id);
    if !exists {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            format!("Model '{}' not found", req.model_id),
        ));
    }
    if let Some(preset) = &req.preset {
        let cfg = c.config().await;
        if !extra_args_allowed(p.role, &cfg.preset_for(&req.model_id), preset) {
            return Err(AuthError::Forbidden.into());
        }
    }
    tracing::info!("'{}' requested load of '{}'", p.username, req.model_id);
    c.load_model_in_background(req.model_id, req.preset);
    Ok((StatusCode::ACCEPTED, Json(json!({ "accepted": true }))))
}

#[derive(Deserialize)]
struct UnloadRequest {
    #[serde(default)]
    model_id: Option<String>,
    #[serde(default)]
    all: bool,
}

async fn unload_model(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<UnloadRequest>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Operator)?;
    if req.all {
        c.unload_all().await;
        return Ok(ok());
    }
    let id = req
        .model_id
        .ok_or_else(|| ApiError::bad_request("Provide model_id or all: true"))?;
    c.unload_model(&id)
        .await
        .map_err(|e| ApiError::new(StatusCode::NOT_FOUND, e))?;
    Ok(ok())
}

#[derive(Deserialize)]
struct PresetRequest {
    /// `None` edits the default preset used by models without their own.
    #[serde(default)]
    model_id: Option<String>,
    /// `None` resets a model to the default preset.
    #[serde(default)]
    preset: Option<LoadPreset>,
}

async fn save_preset(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<PresetRequest>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Operator)?;
    if let Some(preset) = &req.preset {
        let cfg = c.config().await;
        let saved = req
            .model_id
            .as_deref()
            .map_or_else(|| cfg.default_preset.clone(), |id| cfg.preset_for(id));
        if !extra_args_allowed(p.role, &saved, preset) {
            return Err(AuthError::Forbidden.into());
        }
    }
    match req.model_id {
        Some(id) => c.set_model_preset(&id, req.preset).await,
        None => {
            let mut cfg = c.config().await;
            cfg.default_preset = req.preset.unwrap_or_default();
            c.update_config(cfg).await
        }
    }
    .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(ok())
}

#[derive(Deserialize)]
struct EstimateRequest {
    model_id: String,
    preset: LoadPreset,
}

async fn estimate_preset(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<EstimateRequest>,
) -> ApiResult<Json<VramEstimate>> {
    p.require(Role::Viewer)?;
    let model = c
        .state()
        .models
        .read()
        .await
        .iter()
        .find(|m| m.id == req.model_id)
        .cloned()
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "Model not found"))?;
    let hw = c.state().hardware.read().await.clone();
    Ok(Json(estimate_model_vram(
        &model,
        &req.preset,
        hw.total_vram_bytes(),
        hw.ram_available_bytes,
    )))
}

#[derive(Deserialize)]
struct TuneRequest {
    model_id: String,
}

/// The current or last auto-tune run (`null` if none ran since the server started).
async fn tune_status(
    State(c): State<Controller>,
    Authed(p): Authed,
) -> ApiResult<Json<Option<TuneStatus>>> {
    p.require(Role::Viewer)?;
    Ok(Json(c.tuner().status()))
}

async fn start_tune(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<TuneRequest>,
) -> ApiResult<Json<TuneStatus>> {
    p.require(Role::Operator)?;
    c.tuner()
        .start(c.state(), &req.model_id)
        .await
        .map(Json)
        .map_err(|e| {
            let status = match e {
                TuneError::ModelNotFound(_) => StatusCode::NOT_FOUND,
                TuneError::UnsupportedEngine(_) => StatusCode::BAD_REQUEST,
                _ => StatusCode::CONFLICT,
            };
            ApiError::new(status, e.to_string())
        })
}

async fn stop_tune(State(c): State<Controller>, Authed(p): Authed) -> ApiResult<Json<Value>> {
    p.require(Role::Operator)?;
    c.tuner().stop();
    Ok(ok())
}

#[derive(Deserialize)]
struct ApplyTuneRequest {
    index: usize,
}

/// Saves the preset of one auto-tune trial as the model's preset.
async fn apply_tune(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<ApplyTuneRequest>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Operator)?;
    let (model_id, preset) = c
        .tuner()
        .trial_preset(req.index)
        .map_err(|e| ApiError::new(StatusCode::NOT_FOUND, e.to_string()))?;
    let saved = c.config().await.preset_for(&model_id);
    if !extra_args_allowed(p.role, &saved, &preset) {
        return Err(AuthError::Forbidden.into());
    }
    c.set_model_preset(&model_id, Some(preset))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(ok())
}

async fn clear_logs(State(c): State<Controller>, Authed(p): Authed) -> ApiResult<Json<Value>> {
    p.require(Role::Operator)?;
    c.clear_logs();
    Ok(ok())
}

#[derive(Deserialize)]
struct StatsQuery {
    #[serde(flatten)]
    filter: crate::usage::UsageFilter,
    #[serde(default = "default_stats_range")]
    range: StatsRange,
}

fn default_stats_range() -> StatsRange {
    StatsRange::Day
}

async fn usage_stats(
    State(c): State<Controller>,
    Authed(p): Authed,
    Query(q): Query<StatsQuery>,
) -> ApiResult<Json<StatsReport>> {
    p.require(Role::Viewer)?;
    Ok(Json(c.state().usage.filtered(
        q.range,
        Utc::now(),
        &q.filter,
        false,
    )))
}

async fn usage_csv(
    State(c): State<Controller>,
    Authed(p): Authed,
    Query(q): Query<StatsQuery>,
) -> ApiResult<Response> {
    use std::fmt::Write;
    p.require(Role::Viewer)?;
    let report = c
        .state()
        .usage
        .filtered(q.range, Utc::now(), &q.filter, true);
    let mut csv = String::from(
        "model,requests,errors,prompt_tokens,completion_tokens,cost_usd,images,audio_seconds,fallbacks\r\n",
    );
    for row in report.by_model {
        let t = row.totals;
        let mut name = row.key.replace('"', "\"\"");
        if name.trim_start().starts_with(['=', '+', '-', '@'])
            || name.starts_with(['\t', '\r', '\n'])
        {
            name.insert(0, '\'');
        }
        let _ = write!(
            csv,
            "\"{name}\",{},{},{},{},{},{},{},{}\r\n",
            t.requests,
            t.errors,
            t.prompt_tokens,
            t.completion_tokens,
            t.cost_usd,
            t.images,
            t.audio_seconds,
            t.fallbacks
        );
    }
    Ok((
        [
            (header::CONTENT_TYPE, "text/csv; charset=utf-8"),
            (
                header::CONTENT_DISPOSITION,
                "attachment; filename=enif-usage.csv",
            ),
        ],
        csv,
    )
        .into_response())
}

async fn clear_usage_stats(
    State(c): State<Controller>,
    Authed(p): Authed,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let usage = c.state().usage.clone();
    tokio::task::spawn_blocking(move || usage.clear())
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    tracing::info!("'{}' cleared the usage statistics", p.username);
    Ok(ok())
}

#[derive(Deserialize)]
struct RollbackRequest {
    #[serde(default)]
    engine: enif_core::ModelEngine,
    backend: BackendPreference,
}

async fn rollback_runtime(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<RollbackRequest>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let tag = c
        .rollback_engine_runtime(req.engine, req.backend)
        .await
        .map_err(ApiError::bad_request)?;
    tracing::info!(
        "'{}' rolled {} runtime back to {tag}",
        p.username,
        req.engine.label()
    );
    Ok(Json(json!({ "ok": true, "build": tag })))
}

// ---------------------------------------------------------------------------
// Hugging Face, downloads, runtime
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct SearchQuery {
    q: String,
    #[serde(default)]
    format: HfSearchFormat,
    sort: Option<HfSearchSort>,
    direction: Option<HfSearchDirection>,
}

async fn hf_search(
    State(c): State<Controller>,
    Authed(p): Authed,
    Query(q): Query<SearchQuery>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Operator)?;
    let results = c
        .search_hf_detailed(
            &q.q,
            q.format,
            q.sort.unwrap_or_default(),
            q.direction.unwrap_or_default(),
        )
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, e))?;
    Ok(Json(json!({ "results": results })))
}

#[derive(Deserialize)]
struct FilesQuery {
    repo: String,
}

async fn hf_files(
    State(c): State<Controller>,
    Authed(p): Authed,
    Query(q): Query<FilesQuery>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Operator)?;
    let files = c
        .hf_files(&q.repo)
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, e))?;
    Ok(Json(json!({ "files": files })))
}

async fn list_downloads(State(c): State<Controller>, Authed(p): Authed) -> ApiResult<Json<Value>> {
    p.require(Role::Viewer)?;
    Ok(Json(json!({ "downloads": c.downloads() })))
}

#[derive(Deserialize)]
struct DownloadRequest {
    option: HfGgufOption,
}

async fn start_download(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<DownloadRequest>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Operator)?;
    req.option
        .validate()
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    let id = c.start_download(req.option).await;
    Ok(Json(json!({ "id": id })))
}

async fn download_action(
    State(c): State<Controller>,
    Authed(p): Authed,
    Path((id, action)): Path<(Uuid, String)>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Operator)?;
    match action.as_str() {
        "pause" => c.pause_download(id),
        "resume" => c.resume_download(id),
        "cancel" => c.cancel_download(id),
        _ => return Err(ApiError::bad_request("Unknown action")),
    }
    Ok(ok())
}

async fn clear_downloads(State(c): State<Controller>, Authed(p): Authed) -> ApiResult<Json<Value>> {
    p.require(Role::Operator)?;
    c.clear_finished_downloads();
    Ok(ok())
}

#[derive(Deserialize)]
struct InstallRequest {
    #[serde(default)]
    engine: enif_core::ModelEngine,
    backend: BackendPreference,
    /// Release channel (`official` or `enif_fork`); defaults to the configured channel.
    #[serde(default)]
    channel: Option<enif_core::RuntimeChannel>,
    /// Build tag such as `b13171` or `enif-b1` (default: the pinned build for llama.cpp, else newest).
    #[serde(default)]
    build: Option<String>,
}

async fn install_runtime(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<InstallRequest>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    p.require(Role::Admin)?;
    if !c
        .install_engine_runtime(
            req.engine,
            req.backend,
            req.channel,
            req.build.filter(|b| !b.trim().is_empty()),
        )
        .await
    {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            "A runtime install is already running",
        ));
    }
    Ok((StatusCode::ACCEPTED, Json(json!({ "accepted": true }))))
}

// ---------------------------------------------------------------------------
// Model conversion & quantization
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct ConvertNodeQuery {
    #[serde(default)]
    node: Option<String>,
}

fn normalize_node(node: Option<&str>) -> Option<String> {
    node.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn take_node_field(body: &mut Value) -> Option<String> {
    let raw = body
        .as_object_mut()
        .and_then(|obj| obj.remove("node"))
        .and_then(|v| v.as_str().map(str::to_string));
    normalize_node(raw.as_deref())
}

async fn forward_node_convert(
    c: &Controller,
    node: &str,
    method: reqwest::Method,
    path: &str,
    body: Option<Value>,
) -> ApiResult<Response> {
    let (base_url, api_key) = match c.state().cluster.node_target(node).await {
        Some(target) => target,
        None => {
            let exists = c
                .config()
                .await
                .cluster
                .nodes
                .iter()
                .any(|n| n.name == node);
            return if exists {
                Err(ApiError::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    format!("Cluster node '{node}' is offline or disabled"),
                ))
            } else {
                Err(ApiError::new(
                    StatusCode::NOT_FOUND,
                    format!("Cluster node '{node}' not found"),
                ))
            };
        }
    };

    let url = format!("{base_url}{path}");
    let mut req = c
        .state()
        .http
        .request(method, url)
        .timeout(Duration::from_secs(60));
    if let Some(key) = api_key.as_deref().map(str::trim).filter(|k| !k.is_empty()) {
        req = req.bearer_auth(key);
    }
    if let Some(mut payload) = body {
        let _ = take_node_field(&mut payload);
        req = req.json(&payload);
    }

    let resp = req.send().await.map_err(|err| {
        ApiError::new(
            StatusCode::BAD_GATEWAY,
            format!("Failed to reach cluster node '{node}': {err}"),
        )
    })?;
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let bytes = resp.bytes().await.map_err(|err| {
        ApiError::new(
            StatusCode::BAD_GATEWAY,
            format!("Failed reading response from cluster node '{node}': {err}"),
        )
    })?;
    let json_val: Value = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| json!({ "error": String::from_utf8_lossy(&bytes).to_string() }));
    Ok((status, Json(json_val)).into_response())
}

async fn convert_tools(
    State(c): State<Controller>,
    Authed(p): Authed,
    Query(q): Query<ConvertNodeQuery>,
) -> ApiResult<Response> {
    p.require(Role::Viewer)?;
    if let Some(node) = normalize_node(q.node.as_deref()) {
        return forward_node_convert(&c, &node, reqwest::Method::GET, "/api/convert/tools", None)
            .await;
    }
    Ok(Json(c.converter_tools().await).into_response())
}

#[derive(Deserialize)]
struct InstallConvertToolRequest {
    kind: ConverterToolKind,
}

async fn install_convert_tool(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(mut raw): Json<Value>,
) -> ApiResult<Response> {
    p.require(Role::Admin)?;
    let node = take_node_field(&mut raw);
    let req: InstallConvertToolRequest = serde_json::from_value(raw.clone())
        .map_err(|err| ApiError::bad_request(format!("Invalid request body: {err}")))?;
    if let Some(node) = node {
        return forward_node_convert(
            &c,
            &node,
            reqwest::Method::POST,
            "/api/convert/tools/install",
            Some(raw),
        )
        .await;
    }
    match c.install_converter_tool(req.kind).await {
        Ok(true) => Ok((StatusCode::ACCEPTED, Json(json!({ "accepted": true }))).into_response()),
        Ok(false) => Err(ApiError::new(
            StatusCode::CONFLICT,
            "A converter tool install is already running",
        )),
        Err(msg) => Err(ApiError::bad_request(msg)),
    }
}

#[derive(Deserialize)]
struct ConvertHfQuery {
    repo: String,
    #[serde(default)]
    revision: Option<String>,
}

async fn convert_hf_info(
    State(c): State<Controller>,
    Authed(p): Authed,
    Query(q): Query<ConvertHfQuery>,
) -> ApiResult<Json<HfSafetensorsRepoInfo>> {
    p.require(Role::Operator)?;
    let repo = q.repo.trim();
    if repo.is_empty() {
        return Err(ApiError::bad_request("Query parameter 'repo' is required"));
    }
    let info = c
        .hf_client()
        .inspect_safetensors_repo(repo, q.revision.as_deref())
        .await
        .map_err(|err| match err {
            enif_hf::HfError::ApiStatus(404, msg) => ApiError::new(StatusCode::NOT_FOUND, msg),
            enif_hf::HfError::ApiStatus(400, msg) => ApiError::bad_request(msg),
            other => ApiError::new(StatusCode::BAD_GATEWAY, other.to_string()),
        })?;
    Ok(Json(info))
}

fn require_convert_role(p: &Principal, req: &ConvertRequest, check_delete: bool) -> ApiResult<()> {
    p.require(Role::Operator)?;
    let needs_admin = matches!(req.source, Some(SafetensorsSource::LocalDir { .. }))
        || req.imatrix.calibration_file.is_some()
        || (check_delete && req.delete_source);
    if needs_admin {
        p.require(Role::Admin)?;
    }
    Ok(())
}

async fn plan_convert(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(mut raw): Json<Value>,
) -> ApiResult<Response> {
    let node = take_node_field(&mut raw);
    let req: ConvertPlanRequest = serde_json::from_value(raw.clone())
        .map_err(|err| ApiError::bad_request(format!("Invalid conversion request: {err}")))?;
    require_convert_role(&p, &req, false)?;
    if let Some(node) = node {
        return forward_node_convert(
            &c,
            &node,
            reqwest::Method::POST,
            "/api/convert/plan",
            Some(raw),
        )
        .await;
    }
    let plan: QuantPlanEstimate = c.converter().plan(&c, &req).await?;
    Ok(Json(plan).into_response())
}

async fn convert_status(
    State(c): State<Controller>,
    Authed(p): Authed,
    Query(q): Query<ConvertNodeQuery>,
) -> ApiResult<Response> {
    p.require(Role::Viewer)?;
    if let Some(node) = normalize_node(q.node.as_deref()) {
        return forward_node_convert(&c, &node, reqwest::Method::GET, "/api/convert", None).await;
    }
    let status: Option<ConvertJobStatus> = c.converter().status();
    Ok(Json(status).into_response())
}

async fn start_convert(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(mut raw): Json<Value>,
) -> ApiResult<Response> {
    let node = take_node_field(&mut raw);
    let req: ConvertRequest = serde_json::from_value(raw.clone())
        .map_err(|err| ApiError::bad_request(format!("Invalid conversion request: {err}")))?;
    require_convert_role(&p, &req, true)?;
    if let Some(node) = node {
        return forward_node_convert(&c, &node, reqwest::Method::POST, "/api/convert", Some(raw))
            .await;
    }
    let status = c.converter().start(c.clone(), req).await?;
    Ok((StatusCode::ACCEPTED, Json(status)).into_response())
}

async fn cancel_convert(
    State(c): State<Controller>,
    Authed(p): Authed,
    Query(q): Query<ConvertNodeQuery>,
) -> ApiResult<Response> {
    p.require(Role::Operator)?;
    if let Some(node) = normalize_node(q.node.as_deref()) {
        return forward_node_convert(&c, &node, reqwest::Method::DELETE, "/api/convert", None)
            .await;
    }
    c.converter().cancel(&c);
    Ok(ok().into_response())
}

// ---------------------------------------------------------------------------
// Users and API keys
// ---------------------------------------------------------------------------

async fn list_users(State(c): State<Controller>, Authed(p): Authed) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let users: Vec<PublicUser> = c
        .auth()
        .read(|d| d.users.iter().map(PublicUser::from).collect());
    Ok(Json(json!({ "users": users })))
}

#[derive(Deserialize)]
struct CreateUserRequest {
    username: String,
    #[serde(default)]
    password: Option<String>,
    role: Role,
}

async fn create_user(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<CreateUserRequest>,
) -> ApiResult<Json<PublicUser>> {
    p.require(Role::Admin)?;
    let password = req.password.filter(|s| !s.is_empty());
    let user = c
        .auth()
        .write(|d| d.create_user(&req.username, password.as_deref(), req.role))?;
    tracing::info!(
        "'{}' created user '{}' ({})",
        p.username,
        user.username,
        user.role.as_str()
    );
    Ok(Json(PublicUser::from(&user)))
}

#[derive(Deserialize)]
struct UpdateUserRequest {
    #[serde(default)]
    role: Option<Role>,
    #[serde(default)]
    disabled: Option<bool>,
    #[serde(default)]
    password: Option<String>,
}

async fn update_user(
    State(c): State<Controller>,
    Authed(p): Authed,
    Path(id): Path<Uuid>,
    Json(req): Json<UpdateUserRequest>,
) -> ApiResult<Json<PublicUser>> {
    p.require(Role::Admin)?;
    let password = req.password.filter(|s| !s.is_empty());
    let user = c
        .auth()
        .write(|d| d.update_user(id, req.role, req.disabled, password.as_deref()))?;
    tracing::info!("'{}' updated user '{}'", p.username, user.username);
    Ok(Json(PublicUser::from(&user)))
}

async fn delete_user(
    State(c): State<Controller>,
    Authed(p): Authed,
    Path(id): Path<Uuid>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    if p.user_id == Some(id) {
        return Err(ApiError::bad_request("You cannot delete your own account"));
    }
    c.auth().write(|d| d.delete_user(id))?;
    tracing::info!("'{}' deleted user {id}", p.username);
    Ok(ok())
}

#[derive(Serialize)]
struct PublicKey {
    id: Uuid,
    name: String,
    display: String,
    scope: KeyScope,
    created_by: Option<String>,
    created_at: chrono::DateTime<Utc>,
    expires_at: Option<chrono::DateTime<Utc>>,
    last_used_at: Option<chrono::DateTime<Utc>>,
    rate_limit_rpm: Option<u32>,
    rate_limit_tpm: Option<u64>,
    allowed_models: Vec<String>,
}

fn public_key(c: &Controller, k: &ApiKey) -> PublicKey {
    PublicKey {
        id: k.id,
        name: k.name.clone(),
        display: k.display.clone(),
        scope: k.scope,
        created_by: k
            .created_by
            .and_then(|id| c.auth().read(|d| d.user(id).map(|u| u.username.clone()))),
        created_at: k.created_at,
        expires_at: k.expires_at,
        last_used_at: k.last_used_at,
        rate_limit_rpm: k.rate_limit_rpm,
        rate_limit_tpm: k.rate_limit_tpm,
        allowed_models: k.allowed_models.clone(),
    }
}

async fn list_keys(State(c): State<Controller>, Authed(p): Authed) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let keys: Vec<ApiKey> = c.auth().read(|d| d.api_keys.clone());
    let keys: Vec<PublicKey> = keys.iter().map(|k| public_key(&c, k)).collect();
    Ok(Json(json!({ "keys": keys })))
}

#[derive(Deserialize)]
struct CreateKeyRequest {
    name: String,
    scope: KeyScope,
    #[serde(default)]
    expires_in_days: Option<i64>,
    #[serde(default)]
    rate_limit_rpm: Option<u32>,
    #[serde(default)]
    rate_limit_tpm: Option<u64>,
    #[serde(default)]
    allowed_models: Vec<String>,
}

fn deserialize_double_option<'de, T, D>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    T: Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    Option::<T>::deserialize(deserializer).map(Some)
}

#[derive(Deserialize)]
struct UpdateKeyRequest {
    #[serde(default)]
    name: Option<String>,
    #[serde(default, deserialize_with = "deserialize_double_option")]
    rate_limit_rpm: Option<Option<u32>>,
    #[serde(default, deserialize_with = "deserialize_double_option")]
    rate_limit_tpm: Option<Option<u64>>,
    #[serde(default)]
    allowed_models: Option<Vec<String>>,
}

async fn create_key(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<CreateKeyRequest>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    if req.name.trim().is_empty() {
        return Err(ApiError::bad_request("Give the key a name"));
    }
    if req.rate_limit_rpm == Some(0) {
        return Err(ApiError::bad_request(
            "rate_limit_rpm must be at least 1 (omit or pass null for unlimited)",
        ));
    }
    if req.rate_limit_tpm == Some(0) {
        return Err(ApiError::bad_request(
            "rate_limit_tpm must be at least 1 (omit or pass null for unlimited)",
        ));
    }
    let allowed_models = normalize_allowed_models(&req.allowed_models)?;
    let expires_at = req
        .expires_in_days
        .filter(|d| *d > 0)
        .map(|d| Utc::now() + ChronoDuration::days(d.min(MAX_KEY_EXPIRY_DAYS)));
    let (key, secret) = c.auth().write(|d| {
        Ok(d.create_api_key_with_policy(
            &req.name,
            req.scope,
            p.user_id,
            expires_at,
            req.rate_limit_rpm,
            req.rate_limit_tpm,
            allowed_models,
        ))
    })?;
    tracing::info!("'{}' created API key '{}'", p.username, key.name);
    Ok(Json(
        json!({ "key": public_key(&c, &key), "secret": secret }),
    ))
}

async fn update_key(
    State(c): State<Controller>,
    Authed(p): Authed,
    Path(id): Path<Uuid>,
    Json(req): Json<UpdateKeyRequest>,
) -> ApiResult<Json<PublicKey>> {
    p.require(Role::Admin)?;
    if req.name.as_deref().is_some_and(|n| n.trim().is_empty()) {
        return Err(ApiError::bad_request("Key name must not be empty"));
    }
    if req.rate_limit_rpm == Some(Some(0)) {
        return Err(ApiError::bad_request(
            "rate_limit_rpm must be at least 1 (pass null for unlimited)",
        ));
    }
    if req.rate_limit_tpm == Some(Some(0)) {
        return Err(ApiError::bad_request(
            "rate_limit_tpm must be at least 1 (pass null for unlimited)",
        ));
    }
    let key = c.auth().write(|d| {
        d.update_api_key(
            id,
            req.name,
            req.rate_limit_rpm,
            req.rate_limit_tpm,
            req.allowed_models,
        )
    })?;
    tracing::info!("'{}' updated API key '{}'", p.username, key.name);
    Ok(Json(public_key(&c, &key)))
}

async fn revoke_key(
    State(c): State<Controller>,
    Authed(p): Authed,
    Path(id): Path<Uuid>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    c.auth().write(|d| d.revoke_api_key(id))?;
    tracing::info!("'{}' revoked API key {id}", p.username);
    Ok(ok())
}

// ---------------------------------------------------------------------------
// Cluster
// ---------------------------------------------------------------------------

const MAX_NODE_NAME_CHARS: usize = 48;

async fn receive_replica(
    State(c): State<Controller>,
    Authed(p): Authed,
    body: axum::body::Body,
) -> ApiResult<Json<Value>> {
    p.require(Role::Operator)?;
    if p.source != crate::auth::AuthSource::ApiKey || !c.config().await.cluster.accept_replicas {
        return Err(ApiError::new(
            StatusCode::FORBIDDEN,
            "Worker must allow replicas and use a management API key",
        ));
    }
    let _permit =
        c.state().cluster.receiving.try_lock().map_err(|_| {
            ApiError::new(StatusCode::CONFLICT, "Worker is receiving another model")
        })?;
    tokio::time::timeout(
        Duration::from_secs(86400),
        crate::replication::receive(&c, body),
    )
    .await
    .map_err(|_| ApiError::new(StatusCode::REQUEST_TIMEOUT, "Transfer expired"))?
    .map_err(ApiError::bad_request)?;
    Ok(ok())
}

async fn cluster_view(
    State(c): State<Controller>,
    Authed(p): Authed,
) -> ApiResult<Json<crate::cluster::ClusterView>> {
    p.require(Role::Viewer)?;
    let cfg = c.config().await;
    Ok(Json(c.state().cluster.view(&cfg).await))
}

#[derive(Deserialize)]
struct ClusterSettings {
    accept_replicas: Option<bool>,
    #[serde(default)]
    allow_worker_registration: Option<bool>,
    enabled: bool,
    serve_locally: bool,
}

async fn cluster_settings(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<ClusterSettings>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let mut cfg = c.config().await;
    if let Some(accept) = req.accept_replicas {
        cfg.cluster.accept_replicas = accept;
    }
    if let Some(allow_register) = req.allow_worker_registration {
        cfg.cluster.allow_worker_registration = allow_register;
    }
    cfg.cluster.enabled = req.enabled;
    cfg.cluster.serve_locally = req.serve_locally;
    c.update_config(cfg)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    tracing::info!(
        "'{}' set cluster mode {} (serve locally: {})",
        p.username,
        if req.enabled { "on" } else { "off" },
        req.serve_locally
    );
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize)]
struct RegisterWorkerRequest {
    name: String,
    url: String,
    #[serde(default)]
    api_key: Option<String>,
}

async fn register_worker(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<RegisterWorkerRequest>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Operator)?;
    let mut cfg = c.config().await;
    if !cfg.cluster.allow_worker_registration {
        return Err(ApiError::new(
            StatusCode::FORBIDDEN,
            "Worker self-registration is disabled on this server",
        ));
    }
    let name = req.name.trim().to_string();
    let url = req.url.trim().trim_end_matches('/').to_string();
    validate_node(&name, &url)?;
    let req_key = req
        .api_key
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty());
    let env_key = std::env::var("ENIF_CLUSTER_API_KEY")
        .ok()
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty());
    if let Some(existing) = cfg
        .cluster
        .nodes
        .iter_mut()
        .find(|n| n.name.eq_ignore_ascii_case(&name))
    {
        let url_changed = existing.url != url;
        existing.name = name.clone();
        existing.url = url.clone();
        existing.enabled = true;
        if let Some(key) = req_key {
            existing.api_key = Some(key);
        } else if url_changed && existing.api_key.is_some() && p.require(Role::Admin).is_err() {
            return Err(ApiError::new(
                StatusCode::FORBIDDEN,
                "Admin role or a new worker api_key is required to change an existing node URL",
            ));
        } else if url_changed {
            // Never carry a stored Bearer secret over to a redirected URL without an explicit key.
            existing.api_key = env_key;
        } else if existing.api_key.is_none() {
            existing.api_key = env_key;
        }
    } else {
        cfg.cluster.nodes.push(enif_core::ClusterNode {
            replicate: Vec::new(),
            name: name.clone(),
            url: url.clone(),
            api_key: req_key.or(env_key),
            enabled: true,
        });
    }
    c.update_config(cfg)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    tracing::info!(
        "'{}' registered cluster worker '{name}' ({url})",
        p.username
    );
    Ok(Json(json!({ "ok": true, "name": name, "url": url })))
}

#[derive(Deserialize)]
struct NodeRequest {
    name: String,
    url: String,
    #[serde(default)]
    api_key: Option<String>,
}

fn validate_node(name: &str, url: &str) -> ApiResult<()> {
    let name_ok = !name.is_empty()
        && name.chars().count() <= MAX_NODE_NAME_CHARS
        && name
            .chars()
            .all(|ch| ch.is_alphanumeric() || matches!(ch, '-' | '_' | '.'));
    if !name_ok {
        return Err(ApiError::bad_request(
            "Node names use letters, digits, '-', '_' or '.' (up to 48)",
        ));
    }
    let parsed = reqwest::Url::parse(url)
        .map_err(|_| ApiError::bad_request("Enter the worker URL, e.g. http://gpu-2:1234"))?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return Err(ApiError::bad_request(
            "Enter the worker URL, e.g. http://gpu-2:1234",
        ));
    }
    Ok(())
}

async fn add_node(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<NodeRequest>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let name = req.name.trim().to_string();
    let url = req.url.trim().trim_end_matches('/').to_string();
    validate_node(&name, &url)?;
    let mut cfg = c.config().await;
    if cfg
        .cluster
        .nodes
        .iter()
        .any(|n| n.name.eq_ignore_ascii_case(&name))
    {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            format!("A node named '{name}' already exists"),
        ));
    }
    cfg.cluster.nodes.push(enif_core::ClusterNode {
        replicate: Vec::new(),
        name: name.clone(),
        url,
        api_key: req
            .api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty()),
        enabled: true,
    });
    c.update_config(cfg)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    tracing::info!("'{}' added cluster node '{name}'", p.username);
    Ok(ok())
}

#[derive(Deserialize)]
struct NodeUpdate {
    replicate: Option<Vec<String>>,
    #[serde(default)]
    url: Option<String>,
    /// `""` removes the key; absent keeps it.
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    enabled: Option<bool>,
}

async fn update_node(
    State(c): State<Controller>,
    Authed(p): Authed,
    Path(name): Path<String>,
    Json(req): Json<NodeUpdate>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let mut cfg = c.config().await;
    let node = cfg
        .cluster
        .nodes
        .iter_mut()
        .find(|n| n.name.eq_ignore_ascii_case(&name))
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "Node not found"))?;
    if let Some(url) = req.url {
        let url = url.trim().trim_end_matches('/').to_string();
        validate_node(&name, &url)?;
        if node.url != url {
            node.replicate.clear();
        }
        node.url = url;
    }
    if let Some(key) = req.api_key {
        node.api_key = Some(key.trim().to_string()).filter(|k| !k.is_empty());
    }
    if let Some(ids) = req.replicate {
        let models = c.state().models.read().await;
        if ids.len() > 512
            || ids.iter().any(|id| {
                !models.iter().any(|m| m.id == *id && m.variant_of.is_none())
                    && !node.replicate.contains(id)
            })
        {
            return Err(ApiError::bad_request("Select up to 512 local base models"));
        }
        node.replicate = ids;
    }
    if let Some(enabled) = req.enabled {
        node.enabled = enabled;
    }
    c.update_config(cfg)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(ok())
}

async fn remove_node(
    State(c): State<Controller>,
    Authed(p): Authed,
    Path(name): Path<String>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let mut cfg = c.config().await;
    let before = cfg.cluster.nodes.len();
    cfg.cluster
        .nodes
        .retain(|n| !n.name.eq_ignore_ascii_case(&name));
    if cfg.cluster.nodes.len() == before {
        return Err(ApiError::new(StatusCode::NOT_FOUND, "Node not found"));
    }
    c.update_config(cfg)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    tracing::info!("'{}' removed cluster node '{name}'", p.username);
    Ok(ok())
}

#[derive(Deserialize)]
struct TestNodeRequest {
    url: String,
    #[serde(default)]
    api_key: Option<String>,
}

async fn test_node(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<TestNodeRequest>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let url = req.url.trim().trim_end_matches('/').to_string();
    validate_node("test", &url)?;
    match c
        .state()
        .cluster
        .test_node(&url, req.api_key.as_deref())
        .await
    {
        Ok((status, models)) => Ok(Json(json!({
            "ok": true,
            "gpus": status.hardware.gpus.iter().filter(|g| !g.is_integrated).map(|g| g.name.clone()).collect::<Vec<_>>(),
            "vram_total_bytes": status.hardware.total_vram_bytes(),
            "models": models.len(),
            "loaded": status.slots.len(),
        }))),
        Err(error) => Ok(Json(json!({ "ok": false, "error": error }))),
    }
}

// ---------------------------------------------------------------------------
// External providers
// ---------------------------------------------------------------------------

/// A provider as shown in the UI (the key is never returned).
#[derive(Serialize)]
struct ProviderView {
    name: String,
    kind: enif_core::ProviderKind,
    base_url: String,
    has_key: bool,
    enabled: bool,
    models: Vec<enif_core::ProviderModel>,
    headers: Vec<String>,
}

impl From<&enif_core::ProviderConfig> for ProviderView {
    fn from(p: &enif_core::ProviderConfig) -> Self {
        Self {
            name: p.name.clone(),
            kind: p.kind,
            base_url: p.endpoint(),
            has_key: p.api_key.as_deref().is_some_and(|k| !k.trim().is_empty()),
            enabled: p.enabled,
            models: p.models.clone(),
            // Header values may carry credentials; only names are shown.
            headers: p.headers.keys().cloned().collect(),
        }
    }
}

async fn list_providers(
    State(c): State<Controller>,
    Authed(p): Authed,
) -> ApiResult<Json<Vec<ProviderView>>> {
    p.require(Role::Viewer)?;
    Ok(Json(
        c.config()
            .await
            .providers
            .iter()
            .map(ProviderView::from)
            .collect(),
    ))
}

fn clean_models(models: Vec<enif_core::ProviderModel>) -> Vec<enif_core::ProviderModel> {
    let mut models: Vec<_> = models
        .into_iter()
        .map(|mut m| {
            m.id = m.id.trim().to_string();
            m
        })
        .filter(|m| !m.id.is_empty())
        .collect();
    models.dedup_by(|a, b| a.id == b.id);
    models
}

#[derive(Deserialize)]
struct ProviderRequest {
    name: String,
    kind: enif_core::ProviderKind,
    #[serde(default)]
    base_url: Option<String>,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    models: Vec<enif_core::ProviderModel>,
    #[serde(default)]
    headers: std::collections::BTreeMap<String, String>,
}

async fn add_provider(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<ProviderRequest>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let name = req.name.trim().to_string();
    if !crate::providers::valid_name(&name) {
        return Err(ApiError::bad_request(
            "Provider names use letters, digits, '-', '_' or '.' (up to 48)",
        ));
    }
    let base_url = req
        .base_url
        .map(|u| u.trim().trim_end_matches('/').to_string())
        .filter(|u| !u.is_empty())
        .unwrap_or_else(|| req.kind.default_base_url().to_string());
    if !crate::providers::valid_base_url(&base_url) {
        return Err(ApiError::bad_request(
            "Enter the provider's API address, e.g. https://api.example.com/v1",
        ));
    }
    let mut cfg = c.config().await;
    if cfg
        .providers
        .iter()
        .any(|x| x.name.eq_ignore_ascii_case(&name))
    {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            format!("A provider named '{name}' already exists"),
        ));
    }
    cfg.providers.push(enif_core::ProviderConfig {
        name: name.clone(),
        kind: req.kind,
        base_url,
        api_key: req
            .api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty()),
        enabled: true,
        models: clean_models(req.models),
        headers: req.headers,
    });
    c.update_config(cfg)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    tracing::info!("'{}' added provider '{name}'", p.username);
    Ok(ok())
}

#[derive(Deserialize)]
struct ProviderUpdate {
    #[serde(default)]
    base_url: Option<String>,
    /// `""` removes the key; absent keeps it.
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    models: Option<Vec<enif_core::ProviderModel>>,
    #[serde(default)]
    headers: Option<std::collections::BTreeMap<String, String>>,
}

async fn update_provider(
    State(c): State<Controller>,
    Authed(p): Authed,
    Path(name): Path<String>,
    Json(req): Json<ProviderUpdate>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let mut cfg = c.config().await;
    let provider = cfg
        .providers
        .iter_mut()
        .find(|x| x.name.eq_ignore_ascii_case(&name))
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "Provider not found"))?;
    if let Some(url) = req.base_url {
        let url = url.trim().trim_end_matches('/').to_string();
        if !crate::providers::valid_base_url(&url) {
            return Err(ApiError::bad_request(
                "Enter the provider's API address, e.g. https://api.example.com/v1",
            ));
        }
        provider.base_url = url;
    }
    if let Some(key) = req.api_key {
        provider.api_key = Some(key.trim().to_string()).filter(|k| !k.is_empty());
    }
    if let Some(enabled) = req.enabled {
        provider.enabled = enabled;
    }
    if let Some(models) = req.models {
        provider.models = clean_models(models);
    }
    if let Some(headers) = req.headers {
        provider.headers = headers;
    }
    c.update_config(cfg)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(ok())
}

async fn remove_provider(
    State(c): State<Controller>,
    Authed(p): Authed,
    Path(name): Path<String>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let mut cfg = c.config().await;
    let before = cfg.providers.len();
    cfg.providers
        .retain(|x| !x.name.eq_ignore_ascii_case(&name));
    if cfg.providers.len() == before {
        return Err(ApiError::new(StatusCode::NOT_FOUND, "Provider not found"));
    }
    c.update_config(cfg)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    tracing::info!("'{}' removed provider '{name}'", p.username);
    Ok(ok())
}

#[derive(Deserialize)]
struct DiscoverRequest {
    kind: enif_core::ProviderKind,
    #[serde(default)]
    base_url: Option<String>,
    #[serde(default)]
    api_key: Option<String>,
    /// Use the stored key (and headers) of this provider when no key is given.
    #[serde(default)]
    name: Option<String>,
}

async fn discover_provider_models(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<DiscoverRequest>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let cfg = c.config().await;
    let stored = req
        .name
        .as_deref()
        .and_then(|n| cfg.providers.iter().find(|x| x.name == n));
    let base_url = req
        .base_url
        .map(|u| u.trim().trim_end_matches('/').to_string())
        .filter(|u| !u.is_empty())
        .or_else(|| stored.map(enif_core::ProviderConfig::endpoint))
        .unwrap_or_else(|| req.kind.default_base_url().to_string());
    if !crate::providers::valid_base_url(&base_url) {
        return Err(ApiError::bad_request(
            "Enter the provider's API address, e.g. https://api.example.com/v1",
        ));
    }
    let key = req
        .api_key
        .filter(|k| !k.trim().is_empty())
        .or_else(|| stored.and_then(|s| s.api_key.clone()));
    let headers = stored.map(|s| s.headers.clone()).unwrap_or_default();
    match crate::providers::discover(
        &c.state().http,
        req.kind,
        &base_url,
        key.as_deref(),
        &headers,
    )
    .await
    {
        Ok(models) => Ok(Json(json!({ "ok": true, "models": models }))),
        Err(error) => Ok(Json(json!({ "ok": false, "error": error }))),
    }
}

// ---------------------------------------------------------------------------
// Routing presets
// ---------------------------------------------------------------------------

async fn scheduler_history(
    State(c): State<Controller>,
    Authed(p): Authed,
) -> ApiResult<Json<Value>> {
    p.require(Role::Viewer)?;
    Ok(Json(json!(c.state().scheduler.history())))
}

async fn simulate_route(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(body): Json<Value>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Viewer)?;
    Ok(Json(preview_route(&c.config().await, body)))
}

pub fn preview_route(config: &AppConfig, body: Value) -> Value {
    use crate::forward::{self, Endpoint, InferenceCall};
    let mut call = InferenceCall::openai("/v1/chat/completions", Endpoint::Chat, body, None);
    let route = forward::plan(config, &call.model, &call.openai_body);
    forward::apply_route_settings(
        &mut call,
        &route.base_settings,
        route.rule_settings.as_ref(),
    );
    let mut settings = json!({});
    for key in [
        "reasoning_effort",
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
    ] {
        if let Some(value) = call.openai_body.get(key) {
            settings[key] = value.clone();
        }
    }
    json!({"preset":route.preset,"rule":route.rule,"targets":route.targets,"settings":settings})
}

async fn list_presets(
    State(c): State<Controller>,
    Authed(p): Authed,
) -> ApiResult<Json<Vec<enif_core::RoutePreset>>> {
    p.require(Role::Viewer)?;
    Ok(Json(c.config().await.presets))
}

async fn save_presets(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(presets): Json<Vec<enif_core::RoutePreset>>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let cleaned = clean_routes(presets)?;
    let mut cfg = c.config().await;
    cfg.presets = cleaned;
    c.update_config(cfg)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    tracing::info!("'{}' saved routing presets", p.username);
    Ok(ok())
}

pub fn validate_routes(
    routes: Vec<enif_core::RoutePreset>,
) -> Result<Vec<enif_core::RoutePreset>, String> {
    clean_routes(routes).map_err(|e| e.message)
}

fn clean_routes(presets: Vec<enif_core::RoutePreset>) -> ApiResult<Vec<enif_core::RoutePreset>> {
    let mut seen = std::collections::HashSet::new();
    let mut cleaned = Vec::with_capacity(presets.len());
    for mut preset in presets {
        preset.name = preset.name.trim().to_string();
        if !crate::providers::valid_name(&preset.name) {
            return Err(ApiError::bad_request(
                "Preset names use letters, digits, '-', '_' or '.' (up to 48)",
            ));
        }
        if !seen.insert(preset.name.to_ascii_lowercase()) {
            return Err(ApiError::bad_request(format!(
                "Two presets are named '{}'",
                preset.name
            )));
        }
        let trim = |v: Vec<String>| -> Vec<String> {
            v.into_iter()
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect()
        };
        preset.targets = trim(preset.targets);
        preset.aliases = trim(preset.aliases);
        let validate_settings =
            |name: &str, s: &enif_core::RouteRequestSettings| -> ApiResult<()> {
                if let Some(t) = s.temperature
                    && (!t.is_finite() || !(0.0..=2.0).contains(&t))
                {
                    return Err(ApiError::bad_request(format!(
                        "Preset '{name}' temperature must be between 0 and 2"
                    )));
                }
                if let Some(tp) = s.top_p
                    && (!tp.is_finite() || !(0.0..=1.0).contains(&tp))
                {
                    return Err(ApiError::bad_request(format!(
                        "Preset '{name}' top_p must be between 0 and 1"
                    )));
                }
                if let Some(mt) = s.max_tokens
                    && mt == 0
                {
                    return Err(ApiError::bad_request(format!(
                        "Preset '{name}' max_tokens must be at least 1"
                    )));
                }
                Ok(())
            };
        validate_settings(&preset.name, &preset.settings)?;
        for rule in &mut preset.rules {
            rule.targets = trim(std::mem::take(&mut rule.targets));
            validate_settings(&preset.name, &rule.settings)?;
        }
        preset
            .rules
            .retain(|r| !r.targets.is_empty() || !r.settings.is_empty());
        if preset.targets.is_empty() {
            return Err(ApiError::bad_request(format!(
                "Preset '{}' needs at least one target",
                preset.name
            )));
        }
        cleaned.push(preset);
    }
    Ok(cleaned)
}

// ---------------------------------------------------------------------------
// Model variants
// ---------------------------------------------------------------------------

const MAX_VARIANT_ID_CHARS: usize = 120;

fn valid_variant_id(id: &str) -> bool {
    !id.is_empty()
        && id.chars().count() <= MAX_VARIANT_ID_CHARS
        && id
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | '.' | '/' | ':' | '+'))
}

#[derive(Deserialize)]
struct VariantRequest {
    id: String,
    /// Model the variant is based on.
    model: String,
    #[serde(default)]
    display_name: Option<String>,
}

async fn add_variant(
    State(c): State<Controller>,
    Authed(p): Authed,
    Json(req): Json<VariantRequest>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let id = req.id.trim().to_string();
    if !valid_variant_id(&id) {
        return Err(ApiError::bad_request(
            "Variant names use letters, digits and - _ . / : + (up to 120 characters)",
        ));
    }
    let models = c.state().models.read().await.clone();
    let base = models
        .iter()
        .find(|m| m.id == req.model && m.variant_of.is_none())
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, "Base model not found"))?;
    if models.iter().any(|m| m.id.eq_ignore_ascii_case(&id)) {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            format!("A model named '{id}' already exists"),
        ));
    }
    let mut cfg = c.config().await;
    // The variant starts as a copy of the base model's load settings.
    let preset = cfg.preset_for(&base.id);
    cfg.model_presets.insert(id.clone(), preset);
    cfg.model_variants.push(enif_core::ModelVariant {
        id: id.clone(),
        model: base.id.clone(),
        display_name: req
            .display_name
            .map(|n| n.trim().to_string())
            .filter(|n| !n.is_empty()),
    });
    c.update_config(cfg)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    c.rescan_models().await;
    tracing::info!(
        "'{}' added model variant '{id}' of '{}'",
        p.username,
        req.model
    );
    Ok(ok())
}

async fn remove_variant(
    State(c): State<Controller>,
    Authed(p): Authed,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    p.require(Role::Admin)?;
    let mut cfg = c.config().await;
    let before = cfg.model_variants.len();
    cfg.model_variants.retain(|v| v.id != id);
    if cfg.model_variants.len() == before {
        return Err(ApiError::new(StatusCode::NOT_FOUND, "Variant not found"));
    }
    cfg.model_presets.remove(&id);
    c.update_config(cfg)
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    let _ = c.state().scheduler.unload(&id).await;
    c.rescan_models().await;
    tracing::info!("'{}' removed model variant '{id}'", p.username);
    Ok(ok())
}
