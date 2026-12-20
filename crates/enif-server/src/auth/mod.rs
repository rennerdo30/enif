//! Authentication and authorization for the management UI/API and the `/v1` inference API.
//!
//! Sign-in methods (each optional): local accounts (Argon2id passwords), OpenID Connect SSO,
//! and identity headers from a trusted reverse proxy. Machine clients use API keys
//! (`Authorization: Bearer enif_...` or `x-api-key`).
//!
//! Until the first account exists, management access is only granted to direct loopback
//! clients (no forwarding headers), and remote first-run setup requires the one-time setup
//! token that is written to the log at startup.

mod oidc;
pub mod store;
pub mod token;

use std::collections::{HashMap, VecDeque};
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime};

use axum::http::{HeaderMap, Method, header};
use chrono::{Duration as ChronoDuration, Utc};
use enif_core::{AppConfig, Role, WebConfig};
use serde::Serialize;
use thiserror::Error;
use uuid::Uuid;

pub use oidc::OidcError;
pub use store::{ApiKeyPolicy, model_pattern_matches, normalize_allowed_models};
use store::{AuthData, KeyScope, Session, StoreError, User};
use token::{constant_time_eq, random_token, sha256_hex};

pub const SESSION_COOKIE: &str = "enif_session";
pub const OIDC_STATE_COOKIE: &str = "enif_oidc";
pub const CSRF_HEADER: &str = "x-csrf-token";
/// How often the store file is checked for edits made by the `enif` CLI.
const STORE_RELOAD_INTERVAL: Duration = Duration::from_secs(2);
const LOGIN_FAILURE_LIMIT: u32 = 10;
const LOGIN_FAILURE_WINDOW: Duration = Duration::from_secs(15 * 60);
/// Upper bound on tracked client addresses for rate limiting.
const MAX_TRACKED_CLIENTS: usize = 10_000;
/// Sliding window for per-key RPM/TPM rate limiting.
const RATE_LIMIT_WINDOW: Duration = Duration::from_secs(60);
/// Upper bound on tracked API keys in the in-memory rate limiter.
const MAX_RATE_LIMIT_KEYS: usize = 10_000;
/// Minimum interval between disk updates to `ApiKey.last_used_at`.
const LAST_USED_UPDATE_INTERVAL: Duration = Duration::from_secs(60);
const SECONDS_PER_HOUR: i64 = 3600;

#[derive(Debug, Error)]
pub enum AuthError {
    #[error("Sign-in required")]
    Unauthenticated,
    #[error("Invalid API key")]
    InvalidApiKey,
    #[error("Your role does not allow this action")]
    Forbidden,
    #[error("Missing or invalid CSRF token")]
    Csrf,
    #[error("Invalid username or password")]
    BadCredentials,
    #[error("Too many failed sign-in attempts; try again later")]
    RateLimited,
    #[error("Local password sign-in is disabled")]
    LocalLoginDisabled,
    #[error("Setup is already complete")]
    SetupComplete,
    #[error("Invalid setup token")]
    BadSetupToken,
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Oidc(#[from] OidcError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthSource {
    Session,
    ApiKey,
    /// The single `server.api_key` from the config file.
    LegacyKey,
    Proxy,
    /// Direct loopback client before any account exists.
    LocalTrust,
    /// The local admin token from the data directory, presented from this machine.
    LocalToken,
}

#[derive(Debug, Clone, Serialize)]
pub struct Principal {
    pub user_id: Option<Uuid>,
    pub username: String,
    /// `None` for inference-only API keys.
    pub role: Option<Role>,
    pub source: AuthSource,
    #[serde(skip)]
    pub csrf_token: Option<String>,
    #[serde(skip)]
    pub key_policy: Option<ApiKeyPolicy>,
}

impl Principal {
    pub fn require(&self, min: Role) -> Result<(), AuthError> {
        match self.role {
            Some(role) if role >= min => Ok(()),
            _ => Err(AuthError::Forbidden),
        }
    }

    pub fn may_infer(&self) -> bool {
        match self.source {
            AuthSource::LegacyKey => true,
            AuthSource::LocalTrust => false,
            _ => self.role.is_none_or(|r| r >= Role::Operator),
        }
    }
}

/// Network facts about the client, after applying trusted reverse proxy headers.
#[derive(Debug, Clone, Copy)]
pub struct ClientInfo {
    pub ip: IpAddr,
    /// Connected over loopback with no forwarding headers (not via a local reverse proxy).
    pub direct_loopback: bool,
    pub https: bool,
    /// The TCP peer is a configured trusted proxy.
    pub via_trusted_proxy: bool,
    /// The request carries no `Origin`, or its origin is this server (Host or public URL).
    /// Browsers always send `Origin` on cross-site requests, so this blocks CSRF for callers
    /// without a session cookie (loopback trust, proxy identities).
    pub same_origin: bool,
}

impl ClientInfo {
    pub fn from_request(peer: SocketAddr, headers: &HeaderMap, web: &WebConfig) -> Self {
        let forwarded = ["x-forwarded-for", "forwarded", "x-real-ip"]
            .iter()
            .any(|h| headers.contains_key(*h));
        let peer_ip = peer.ip().to_canonical();
        let via_trusted_proxy = web
            .trusted_proxies
            .iter()
            .filter_map(|p| p.trim().parse::<IpAddr>().ok())
            .any(|p| p.to_canonical() == peer_ip);
        let trust_headers = web.trust_proxy_headers && via_trusted_proxy;
        let trusted: Vec<IpAddr> = web
            .trusted_proxies
            .iter()
            .filter_map(|p| p.trim().parse::<IpAddr>().ok())
            .map(|p| p.to_canonical())
            .collect();
        // Walk X-Forwarded-For from the right: the first hop not added by a trusted proxy is the
        // client. Left-most entries are client-controlled and must not be believed.
        let ip = if trust_headers {
            headers
                .get("x-forwarded-for")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| {
                    v.rsplit(',')
                        .filter_map(|hop| hop.trim().parse::<IpAddr>().ok())
                        .map(|hop| hop.to_canonical())
                        .find(|hop| !trusted.contains(hop))
                })
                .unwrap_or(peer_ip)
        } else {
            peer_ip
        };
        let host = headers.get(header::HOST).and_then(|v| v.to_str().ok());
        let forwarded_https = trust_headers
            && headers
                .get("x-forwarded-proto")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.eq_ignore_ascii_case("https"));
        let public_https = web
            .public_url
            .as_deref()
            .is_some_and(|u| u.trim().to_ascii_lowercase().starts_with("https://"));
        let same_origin = match headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) {
            None => true,
            Some(origin) => {
                let authority = origin_authority(origin);
                authority.is_some_and(|a| {
                    host.is_some_and(|h| h.eq_ignore_ascii_case(a))
                        || web
                            .public_url
                            .as_deref()
                            .and_then(origin_authority)
                            .is_some_and(|p| p.eq_ignore_ascii_case(a))
                })
            }
        };
        Self {
            ip,
            // A loopback peer is only "local" when it also addressed us by a loopback name:
            // a DNS-rebinding page reaches 127.0.0.1 but sends its own domain as Host.
            direct_loopback: peer_ip.is_loopback()
                && !forwarded
                && host.is_some_and(is_loopback_host),
            https: forwarded_https || public_https,
            via_trusted_proxy,
            same_origin,
        }
    }
}

/// `host[:port]` part of an origin or URL (`https://example.com:8443/x` → `example.com:8443`).
fn origin_authority(url: &str) -> Option<&str> {
    let rest = url.trim().split_once("://")?.1;
    let authority = rest.split(['/', '?', '#']).next()?;
    (!authority.is_empty()).then_some(authority)
}

fn is_loopback_host(host: &str) -> bool {
    let name = if let Some(rest) = host.strip_prefix('[') {
        rest.split(']').next().unwrap_or_default()
    } else {
        host.rsplit_once(':').map_or(host, |(name, _)| name)
    };
    name.eq_ignore_ascii_case("localhost")
        || name
            .parse::<IpAddr>()
            .is_ok_and(|ip| ip.to_canonical().is_loopback())
}

#[derive(Debug, Clone, Serialize)]
pub struct PublicUser {
    pub id: Uuid,
    pub username: String,
    pub display_name: Option<String>,
    pub email: Option<String>,
    pub role: Role,
    pub disabled: bool,
    pub has_password: bool,
    pub sso_linked: bool,
    pub created_at: chrono::DateTime<Utc>,
    pub last_login_at: Option<chrono::DateTime<Utc>>,
}

impl From<&User> for PublicUser {
    fn from(u: &User) -> Self {
        Self {
            id: u.id,
            username: u.username.clone(),
            display_name: u.display_name.clone(),
            email: u.email.clone(),
            role: u.role,
            disabled: u.disabled,
            has_password: u.password_hash.is_some(),
            sso_linked: u.oidc_subject.is_some(),
            created_at: u.created_at,
            last_login_at: u.last_login_at,
        }
    }
}

/// Newly created browser session: cookie value plus the CSRF token the UI must echo back.
pub struct NewSession {
    pub token: String,
    pub csrf_token: String,
    pub max_age_secs: i64,
}

struct FileStamp {
    modified: Option<SystemTime>,
    checked_at: Instant,
}

/// In-memory 60-second sliding-window RPM/TPM rate limiter keyed by API key id.
#[derive(Clone, Default)]
pub struct RateLimiter {
    inner: Arc<Mutex<HashMap<Uuid, KeyWindow>>>,
}

#[derive(Default)]
struct KeyWindow {
    requests: VecDeque<Instant>,
    tokens: VecDeque<(Instant, u64)>,
    total_tokens: u64,
}

impl KeyWindow {
    fn prune(&mut self, now: Instant, window: Duration) {
        while self
            .requests
            .front()
            .is_some_and(|t| now.saturating_duration_since(*t) >= window)
        {
            self.requests.pop_front();
        }
        while let Some((t, count)) = self.tokens.front().copied() {
            if now.saturating_duration_since(t) >= window {
                self.tokens.pop_front();
                self.total_tokens = self.total_tokens.saturating_sub(count);
            } else {
                break;
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.requests.is_empty() && self.tokens.is_empty()
    }
}

fn retry_after_from(oldest: Option<Instant>, now: Instant, window: Duration) -> u64 {
    let Some(oldest) = oldest else {
        return window.as_secs().max(1);
    };
    let elapsed = now.saturating_duration_since(oldest);
    let remaining = window.saturating_sub(elapsed);
    remaining
        .as_secs()
        .saturating_add(u64::from(remaining.subsec_nanos() > 0))
        .max(1)
}

impl RateLimiter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Checks RPM and TPM limits for `key_id` and records the request when allowed.
    /// Returns `Err(retry_after_secs)` when limited.
    pub fn check_and_record_request(
        &self,
        key_id: Uuid,
        rpm: Option<u32>,
        tpm: Option<u64>,
    ) -> Result<(), u64> {
        self.check_and_record_at(key_id, rpm, tpm, Instant::now())
    }

    fn check_and_record_at(
        &self,
        key_id: Uuid,
        rpm: Option<u32>,
        tpm: Option<u64>,
        now: Instant,
    ) -> Result<(), u64> {
        if rpm.is_none() && tpm.is_none() {
            return Ok(());
        }
        let mut map = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if map.len() >= MAX_RATE_LIMIT_KEYS && !map.contains_key(&key_id) {
            for w in map.values_mut() {
                w.prune(now, RATE_LIMIT_WINDOW);
            }
            map.retain(|_, w| !w.is_empty());
            if map.len() >= MAX_RATE_LIMIT_KEYS
                && let Some(evict) = map
                    .iter()
                    .min_by_key(|(_, w)| {
                        w.requests
                            .back()
                            .copied()
                            .or_else(|| w.tokens.back().map(|(t, _)| *t))
                    })
                    .map(|(id, _)| *id)
            {
                map.remove(&evict);
            }
        }
        let window = map.entry(key_id).or_default();
        window.prune(now, RATE_LIMIT_WINDOW);
        if let Some(limit) = rpm
            && window.requests.len() >= limit as usize
        {
            return Err(retry_after_from(
                window.requests.front().copied(),
                now,
                RATE_LIMIT_WINDOW,
            ));
        }
        if let Some(limit) = tpm
            && window.total_tokens >= limit
        {
            return Err(retry_after_from(
                window.tokens.front().map(|(t, _)| *t),
                now,
                RATE_LIMIT_WINDOW,
            ));
        }
        if rpm.is_some() {
            window.requests.push_back(now);
        }
        Ok(())
    }

    /// Records actual prompt + completion tokens used by `key_id`.
    pub fn record_tokens(&self, key_id: Uuid, tokens: u64) {
        self.record_tokens_at(key_id, tokens, Instant::now());
    }

    fn record_tokens_at(&self, key_id: Uuid, tokens: u64, now: Instant) {
        if tokens == 0 {
            return;
        }
        let mut map = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if map.len() >= MAX_RATE_LIMIT_KEYS && !map.contains_key(&key_id) {
            for w in map.values_mut() {
                w.prune(now, RATE_LIMIT_WINDOW);
            }
            map.retain(|_, w| !w.is_empty());
            if map.len() >= MAX_RATE_LIMIT_KEYS {
                return;
            }
        }
        let window = map.entry(key_id).or_default();
        window.prune(now, RATE_LIMIT_WINDOW);
        window.tokens.push_back((now, tokens));
        window.total_tokens = window.total_tokens.saturating_add(tokens);
    }
}

pub struct AuthService {
    path: PathBuf,
    data: RwLock<AuthData>,
    stamp: Mutex<FileStamp>,
    setup_token: Mutex<Option<String>>,
    login_failures: Mutex<HashMap<IpAddr, (u32, Instant)>>,
    last_used_flush: Mutex<HashMap<Uuid, Instant>>,
    pending_last_used: Mutex<HashMap<Uuid, chrono::DateTime<Utc>>>,
    oidc: oidc::OidcClient,
    /// Set when the store file could not be read: nothing is written (so accounts on disk are
    /// never overwritten), first-run setup and loopback trust are disabled.
    locked: bool,
    /// Admin token written to the data directory for local operations (CLI, health checks).
    local_token: Mutex<Option<String>>,
}

/// Name logged for requests made with the local admin token.
pub const LOCAL_ADMIN: &str = "local-admin";
/// File in the data directory that holds the local admin token.
pub const LOCAL_TOKEN_FILE: &str = "local-admin.token";

impl AuthService {
    /// Creates a fresh local admin token, writes it to `dir/local-admin.token` (owner-only) and
    /// accepts it from loopback clients from now on.
    pub fn issue_local_token(&self, dir: &std::path::Path) -> std::io::Result<()> {
        let token = random_token();
        std::fs::create_dir_all(dir)?;
        let path = dir.join(LOCAL_TOKEN_FILE);
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, &token)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
        }
        std::fs::rename(&tmp, &path)?;
        if let Ok(mut slot) = self.local_token.lock() {
            *slot = Some(token);
        }
        Ok(())
    }

    pub fn open(path: PathBuf) -> Result<Self, StoreError> {
        let mut data = AuthData::load(&path)?;
        data.prune_expired_sessions();
        let setup_token = (!data.has_users()).then(random_token);
        Ok(Self {
            stamp: Mutex::new(FileStamp {
                modified: file_modified(&path),
                checked_at: Instant::now(),
            }),
            path,
            data: RwLock::new(data),
            setup_token: Mutex::new(setup_token),
            login_failures: Mutex::new(HashMap::new()),
            last_used_flush: Mutex::new(HashMap::new()),
            pending_last_used: Mutex::new(HashMap::new()),
            local_token: Mutex::new(None),
            oidc: oidc::OidcClient::new(),
            locked: false,
        })
    }

    /// Store at the default location. If the file is unreadable the service starts *locked*:
    /// no sign-in, no setup, no writes. Check [`Self::is_locked`] to refuse to serve instead.
    pub fn open_default() -> Self {
        let path = store::default_store_path();
        Self::open(path.clone()).unwrap_or_else(|err| {
            tracing::error!(
                "Auth store {} is unreadable ({err}); management sign-in is disabled until it is fixed",
                path.display()
            );
            Self {
                stamp: Mutex::new(FileStamp {
                    modified: None,
                    checked_at: Instant::now(),
                }),
                path,
                data: RwLock::new(AuthData::default()),
                setup_token: Mutex::new(None),
                login_failures: Mutex::new(HashMap::new()),
                last_used_flush: Mutex::new(HashMap::new()),
                pending_last_used: Mutex::new(HashMap::new()),
                local_token: Mutex::new(None),
                oidc: oidc::OidcClient::new(),
                locked: true,
            }
        })
    }

    pub fn is_locked(&self) -> bool {
        self.locked
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// One-time token for remote first-run setup; `None` once an account exists.
    pub fn setup_token(&self) -> Option<String> {
        if self.has_users() {
            return None;
        }
        self.setup_token.lock().ok().and_then(|t| t.clone())
    }

    fn reload_if_changed(&self) {
        let Ok(mut stamp) = self.stamp.lock() else {
            return;
        };
        if stamp.checked_at.elapsed() < STORE_RELOAD_INTERVAL {
            return;
        }
        stamp.checked_at = Instant::now();
        let modified = file_modified(&self.path);
        if modified == stamp.modified {
            return;
        }
        match AuthData::load(&self.path) {
            Ok(fresh) => {
                if let Ok(mut data) = self.data.write() {
                    *data = fresh;
                }
                stamp.modified = modified;
                tracing::info!("Reloaded auth store after external change");
            }
            Err(err) => tracing::warn!("Ignoring unreadable auth store change: {err}"),
        }
    }

    pub fn read<T>(&self, f: impl FnOnce(&AuthData) -> T) -> T {
        self.reload_if_changed();
        let guard = self.data.read().unwrap_or_else(|p| p.into_inner());
        f(&guard)
    }

    /// Applies `f` and persists the store when it succeeds.
    pub fn write<T>(
        &self,
        f: impl FnOnce(&mut AuthData) -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        if self.locked {
            return Err(StoreError::Locked);
        }
        self.reload_if_changed();
        let mut guard = self.data.write().unwrap_or_else(|p| p.into_inner());
        let out = f(&mut guard)?;
        guard.save(&self.path)?;
        if let Ok(mut stamp) = self.stamp.lock() {
            stamp.modified = file_modified(&self.path);
        }
        Ok(out)
    }

    /// A locked store counts as having users, so loopback trust and setup stay off.
    pub fn has_users(&self) -> bool {
        self.locked || self.read(AuthData::has_users)
    }

    /// `/v1` needs credentials when the operator asked for it or any key that grants inference exists.
    pub fn inference_auth_required(&self, cfg: &AppConfig) -> bool {
        cfg.auth.require_api_key
            || legacy_key(cfg).is_some()
            || self.read(|d| d.api_keys.iter().any(|k| k.scope == KeyScope::Inference))
    }

    /// Resolves the caller from API key, session cookie, proxy headers or loopback trust.
    /// `Ok(None)` means anonymous; an invalid API key is an error rather than anonymous.
    pub fn authenticate(
        &self,
        method: &Method,
        headers: &HeaderMap,
        client: &ClientInfo,
        cfg: &AppConfig,
    ) -> Result<Option<Principal>, AuthError> {
        if let Some(secret) = presented_api_key(headers) {
            // The local token only works from this machine: it lives in a file only the server's
            // user can read, and a copy taken elsewhere is useless.
            if client.ip.is_loopback()
                && self
                    .local_token
                    .lock()
                    .ok()
                    .and_then(|t| t.clone())
                    .is_some_and(|t| constant_time_eq(&secret, &t))
            {
                return Ok(Some(Principal {
                    user_id: None,
                    username: LOCAL_ADMIN.to_string(),
                    role: Some(Role::Admin),
                    source: AuthSource::LocalToken,
                    csrf_token: None,
                    key_policy: None,
                }));
            }
            return self.authenticate_key(&secret, cfg).map(Some);
        }

        if let Some(cookie) = cookie_value(headers, SESSION_COOKIE)
            && let Some(principal) = self.session_principal(&cookie)
        {
            if !is_safe_method(method) {
                let sent = headers.get(CSRF_HEADER).and_then(|v| v.to_str().ok());
                let expected = principal.csrf_token.as_deref().unwrap_or_default();
                if !sent.is_some_and(|s| constant_time_eq(s, expected)) {
                    return Err(AuthError::Csrf);
                }
            }
            return Ok(Some(principal));
        }

        let cross_site_write = !is_safe_method(method) && !client.same_origin;
        if cfg.auth.proxy.enabled
            && client.via_trusted_proxy
            && let Some(principal) = self.proxy_principal(headers, cfg)?
        {
            if cross_site_write {
                return Err(AuthError::Csrf);
            }
            return Ok(Some(principal));
        }

        if client.direct_loopback && !self.has_users() && !cfg.auth.proxy.enabled {
            if !client.same_origin {
                return Err(AuthError::Csrf);
            }
            return Ok(Some(Principal {
                user_id: None,
                username: "local".to_string(),
                role: Some(Role::Admin),
                source: AuthSource::LocalTrust,
                csrf_token: None,
                key_policy: None,
            }));
        }
        Ok(None)
    }

    fn authenticate_key(&self, secret: &str, cfg: &AppConfig) -> Result<Principal, AuthError> {
        if let Some(legacy) = legacy_key(cfg)
            && constant_time_eq(secret, &legacy)
        {
            return Ok(Principal {
                user_id: None,
                username: "api-key".to_string(),
                role: Some(Role::Operator),
                source: AuthSource::LegacyKey,
                csrf_token: None,
                key_policy: None,
            });
        }
        let (key, creator) = self
            .read(|d| {
                d.find_api_key(secret)
                    .cloned()
                    .map(|k| (k.clone(), k.created_by.map(|id| d.user(id).cloned())))
            })
            .ok_or(AuthError::InvalidApiKey)?;
        // A key never grants more than its creator currently has; keys of disabled or deleted
        // users stop working. Keys created with the CLI (no creator) keep their scope.
        let role = match creator {
            None => key.scope.management_role(),
            Some(Some(user)) if !user.disabled => {
                key.scope.management_role().map(|r| r.min(user.role))
            }
            Some(_) => return Err(AuthError::InvalidApiKey),
        };
        let policy = key.policy();
        self.touch_api_key_last_used(key.id);
        Ok(Principal {
            user_id: key.created_by,
            username: format!("key:{}", key.name),
            role,
            source: AuthSource::ApiKey,
            csrf_token: None,
            key_policy: Some(policy),
        })
    }

    /// Updates `ApiKey.last_used_at` at most once per 60 seconds per key to avoid write storms.
    fn touch_api_key_last_used(&self, key_id: Uuid) {
        if self.locked {
            return;
        }
        let should_write = {
            let mut map = self
                .last_used_flush
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if map.len() >= MAX_TRACKED_CLIENTS {
                map.retain(|_, at| at.elapsed() < LAST_USED_UPDATE_INTERVAL);
            }
            match map.get_mut(&key_id) {
                Some(last) if last.elapsed() < LAST_USED_UPDATE_INTERVAL => false,
                Some(last) => {
                    *last = Instant::now();
                    true
                }
                None => {
                    map.insert(key_id, Instant::now());
                    true
                }
            }
        };
        if should_write {
            let now = Utc::now();
            if tokio::runtime::Handle::try_current().is_ok() {
                let mut pending = self
                    .pending_last_used
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                pending.insert(key_id, now);
            } else {
                let _ = self.write(|d| {
                    if let Some(k) = d.api_keys.iter_mut().find(|k| k.id == key_id) {
                        k.last_used_at = Some(now);
                    }
                    Ok(())
                });
            }
        }
    }

    /// Flushes queued `ApiKey.last_used_at` updates to disk (safe to run via `spawn_blocking`).
    pub(crate) fn flush_pending_last_used(&self) {
        if self.locked {
            return;
        }
        let batch: Vec<(Uuid, chrono::DateTime<Utc>)> = {
            let mut pending = self
                .pending_last_used
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if pending.is_empty() {
                return;
            }
            pending.drain().collect()
        };
        let _ = self.write(|d| {
            for (id, at) in batch {
                if let Some(k) = d.api_keys.iter_mut().find(|k| k.id == id) {
                    k.last_used_at = Some(at);
                }
            }
            Ok(())
        });
    }

    pub(crate) fn has_pending_last_used(&self) -> bool {
        !self
            .pending_last_used
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_empty()
    }

    fn session_principal(&self, cookie: &str) -> Option<Principal> {
        let hash = sha256_hex(cookie);
        let now = Utc::now();
        self.read(|d| {
            let session = d
                .sessions
                .iter()
                .find(|s| s.token_hash == hash && s.expires_at > now)?;
            let user = d.user(session.user_id).filter(|u| !u.disabled)?;
            Some(Principal {
                user_id: Some(user.id),
                username: user.username.clone(),
                role: Some(user.role),
                source: AuthSource::Session,
                csrf_token: Some(session.csrf_token.clone()),
                key_policy: None,
            })
        })
    }

    fn proxy_principal(
        &self,
        headers: &HeaderMap,
        cfg: &AppConfig,
    ) -> Result<Option<Principal>, AuthError> {
        let proxy = &cfg.auth.proxy;
        let header_str = |name: &str| {
            headers
                .get(name)
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(ToOwned::to_owned)
        };
        let Some(username) = header_str(&proxy.user_header) else {
            return Ok(None);
        };
        let groups: Vec<String> = header_str(&proxy.groups_header)
            .map(|g| g.split(',').map(|s| s.trim().to_string()).collect())
            .unwrap_or_default();
        let mapped = mapped_role(
            &groups,
            &proxy.admin_groups,
            &proxy.operator_groups,
            proxy.default_role,
        );
        let email = header_str(&proxy.email_header);
        let to_principal = |u: User| {
            (!u.disabled).then_some(Principal {
                user_id: Some(u.id),
                username: u.username,
                role: Some(u.role),
                source: AuthSource::Proxy,
                csrf_token: None,
                key_policy: None,
            })
        };
        // Fast path without a disk write: known user whose role and email are unchanged.
        if let Some(known) = self.read(|d| d.user_by_name(&username).cloned())
            && mapped.is_none_or(|r| r == known.role)
            && (email.is_none() || email == known.email)
        {
            return Ok(to_principal(known));
        }
        let user = self.write(|d| {
            if let Some(existing) = d.user_by_name(&username).cloned() {
                let user = d
                    .users
                    .iter_mut()
                    .find(|u| u.id == existing.id)
                    .ok_or(StoreError::UserNotFound)?;
                if let Some(role) = mapped {
                    user.role = role;
                }
                if email.is_some() {
                    user.email = email.clone();
                }
                return Ok(Some(user.clone()));
            }
            if !proxy.auto_create_users {
                return Ok(None);
            }
            let created = d.create_user(&username, None, mapped.unwrap_or(proxy.default_role))?;
            let stored = d
                .users
                .iter_mut()
                .find(|u| u.id == created.id)
                .ok_or(StoreError::UserNotFound)?;
            stored.email = email.clone();
            Ok(Some(stored.clone()))
        })?;
        Ok(user.and_then(to_principal))
    }

    /// Counts an attempt before the credentials are checked (check and count are one step, so
    /// parallel attempts cannot exceed the limit). A successful sign-in clears the counter.
    fn begin_attempt(&self, ip: IpAddr) -> Result<(), AuthError> {
        let mut attempts = self
            .login_failures
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        attempts.retain(|_, (_, since)| since.elapsed() < LOGIN_FAILURE_WINDOW);
        if attempts.len() >= MAX_TRACKED_CLIENTS {
            attempts.retain(|_, (count, _)| *count >= LOGIN_FAILURE_LIMIT);
        }
        let entry = attempts.entry(ip).or_insert((0, Instant::now()));
        if entry.0 >= LOGIN_FAILURE_LIMIT {
            return Err(AuthError::RateLimited);
        }
        entry.0 += 1;
        Ok(())
    }

    fn clear_attempts(&self, ip: IpAddr) {
        self.login_failures
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&ip);
    }

    pub fn login_password(
        &self,
        username: &str,
        password: &str,
        client: &ClientInfo,
        cfg: &AppConfig,
    ) -> Result<(PublicUser, NewSession), AuthError> {
        if !cfg.auth.local_login {
            return Err(AuthError::LocalLoginDisabled);
        }
        self.begin_attempt(client.ip)?;
        let user = self.read(|d| d.user_by_name(username).cloned());
        let valid = user.as_ref().is_some_and(|u| {
            !u.disabled
                && u.password_hash
                    .as_deref()
                    .is_some_and(|h| store::verify_password(password, h))
        });
        let Some(user) = user.filter(|_| valid) else {
            tracing::warn!(
                "Failed sign-in for '{}' from {}",
                username.trim(),
                client.ip
            );
            return Err(AuthError::BadCredentials);
        };
        self.clear_attempts(client.ip);
        let session = self.start_session(user.id, cfg)?;
        tracing::info!("User '{}' signed in from {}", user.username, client.ip);
        Ok((PublicUser::from(&user), session))
    }

    /// Creates the first admin account. Allowed for direct loopback clients or with the setup token.
    pub fn complete_setup(
        &self,
        username: &str,
        password: &str,
        setup_token: Option<&str>,
        client: &ClientInfo,
        cfg: &AppConfig,
    ) -> Result<(PublicUser, NewSession), AuthError> {
        if self.has_users() {
            return Err(AuthError::SetupComplete);
        }
        if !client.direct_loopback {
            self.begin_attempt(client.ip)?;
            let expected = self.setup_token().unwrap_or_default();
            if !setup_token
                .is_some_and(|t| !expected.is_empty() && constant_time_eq(t.trim(), &expected))
            {
                return Err(AuthError::BadSetupToken);
            }
        }
        let user = self.write(|d| {
            if d.has_users() {
                return Err(StoreError::UserExists(username.to_string()));
            }
            d.create_user(username, Some(password), Role::Admin)
        })?;
        if let Ok(mut token) = self.setup_token.lock() {
            *token = None;
        }
        tracing::info!("First admin account '{}' created", user.username);
        let session = self.start_session(user.id, cfg)?;
        Ok((PublicUser::from(&user), session))
    }

    pub fn start_session(&self, user_id: Uuid, cfg: &AppConfig) -> Result<NewSession, StoreError> {
        let token = random_token();
        let csrf_token = random_token();
        let max_age_secs = i64::try_from(cfg.web.session_ttl_hours.max(1))
            .unwrap_or(i64::MAX / SECONDS_PER_HOUR)
            .saturating_mul(SECONDS_PER_HOUR);
        let now = Utc::now();
        let session = Session {
            token_hash: sha256_hex(&token),
            user_id,
            csrf_token: csrf_token.clone(),
            created_at: now,
            expires_at: now + ChronoDuration::seconds(max_age_secs),
        };
        self.write(|d| {
            d.prune_expired_sessions();
            d.sessions.push(session);
            if let Some(user) = d.users.iter_mut().find(|u| u.id == user_id) {
                user.last_login_at = Some(now);
            }
            Ok(())
        })?;
        Ok(NewSession {
            token,
            csrf_token,
            max_age_secs,
        })
    }

    pub fn end_session(&self, headers: &HeaderMap) {
        if let Some(cookie) = cookie_value(headers, SESSION_COOKIE) {
            let hash = sha256_hex(&cookie);
            let _ = self.write(|d| {
                d.sessions.retain(|s| s.token_hash != hash);
                Ok(())
            });
        }
    }

    pub fn change_own_password(
        &self,
        user_id: Uuid,
        current: &str,
        new_password: &str,
        cfg: &AppConfig,
    ) -> Result<NewSession, AuthError> {
        let user = self
            .read(|d| d.user(user_id).cloned())
            .ok_or(AuthError::Store(StoreError::UserNotFound))?;
        if let Some(hash) = user.password_hash.as_deref()
            && !store::verify_password(current, hash)
        {
            return Err(AuthError::BadCredentials);
        }
        self.write(|d| d.update_user(user_id, None, None, Some(new_password)))?;
        // Other sessions were revoked by the password change; keep the caller signed in.
        Ok(self.start_session(user_id, cfg)?)
    }

    pub async fn oidc_begin(
        &self,
        cfg: &AppConfig,
        redirect_uri: &str,
        next: Option<String>,
    ) -> Result<(String, String), AuthError> {
        Ok(self.oidc.begin(&cfg.auth.oidc, redirect_uri, next).await?)
    }

    /// Finishes the code flow, provisions/updates the user and starts a session.
    pub async fn oidc_complete(
        &self,
        cfg: &AppConfig,
        code: &str,
        state: &str,
        browser_state: Option<&str>,
    ) -> Result<(PublicUser, NewSession, Option<String>), AuthError> {
        let oidc_cfg = &cfg.auth.oidc;
        let identity = self
            .oidc
            .complete(oidc_cfg, code, state, browser_state)
            .await?;
        if !oidc_cfg.allowed_groups.is_empty()
            && !identity
                .groups
                .iter()
                .any(|g| oidc_cfg.allowed_groups.iter().any(|a| a == g))
        {
            return Err(OidcError::NotAllowed.into());
        }
        let mapped = mapped_role(
            &identity.groups,
            &oidc_cfg.admin_groups,
            &oidc_cfg.operator_groups,
            oidc_cfg.default_role,
        );
        let user = self.write(|d| {
            // An account an admin created for single sign-on (same user name, no password, not
            // linked yet) is linked on its first sign-in. Accounts with a password are never
            // taken over this way.
            let pre_created = || {
                let id = d
                    .user_by_name(&identity.username)
                    .filter(|u| u.oidc_subject.is_none() && u.password_hash.is_none())?
                    .id;
                d.users.iter().position(|u| u.id == id)
            };
            let linked = d
                .users
                .iter()
                .position(|u| u.oidc_subject.as_deref() == Some(identity.subject.as_str()))
                .or_else(pre_created);
            let index = match linked {
                Some(i) => i,
                None => {
                    if !oidc_cfg.auto_create_users {
                        return Err(StoreError::UserNotFound);
                    }
                    let name = d.unique_username(&identity.username);
                    let user =
                        d.create_user(&name, None, mapped.unwrap_or(oidc_cfg.default_role))?;
                    d.users
                        .iter()
                        .position(|u| u.id == user.id)
                        .ok_or(StoreError::UserNotFound)?
                }
            };
            let user = &mut d.users[index];
            user.oidc_subject = Some(identity.subject.clone());
            user.display_name = identity.display_name.clone().or(user.display_name.take());
            user.email = identity.email.clone().or(user.email.take());
            if let Some(role) = mapped {
                user.role = role;
            }
            Ok(user.clone())
        });
        let user = match user {
            Ok(u) => u,
            Err(StoreError::UserNotFound) => return Err(OidcError::NoAccount.into()),
            Err(e) => return Err(e.into()),
        };
        if user.disabled {
            return Err(OidcError::NoAccount.into());
        }
        let session = self.start_session(user.id, cfg)?;
        tracing::info!(
            "User '{}' signed in via {}",
            user.username,
            oidc_cfg.display_name
        );
        Ok((PublicUser::from(&user), session, identity.next))
    }
}

fn file_modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

fn legacy_key(cfg: &AppConfig) -> Option<String> {
    cfg.server
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .map(ToOwned::to_owned)
}

fn is_safe_method(method: &Method) -> bool {
    matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS)
}

/// Role from group membership. With any group mapping configured the identity provider is
/// authoritative: users in no mapped group get `default` (so removal from a group demotes).
/// Without mappings, `None` keeps the role an admin assigned in Enif.
fn mapped_role(
    groups: &[String],
    admin: &[String],
    operator: &[String],
    default: Role,
) -> Option<Role> {
    if admin.is_empty() && operator.is_empty() {
        return None;
    }
    let member = |list: &[String]| groups.iter().any(|g| list.iter().any(|l| l == g));
    Some(if member(admin) {
        Role::Admin
    } else if member(operator) {
        Role::Operator
    } else {
        default
    })
}

pub fn presented_api_key(headers: &HeaderMap) -> Option<String> {
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| {
            s.strip_prefix("Bearer ")
                .or_else(|| s.strip_prefix("bearer "))
        })
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let x_api_key = headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    bearer.or(x_api_key).map(ToOwned::to_owned)
}

pub fn cookie_value(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(';'))
        .filter_map(|pair| pair.trim().split_once('='))
        .find(|(k, _)| *k == name)
        .map(|(_, v)| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// `Set-Cookie` value for an HttpOnly, SameSite=Lax cookie (`max_age_secs = 0` clears it).
pub fn set_cookie(name: &str, value: &str, max_age_secs: i64, secure: bool) -> String {
    let secure = if secure { "; Secure" } else { "" };
    format!("{name}={value}; Path=/; HttpOnly; SameSite=Lax; Max-Age={max_age_secs}{secure}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    fn service() -> (AuthService, PathBuf) {
        let dir = std::env::temp_dir().join(format!("enif-auth-test-{}", Uuid::new_v4()));
        let path = dir.join("auth.json");
        (AuthService::open(path.clone()).expect("open store"), dir)
    }

    fn client(loopback: bool) -> ClientInfo {
        ClientInfo {
            ip: if loopback {
                IpAddr::from([127, 0, 0, 1])
            } else {
                IpAddr::from([10, 0, 0, 9])
            },
            direct_loopback: loopback,
            https: false,
            via_trusted_proxy: false,
            same_origin: true,
        }
    }

    #[test]
    fn local_admin_token_works_only_from_this_machine() {
        let (auth, dir) = service();
        auth.issue_local_token(&dir).expect("token");
        let token = std::fs::read_to_string(dir.join(LOCAL_TOKEN_FILE)).expect("token file");
        let cfg = AppConfig::default();
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {token}")).expect("hdr"),
        );
        let p = auth
            .authenticate(&Method::POST, &headers, &client(true), &cfg)
            .expect("ok")
            .expect("principal");
        assert_eq!(p.source, AuthSource::LocalToken);
        assert!(p.require(Role::Admin).is_ok());
        assert!(
            auth.authenticate(&Method::POST, &headers, &client(false), &cfg)
                .is_err(),
            "a copied token is useless from another address"
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn loopback_is_trusted_only_until_first_account() {
        let (auth, dir) = service();
        let cfg = AppConfig::default();
        let headers = HeaderMap::new();
        let local = auth
            .authenticate(&Method::GET, &headers, &client(true), &cfg)
            .expect("auth");
        assert_eq!(local.map(|p| p.source), Some(AuthSource::LocalTrust));
        assert!(
            auth.authenticate(&Method::GET, &headers, &client(false), &cfg)
                .expect("auth")
                .is_none()
        );

        let err = auth.complete_setup("admin", "password123", None, &client(false), &cfg);
        assert!(matches!(err, Err(AuthError::BadSetupToken)));
        let token = auth
            .setup_token()
            .expect("setup token before first account");
        auth.complete_setup("admin", "password123", Some(&token), &client(false), &cfg)
            .expect("remote setup with token");
        assert!(auth.setup_token().is_none());
        assert!(
            auth.authenticate(&Method::GET, &headers, &client(true), &cfg)
                .expect("auth")
                .is_none()
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn session_requires_csrf_for_unsafe_methods() {
        let (auth, dir) = service();
        let cfg = AppConfig::default();
        let (_, session) = auth
            .complete_setup("admin", "password123", None, &client(true), &cfg)
            .expect("setup");
        let mut headers = HeaderMap::new();
        headers.insert(
            header::COOKIE,
            HeaderValue::from_str(&format!("other=1; {SESSION_COOKIE}={}", session.token))
                .expect("cookie"),
        );
        let get = auth
            .authenticate(&Method::GET, &headers, &client(false), &cfg)
            .expect("get");
        assert_eq!(get.and_then(|p| p.role), Some(Role::Admin));
        assert!(matches!(
            auth.authenticate(&Method::POST, &headers, &client(false), &cfg),
            Err(AuthError::Csrf)
        ));
        headers.insert(
            CSRF_HEADER,
            HeaderValue::from_str(&session.csrf_token).expect("csrf"),
        );
        assert!(
            auth.authenticate(&Method::POST, &headers, &client(false), &cfg)
                .expect("post")
                .is_some()
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn api_keys_and_inference_requirement() {
        let (auth, dir) = service();
        let cfg = AppConfig::default();
        assert!(!auth.inference_auth_required(&cfg));
        let (_, admin_secret) = auth
            .write(|d| Ok(d.create_api_key("cli", KeyScope::Admin, None, None)))
            .expect("key");
        assert!(
            !auth.inference_auth_required(&cfg),
            "management keys do not lock /v1"
        );
        let (_, secret) = auth
            .write(|d| Ok(d.create_api_key("app", KeyScope::Inference, None, None)))
            .expect("key");
        assert!(auth.inference_auth_required(&cfg));
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {secret}")).expect("hdr"),
        );
        let p = auth
            .authenticate(&Method::POST, &headers, &client(false), &cfg)
            .expect("ok")
            .expect("principal");
        assert!(p.may_infer());
        assert!(p.require(Role::Viewer).is_err());
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {admin_secret}")).expect("hdr"),
        );
        let p = auth
            .authenticate(&Method::POST, &headers, &client(false), &cfg)
            .expect("ok")
            .expect("principal");
        assert!(p.require(Role::Admin).is_ok());
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer enif_wrong"),
        );
        assert!(matches!(
            auth.authenticate(&Method::POST, &headers, &client(true), &cfg),
            Err(AuthError::InvalidApiKey)
        ));
        let _ = std::fs::remove_dir_all(dir);
    }

    fn request_headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
        let mut headers = HeaderMap::new();
        for (name, value) in pairs {
            headers.insert(*name, HeaderValue::from_str(value).expect("header"));
        }
        headers
    }

    #[test]
    fn loopback_trust_rejects_rebinding_and_cross_site_writes() {
        let web = AppConfig::default().web;
        let peer: SocketAddr = "127.0.0.1:50000".parse().expect("addr");
        let local =
            ClientInfo::from_request(peer, &request_headers(&[("host", "127.0.0.1:1234")]), &web);
        assert!(local.direct_loopback && local.same_origin);
        let rebound = ClientInfo::from_request(
            peer,
            &request_headers(&[("host", "evil.example:1234")]),
            &web,
        );
        assert!(
            !rebound.direct_loopback,
            "DNS rebinding sends a foreign Host"
        );
        let cross = ClientInfo::from_request(
            peer,
            &request_headers(&[
                ("host", "localhost:1234"),
                ("origin", "https://evil.example"),
            ]),
            &web,
        );
        assert!(cross.direct_loopback && !cross.same_origin);
        let (auth, dir) = service();
        let cfg = AppConfig::default();
        assert!(matches!(
            auth.authenticate(&Method::POST, &HeaderMap::new(), &cross, &cfg),
            Err(AuthError::Csrf)
        ));
        let v6 = ClientInfo::from_request(peer, &request_headers(&[("host", "[::1]:1234")]), &web);
        assert!(v6.direct_loopback);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn forwarded_for_is_read_from_the_right() {
        let mut web = AppConfig::default().web;
        web.trust_proxy_headers = true;
        let proxy: SocketAddr = "127.0.0.1:50000".parse().expect("addr");
        let info = ClientInfo::from_request(
            proxy,
            &request_headers(&[
                ("host", "enif.example"),
                ("x-forwarded-for", "6.6.6.6, 10.0.0.7"),
            ]),
            &web,
        );
        assert_eq!(
            info.ip,
            IpAddr::from([10, 0, 0, 7]),
            "left-most entry is client-controlled"
        );
    }

    #[test]
    fn keys_are_bounded_by_their_creator() {
        let (auth, dir) = service();
        let cfg = AppConfig::default();
        let user = auth
            .write(|d| d.create_user("ops", Some("password123"), Role::Admin))
            .expect("user");
        let (_, secret) = auth
            .write(|d| Ok(d.create_api_key("k", KeyScope::Admin, Some(user.id), None)))
            .expect("key");
        auth.write(|d| d.create_user("other", Some("password123"), Role::Admin))
            .expect("second admin");
        auth.write(|d| d.update_user(user.id, Some(Role::Viewer), None, None))
            .expect("demote");
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {secret}")).expect("hdr"),
        );
        let p = auth
            .authenticate(&Method::GET, &headers, &client(false), &cfg)
            .expect("ok")
            .expect("principal");
        assert_eq!(p.role, Some(Role::Viewer));
        auth.write(|d| d.update_user(user.id, None, Some(true), None))
            .expect("disable");
        assert!(matches!(
            auth.authenticate(&Method::GET, &headers, &client(false), &cfg),
            Err(AuthError::InvalidApiKey)
        ));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn group_mapping_demotes_users_who_left_the_group() {
        let admin = vec!["admins".to_string()];
        assert_eq!(
            mapped_role(&["admins".into()], &admin, &[], Role::Viewer),
            Some(Role::Admin)
        );
        assert_eq!(
            mapped_role(&["devs".into()], &admin, &[], Role::Viewer),
            Some(Role::Viewer)
        );
        assert_eq!(mapped_role(&["devs".into()], &[], &[], Role::Viewer), None);
    }

    #[test]
    fn failed_logins_are_rate_limited() {
        let (auth, dir) = service();
        let cfg = AppConfig::default();
        auth.complete_setup("admin", "password123", None, &client(true), &cfg)
            .expect("setup");
        for _ in 0..LOGIN_FAILURE_LIMIT {
            assert!(matches!(
                auth.login_password("admin", "nope-nope", &client(false), &cfg),
                Err(AuthError::BadCredentials)
            ));
        }
        assert!(matches!(
            auth.login_password("admin", "password123", &client(false), &cfg),
            Err(AuthError::RateLimited)
        ));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn rate_limiter_enforces_sliding_rpm_and_tpm_windows() {
        let limiter = RateLimiter::new();
        let key_id = Uuid::new_v4();
        let t0 = Instant::now();

        assert!(
            limiter
                .check_and_record_at(key_id, Some(2), None, t0)
                .is_ok()
        );
        assert!(
            limiter
                .check_and_record_at(key_id, Some(2), None, t0 + Duration::from_secs(10))
                .is_ok()
        );
        let retry = limiter
            .check_and_record_at(key_id, Some(2), None, t0 + Duration::from_secs(20))
            .expect_err("3rd request in 60s should be limited");
        assert_eq!(retry, 40);

        // Once the first request slides past 60s, a new request is allowed.
        assert!(
            limiter
                .check_and_record_at(key_id, Some(2), None, t0 + Duration::from_secs(60))
                .is_ok()
        );

        // TPM pre-check blocks once cumulative tokens in the last 60s reach limit.
        let tpm_key = Uuid::new_v4();
        assert!(
            limiter
                .check_and_record_at(tpm_key, None, Some(100), t0)
                .is_ok()
        );
        limiter.record_tokens_at(tpm_key, 60, t0);
        assert!(
            limiter
                .check_and_record_at(tpm_key, None, Some(100), t0 + Duration::from_secs(5))
                .is_ok()
        );
        limiter.record_tokens_at(tpm_key, 40, t0 + Duration::from_secs(5));
        let retry_tpm = limiter
            .check_and_record_at(tpm_key, None, Some(100), t0 + Duration::from_secs(15))
            .expect_err("100 tokens used >= limit 100");
        assert_eq!(retry_tpm, 45);
        assert!(
            limiter
                .check_and_record_at(tpm_key, None, Some(100), t0 + Duration::from_secs(60))
                .is_ok()
        );
    }

    #[test]
    fn model_acl_globs_match_exact_and_trailing_wildcard_case_insensitively() {
        assert!(model_pattern_matches("llama-3-8b", "Llama-3-8B"));
        assert!(!model_pattern_matches("llama-3-8b", "llama-3-8b-instruct"));
        assert!(model_pattern_matches("qwen-*", "Qwen-2.5-Coder"));
        assert!(model_pattern_matches("qwen-*", "qwen-"));
        assert!(!model_pattern_matches("qwen-*", "mistral-7b"));
        assert!(model_pattern_matches("*", "anything"));

        let policy = ApiKeyPolicy {
            id: Uuid::new_v4(),
            rate_limit_rpm: None,
            rate_limit_tpm: None,
            allowed_models: vec!["qwen-*".into(), "embedding-v1".into()],
        };
        assert!(policy.allows_model("QWEN-3-8B"));
        assert!(policy.allows_model("embedding-v1"));
        assert!(!policy.allows_model("llama-3-70b"));
        assert!(!policy.allows_model(""));

        let open = ApiKeyPolicy {
            id: Uuid::new_v4(),
            rate_limit_rpm: None,
            rate_limit_tpm: None,
            allowed_models: Vec::new(),
        };
        assert!(open.allows_model("anything"));
    }

    #[test]
    fn api_key_last_used_at_is_throttled() {
        let (auth, dir) = service();
        let cfg = AppConfig::default();
        let (key, secret) = auth
            .write(|d| Ok(d.create_api_key("app", KeyScope::Inference, None, None)))
            .expect("key");
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {secret}")).expect("hdr"),
        );
        auth.authenticate(&Method::POST, &headers, &client(false), &cfg)
            .expect("first auth");
        let first = auth
            .read(|d| {
                d.api_keys
                    .iter()
                    .find(|k| k.id == key.id)
                    .and_then(|k| k.last_used_at)
            })
            .expect("last_used_at populated");
        std::thread::sleep(Duration::from_millis(15));
        auth.authenticate(&Method::POST, &headers, &client(false), &cfg)
            .expect("second auth");
        let second = auth
            .read(|d| {
                d.api_keys
                    .iter()
                    .find(|k| k.id == key.id)
                    .and_then(|k| k.last_used_at)
            })
            .expect("last_used_at still populated");
        assert_eq!(
            first, second,
            "second auth within 60s must not rewrite auth.json"
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}
