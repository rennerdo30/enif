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

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime};

use axum::http::{HeaderMap, Method, header};
use chrono::{Duration as ChronoDuration, Utc};
use enif_core::{AppConfig, Role, WebConfig};
use serde::Serialize;
use thiserror::Error;
use uuid::Uuid;

pub use oidc::OidcError;
use store::{AuthData, KeyScope, Session, StoreError, User};
use token::{constant_time_eq, random_token, sha256_hex};

pub const SESSION_COOKIE: &str = "enif_session";
pub const OIDC_STATE_COOKIE: &str = "enif_oidc";
pub const CSRF_HEADER: &str = "x-csrf-token";
/// How often the store file is checked for edits made by the `enif` CLI.
const STORE_RELOAD_INTERVAL: Duration = Duration::from_secs(2);
const LOGIN_FAILURE_LIMIT: u32 = 10;
const LOGIN_FAILURE_WINDOW: Duration = Duration::from_secs(15 * 60);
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
        let ip = if trust_headers {
            headers
                .get("x-forwarded-for")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.split(',').next())
                .and_then(|v| v.trim().parse::<IpAddr>().ok())
                .unwrap_or(peer_ip)
        } else {
            peer_ip
        };
        let forwarded_https = trust_headers
            && headers
                .get("x-forwarded-proto")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.eq_ignore_ascii_case("https"));
        let public_https = web
            .public_url
            .as_deref()
            .is_some_and(|u| u.trim().to_ascii_lowercase().starts_with("https://"));
        Self {
            ip,
            direct_loopback: peer_ip.is_loopback() && !forwarded,
            https: forwarded_https || public_https,
            via_trusted_proxy,
        }
    }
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

pub struct AuthService {
    path: PathBuf,
    data: RwLock<AuthData>,
    stamp: Mutex<FileStamp>,
    setup_token: Mutex<Option<String>>,
    login_failures: Mutex<HashMap<IpAddr, (u32, Instant)>>,
    oidc: oidc::OidcClient,
}

impl AuthService {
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
            oidc: oidc::OidcClient::new(),
        })
    }

    /// Store at the default location; falls back to an in-memory store (with a warning)
    /// if the file is unreadable, so the gateway still starts.
    pub fn open_default() -> Self {
        let path = store::default_store_path();
        Self::open(path.clone()).unwrap_or_else(|err| {
            tracing::error!(
                "Auth store {} unreadable ({err}); starting with an empty store",
                path.display()
            );
            Self {
                stamp: Mutex::new(FileStamp {
                    modified: None,
                    checked_at: Instant::now(),
                }),
                path,
                data: RwLock::new(AuthData::default()),
                setup_token: Mutex::new(Some(random_token())),
                login_failures: Mutex::new(HashMap::new()),
                oidc: oidc::OidcClient::new(),
            }
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// One-time token for remote first-run setup; `None` once an account exists.
    pub fn setup_token(&self) -> Option<String> {
        self.reload_if_changed();
        if self.read(AuthData::has_users) {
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
        self.reload_if_changed();
        let mut guard = self.data.write().unwrap_or_else(|p| p.into_inner());
        let out = f(&mut guard)?;
        guard.save(&self.path)?;
        if let Ok(mut stamp) = self.stamp.lock() {
            stamp.modified = file_modified(&self.path);
        }
        Ok(out)
    }

    pub fn has_users(&self) -> bool {
        self.read(AuthData::has_users)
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

        if cfg.auth.proxy.enabled
            && client.via_trusted_proxy
            && let Some(principal) = self.proxy_principal(headers, cfg)?
        {
            return Ok(Some(principal));
        }

        if client.direct_loopback && !self.has_users() && !cfg.auth.proxy.enabled {
            return Ok(Some(Principal {
                user_id: None,
                username: "local".to_string(),
                role: Some(Role::Admin),
                source: AuthSource::LocalTrust,
                csrf_token: None,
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
            });
        }
        let key = self
            .read(|d| d.find_api_key(secret).cloned())
            .ok_or(AuthError::InvalidApiKey)?;
        Ok(Principal {
            user_id: key.created_by,
            username: format!("key:{}", key.name),
            role: key.scope.management_role(),
            source: AuthSource::ApiKey,
            csrf_token: None,
        })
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
        let mapped = map_groups(&groups, &proxy.admin_groups, &proxy.operator_groups);
        let email = header_str(&proxy.email_header);
        let to_principal = |u: User| {
            (!u.disabled).then_some(Principal {
                user_id: Some(u.id),
                username: u.username,
                role: Some(u.role),
                source: AuthSource::Proxy,
                csrf_token: None,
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

    fn check_rate_limit(&self, ip: IpAddr) -> Result<(), AuthError> {
        let mut failures = self
            .login_failures
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        failures.retain(|_, (_, since)| since.elapsed() < LOGIN_FAILURE_WINDOW);
        match failures.get(&ip) {
            Some((count, _)) if *count >= LOGIN_FAILURE_LIMIT => Err(AuthError::RateLimited),
            _ => Ok(()),
        }
    }

    fn record_failure(&self, ip: IpAddr) {
        let mut failures = self
            .login_failures
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let entry = failures.entry(ip).or_insert((0, Instant::now()));
        entry.0 += 1;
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
        self.check_rate_limit(client.ip)?;
        let user = self.read(|d| d.user_by_name(username).cloned());
        let valid = user.as_ref().is_some_and(|u| {
            !u.disabled
                && u.password_hash
                    .as_deref()
                    .is_some_and(|h| store::verify_password(password, h))
        });
        let Some(user) = user.filter(|_| valid) else {
            self.record_failure(client.ip);
            tracing::warn!(
                "Failed sign-in for '{}' from {}",
                username.trim(),
                client.ip
            );
            return Err(AuthError::BadCredentials);
        };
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
            self.check_rate_limit(client.ip)?;
            let expected = self.setup_token().unwrap_or_default();
            if !setup_token
                .is_some_and(|t| !expected.is_empty() && constant_time_eq(t.trim(), &expected))
            {
                self.record_failure(client.ip);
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
        let mapped = map_groups(
            &identity.groups,
            &oidc_cfg.admin_groups,
            &oidc_cfg.operator_groups,
        );
        let user = self.write(|d| {
            let linked = d
                .users
                .iter()
                .position(|u| u.oidc_subject.as_deref() == Some(identity.subject.as_str()));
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

/// Highest role granted by group membership, if any mapping matches.
fn map_groups(groups: &[String], admin: &[String], operator: &[String]) -> Option<Role> {
    let member = |list: &[String]| groups.iter().any(|g| list.iter().any(|l| l == g));
    if member(admin) {
        Some(Role::Admin)
    } else if member(operator) {
        Some(Role::Operator)
    } else {
        None
    }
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
        }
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
}
