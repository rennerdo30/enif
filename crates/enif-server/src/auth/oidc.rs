//! Minimal OpenID Connect relying party: authorization code flow with PKCE (S256).
//!
//! Tokens come straight from the token endpoint over TLS, so the ID token's issuer, audience,
//! expiry and nonce are validated without verifying its signature (OIDC Core 1.0 §3.1.3.7).
//! Profile and group claims are then read from the UserInfo endpoint when it exists.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use chrono::Utc;
use enif_core::OidcConfig;
use serde::Deserialize;
use serde_json::{Map, Value};
use thiserror::Error;

use super::token::{base64url_decode, constant_time_eq, pkce_challenge, random_token};

const DISCOVERY_PATH: &str = "/.well-known/openid-configuration";
const DISCOVERY_CACHE_TTL: Duration = Duration::from_secs(3600);
const PENDING_LOGIN_TTL: Duration = Duration::from_secs(600);
const HTTP_TIMEOUT: Duration = Duration::from_secs(15);
/// Accepted clock difference between Enif and the identity provider.
const CLOCK_SKEW_SECS: i64 = 120;

#[derive(Debug, Error)]
pub enum OidcError {
    #[error("Single sign-on is not enabled")]
    Disabled,
    #[error("Single sign-on is misconfigured: {0}")]
    Misconfigured(String),
    #[error("Could not reach the identity provider: {0}")]
    Provider(String),
    #[error("The sign-in attempt expired or was started in another browser; try again")]
    InvalidState,
    #[error("The identity provider rejected the sign-in: {0}")]
    Rejected(String),
    #[error("Invalid ID token: {0}")]
    InvalidIdToken(String),
    #[error("Your account is not in a group that may use this server")]
    NotAllowed,
    #[error("No Enif account exists for this identity; ask an administrator")]
    NoAccount,
}

#[derive(Debug, Clone, Deserialize)]
struct Discovery {
    issuer: String,
    authorization_endpoint: String,
    token_endpoint: String,
    #[serde(default)]
    userinfo_endpoint: Option<String>,
    #[serde(default)]
    token_endpoint_auth_methods_supported: Option<Vec<String>>,
}

struct PendingLogin {
    verifier: String,
    nonce: String,
    redirect_uri: String,
    next: Option<String>,
    created: Instant,
}

#[derive(Deserialize)]
struct TokenResponse {
    #[serde(default)]
    access_token: Option<String>,
    #[serde(default)]
    id_token: Option<String>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    error_description: Option<String>,
}

/// Identity established by a completed sign-in.
pub struct OidcIdentity {
    /// `issuer|sub`, stable across renames at the provider.
    pub subject: String,
    pub username: String,
    pub display_name: Option<String>,
    pub email: Option<String>,
    pub groups: Vec<String>,
    pub next: Option<String>,
}

pub struct OidcClient {
    http: reqwest::Client,
    discovery: tokio::sync::Mutex<Option<(String, Discovery, Instant)>>,
    pending: Mutex<HashMap<String, PendingLogin>>,
}

impl OidcClient {
    pub fn new() -> Self {
        Self {
            http: reqwest::Client::builder()
                .timeout(HTTP_TIMEOUT)
                .build()
                .unwrap_or_else(|_| reqwest::Client::new()),
            discovery: tokio::sync::Mutex::new(None),
            pending: Mutex::new(HashMap::new()),
        }
    }

    async fn discover(&self, cfg: &OidcConfig) -> Result<Discovery, OidcError> {
        let issuer = cfg.issuer_url.trim().trim_end_matches('/').to_string();
        if !cfg.enabled {
            return Err(OidcError::Disabled);
        }
        if issuer.is_empty() || cfg.client_id.trim().is_empty() {
            return Err(OidcError::Misconfigured(
                "issuer URL and client ID are required".into(),
            ));
        }
        let mut cache = self.discovery.lock().await;
        if let Some((cached_issuer, doc, at)) = cache.as_ref()
            && *cached_issuer == issuer
            && at.elapsed() < DISCOVERY_CACHE_TTL
        {
            return Ok(doc.clone());
        }
        let doc: Discovery = self
            .http
            .get(format!("{issuer}{DISCOVERY_PATH}"))
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|e| OidcError::Provider(e.to_string()))?
            .json()
            .await
            .map_err(|e| OidcError::Provider(format!("invalid discovery document: {e}")))?;
        if doc.issuer.trim_end_matches('/') != issuer {
            return Err(OidcError::Misconfigured(format!(
                "issuer mismatch: configured '{issuer}', provider reports '{}'",
                doc.issuer
            )));
        }
        *cache = Some((issuer, doc.clone(), Instant::now()));
        Ok(doc)
    }

    /// Returns the provider authorization URL and the `state` value to bind to the browser.
    pub async fn begin(
        &self,
        cfg: &OidcConfig,
        redirect_uri: &str,
        next: Option<String>,
    ) -> Result<(String, String), OidcError> {
        let doc = self.discover(cfg).await?;
        let state = random_token();
        let pending = PendingLogin {
            verifier: random_token(),
            nonce: random_token(),
            redirect_uri: redirect_uri.to_string(),
            next,
            created: Instant::now(),
        };
        let mut url = reqwest::Url::parse(&doc.authorization_endpoint)
            .map_err(|e| OidcError::Provider(format!("invalid authorization endpoint: {e}")))?;
        let scopes = if cfg.scopes.iter().any(|s| s == "openid") {
            cfg.scopes.join(" ")
        } else {
            std::iter::once("openid".to_string())
                .chain(cfg.scopes.iter().cloned())
                .collect::<Vec<_>>()
                .join(" ")
        };
        url.query_pairs_mut()
            .append_pair("response_type", "code")
            .append_pair("client_id", cfg.client_id.trim())
            .append_pair("redirect_uri", redirect_uri)
            .append_pair("scope", &scopes)
            .append_pair("state", &state)
            .append_pair("nonce", &pending.nonce)
            .append_pair("code_challenge", &pkce_challenge(&pending.verifier))
            .append_pair("code_challenge_method", "S256");
        let mut map = self.pending.lock().unwrap_or_else(|p| p.into_inner());
        map.retain(|_, p| p.created.elapsed() < PENDING_LOGIN_TTL);
        map.insert(state.clone(), pending);
        Ok((url.to_string(), state))
    }

    pub async fn complete(
        &self,
        cfg: &OidcConfig,
        code: &str,
        state: &str,
        browser_state: Option<&str>,
    ) -> Result<OidcIdentity, OidcError> {
        if !browser_state.is_some_and(|b| constant_time_eq(b, state)) {
            return Err(OidcError::InvalidState);
        }
        let pending = self
            .pending
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(state)
            .filter(|p| p.created.elapsed() < PENDING_LOGIN_TTL)
            .ok_or(OidcError::InvalidState)?;
        let doc = self.discover(cfg).await?;
        let client_id = cfg.client_id.trim();

        let mut form = vec![
            ("grant_type", "authorization_code".to_string()),
            ("code", code.to_string()),
            ("redirect_uri", pending.redirect_uri.clone()),
            ("code_verifier", pending.verifier.clone()),
            ("client_id", client_id.to_string()),
        ];
        let mut request = self.http.post(&doc.token_endpoint);
        if let Some(secret) = cfg.effective_client_secret() {
            // client_secret_basic is the spec default when the provider lists no methods.
            let basic = doc
                .token_endpoint_auth_methods_supported
                .as_ref()
                .is_none_or(|m| m.iter().any(|x| x == "client_secret_basic"));
            if basic {
                request = request.basic_auth(client_id, Some(secret));
            } else {
                form.push(("client_secret", secret));
            }
        }
        let tokens: TokenResponse = request
            .form(&form)
            .send()
            .await
            .map_err(|e| OidcError::Provider(e.to_string()))?
            .json()
            .await
            .map_err(|e| OidcError::Provider(format!("invalid token response: {e}")))?;
        if let Some(err) = tokens.error {
            return Err(OidcError::Rejected(
                tokens
                    .error_description
                    .map_or(err.clone(), |d| format!("{err}: {d}")),
            ));
        }
        let id_token = tokens
            .id_token
            .ok_or_else(|| OidcError::InvalidIdToken("provider returned no ID token".into()))?;
        let mut claims = validate_id_token(&id_token, &doc.issuer, client_id, &pending.nonce)?;
        let subject = claims
            .get("sub")
            .and_then(Value::as_str)
            .ok_or_else(|| OidcError::InvalidIdToken("missing sub".into()))?
            .to_string();

        if let (Some(endpoint), Some(access_token)) = (&doc.userinfo_endpoint, &tokens.access_token)
        {
            let info: Map<String, Value> = self
                .http
                .get(endpoint)
                .bearer_auth(access_token)
                .send()
                .await
                .and_then(reqwest::Response::error_for_status)
                .map_err(|e| OidcError::Provider(format!("userinfo: {e}")))?
                .json()
                .await
                .map_err(|e| OidcError::Provider(format!("invalid userinfo: {e}")))?;
            if info.get("sub").and_then(Value::as_str) != Some(subject.as_str()) {
                return Err(OidcError::InvalidIdToken(
                    "userinfo subject mismatch".into(),
                ));
            }
            claims.extend(info);
        }

        let string_claim = |name: &str| {
            claims
                .get(name)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
        };
        let email = string_claim("email");
        let username = string_claim(&cfg.username_claim)
            .or_else(|| string_claim("preferred_username"))
            .or_else(|| string_claim("nickname"))
            .or_else(|| email.clone())
            .unwrap_or_else(|| subject.clone());
        let groups = match claims.get(&cfg.groups_claim) {
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect(),
            Some(Value::String(s)) => s.split(',').map(|g| g.trim().to_string()).collect(),
            _ => Vec::new(),
        };
        Ok(OidcIdentity {
            subject: format!("{}|{subject}", doc.issuer.trim_end_matches('/')),
            username,
            display_name: string_claim("name"),
            email,
            groups,
            next: pending.next,
        })
    }
}

fn validate_id_token(
    token: &str,
    issuer: &str,
    client_id: &str,
    nonce: &str,
) -> Result<Map<String, Value>, OidcError> {
    let payload = token
        .split('.')
        .nth(1)
        .and_then(base64url_decode)
        .ok_or_else(|| OidcError::InvalidIdToken("malformed token".into()))?;
    let claims: Map<String, Value> = serde_json::from_slice(&payload)
        .map_err(|e| OidcError::InvalidIdToken(format!("malformed claims: {e}")))?;
    let iss = claims
        .get("iss")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if iss.trim_end_matches('/') != issuer.trim_end_matches('/') {
        return Err(OidcError::InvalidIdToken("issuer mismatch".into()));
    }
    let aud_ok = match claims.get("aud") {
        Some(Value::String(a)) => a == client_id,
        Some(Value::Array(list)) => list.iter().any(|a| a.as_str() == Some(client_id)),
        _ => false,
    };
    if !aud_ok {
        return Err(OidcError::InvalidIdToken("audience mismatch".into()));
    }
    let exp = claims.get("exp").and_then(Value::as_i64).unwrap_or(0);
    if exp + CLOCK_SKEW_SECS < Utc::now().timestamp() {
        return Err(OidcError::InvalidIdToken("token expired".into()));
    }
    if claims.get("nonce").and_then(Value::as_str) != Some(nonce) {
        return Err(OidcError::InvalidIdToken("nonce mismatch".into()));
    }
    Ok(claims)
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine;
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;

    fn token(claims: &Value) -> String {
        format!(
            "{}.{}.sig",
            URL_SAFE_NO_PAD.encode(b"{\"alg\":\"RS256\"}"),
            URL_SAFE_NO_PAD.encode(claims.to_string())
        )
    }

    #[test]
    fn id_token_claims_are_validated() {
        let exp = Utc::now().timestamp() + 300;
        let good = serde_json::json!({
            "iss": "https://gitlab.example.com", "aud": "enif", "sub": "42",
            "exp": exp, "nonce": "n1"
        });
        assert!(
            validate_id_token(&token(&good), "https://gitlab.example.com/", "enif", "n1").is_ok()
        );
        assert!(
            validate_id_token(&token(&good), "https://gitlab.example.com", "enif", "n2").is_err()
        );
        assert!(
            validate_id_token(&token(&good), "https://evil.example.com", "enif", "n1").is_err()
        );
        assert!(
            validate_id_token(&token(&good), "https://gitlab.example.com", "other", "n1").is_err()
        );
        let expired = serde_json::json!({
            "iss": "https://gitlab.example.com", "aud": ["enif"], "sub": "42",
            "exp": exp - 3600, "nonce": "n1"
        });
        assert!(
            validate_id_token(&token(&expired), "https://gitlab.example.com", "enif", "n1")
                .is_err()
        );
    }
}
