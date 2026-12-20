//! Persistent identity data: users, API keys and browser sessions (`auth.json` in the data dir).

use std::path::{Path, PathBuf};

use argon2::Argon2;
use argon2::password_hash::{PasswordHasher, PasswordVerifier};
use chrono::{DateTime, Utc};
use enif_core::{Role, write_private_file};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

use super::token::{random_token, sha256_hex};

const STORE_VERSION: u32 = 1;
pub const API_KEY_PREFIX: &str = "enif_";
/// Characters of the key shown in listings so users can tell keys apart.
const KEY_DISPLAY_CHARS: usize = 12;
pub const MIN_PASSWORD_CHARS: usize = 8;
const MAX_USERNAME_CHARS: usize = 64;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Corrupt auth store: {0}")]
    Parse(#[from] serde_json::Error),
    #[error("Password hashing failed")]
    Hash,
    #[error("A user named '{0}' already exists")]
    UserExists(String),
    #[error("User not found")]
    UserNotFound,
    #[error("API key not found")]
    KeyNotFound,
    #[error("Usernames must be 1-64 characters of letters, digits, '.', '_', '-' or '@'")]
    InvalidUsername,
    #[error("Passwords must be at least 8 characters")]
    WeakPassword,
    #[error("At least one enabled admin must remain")]
    LastAdmin,
    #[error("Model patterns must not be empty")]
    InvalidModelPattern,
    #[error("The auth store could not be read at startup; fix or remove it and restart Enif")]
    Locked,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct User {
    pub id: Uuid,
    pub username: String,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default)]
    pub email: Option<String>,
    pub role: Role,
    /// Argon2id PHC string; `None` for accounts that only sign in through SSO or a proxy.
    #[serde(default)]
    pub password_hash: Option<String>,
    /// `issuer|subject` of the linked OIDC identity.
    #[serde(default)]
    pub oidc_subject: Option<String>,
    #[serde(default)]
    pub disabled: bool,
    pub created_at: DateTime<Utc>,
    #[serde(default)]
    pub last_login_at: Option<DateTime<Utc>>,
}

/// What an API key may do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KeyScope {
    /// Only the OpenAI-compatible `/v1` inference API.
    Inference,
    Viewer,
    Operator,
    Admin,
}

impl KeyScope {
    pub fn management_role(self) -> Option<Role> {
        match self {
            Self::Inference => None,
            Self::Viewer => Some(Role::Viewer),
            Self::Operator => Some(Role::Operator),
            Self::Admin => Some(Role::Admin),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Inference => "inference",
            Self::Viewer => "viewer",
            Self::Operator => "operator",
            Self::Admin => "admin",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "inference" => Some(Self::Inference),
            "viewer" => Some(Self::Viewer),
            "operator" => Some(Self::Operator),
            "admin" => Some(Self::Admin),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiKey {
    pub id: Uuid,
    pub name: String,
    /// Leading characters of the key for display (`enif_1a2b3c4d…`).
    pub display: String,
    /// SHA-256 of the full key (keys are 256-bit random, so a fast hash is sufficient).
    pub hash: String,
    pub scope: KeyScope,
    #[serde(default)]
    pub created_by: Option<Uuid>,
    pub created_at: DateTime<Utc>,
    #[serde(default)]
    pub expires_at: Option<DateTime<Utc>>,
    #[serde(default)]
    pub last_used_at: Option<DateTime<Utc>>,
    #[serde(default)]
    pub rate_limit_rpm: Option<u32>,
    #[serde(default)]
    pub rate_limit_tpm: Option<u64>,
    #[serde(default)]
    pub allowed_models: Vec<String>,
}

/// Rate-limit and model-ACL policy copied from an [`ApiKey`] onto authenticated requests.
#[derive(Debug, Clone)]
pub struct ApiKeyPolicy {
    pub id: Uuid,
    pub rate_limit_rpm: Option<u32>,
    pub rate_limit_tpm: Option<u64>,
    pub allowed_models: Vec<String>,
}

impl ApiKeyPolicy {
    pub fn allows_model(&self, model: &str) -> bool {
        self.allowed_models.is_empty()
            || self
                .allowed_models
                .iter()
                .any(|pattern| model_pattern_matches(pattern, model))
    }
}

impl ApiKey {
    pub fn policy(&self) -> ApiKeyPolicy {
        ApiKeyPolicy {
            id: self.id,
            rate_limit_rpm: self.rate_limit_rpm,
            rate_limit_tpm: self.rate_limit_tpm,
            allowed_models: self.allowed_models.clone(),
        }
    }
}

/// Trims and validates model ACL patterns (each must be non-empty).
pub fn normalize_allowed_models(patterns: &[String]) -> Result<Vec<String>, StoreError> {
    let mut out = Vec::with_capacity(patterns.len());
    for raw in patterns {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(StoreError::InvalidModelPattern);
        }
        out.push(trimmed.to_string());
    }
    Ok(out)
}

/// Case-insensitive exact match or trailing `*` prefix glob.
pub fn model_pattern_matches(pattern: &str, model: &str) -> bool {
    let p = pattern.trim();
    let m = model.trim();
    if let Some(prefix) = p.strip_suffix('*') {
        m.to_ascii_lowercase()
            .starts_with(&prefix.to_ascii_lowercase())
    } else {
        m.eq_ignore_ascii_case(p)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    /// SHA-256 of the session cookie value.
    pub token_hash: String,
    pub user_id: Uuid,
    pub csrf_token: String,
    pub created_at: DateTime<Utc>,
    pub expires_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuthData {
    pub version: u32,
    #[serde(default)]
    pub users: Vec<User>,
    #[serde(default)]
    pub api_keys: Vec<ApiKey>,
    #[serde(default)]
    pub sessions: Vec<Session>,
}

impl Default for AuthData {
    fn default() -> Self {
        Self {
            version: STORE_VERSION,
            users: Vec::new(),
            api_keys: Vec::new(),
            sessions: Vec::new(),
        }
    }
}

pub fn default_store_path() -> PathBuf {
    enif_core::default_data_dir().join("auth.json")
}

pub fn hash_password(password: &str) -> Result<String, StoreError> {
    if password.chars().count() < MIN_PASSWORD_CHARS {
        return Err(StoreError::WeakPassword);
    }
    Argon2::default()
        .hash_password(password.as_bytes())
        .map(|h| h.to_string())
        .map_err(|_| StoreError::Hash)
}

pub fn verify_password(password: &str, phc: &str) -> bool {
    Argon2::default()
        .verify_password(password.as_bytes(), phc)
        .is_ok()
}

fn valid_username(name: &str) -> bool {
    let len = name.chars().count();
    (1..=MAX_USERNAME_CHARS).contains(&len)
        && name
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '.' | '_' | '-' | '@'))
}

impl AuthData {
    pub fn load(path: &Path) -> Result<Self, StoreError> {
        match std::fs::read_to_string(path) {
            Ok(raw) => Ok(serde_json::from_str(&raw)?),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(err) => Err(err.into()),
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), StoreError> {
        let raw = serde_json::to_vec_pretty(self)?;
        write_private_file(path, &raw)?;
        Ok(())
    }

    pub fn has_users(&self) -> bool {
        !self.users.is_empty()
    }

    pub fn user(&self, id: Uuid) -> Option<&User> {
        self.users.iter().find(|u| u.id == id)
    }

    pub fn user_by_name(&self, username: &str) -> Option<&User> {
        self.users
            .iter()
            .find(|u| u.username.eq_ignore_ascii_case(username.trim()))
    }

    pub fn create_user(
        &mut self,
        username: &str,
        password: Option<&str>,
        role: Role,
    ) -> Result<User, StoreError> {
        let username = username.trim();
        if !valid_username(username) {
            return Err(StoreError::InvalidUsername);
        }
        if self.user_by_name(username).is_some() {
            return Err(StoreError::UserExists(username.to_string()));
        }
        let password_hash = password.map(hash_password).transpose()?;
        let user = User {
            id: Uuid::new_v4(),
            username: username.to_string(),
            display_name: None,
            email: None,
            role,
            password_hash,
            oidc_subject: None,
            disabled: false,
            created_at: Utc::now(),
            last_login_at: None,
        };
        self.users.push(user.clone());
        Ok(user)
    }

    /// Picks a free username derived from `preferred` for SSO/proxy-provisioned accounts.
    pub fn unique_username(&self, preferred: &str) -> String {
        let base: String = preferred
            .chars()
            .filter(|c| c.is_alphanumeric() || matches!(c, '.' | '_' | '-' | '@'))
            .take(MAX_USERNAME_CHARS - 4)
            .collect();
        let base = if base.is_empty() {
            "user".to_string()
        } else {
            base
        };
        if self.user_by_name(&base).is_none() {
            return base;
        }
        (2..)
            .map(|n| format!("{base}-{n}"))
            .find(|candidate| self.user_by_name(candidate).is_none())
            .unwrap_or(base)
    }

    fn enabled_admins_excluding(&self, id: Uuid) -> usize {
        self.users
            .iter()
            .filter(|u| u.id != id && u.role == Role::Admin && !u.disabled)
            .count()
    }

    pub fn update_user(
        &mut self,
        id: Uuid,
        role: Option<Role>,
        disabled: Option<bool>,
        password: Option<&str>,
    ) -> Result<User, StoreError> {
        let demotes_admin = {
            let user = self.user(id).ok_or(StoreError::UserNotFound)?;
            user.role == Role::Admin
                && !user.disabled
                && (role.is_some_and(|r| r != Role::Admin) || disabled == Some(true))
        };
        if demotes_admin && self.enabled_admins_excluding(id) == 0 {
            return Err(StoreError::LastAdmin);
        }
        let password_hash = password.map(hash_password).transpose()?;
        let user = self
            .users
            .iter_mut()
            .find(|u| u.id == id)
            .ok_or(StoreError::UserNotFound)?;
        if let Some(role) = role {
            user.role = role;
        }
        if let Some(disabled) = disabled {
            user.disabled = disabled;
        }
        if let Some(hash) = password_hash {
            user.password_hash = Some(hash);
        }
        let updated = user.clone();
        if updated.disabled || password.is_some() {
            self.sessions.retain(|s| s.user_id != id);
        }
        Ok(updated)
    }

    pub fn delete_user(&mut self, id: Uuid) -> Result<(), StoreError> {
        let user = self.user(id).ok_or(StoreError::UserNotFound)?;
        if user.role == Role::Admin && !user.disabled && self.enabled_admins_excluding(id) == 0 {
            return Err(StoreError::LastAdmin);
        }
        self.users.retain(|u| u.id != id);
        self.sessions.retain(|s| s.user_id != id);
        self.api_keys.retain(|k| k.created_by != Some(id));
        Ok(())
    }

    /// Creates a key and returns it with the plaintext secret, which is shown exactly once.
    pub fn create_api_key(
        &mut self,
        name: &str,
        scope: KeyScope,
        created_by: Option<Uuid>,
        expires_at: Option<DateTime<Utc>>,
    ) -> (ApiKey, String) {
        self.create_api_key_with_policy(name, scope, created_by, expires_at, None, None, Vec::new())
    }

    /// Creates a key with optional rate limits and model ACL patterns.
    #[allow(clippy::too_many_arguments)]
    pub fn create_api_key_with_policy(
        &mut self,
        name: &str,
        scope: KeyScope,
        created_by: Option<Uuid>,
        expires_at: Option<DateTime<Utc>>,
        rate_limit_rpm: Option<u32>,
        rate_limit_tpm: Option<u64>,
        allowed_models: Vec<String>,
    ) -> (ApiKey, String) {
        let secret = format!("{API_KEY_PREFIX}{}", random_token());
        let key = ApiKey {
            id: Uuid::new_v4(),
            name: name.trim().to_string(),
            display: format!("{}…", &secret[..KEY_DISPLAY_CHARS]),
            hash: sha256_hex(&secret),
            scope,
            created_by,
            created_at: Utc::now(),
            expires_at,
            last_used_at: None,
            rate_limit_rpm,
            rate_limit_tpm,
            allowed_models,
        };
        self.api_keys.push(key.clone());
        (key, secret)
    }

    /// Updates mutable policy fields on an existing API key.
    pub fn update_api_key(
        &mut self,
        id: Uuid,
        name: Option<String>,
        rate_limit_rpm: Option<Option<u32>>,
        rate_limit_tpm: Option<Option<u64>>,
        allowed_models: Option<Vec<String>>,
    ) -> Result<ApiKey, StoreError> {
        let validated_models = allowed_models
            .as_deref()
            .map(normalize_allowed_models)
            .transpose()?;
        let key = self
            .api_keys
            .iter_mut()
            .find(|k| k.id == id)
            .ok_or(StoreError::KeyNotFound)?;
        if let Some(n) = name {
            key.name = n.trim().to_string();
        }
        if let Some(rpm) = rate_limit_rpm {
            key.rate_limit_rpm = rpm;
        }
        if let Some(tpm) = rate_limit_tpm {
            key.rate_limit_tpm = tpm;
        }
        if let Some(models) = validated_models {
            key.allowed_models = models;
        }
        Ok(key.clone())
    }

    /// Ensures an API key with `name` matches `secret` (rotating its hash if `name` exists with a
    /// different secret). Returns `true` when the store was modified.
    pub fn ensure_api_key(&mut self, name: &str, secret: &str, scope: KeyScope) -> bool {
        let trimmed = secret.trim();
        let name = name.trim();
        if trimmed.is_empty() || name.is_empty() {
            return false;
        }
        let hash = sha256_hex(trimmed);
        let prefix: String = trimmed.chars().take(KEY_DISPLAY_CHARS).collect();
        if let Some(existing) = self
            .api_keys
            .iter_mut()
            .find(|k| k.name.eq_ignore_ascii_case(name))
        {
            if existing.hash == hash && existing.scope == scope {
                return false;
            }
            existing.hash = hash;
            existing.display = format!("{prefix}…");
            existing.scope = scope;
            return true;
        }
        if self.api_keys.iter().any(|k| k.hash == hash) {
            return false;
        }
        self.api_keys.push(ApiKey {
            id: Uuid::new_v4(),
            name: name.to_string(),
            display: format!("{prefix}…"),
            hash,
            scope,
            created_by: None,
            created_at: Utc::now(),
            expires_at: None,
            last_used_at: None,
            rate_limit_rpm: None,
            rate_limit_tpm: None,
            allowed_models: Vec::new(),
        });
        true
    }

    pub fn revoke_api_key(&mut self, id: Uuid) -> Result<(), StoreError> {
        let before = self.api_keys.len();
        self.api_keys.retain(|k| k.id != id);
        if self.api_keys.len() == before {
            return Err(StoreError::KeyNotFound);
        }
        Ok(())
    }

    pub fn find_api_key(&self, secret: &str) -> Option<&ApiKey> {
        let hash = sha256_hex(secret.trim());
        let now = Utc::now();
        self.api_keys
            .iter()
            .find(|k| k.hash == hash && k.expires_at.is_none_or(|exp| exp > now))
    }

    pub fn prune_expired_sessions(&mut self) {
        let now = Utc::now();
        self.sessions.retain(|s| s.expires_at > now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passwords_hash_and_verify() {
        let hash = hash_password("correct horse").expect("hash");
        assert!(verify_password("correct horse", &hash));
        assert!(!verify_password("wrong horse!", &hash));
        assert!(matches!(
            hash_password("short"),
            Err(StoreError::WeakPassword)
        ));
    }

    #[test]
    fn last_admin_cannot_be_removed_or_demoted() {
        let mut data = AuthData::default();
        let admin = data
            .create_user("admin", Some("password123"), Role::Admin)
            .expect("admin");
        assert!(matches!(
            data.delete_user(admin.id),
            Err(StoreError::LastAdmin)
        ));
        assert!(matches!(
            data.update_user(admin.id, Some(Role::Viewer), None, None),
            Err(StoreError::LastAdmin)
        ));
        let second = data
            .create_user("second", None, Role::Admin)
            .expect("second");
        data.update_user(admin.id, Some(Role::Viewer), None, None)
            .expect("demote");
        assert!(matches!(
            data.delete_user(second.id),
            Err(StoreError::LastAdmin)
        ));
    }

    #[test]
    fn api_keys_are_hashed_and_revocable() {
        let mut data = AuthData::default();
        let (key, secret) = data.create_api_key("ci", KeyScope::Inference, None, None);
        assert!(secret.starts_with(API_KEY_PREFIX));
        assert_ne!(key.hash, secret);
        assert_eq!(data.find_api_key(&secret).map(|k| k.id), Some(key.id));
        data.revoke_api_key(key.id).expect("revoke");
        assert!(data.find_api_key(&secret).is_none());
    }

    #[test]
    fn usernames_are_validated_and_deduplicated() {
        let mut data = AuthData::default();
        assert!(matches!(
            data.create_user("bad name", None, Role::Viewer),
            Err(StoreError::InvalidUsername)
        ));
        data.create_user("jane", None, Role::Viewer).expect("jane");
        assert!(matches!(
            data.create_user("JANE", None, Role::Viewer),
            Err(StoreError::UserExists(_))
        ));
        assert_eq!(data.unique_username("jane"), "jane-2");
    }
}
