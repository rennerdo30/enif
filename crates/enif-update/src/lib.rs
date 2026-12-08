//! Release discovery, SemVer ordering, channel selection, checksum verification,
//! and bounded HTTPS downloads for Enif in-app updates.
//!
//! Only fixed GitHub URLs under `rennerdo30/enif` are ever contacted.

use std::cmp::Ordering;
use std::fmt;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const REPO: &str = "rennerdo30/enif";
pub const RELEASE_PAGE: &str = "https://github.com/rennerdo30/enif/releases";
const API_URL: &str = "https://api.github.com/repos/rennerdo30/enif/releases?per_page=30";
const DOWNLOAD_PREFIX: &str = "https://github.com/rennerdo30/enif/releases/download/";
pub const SUMS: &str = "SHA256SUMS.txt";
pub const MAX_METADATA: usize = 8 * 1024 * 1024;
pub const MAX_SETUP: usize = 200 * 1024 * 1024;
const CHECK_INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);

#[derive(Debug, Error)]
pub enum UpdateError {
    #[error("{0}")]
    Message(String),
}

fn err(msg: impl Into<String>) -> UpdateError {
    UpdateError::Message(msg.into())
}

/// Strict SemVer version (`MAJOR.MINOR.PATCH[-PRE]`, no build metadata).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Version {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pre: Vec<Ident>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum Ident {
    Num(u64),
    Text(String),
}

impl Version {
    /// Strict parse; accepts an optional leading `v` (git tags).
    pub fn parse(input: &str) -> Result<Self, UpdateError> {
        let input = input.strip_prefix('v').unwrap_or(input);
        if input.len() > 64 {
            return Err(err("version string is too long"));
        }
        let (core, pre) = match input.split_once('-') {
            Some((c, p)) => (c, Some(p)),
            None => (input, None),
        };
        let mut parts = core.split('.');
        let mut number = || -> Result<u64, UpdateError> {
            let s = parts
                .next()
                .ok_or_else(|| err("version needs major.minor.patch"))?;
            if s.is_empty()
                || (s.len() > 1 && s.starts_with('0'))
                || !s.bytes().all(|c| c.is_ascii_digit())
            {
                return Err(err("invalid numeric version component"));
            }
            s.parse().map_err(|_| err("version component is too large"))
        };
        let (major, minor, patch) = (number()?, number()?, number()?);
        if parts.next().is_some() {
            return Err(err("version needs exactly three numeric components"));
        }
        let mut ids = Vec::new();
        if let Some(pre) = pre {
            for part in pre.split('.') {
                if part.is_empty()
                    || !part
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || c == b'-')
                {
                    return Err(err("invalid prerelease identifier"));
                }
                if part.bytes().all(|c| c.is_ascii_digit()) {
                    if part.len() > 1 && part.starts_with('0') {
                        return Err(err("numeric prerelease identifier has leading zero"));
                    }
                    ids.push(Ident::Num(
                        part.parse()
                            .map_err(|_| err("prerelease number is too large"))?,
                    ));
                } else {
                    ids.push(Ident::Text(part.to_owned()));
                }
            }
        }
        Ok(Self {
            major,
            minor,
            patch,
            pre: ids,
        })
    }

    pub fn is_prerelease(&self) -> bool {
        !self.pre.is_empty()
    }
}

impl Ord for Version {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (self.pre.is_empty(), other.pre.is_empty()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => {
                    for (a, b) in self.pre.iter().zip(&other.pre) {
                        let c = match (a, b) {
                            (Ident::Num(x), Ident::Num(y)) => x.cmp(y),
                            (Ident::Num(_), Ident::Text(_)) => Ordering::Less,
                            (Ident::Text(_), Ident::Num(_)) => Ordering::Greater,
                            (Ident::Text(x), Ident::Text(y)) => x.cmp(y),
                        };
                        if c != Ordering::Equal {
                            return c;
                        }
                    }
                    self.pre.len().cmp(&other.pre.len())
                }
            })
    }
}

impl PartialOrd for Version {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)?;
        for (i, p) in self.pre.iter().enumerate() {
            f.write_str(if i == 0 { "-" } else { "." })?;
            match p {
                Ident::Num(n) => write!(f, "{n}")?,
                Ident::Text(s) => f.write_str(s)?,
            }
        }
        Ok(())
    }
}

/// Which release channel an install follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Channel {
    /// Published stable releases only.
    Stable,
    /// Newest published release, beta prereleases or stable.
    Beta,
}

impl Channel {
    pub fn for_version(v: &Version) -> Self {
        if v.is_prerelease() {
            Self::Beta
        } else {
            Self::Stable
        }
    }

    pub fn from_setting(s: Option<&str>, current: &Version) -> Self {
        match s.map(str::to_ascii_lowercase).as_deref() {
            Some("stable") => Self::Stable,
            Some("beta") => Self::Beta,
            _ => Self::for_version(current),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Stable => "stable",
            Self::Beta => "beta",
        }
    }
}

pub fn setup_name(v: &Version) -> String {
    format!("enif-{v}-setup.exe")
}

pub fn release_tag_url(v: &Version) -> String {
    format!("https://github.com/{REPO}/releases/tag/v{v}")
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Candidate {
    pub version: Version,
    pub setup_url: String,
    pub sums_url: String,
    pub release_url: String,
}

/// Selects the newest published release newer than `current` matching `channel` from the
/// GitHub releases JSON list. Drafts, unparseable tags, downgrades, and releases missing
/// the Windows setup or `SHA256SUMS.txt` are skipped.
pub fn pick(
    current: &Version,
    channel: Channel,
    body: &[u8],
) -> Result<Option<Candidate>, UpdateError> {
    if body.len() > MAX_METADATA {
        return Err(err("release metadata exceeds 8 MiB"));
    }
    let v: Value = serde_json::from_slice(body)
        .map_err(|e| err(format!("unexpected answer from GitHub: {e}")))?;
    let list = v
        .as_array()
        .ok_or_else(|| err("unexpected answer from GitHub: not a list"))?;
    let mut best: Option<Candidate> = None;
    for rel in list {
        if rel.get("draft").and_then(Value::as_bool) != Some(false) {
            continue;
        }
        let Some(version) = rel
            .get("tag_name")
            .and_then(Value::as_str)
            .and_then(|t| Version::parse(t).ok())
        else {
            continue;
        };
        let pre = rel
            .get("prerelease")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if version <= *current
            || (channel == Channel::Stable && (pre || version.is_prerelease()))
        {
            continue;
        }
        let Some(assets) = rel.get("assets").and_then(Value::as_array) else {
            continue;
        };
        let url = |name: &str| {
            assets
                .iter()
                .find(|a| a.get("name").and_then(Value::as_str) == Some(name))
                .and_then(|a| a.get("browser_download_url"))
                .and_then(Value::as_str)
                .filter(|u| u.starts_with(DOWNLOAD_PREFIX))
                .map(str::to_owned)
        };
        let (Some(setup_url), Some(sums_url)) = (url(&setup_name(&version)), url(SUMS)) else {
            continue;
        };
        if best.as_ref().is_none_or(|b| version > b.version) {
            let release_url = release_tag_url(&version);
            best = Some(Candidate {
                version,
                setup_url,
                sums_url,
                release_url,
            });
        }
    }
    Ok(best)
}

/// Extracts the expected lowercase SHA-256 hex digest for `name` from a `SHA256SUMS.txt` file.
pub fn expected_hash(sums: &str, name: &str) -> Result<String, UpdateError> {
    let mut found = Vec::new();
    for line in sums.lines() {
        let line = line.trim_end_matches('\r');
        let Some((hash, file)) = line.split_once(' ') else {
            continue;
        };
        let file = file.trim_start_matches([' ', '*']);
        if file == name {
            if hash.len() != 64 || !hash.bytes().all(|c| c.is_ascii_hexdigit()) {
                return Err(err(format!("{SUMS} has a malformed entry for {name}")));
            }
            found.push(hash.to_ascii_lowercase());
        }
    }
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => Err(err(format!("{SUMS} has no checksum for {name}"))),
        _ => Err(err(format!("{SUMS} lists {name} more than once"))),
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Returns true if a daily check is due based on the timestamp file of the previous check.
pub fn due(stamp: &Path, now: SystemTime) -> bool {
    let last = std::fs::read_to_string(stamp)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok());
    let now = now
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    last.is_none_or(|l| now.saturating_sub(l) >= CHECK_INTERVAL.as_secs() || l > now)
}

pub fn write_stamp(stamp: &Path, now: SystemTime) -> Result<(), UpdateError> {
    if let Some(dir) = stamp.parent() {
        std::fs::create_dir_all(dir).map_err(|e| err(e.to_string()))?;
    }
    let secs = now
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    std::fs::write(stamp, secs.to_string()).map_err(|e| err(e.to_string()))
}

fn allowed_url(url: &str) -> bool {
    url.starts_with("https://api.github.com/repos/rennerdo30/enif/")
        || url.starts_with(DOWNLOAD_PREFIX)
}

fn http_client() -> Result<reqwest::Client, UpdateError> {
    reqwest::Client::builder()
        .user_agent(concat!("enif/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(120))
        .https_only(true)
        .build()
        .map_err(|e| err(format!("HTTP client error: {e}")))
}

async fn fetch_bounded(url: &str, limit: usize) -> Result<Vec<u8>, UpdateError> {
    if !allowed_url(url) {
        return Err(err("refusing a URL outside Enif's GitHub releases"));
    }
    let client = http_client()?;
    let mut resp = client
        .get(url)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .map_err(|e| err(format!("network request to GitHub failed: {e}")))?;

    let status = resp.status();
    if !status.is_success() {
        return Err(err(format!("GitHub returned HTTP {}", status.as_u16())));
    }
    if let Some(len) = resp.content_length()
        && len as usize > limit
    {
        return Err(err("download exceeds maximum allowed size"));
    }

    let mut out = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| err(format!("download interrupted: {e}")))?
    {
        if out.len().saturating_add(chunk.len()) > limit {
            return Err(err("download exceeds maximum allowed size"));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

/// Checks GitHub Releases for a newer version on `channel`.
pub async fn check(
    current: &Version,
    channel: Channel,
) -> Result<Option<Candidate>, UpdateError> {
    let body = fetch_bounded(API_URL, MAX_METADATA).await?;
    pick(current, channel, &body)
}

/// Downloads `SHA256SUMS.txt` and the Windows setup executable for `candidate`, returning
/// the installer bytes only when the SHA-256 hash matches exactly.
pub async fn download_verified(candidate: &Candidate) -> Result<Vec<u8>, UpdateError> {
    let sums_bytes = fetch_bounded(&candidate.sums_url, 1024 * 1024).await?;
    let sums = String::from_utf8(sums_bytes)
        .map_err(|_| err(format!("{SUMS} is not valid UTF-8 text")))?;
    let expected = expected_hash(&sums, &setup_name(&candidate.version))?;
    let setup = fetch_bounded(&candidate.setup_url, MAX_SETUP).await?;
    if sha256_hex(&setup) != expected {
        return Err(err(
            "downloaded setup did not match SHA256SUMS.txt, so it was not run",
        ));
    }
    Ok(setup)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_ordering_matches_spec() {
        let b1 = Version::parse("0.1.0-beta.1").unwrap();
        let b2 = Version::parse("0.1.0-beta.2").unwrap();
        let b10 = Version::parse("0.1.0-beta.10").unwrap();
        let rel = Version::parse("0.1.0").unwrap();
        let next = Version::parse("v0.2.0").unwrap();
        assert!(b1 < b2);
        assert!(b2 < b10);
        assert!(b10 < rel);
        assert!(rel < next);
        assert!(b1.is_prerelease());
        assert!(!rel.is_prerelease());
    }

    #[test]
    fn picks_candidate_by_channel_and_ignores_drafts() {
        let json = br#"[
            {
                "tag_name": "v0.1.0-beta.3",
                "draft": true,
                "prerelease": true,
                "assets": [
                    {"name": "enif-0.1.0-beta.3-setup.exe", "browser_download_url": "https://github.com/rennerdo30/enif/releases/download/v0.1.0-beta.3/enif-0.1.0-beta.3-setup.exe"},
                    {"name": "SHA256SUMS.txt", "browser_download_url": "https://github.com/rennerdo30/enif/releases/download/v0.1.0-beta.3/SHA256SUMS.txt"}
                ]
            },
            {
                "tag_name": "v0.1.0-beta.2",
                "draft": false,
                "prerelease": true,
                "assets": [
                    {"name": "enif-0.1.0-beta.2-setup.exe", "browser_download_url": "https://github.com/rennerdo30/enif/releases/download/v0.1.0-beta.2/enif-0.1.0-beta.2-setup.exe"},
                    {"name": "SHA256SUMS.txt", "browser_download_url": "https://github.com/rennerdo30/enif/releases/download/v0.1.0-beta.2/SHA256SUMS.txt"}
                ]
            }
        ]"#;
        let current = Version::parse("0.1.0-beta.1").unwrap();
        assert!(pick(&current, Channel::Stable, json).unwrap().is_none());
        let picked = pick(&current, Channel::Beta, json)
            .unwrap()
            .expect("beta.2 picked");
        assert_eq!(picked.version.to_string(), "0.1.0-beta.2");
    }

    #[test]
    fn parses_sha256sums_strictly() {
        let hash = "a".repeat(64);
        let sums = format!("{hash}  enif-0.1.0-beta.1-setup.exe\n");
        assert_eq!(
            expected_hash(&sums, "enif-0.1.0-beta.1-setup.exe").unwrap(),
            hash
        );
        assert!(expected_hash(&sums, "missing.exe").is_err());
    }
}
