use std::collections::HashMap;
use std::ffi::OsStr;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime};

use enif_core::{AppConfig, BackendPreference, ModelEngine, RuntimeChannel};
use enif_hw::HardwareSnapshot;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::AsyncWriteExt;

fn releases_api_url(channel: RuntimeChannel, build: Option<&str>) -> String {
    let repo = channel.github_repo();
    match build {
        Some(tag) => format!("https://api.github.com/repos/{repo}/releases/tags/{tag}"),
        None => format!("https://api.github.com/repos/{repo}/releases?per_page=15"),
    }
}

#[derive(Debug, Error)]
pub enum InstallError {
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Archive error: {0}")]
    Archive(String),
    #[error("No compatible runtime release asset found for {os}/{arch} ({backend:?})")]
    NoMatchingAsset {
        os: &'static str,
        arch: &'static str,
        backend: BackendPreference,
    },
    #[error("GitHub API returned status {0}: {1}")]
    ApiStatus(u16, String),
    #[error("The downloaded runtime does not start on this system: {0}")]
    Verify(String),
    #[error("{0}")]
    Unsupported(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeSource {
    Custom,
    Managed,
    SystemPath,
    /// Part of the Enif CLI (the ONNX engine runs as `enif onnx-serve`).
    BuiltIn,
}

/// Optional capabilities probed once from `llama-server --help`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeCapabilities {
    /// Binary supports `--moe-pin-mib`, `--moe-pin`, `--moe-pin-warmup`, and `--moe-expert-stats`.
    pub moe_pin: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeBinary {
    #[serde(default)]
    pub engine: ModelEngine,
    pub path: PathBuf,
    /// Dynamically loaded shared library for engines that load a runtime dylib (e.g. `onnxruntime.dll`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub library_path: Option<PathBuf>,
    pub backend: BackendPreference,
    pub version: Option<String>,
    pub source: RuntimeSource,
    /// Release channel for managed runtimes (`Official` or `EnifFork`).
    #[serde(default)]
    pub channel: Option<RuntimeChannel>,
    #[serde(default)]
    pub capabilities: RuntimeCapabilities,
}

/// Probes optional flags supported by `llama-server` (cached per path + mtime).
pub fn probe_capabilities(path: &Path) -> RuntimeCapabilities {
    type CapCache = HashMap<(PathBuf, Option<SystemTime>), RuntimeCapabilities>;
    static CACHE: OnceLock<Mutex<CapCache>> = OnceLock::new();
    let mtime = std::fs::metadata(path).and_then(|m| m.modified()).ok();
    let key = (path.to_path_buf(), mtime);
    let cache = CACHE.get_or_init(Mutex::default);
    if let Ok(guard) = cache.lock()
        && let Some(&caps) = guard.get(&key)
    {
        return caps;
    }

    let mut cmd = std::process::Command::new(path);
    cmd.arg("--help")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let caps = match cmd.output() {
        Ok(out) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let has = |flag: &str| stdout.contains(flag) || stderr.contains(flag);
            RuntimeCapabilities {
                moe_pin: has("--moe-pin-mib") && has("--moe-expert-stats"),
            }
        }
        Err(_) => RuntimeCapabilities::default(),
    };
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, caps);
    }
    caps
}

/// Per-backend install record (`<runtime_dir>/<backend>/enif-runtime-meta.json`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct RuntimeMeta {
    /// Active llama.cpp build (`b13171` or `enif-b1`).
    tag: String,
    backend: BackendPreference,
    asset: String,
    /// Release channel this active build came from.
    #[serde(default)]
    channel: RuntimeChannel,
    /// Build that was active before `tag`, kept for rollback.
    #[serde(default)]
    previous: Option<String>,
}

const META_FILE: &str = "enif-runtime-meta.json";
const SILERO_VAD_FILE: &str = "silero_vad.onnx";
/// Pinned `snakers4/silero-vad` v6.3 (MIT) ONNX model.
const SILERO_VAD_URL: &str = "https://raw.githubusercontent.com/snakers4/silero-vad/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/src/silero_vad/data/silero_vad.onnx";
const SILERO_VAD_SHA256: &str = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31";
/// Seconds `llama-server --version` may take when a new build is verified.
const VERIFY_TIMEOUT: Duration = Duration::from_secs(20);
/// Lines of `llama-server` output quoted when verification fails.
const VERIFY_ERROR_LINES: usize = 4;

fn read_meta(backend_dir: &Path) -> Option<RuntimeMeta> {
    std::fs::read_to_string(backend_dir.join(META_FILE))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
}

fn write_meta(backend_dir: &Path, meta: &RuntimeMeta) -> std::io::Result<()> {
    let json = serde_json::to_string_pretty(meta).map_err(std::io::Error::other)?;
    std::fs::write(backend_dir.join(META_FILE), json)
}

/// Only plain build tags (`b13171`) name runtime folders.
fn valid_tag(tag: &str) -> bool {
    !tag.is_empty()
        && tag
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

pub fn server_binary_name() -> &'static str {
    if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

pub fn onnx_library_name() -> &'static str {
    if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    }
}

/// Managed path of the Silero VAD ONNX model (`<runtime_dir>/onnx/silero_vad.onnx`).
pub fn silero_vad_path(runtime_dir: &Path) -> PathBuf {
    engine_runtime_root(runtime_dir, ModelEngine::Onnx).join(SILERO_VAD_FILE)
}

/// Returns the managed Silero VAD ONNX model path if it is installed and non-empty.
pub fn discover_silero_vad(runtime_dir: &Path) -> Option<PathBuf> {
    let path = silero_vad_path(runtime_dir);
    let meta = std::fs::metadata(&path).ok()?;
    (meta.is_file() && meta.len() > 0).then_some(path)
}

/// Minimal FIPS 180-4 SHA-256 hex digest for verifying small managed runtime assets.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

async fn ensure_silero_vad_with_client(
    http: &reqwest::Client,
    runtime_dir: &Path,
) -> Result<PathBuf, InstallError> {
    let dest = silero_vad_path(runtime_dir);
    if let Ok(existing) = tokio::fs::read(&dest).await
        && sha256_hex(&existing) == SILERO_VAD_SHA256
    {
        return Ok(dest);
    }

    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }

    let mut resp = http.get(SILERO_VAD_URL).send().await?;
    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        return Err(InstallError::ApiStatus(code, body));
    }
    const MAX_SILERO_VAD_BYTES: usize = 16 * 1024 * 1024;
    let mut bytes = Vec::with_capacity(2_500_000);
    while let Some(chunk) = resp.chunk().await? {
        if bytes.len().saturating_add(chunk.len()) > MAX_SILERO_VAD_BYTES {
            return Err(InstallError::Verify(format!(
                "Silero VAD download exceeded {MAX_SILERO_VAD_BYTES} byte limit"
            )));
        }
        bytes.extend_from_slice(&chunk);
    }
    let actual = sha256_hex(&bytes);
    if actual != SILERO_VAD_SHA256 {
        return Err(InstallError::Verify(format!(
            "Silero VAD checksum mismatch: expected {SILERO_VAD_SHA256}, got {actual}"
        )));
    }

    let tmp = dest.with_file_name(format!(".{SILERO_VAD_FILE}.{}.tmp", uuid::Uuid::new_v4()));
    tokio::fs::write(&tmp, &bytes).await?;
    #[cfg(windows)]
    if dest.exists() {
        let _ = tokio::fs::remove_file(&dest).await;
    }
    if let Err(err) = tokio::fs::rename(&tmp, &dest).await {
        let _ = tokio::fs::remove_file(&tmp).await;
        return Err(InstallError::Io(err));
    }
    Ok(dest)
}

/// Ensures the pinned Silero VAD ONNX model (`<runtime_dir>/onnx/silero_vad.onnx`) is present and
/// matches its expected SHA-256 checksum, downloading it if missing or outdated.
pub async fn ensure_silero_vad(runtime_dir: &Path) -> Result<PathBuf, InstallError> {
    let http = reqwest::Client::builder()
        .user_agent(concat!("enif/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .build()?;
    ensure_silero_vad_with_client(&http, runtime_dir).await
}

/// Discovers the best available `llama-server` binary (convenience wrapper over `discover_runtime_for`).
pub fn discover_runtime(config: &AppConfig, hw: &HardwareSnapshot) -> Option<RuntimeBinary> {
    discover_runtime_for(ModelEngine::LlamaCpp, config, hw)
}

/// Discovers every available engine binary (`llama-server`, `whisper-server`, `sd-server`).
pub fn discover_all_runtimes(
    config: &AppConfig,
    hw: &HardwareSnapshot,
) -> HashMap<ModelEngine, RuntimeBinary> {
    let mut map = HashMap::new();
    for engine in ModelEngine::ALL {
        if let Some(bin) = discover_runtime_for(engine, config, hw) {
            map.insert(engine, bin);
        }
    }
    map
}

fn engine_runtime_root(runtime_dir: &Path, engine: ModelEngine) -> PathBuf {
    match engine {
        ModelEngine::LlamaCpp => runtime_dir.to_path_buf(),
        ModelEngine::WhisperCpp => runtime_dir.join("whisper"),
        ModelEngine::StableDiffusionCpp => runtime_dir.join("sd"),
        ModelEngine::Onnx => runtime_dir.join("onnx"),
        ModelEngine::Mlx => runtime_dir.join("tools").join("mlx-convert"),
    }
}

/// Resolves the `enif` CLI binary that hosts `enif onnx-serve` for both desktop and headless sessions.
pub fn resolve_onnx_cli_path() -> Option<PathBuf> {
    let current = std::env::current_exe().ok()?;
    resolve_built_in_onnx_path(&current, std::env::var_os("PATH").as_deref())
}

fn onnx_preferred_backend(resolved: BackendPreference) -> BackendPreference {
    match resolved {
        BackendPreference::Cuda | BackendPreference::Metal => resolved,
        BackendPreference::Vulkan if cfg!(target_os = "windows") => BackendPreference::Vulkan,
        _ => BackendPreference::Cpu,
    }
}

fn find_onnx_library(dir: &Path) -> Option<PathBuf> {
    let primary = onnx_library_name();
    if let Some(found) = find_binary_recursive(dir, primary, 4) {
        return Some(found);
    }
    #[cfg(unix)]
    {
        find_onnx_versioned_library(dir, 4)
    }
    #[cfg(not(unix))]
    {
        None
    }
}

#[cfg(unix)]
fn find_onnx_versioned_library(dir: &Path, depth: usize) -> Option<PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut subdirs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            subdirs.push(path);
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let is_ort = if cfg!(target_os = "macos") {
            name.starts_with("libonnxruntime.") && name.ends_with(".dylib")
        } else {
            name.starts_with("libonnxruntime.so.")
        };
        if is_ort {
            return Some(path);
        }
    }
    if depth == 0 {
        return None;
    }
    for sub in subdirs {
        if let Some(found) = find_onnx_versioned_library(&sub, depth - 1) {
            return Some(found);
        }
    }
    None
}

fn find_managed_onnx(
    engine_root: &Path,
    backend: BackendPreference,
    cli: &Path,
) -> Option<RuntimeBinary> {
    let dir = engine_root.join(backend.short_name());
    if !dir.is_dir() {
        return None;
    }
    let meta = read_meta(&dir);
    let lib = meta
        .as_ref()
        .map(|m| dir.join(&m.tag))
        .filter(|d| d.is_dir())
        .and_then(|d| find_onnx_library(&d))
        .or_else(|| find_onnx_library(&dir))?;
    let version = meta.map(|m| m.tag);
    Some(RuntimeBinary {
        engine: ModelEngine::Onnx,
        path: cli.to_path_buf(),
        library_path: Some(lib),
        backend,
        version,
        source: RuntimeSource::Managed,
        channel: None,
        capabilities: RuntimeCapabilities::default(),
    })
}

fn discover_onnx_runtime_with(
    cli: PathBuf,
    config: &AppConfig,
    hw: &HardwareSnapshot,
    ort_dylib_env: Option<&OsStr>,
) -> Option<RuntimeBinary> {
    let resolved = onnx_preferred_backend(hw.resolve_backend(config.backend_preference));

    if let Some(custom) = config.custom_onnx_runtime_path.as_ref()
        && custom.is_file()
    {
        return Some(RuntimeBinary {
            engine: ModelEngine::Onnx,
            path: cli,
            library_path: Some(custom.clone()),
            backend: resolved,
            version: None,
            source: RuntimeSource::Custom,
            channel: None,
            capabilities: RuntimeCapabilities::default(),
        });
    }

    let root = engine_runtime_root(&config.runtime_dir, ModelEngine::Onnx);
    if let Some(found) = find_managed_onnx(&root, resolved, &cli) {
        return Some(found);
    }

    for candidate in [
        BackendPreference::Cuda,
        BackendPreference::Metal,
        BackendPreference::Cpu,
        BackendPreference::Vulkan,
        BackendPreference::Rocm,
    ] {
        if candidate != resolved
            && let Some(found) = find_managed_onnx(&root, candidate, &cli)
        {
            return Some(found);
        }
    }

    if let Some(env_val) = ort_dylib_env
        && !env_val.is_empty()
    {
        let lib = PathBuf::from(env_val);
        if lib.is_file() {
            return Some(RuntimeBinary {
                engine: ModelEngine::Onnx,
                path: cli,
                library_path: Some(lib),
                backend: resolved,
                version: None,
                source: RuntimeSource::SystemPath,
                channel: None,
                capabilities: RuntimeCapabilities::default(),
            });
        }
    }

    None
}

fn is_gui_binary(path: &Path) -> bool {
    path.file_stem()
        .is_some_and(|stem| stem.eq_ignore_ascii_case("enif-gui"))
}

fn resolve_built_in_onnx_path(current_exe: &Path, path_env: Option<&OsStr>) -> Option<PathBuf> {
    let canonical = std::fs::canonicalize(current_exe).ok();
    let running_gui = is_gui_binary(current_exe) || canonical.as_deref().is_some_and(is_gui_binary);
    if !running_gui {
        return Some(current_exe.to_owned());
    }

    // Prefer the matching CLI shipped in the desktop package (next to the link or its canonical target).
    // The GUI executable itself does not host `onnx-serve`.
    let cli = if cfg!(windows) { "enif.exe" } else { "enif" };
    let sibling = current_exe.with_file_name(cli);
    if sibling.is_file() {
        return Some(sibling);
    }
    if let Some(real) = canonical {
        let real_sibling = real.with_file_name(cli);
        if real_sibling.is_file() {
            return Some(real_sibling);
        }
    }
    find_on_path(cli, path_env)
}

/// Resolves an engine runtime in this order:
/// 1. Explicit custom path in `AppConfig`
/// 2. Managed install inside `<engine_root>/<resolved_backend>/`
/// 3. Any other managed backend inside `<engine_root>/`
/// 4. System `PATH` (or `ORT_DYLIB_PATH` for ONNX Runtime)
pub fn discover_runtime_for(
    engine: ModelEngine,
    config: &AppConfig,
    hw: &HardwareSnapshot,
) -> Option<RuntimeBinary> {
    if engine == ModelEngine::Onnx {
        let cli = resolve_onnx_cli_path()?;
        return discover_onnx_runtime_with(
            cli,
            config,
            hw,
            std::env::var_os("ORT_DYLIB_PATH").as_deref(),
        );
    }
    if engine == ModelEngine::Mlx {
        if !crate::tools::is_mlx_supported() {
            return None;
        }
        if let Some(custom) = config.custom_mlx_python_path.as_ref()
            && custom.is_file()
        {
            return Some(RuntimeBinary {
                engine: ModelEngine::Mlx,
                path: custom.clone(),
                library_path: None,
                backend: BackendPreference::Metal,
                version: None,
                source: RuntimeSource::Custom,
                channel: None,
                capabilities: RuntimeCapabilities::default(),
            });
        }
        let status = crate::tools::mlx_converter_status(&config.runtime_dir, None);
        if status.installed
            && let Some(python_path) = status.python_path
        {
            return Some(RuntimeBinary {
                engine: ModelEngine::Mlx,
                path: python_path,
                library_path: None,
                backend: BackendPreference::Metal,
                version: status.version,
                source: RuntimeSource::Managed,
                channel: None,
                capabilities: RuntimeCapabilities::default(),
            });
        }
        return None;
    }
    let resolved = hw.resolve_backend(config.backend_preference);
    let custom_path = match engine {
        ModelEngine::LlamaCpp => config.custom_llama_server_path.as_ref(),
        ModelEngine::WhisperCpp => config.custom_whisper_server_path.as_ref(),
        ModelEngine::StableDiffusionCpp => config.custom_sd_server_path.as_ref(),
        ModelEngine::Onnx | ModelEngine::Mlx => None,
    };

    if let Some(custom) = custom_path
        && custom.is_file()
    {
        return Some(RuntimeBinary {
            engine,
            capabilities: if engine == ModelEngine::LlamaCpp {
                probe_capabilities(custom)
            } else {
                RuntimeCapabilities::default()
            },
            path: custom.clone(),
            library_path: None,
            backend: resolved,
            version: None,
            source: RuntimeSource::Custom,
            channel: None,
        });
    }

    let root = engine_runtime_root(&config.runtime_dir, engine);
    if let Some(found) = find_managed_in_engine(&root, engine, resolved) {
        return Some(found);
    }

    // Fall back to any installed managed backend.
    for candidate in [
        BackendPreference::Cuda,
        BackendPreference::Vulkan,
        BackendPreference::Rocm,
        BackendPreference::Metal,
        BackendPreference::Cpu,
    ] {
        if candidate != resolved
            && let Some(found) = find_managed_in_engine(&root, engine, candidate)
        {
            return Some(found);
        }
    }

    if let Some(path_bin) = find_on_path(engine.binary_name(), std::env::var_os("PATH").as_deref())
    {
        return Some(RuntimeBinary {
            engine,
            capabilities: if engine == ModelEngine::LlamaCpp {
                probe_capabilities(&path_bin)
            } else {
                RuntimeCapabilities::default()
            },
            path: path_bin,
            library_path: None,
            backend: resolved,
            version: None,
            source: RuntimeSource::SystemPath,
            channel: None,
        });
    }

    None
}

#[cfg(test)]
fn find_managed_in(runtime_dir: &Path, backend: BackendPreference) -> Option<RuntimeBinary> {
    find_managed_in_engine(runtime_dir, ModelEngine::LlamaCpp, backend)
}

fn find_managed_in_engine(
    engine_root: &Path,
    engine: ModelEngine,
    backend: BackendPreference,
) -> Option<RuntimeBinary> {
    let dir = engine_root.join(backend.short_name());
    if !dir.is_dir() {
        return None;
    }
    let meta = read_meta(&dir);
    let bin_name = engine.binary_name();
    let exe = meta
        .as_ref()
        .map(|m| dir.join(&m.tag))
        .filter(|d| d.is_dir())
        .and_then(|d| find_binary_recursive(&d, bin_name, 3))
        .or_else(|| find_binary_recursive(&dir, bin_name, 3))?;
    let (version, channel) = match meta {
        Some(m) => (
            Some(m.tag),
            (engine == ModelEngine::LlamaCpp).then_some(m.channel),
        ),
        None => (None, None),
    };
    Some(RuntimeBinary {
        engine,
        capabilities: if engine == ModelEngine::LlamaCpp {
            probe_capabilities(&exe)
        } else {
            RuntimeCapabilities::default()
        },
        path: exe,
        library_path: None,
        backend,
        version,
        source: RuntimeSource::Managed,
        channel,
    })
}

pub(crate) fn find_binary_recursive(
    dir: &Path,
    target_name: &str,
    depth: usize,
) -> Option<PathBuf> {
    let direct = dir.join(target_name);
    if direct.is_file() {
        return Some(direct);
    }
    if depth == 0 {
        return None;
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir()
            && let Some(found) = find_binary_recursive(&path, target_name, depth - 1)
        {
            return Some(found);
        }
    }
    None
}

pub(crate) fn find_on_path(bin_name: &str, path_env: Option<&OsStr>) -> Option<PathBuf> {
    for dir in std::env::split_paths(path_env?) {
        let candidate = dir.join(bin_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[derive(Debug, Deserialize)]
pub(crate) struct GhRelease {
    pub(crate) tag_name: String,
    pub(crate) assets: Vec<GhAsset>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct GhAsset {
    pub(crate) name: String,
    pub(crate) browser_download_url: String,
    pub(crate) size: u64,
}

/// Downloads `url` to `dest`, reporting progress.
pub(crate) async fn download<F>(
    http: &reqwest::Client,
    url: &str,
    dest: &Path,
    size: u64,
    label: &str,
    on_progress: &mut F,
) -> Result<(), InstallError>
where
    F: FnMut(u64, u64, &str) + Send,
{
    let resp = http.get(url).send().await?;
    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        return Err(InstallError::ApiStatus(code, body));
    }
    let total = resp.content_length().unwrap_or(size);
    let mut file = tokio::fs::File::create(dest).await?;
    let mut stream = resp.bytes_stream();
    let mut done = 0u64;
    on_progress(0, total, label);
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        file.write_all(&chunk).await?;
        done = done.saturating_add(chunk.len() as u64);
        on_progress(done, total, label);
    }
    file.flush().await?;
    Ok(())
}

/// Runs `llama-server --version` so a build that cannot start on this system (too old a C
/// library, missing shared libraries) is caught before it replaces a working one.
async fn verify_runtime(exe: &Path) -> Result<(), InstallError> {
    let mut cmd = tokio::process::Command::new(exe);
    cmd.arg("--version")
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let output = match tokio::time::timeout(VERIFY_TIMEOUT, cmd.output()).await {
        Ok(Ok(out)) => out,
        Ok(Err(err)) => return Err(InstallError::Verify(err.to_string())),
        Err(_) => {
            return Err(InstallError::Verify(
                "llama-server --version did not finish".into(),
            ));
        }
    };
    if output.status.success() {
        return Ok(());
    }
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    let detail: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(VERIFY_ERROR_LINES)
        .collect();
    let hint = if text.contains("GLIBC_") {
        " This llama.cpp build needs a newer C library (glibc) than this system has: use the \
         Docker image, or build llama.cpp yourself and set it as the custom llama-server path."
    } else if text.contains("shared libraries") || text.contains("cannot open shared object") {
        " A shared library is missing (for CUDA builds: the CUDA runtime or driver)."
    } else {
        ""
    };
    Err(InstallError::Verify(format!(
        "{}.{hint}",
        detail.join(" / ")
    )))
}

/// Downloads, verifies and activates an official `ggml-org/llama.cpp` prebuilt binary for this
/// OS, architecture and backend: the newest build, or `build` (e.g. `b13171`) when pinned.
///
/// Each build gets its own folder (`<runtime_dir>/<backend>/<tag>/`). The new build only becomes
/// active once `llama-server --version` runs; the previously active build is kept for
/// [`rollback_runtime`], older ones are removed.
pub async fn install_llama_cpp<F>(
    backend: BackendPreference,
    runtime_dir: &Path,
    channel: RuntimeChannel,
    build: Option<&str>,
    mut on_progress: F,
) -> Result<RuntimeBinary, InstallError>
where
    F: FnMut(u64, u64, &str) + Send,
{
    let http = reqwest::Client::builder()
        .user_agent(concat!("enif/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .build()?;

    let build = build.map(str::trim).filter(|b| !b.is_empty());
    let fetch_label = format!("Fetching {} releases from GitHub...", channel.github_repo());
    on_progress(0, 0, &fetch_label);
    let url = releases_api_url(channel, build);
    let resp = http
        .get(url)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await?;
    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        return Err(InstallError::ApiStatus(code, body));
    }
    let releases: Vec<GhRelease> = if build.is_some() {
        vec![resp.json().await?]
    } else {
        resp.json().await?
    };
    let (release, asset) = releases
        .iter()
        .find_map(|rel| {
            select_release_asset(
                &rel.assets,
                std::env::consts::OS,
                std::env::consts::ARCH,
                backend,
            )
            .map(|a| (rel, a))
        })
        .ok_or(InstallError::NoMatchingAsset {
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            backend,
        })?;
    if !valid_tag(&release.tag_name) {
        return Err(InstallError::Archive(format!(
            "Unexpected release tag {}",
            release.tag_name
        )));
    }

    // Releases without a Linux CUDA build fall back to the Vulkan build (it runs on NVIDIA too);
    // install and report it as what it is.
    let backend = if backend == BackendPreference::Cuda && asset.name.contains("vulkan") {
        tracing::warn!(
            "llama.cpp {} has no CUDA build for this system; installing the Vulkan build",
            release.tag_name
        );
        BackendPreference::Vulkan
    } else {
        backend
    };
    let backend_dir = runtime_dir.join(backend.short_name());
    let build_dir = backend_dir.join(&release.tag_name);
    // A fresh folder per build; a half-finished earlier attempt is discarded.
    if build_dir.exists() {
        tokio::fs::remove_dir_all(&build_dir).await?;
    }
    tokio::fs::create_dir_all(&build_dir).await?;
    let label = format!("Downloading {} ({})...", asset.name, release.tag_name);
    let archive_path = backend_dir.join(&asset.name);
    download(
        &http,
        &asset.browser_download_url,
        &archive_path,
        asset.size,
        &label,
        &mut on_progress,
    )
    .await?;

    on_progress(1, 1, "Extracting runtime archive...");
    let (archive_clone, dest_clone) = (archive_path.clone(), build_dir.clone());
    let extracted =
        tokio::task::spawn_blocking(move || extract_archive(&archive_clone, &dest_clone))
            .await
            .map_err(|e| InstallError::Archive(e.to_string()));
    let _ = tokio::fs::remove_file(&archive_path).await;
    extracted??;

    let exe = find_binary_recursive(&build_dir, server_binary_name(), 4).ok_or_else(|| {
        InstallError::Archive(format!(
            "{} not found inside downloaded archive {}",
            server_binary_name(),
            asset.name
        ))
    })?;
    let exe_dir = exe
        .parent()
        .map_or_else(|| build_dir.clone(), Path::to_path_buf);

    // CUDA builds: the CUDA runtime libraries go next to llama-server, where it looks for them
    // (RUNPATH=$ORIGIN on Linux, the executable's folder on Windows).
    if backend == BackendPreference::Cuda
        && let Some(cudart) = select_cudart_companion(&release.assets, &asset.name)
    {
        let cudart_path = backend_dir.join(&cudart.name);
        let label = format!("Downloading CUDA runtime {}...", cudart.name);
        match download(
            &http,
            &cudart.browser_download_url,
            &cudart_path,
            cudart.size,
            &label,
            &mut on_progress,
        )
        .await
        {
            Ok(()) => {
                on_progress(1, 1, "Extracting CUDA runtime libraries...");
                let staging = backend_dir.join(format!(".{}-cudart", release.tag_name));
                let (c_clone, s_clone, d_clone) =
                    (cudart_path.clone(), staging.clone(), exe_dir.clone());
                let merged = tokio::task::spawn_blocking(move || -> Result<(), InstallError> {
                    extract_archive(&c_clone, &s_clone)?;
                    merge_libraries(&s_clone, &d_clone)?;
                    let _ = std::fs::remove_dir_all(&s_clone);
                    Ok(())
                })
                .await
                .map_err(|e| InstallError::Archive(e.to_string()))?;
                if let Err(err) = merged {
                    tracing::warn!("CUDA runtime libraries could not be installed: {err}");
                }
            }
            Err(err) => tracing::warn!("CUDA runtime download failed: {err}"),
        }
        let _ = tokio::fs::remove_file(&cudart_path).await;
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = std::fs::metadata(&exe) {
            let mut perms = meta.permissions();
            perms.set_mode(perms.mode() | 0o755);
            let _ = std::fs::set_permissions(&exe, perms);
        }
    }

    on_progress(1, 1, "Checking that llama-server starts...");
    if let Err(err) = verify_runtime(&exe).await {
        let _ = tokio::fs::remove_dir_all(&build_dir).await;
        return Err(err);
    }

    let old = read_meta(&backend_dir);
    let previous = old
        .as_ref()
        .map(|m| m.tag.clone())
        .filter(|t| *t != release.tag_name && backend_dir.join(t).is_dir());
    let meta = RuntimeMeta {
        tag: release.tag_name.clone(),
        backend,
        asset: asset.name.clone(),
        channel,
        previous: previous.clone(),
    };
    write_meta(&backend_dir, &meta)?;
    prune_builds(
        &backend_dir,
        &[Some(release.tag_name.as_str()), previous.as_deref()],
    );

    on_progress(1, 1, "Runtime installed.");
    Ok(RuntimeBinary {
        engine: ModelEngine::LlamaCpp,
        capabilities: probe_capabilities(&exe),
        path: exe,
        library_path: None,
        backend,
        version: Some(release.tag_name.clone()),
        source: RuntimeSource::Managed,
        channel: Some(channel),
    })
}

/// Installs the requested engine (`llama.cpp`, `whisper.cpp`, `stable-diffusion.cpp`, or `ONNX Runtime`).
pub async fn install_engine_runtime<F>(
    engine: ModelEngine,
    backend: BackendPreference,
    runtime_dir: &Path,
    channel: RuntimeChannel,
    build: Option<&str>,
    on_progress: F,
) -> Result<RuntimeBinary, InstallError>
where
    F: FnMut(u64, u64, &str) + Send,
{
    match engine {
        ModelEngine::Onnx => install_onnx_runtime(backend, runtime_dir, build, on_progress).await,
        ModelEngine::LlamaCpp => {
            install_llama_cpp(backend, runtime_dir, channel, build, on_progress).await
        }
        ModelEngine::WhisperCpp => {
            install_companion_engine(
                ModelEngine::WhisperCpp,
                "ggml-org/whisper.cpp",
                backend,
                runtime_dir,
                build,
                on_progress,
            )
            .await
        }
        ModelEngine::StableDiffusionCpp => {
            install_companion_engine(
                ModelEngine::StableDiffusionCpp,
                "leejet/stable-diffusion.cpp",
                backend,
                runtime_dir,
                build,
                on_progress,
            )
            .await
        }
        ModelEngine::Mlx => {
            let status = crate::tools::install_converter_tool(
                runtime_dir,
                crate::tools::ConverterToolKind::MlxConverter,
                None,
                on_progress,
            )
            .await?;
            let path = status.python_path.ok_or_else(|| {
                InstallError::Verify("MLX converter installed without python executable".into())
            })?;
            Ok(RuntimeBinary {
                engine: ModelEngine::Mlx,
                path,
                library_path: None,
                backend: BackendPreference::Metal,
                version: status.version,
                source: RuntimeSource::Managed,
                channel: None,
                capabilities: RuntimeCapabilities::default(),
            })
        }
    }
}

/// Verifies an installed ONNX Runtime library by running
/// `<enif> onnx-serve --ort-lib <lib> --check [--device <device>]`.
async fn verify_onnx_library(
    cli: &Path,
    lib: &Path,
    device: Option<&str>,
) -> Result<(), InstallError> {
    let mut args = enif_core::onnx::OnnxServeArgs::check(lib.to_path_buf()).to_args();
    if let Some(dev) = device.filter(|d| !d.trim().is_empty()) {
        args.push("--device".into());
        args.push(dev.to_string());
    }
    let mut cmd = tokio::process::Command::new(cli);
    cmd.arg(enif_core::onnx::CHILD_COMMAND)
        .args(args)
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    #[cfg(unix)]
    if let Some(lib_dir) = lib.parent() {
        let var = if cfg!(target_os = "macos") {
            "DYLD_LIBRARY_PATH"
        } else {
            "LD_LIBRARY_PATH"
        };
        let mut paths = vec![lib_dir.to_path_buf()];
        if let Some(existing) = std::env::var_os(var) {
            paths.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(paths) {
            cmd.env(var, joined);
        }
    }
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let output = match tokio::time::timeout(VERIFY_TIMEOUT, cmd.output()).await {
        Ok(Ok(out)) => out,
        Ok(Err(err)) => return Err(InstallError::Verify(err.to_string())),
        Err(_) => {
            return Err(InstallError::Verify(
                "onnx-serve --check did not finish".into(),
            ));
        }
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if output.status.success() && stdout.contains("onnxruntime ok") {
        return Ok(());
    }
    let text = format!("{stderr}\n{stdout}");
    let lower = text.to_ascii_lowercase();
    let has_glibc_err = text.contains("GLIBC_") || text.contains("GLIBCXX_");
    let has_loader_err = has_glibc_err
        || lower.contains("error while loading shared libraries")
        || lower.contains("cannot open shared object")
        || lower.contains("dyld:")
        || lower.contains("library not loaded")
        || lower.contains("could not find module");
    let detail: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(VERIFY_ERROR_LINES)
        .collect();
    let hint = if has_glibc_err {
        " This ONNX Runtime build needs a newer C/C++ runtime library (glibc/libstdc++) than this system has."
    } else if has_loader_err {
        " A shared library dependency is missing (for CUDA builds: CUDA 12/13 runtime and cuDNN, or switch to CPU)."
    } else {
        ""
    };
    let summary = if detail.is_empty() {
        format!("exited with {}", output.status)
    } else {
        detail.join(" / ")
    };
    Err(InstallError::Verify(format!("{summary}.{hint}")))
}

const DIRECTML_NUGET_PACKAGE: &str = "microsoft.ml.onnxruntime.directml";
const DIRECTML_NUGET_INDEX_URL: &str =
    "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/index.json";

#[derive(Debug, Deserialize)]
struct NuGetVersionsIndex {
    versions: Vec<String>,
}

fn parse_numeric_version_key(version: &str) -> Option<Vec<u64>> {
    let mut parts = Vec::new();
    for seg in version.split('.') {
        if seg.is_empty() || !seg.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        parts.push(seg.parse::<u64>().ok()?);
    }
    (!parts.is_empty()).then_some(parts)
}

fn parse_latest_stable_nuget_version(body: &str) -> Result<String, InstallError> {
    let index: NuGetVersionsIndex = serde_json::from_str(body)
        .map_err(|e| InstallError::Archive(format!("Invalid NuGet index JSON: {e}")))?;
    index
        .versions
        .into_iter()
        .filter(|v| !v.contains('-') && valid_tag(v))
        .filter_map(|v| parse_numeric_version_key(&v).map(|key| (key, v)))
        .max_by(|(ka, _), (kb, _)| ka.cmp(kb))
        .map(|(_, v)| v)
        .ok_or_else(|| {
            InstallError::Archive(format!(
                "No stable version found in NuGet index for {DIRECTML_NUGET_PACKAGE}"
            ))
        })
}

fn directml_nupkg_url(version: &str) -> String {
    let ver = version.to_ascii_lowercase();
    format!(
        "https://api.nuget.org/v3-flatcontainer/{DIRECTML_NUGET_PACKAGE}/{ver}/{DIRECTML_NUGET_PACKAGE}.{ver}.nupkg"
    )
}

fn directml_native_dir(arch: &str) -> Result<&'static str, InstallError> {
    match arch {
        "x86_64" => Ok("runtimes/win-x64/native/"),
        "aarch64" => Ok("runtimes/win-arm64/native/"),
        _ => Err(InstallError::NoMatchingAsset {
            os: "windows",
            arch: match arch {
                "x86" => "x86",
                _ => "unknown",
            },
            backend: BackendPreference::Vulkan,
        }),
    }
}

fn normalize_nuget_version(build: &str) -> Result<String, InstallError> {
    let trimmed = build.trim();
    let ver = trimmed
        .strip_prefix('v')
        .filter(|rest| rest.chars().next().is_some_and(|c| c.is_ascii_digit()))
        .unwrap_or(trimmed);
    if !valid_tag(ver) || parse_numeric_version_key(ver).is_none() {
        return Err(InstallError::Archive(format!(
            "Invalid DirectML NuGet version '{build}'"
        )));
    }
    Ok(ver.to_string())
}

fn is_safe_zip_entry_name(name: &str) -> bool {
    if name.is_empty() || name.starts_with('/') || name.starts_with('\\') {
        return false;
    }
    let normalized = name.replace('\\', "/");
    if normalized.contains(':') {
        return false;
    }
    !normalized.split('/').any(|seg| seg == "..")
}

/// Safely extracts `onnxruntime.dll` and `DirectML.dll` (when present) from the Windows native
/// folder of a `microsoft.ml.onnxruntime.directml` `.nupkg` archive, rejecting path traversal.
fn extract_directml_nupkg(
    nupkg_path: &Path,
    arch: &str,
    dest_dir: &Path,
) -> Result<Vec<PathBuf>, InstallError> {
    let native_prefix = directml_native_dir(arch)?;
    let file = std::fs::File::open(nupkg_path)?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| InstallError::Archive(e.to_string()))?;
    let mut extracted = Vec::new();
    let mut found_ort = false;

    for i in 0..zip.len() {
        let mut entry = zip
            .by_index(i)
            .map_err(|e| InstallError::Archive(e.to_string()))?;
        let raw_name = entry
            .name()
            .map_err(|e| InstallError::Archive(e.to_string()))?
            .into_owned();
        if !is_safe_zip_entry_name(&raw_name) || entry.enclosed_name().is_none() {
            return Err(InstallError::Archive(format!(
                "Unsafe zip entry path in NuGet archive: '{raw_name}'"
            )));
        }
        if entry.is_dir() || entry.is_symlink() {
            continue;
        }
        let normalized = raw_name.replace('\\', "/");
        let lower = normalized.to_ascii_lowercase();
        let Some(rel) = lower.strip_prefix(native_prefix) else {
            continue;
        };
        if rel.contains('/') {
            continue;
        }
        let target_name = match rel {
            "onnxruntime.dll" => {
                found_ort = true;
                "onnxruntime.dll"
            }
            "directml.dll" => "DirectML.dll",
            _ => continue,
        };
        const MAX_DIRECTML_DLL_BYTES: u64 = 512 * 1024 * 1024;
        let out_path = dest_dir.join(target_name);
        let mut limited = (&mut entry).take(MAX_DIRECTML_DLL_BYTES + 1);
        write_entry(&out_path, &mut limited, None)?;
        if std::fs::metadata(&out_path)?.len() > MAX_DIRECTML_DLL_BYTES {
            let _ = std::fs::remove_file(&out_path);
            return Err(InstallError::Archive(format!(
                "{target_name} exceeded {MAX_DIRECTML_DLL_BYTES} bytes uncompressed limit"
            )));
        }
        extracted.push(out_path);
    }

    if !found_ort {
        return Err(InstallError::Archive(format!(
            "onnxruntime.dll not found under {native_prefix} inside NuGet package"
        )));
    }
    Ok(extracted)
}

async fn install_onnx_directml<F>(
    cli: PathBuf,
    http: &reqwest::Client,
    runtime_dir: &Path,
    arch: &str,
    build: Option<&str>,
    on_progress: &mut F,
) -> Result<RuntimeBinary, InstallError>
where
    F: FnMut(u64, u64, &str) + Send,
{
    let _ = directml_native_dir(arch)?;
    let version = match build {
        Some(tag) => normalize_nuget_version(tag)?,
        None => {
            on_progress(
                0,
                0,
                "Fetching ONNX Runtime DirectML versions from NuGet...",
            );
            let resp = http.get(DIRECTML_NUGET_INDEX_URL).send().await?;
            if !resp.status().is_success() {
                let code = resp.status().as_u16();
                let body = resp.text().await.unwrap_or_default();
                return Err(InstallError::ApiStatus(code, body));
            }
            let body = resp.text().await?;
            parse_latest_stable_nuget_version(&body)?
        }
    };

    let nupkg_name = format!("{DIRECTML_NUGET_PACKAGE}.{version}.nupkg");
    let nupkg_url = directml_nupkg_url(&version);
    let root = engine_runtime_root(runtime_dir, ModelEngine::Onnx);
    let backend_dir = root.join(BackendPreference::Vulkan.short_name());
    tokio::fs::create_dir_all(&backend_dir).await?;
    let archive_path = backend_dir.join(&nupkg_name);
    let label = format!("Downloading {nupkg_name}...");
    download(http, &nupkg_url, &archive_path, 0, &label, on_progress).await?;

    let build_dir = backend_dir.join(&version);
    if build_dir.exists() {
        let _ = tokio::fs::remove_dir_all(&build_dir).await;
    }
    tokio::fs::create_dir_all(&build_dir).await?;

    on_progress(1, 1, "Extracting DirectML ONNX Runtime libraries...");
    let archive_clone = archive_path.clone();
    let dest_clone = build_dir.clone();
    let arch_owned = arch.to_string();
    let extracted = tokio::task::spawn_blocking(move || {
        extract_directml_nupkg(&archive_clone, &arch_owned, &dest_clone)
    })
    .await
    .map_err(|e| InstallError::Archive(e.to_string()));
    let _ = tokio::fs::remove_file(&archive_path).await;
    if let Err(err) = extracted.and_then(|r| r) {
        let _ = tokio::fs::remove_dir_all(&build_dir).await;
        return Err(err);
    }

    let lib = build_dir.join(onnx_library_name());
    on_progress(1, 1, "Verifying ONNX Runtime DirectML library...");
    if let Err(err) = verify_onnx_library(&cli, &lib, Some("directml")).await {
        let _ = tokio::fs::remove_dir_all(&build_dir).await;
        return Err(err);
    }

    let old = read_meta(&backend_dir);
    let previous = old
        .as_ref()
        .map(|m| m.tag.clone())
        .filter(|t| *t != version && backend_dir.join(t).is_dir());
    let meta = RuntimeMeta {
        tag: version.clone(),
        backend: BackendPreference::Vulkan,
        asset: nupkg_name,
        channel: RuntimeChannel::Official,
        previous: previous.clone(),
    };
    write_meta(&backend_dir, &meta)?;
    prune_builds(&backend_dir, &[Some(version.as_str()), previous.as_deref()]);

    on_progress(1, 1, "Fetching Silero VAD model...");
    if let Err(err) = ensure_silero_vad_with_client(http, runtime_dir).await {
        tracing::warn!(
            "Silero VAD download failed (realtime voice calls will use RMS fallback): {err}"
        );
    }

    on_progress(1, 1, "ONNX Runtime (DirectML) installed.");
    Ok(RuntimeBinary {
        engine: ModelEngine::Onnx,
        path: cli,
        library_path: Some(lib),
        backend: BackendPreference::Vulkan,
        version: Some(version),
        source: RuntimeSource::Managed,
        channel: None,
        capabilities: RuntimeCapabilities::default(),
    })
}

/// Downloads, extracts, verifies and activates an official `microsoft/onnxruntime` shared-library
/// release for this OS, architecture, and backend (using NuGet DirectML packages for Windows Vulkan).
pub async fn install_onnx_runtime<F>(
    backend: BackendPreference,
    runtime_dir: &Path,
    build: Option<&str>,
    mut on_progress: F,
) -> Result<RuntimeBinary, InstallError>
where
    F: FnMut(u64, u64, &str) + Send,
{
    let cli = resolve_onnx_cli_path().ok_or_else(|| {
        InstallError::Io(std::io::Error::other(
            "ONNX Runtime requires the `enif` CLI binary beside `enif-gui` or on PATH.",
        ))
    })?;
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let build = build.map(str::trim).filter(|b| !b.is_empty());
    if let Some(tag) = build
        && !valid_tag(tag)
    {
        return Err(InstallError::Archive(format!("Invalid build name '{tag}'")));
    }

    let http = reqwest::Client::builder()
        .user_agent(concat!("enif/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .build()?;

    if os == "windows" && backend == BackendPreference::Vulkan {
        return install_onnx_directml(cli, &http, runtime_dir, arch, build, &mut on_progress).await;
    }

    let url = match build {
        Some(tag) => {
            format!("https://api.github.com/repos/microsoft/onnxruntime/releases/tags/{tag}")
        }
        None => "https://api.github.com/repos/microsoft/onnxruntime/releases/latest".to_string(),
    };
    on_progress(0, 0, "Fetching ONNX Runtime release from GitHub...");
    let resp = http
        .get(&url)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await?;
    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        return Err(InstallError::ApiStatus(code, body));
    }
    let release: GhRelease = resp.json().await?;
    if !valid_tag(&release.tag_name) {
        return Err(InstallError::Archive(format!(
            "Unexpected release tag '{}'",
            release.tag_name
        )));
    }

    let (asset, effective_backend) = select_onnx_asset(&release.assets, os, arch, backend)
        .ok_or(InstallError::NoMatchingAsset { os, arch, backend })?;
    let asset_name = asset.name.clone();
    let asset_url = asset.browser_download_url.clone();
    let asset_size = asset.size;

    if effective_backend != backend {
        tracing::warn!(
            "ONNX Runtime {} has no {} build for {os}/{arch}; installing {} build ({})",
            release.tag_name,
            backend.label(),
            effective_backend.label(),
            asset_name
        );
    }

    let root = engine_runtime_root(runtime_dir, ModelEngine::Onnx);
    let backend_dir = root.join(effective_backend.short_name());
    tokio::fs::create_dir_all(&backend_dir).await?;
    let archive_path = backend_dir.join(&asset_name);
    let label = format!("Downloading {asset_name} ({})...", release.tag_name);
    download(
        &http,
        &asset_url,
        &archive_path,
        asset_size,
        &label,
        &mut on_progress,
    )
    .await?;

    let build_dir = backend_dir.join(&release.tag_name);
    if build_dir.exists() {
        let _ = tokio::fs::remove_dir_all(&build_dir).await;
    }
    tokio::fs::create_dir_all(&build_dir).await?;

    on_progress(1, 1, "Extracting ONNX Runtime libraries...");
    let archive_clone = archive_path.clone();
    let dest_clone = build_dir.clone();
    let extracted =
        tokio::task::spawn_blocking(move || extract_archive(&archive_clone, &dest_clone))
            .await
            .map_err(|e| InstallError::Archive(e.to_string()));
    let _ = tokio::fs::remove_file(&archive_path).await;
    if let Err(err) = extracted.and_then(|r| r) {
        let _ = tokio::fs::remove_dir_all(&build_dir).await;
        return Err(err);
    }

    let lib_name = onnx_library_name();
    let lib = find_onnx_library(&build_dir).ok_or_else(|| {
        let _ = std::fs::remove_dir_all(&build_dir);
        InstallError::Archive(format!("{lib_name} not found inside {asset_name}"))
    })?;

    on_progress(1, 1, "Verifying ONNX Runtime library...");
    let verify_device = if os == "windows" && effective_backend == BackendPreference::Vulkan {
        Some("directml")
    } else {
        None
    };
    if let Err(err) = verify_onnx_library(&cli, &lib, verify_device).await {
        let _ = tokio::fs::remove_dir_all(&build_dir).await;
        return Err(err);
    }

    let old = read_meta(&backend_dir);
    let previous = old
        .as_ref()
        .map(|m| m.tag.clone())
        .filter(|t| *t != release.tag_name && backend_dir.join(t).is_dir());
    let meta = RuntimeMeta {
        tag: release.tag_name.clone(),
        backend: effective_backend,
        asset: asset_name,
        channel: RuntimeChannel::Official,
        previous: previous.clone(),
    };
    write_meta(&backend_dir, &meta)?;
    prune_builds(
        &backend_dir,
        &[Some(release.tag_name.as_str()), previous.as_deref()],
    );

    on_progress(1, 1, "Fetching Silero VAD model...");
    if let Err(err) = ensure_silero_vad_with_client(&http, runtime_dir).await {
        tracing::warn!(
            "Silero VAD download failed (realtime voice calls will use RMS fallback): {err}"
        );
    }

    on_progress(1, 1, "ONNX Runtime installed.");
    Ok(RuntimeBinary {
        engine: ModelEngine::Onnx,
        path: cli,
        library_path: Some(lib),
        backend: effective_backend,
        version: Some(release.tag_name),
        source: RuntimeSource::Managed,
        channel: None,
        capabilities: RuntimeCapabilities::default(),
    })
}

fn classify_companion_help_output(
    success: bool,
    status_desc: &str,
    stdout: &str,
    stderr: &str,
) -> Result<(), String> {
    if success {
        return Ok(());
    }
    let text = format!("{stderr}\n{stdout}");
    let lower = text.to_ascii_lowercase();
    let has_glibc_err = text.contains("GLIBC_") || text.contains("GLIBCXX_");
    let has_loader_err = has_glibc_err
        || lower.contains("error while loading shared libraries")
        || lower.contains("cannot open shared object")
        || lower.contains("dyld:")
        || lower.contains("library not loaded")
        || lower.contains("symbol not found")
        || lower.contains("entry point not found");
    let looks_like_help = !has_loader_err
        && (lower.contains("usage")
            || lower.contains("--help")
            || lower.contains("--port")
            || lower.contains("--listen-port"));
    if looks_like_help {
        return Ok(());
    }
    let detail: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(VERIFY_ERROR_LINES)
        .collect();
    let hint = if has_glibc_err {
        " This build needs a newer C/C++ runtime library (glibc) than this system has."
    } else if has_loader_err {
        " A shared library is missing (for CUDA builds: the CUDA runtime or driver; for Vulkan builds: libvulkan1)."
    } else if detail.is_empty() {
        " A required shared library or DLL may be missing (for CUDA builds: the CUDA runtime or driver)."
    } else {
        ""
    };
    let summary = if detail.is_empty() {
        format!("exited with {status_desc}")
    } else {
        detail.join(" / ")
    };
    Err(format!("{summary}.{hint}"))
}

async fn verify_companion_binary(exe: &Path) -> Result<(), InstallError> {
    let mut cmd = tokio::process::Command::new(exe);
    cmd.arg("--help")
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let output = match tokio::time::timeout(VERIFY_TIMEOUT, cmd.output()).await {
        Ok(Ok(out)) => out,
        Ok(Err(err)) => return Err(InstallError::Verify(err.to_string())),
        Err(_) => {
            return Err(InstallError::Verify(format!(
                "{} --help did not finish",
                exe.display()
            )));
        }
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    classify_companion_help_output(
        output.status.success(),
        &output.status.to_string(),
        &stdout,
        &stderr,
    )
    .map_err(InstallError::Verify)
}

async fn install_companion_engine<F>(
    engine: ModelEngine,
    repo: &str,
    backend: BackendPreference,
    runtime_dir: &Path,
    build: Option<&str>,
    mut on_progress: F,
) -> Result<RuntimeBinary, InstallError>
where
    F: FnMut(u64, u64, &str) + Send,
{
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let build = build.map(str::trim).filter(|b| !b.is_empty());
    if let Some(tag) = build
        && !valid_tag(tag)
    {
        return Err(InstallError::Archive(format!("Invalid build name '{tag}'")));
    }

    let http = reqwest::Client::builder()
        .user_agent(concat!("enif/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .build()?;

    let url = match build {
        Some(tag) => format!("https://api.github.com/repos/{repo}/releases/tags/{tag}"),
        None => format!("https://api.github.com/repos/{repo}/releases?per_page=15"),
    };
    on_progress(0, 0, &format!("Fetching {} releases...", engine.label()));
    let resp = http
        .get(&url)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await?;
    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        return Err(InstallError::ApiStatus(code, body));
    }
    let releases: Vec<GhRelease> = if build.is_some() {
        vec![resp.json().await?]
    } else {
        resp.json().await?
    };

    let (release, asset, effective_backend) = releases
        .into_iter()
        .find_map(|rel| {
            let pick = match engine {
                ModelEngine::WhisperCpp => select_whisper_asset(&rel.assets, os, arch, backend),
                ModelEngine::StableDiffusionCpp => select_sd_asset(&rel.assets, os, arch, backend),
                ModelEngine::LlamaCpp | ModelEngine::Onnx | ModelEngine::Mlx => None,
            }
            .map(|(a, eff)| {
                (
                    GhAsset {
                        name: a.name.clone(),
                        browser_download_url: a.browser_download_url.clone(),
                        size: a.size,
                    },
                    eff,
                )
            });
            pick.map(|(cloned, eff)| (rel, cloned, eff))
        })
        .ok_or(InstallError::NoMatchingAsset { os, arch, backend })?;

    if !valid_tag(&release.tag_name) {
        return Err(InstallError::Archive(format!(
            "Unexpected release tag '{}'",
            release.tag_name
        )));
    }
    if effective_backend != backend {
        tracing::warn!(
            "{} {} has no {} build for {os}/{arch}; installing {} build ({})",
            engine.label(),
            release.tag_name,
            backend.label(),
            effective_backend.label(),
            asset.name
        );
    }

    let root = engine_runtime_root(runtime_dir, engine);
    let backend_dir = root.join(effective_backend.short_name());
    tokio::fs::create_dir_all(&backend_dir).await?;
    let archive_path = backend_dir.join(&asset.name);
    let label = format!("Downloading {} ({})...", asset.name, release.tag_name);
    download(
        &http,
        &asset.browser_download_url,
        &archive_path,
        asset.size,
        &label,
        &mut on_progress,
    )
    .await?;

    let build_dir = backend_dir.join(&release.tag_name);
    if build_dir.exists() {
        let _ = tokio::fs::remove_dir_all(&build_dir).await;
    }
    tokio::fs::create_dir_all(&build_dir).await?;

    on_progress(1, 1, &format!("Extracting {}...", engine.label()));
    let archive_clone = archive_path.clone();
    let dest_clone = build_dir.clone();
    let extracted =
        tokio::task::spawn_blocking(move || extract_archive(&archive_clone, &dest_clone))
            .await
            .map_err(|e| InstallError::Archive(e.to_string()));
    let _ = tokio::fs::remove_file(&archive_path).await;
    if let Err(err) = extracted.and_then(|r| r) {
        let _ = tokio::fs::remove_dir_all(&build_dir).await;
        return Err(err);
    }

    let bin_name = engine.binary_name();
    let exe = find_binary_recursive(&build_dir, bin_name, 3).ok_or_else(|| {
        let _ = std::fs::remove_dir_all(&build_dir);
        InstallError::Archive(format!("{bin_name} not found inside {}", asset.name))
    })?;
    let exe_dir = exe
        .parent()
        .map_or_else(|| build_dir.clone(), Path::to_path_buf);

    // CUDA companion builds (e.g. `sd-server` on Windows) ship CUDA runtime libraries in a
    // separate `cudart-*` archive that must live alongside the server binary.
    if effective_backend == BackendPreference::Cuda
        && let Some(cudart) =
            select_companion_cudart(&release.assets, engine, &asset.name, os, arch)
    {
        let cudart_path = backend_dir.join(&cudart.name);
        let label = format!("Downloading CUDA runtime {}...", cudart.name);
        if let Err(err) = download(
            &http,
            &cudart.browser_download_url,
            &cudart_path,
            cudart.size,
            &label,
            &mut on_progress,
        )
        .await
        {
            let _ = tokio::fs::remove_file(&cudart_path).await;
            let _ = tokio::fs::remove_dir_all(&build_dir).await;
            tracing::warn!(
                "CUDA runtime download failed for {} ({}): {err}",
                engine.label(),
                cudart.name
            );
            return Err(InstallError::Archive(format!(
                "Failed to download CUDA runtime {}: {err}",
                cudart.name
            )));
        }
        on_progress(1, 1, "Extracting CUDA runtime libraries...");
        let staging = backend_dir.join(format!(".{}-cudart", release.tag_name));
        let (c_clone, s_clone, d_clone) = (cudart_path.clone(), staging.clone(), exe_dir.clone());
        let merged = tokio::task::spawn_blocking(move || -> Result<(), InstallError> {
            let res = extract_archive(&c_clone, &s_clone)
                .and_then(|()| merge_libraries(&s_clone, &d_clone));
            let _ = std::fs::remove_dir_all(&s_clone);
            res
        })
        .await
        .map_err(|e| InstallError::Archive(e.to_string()));
        let _ = tokio::fs::remove_file(&cudart_path).await;
        if let Err(err) = merged.and_then(|r| r) {
            let _ = tokio::fs::remove_dir_all(&build_dir).await;
            tracing::warn!(
                "CUDA runtime extraction failed for {} ({}): {err}",
                engine.label(),
                cudart.name
            );
            return Err(InstallError::Archive(format!(
                "Failed to install CUDA runtime {}: {err}",
                cudart.name
            )));
        }
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = std::fs::metadata(&exe) {
            let mut perms = meta.permissions();
            perms.set_mode(perms.mode() | 0o755);
            let _ = std::fs::set_permissions(&exe, perms);
        }
    }

    on_progress(1, 1, &format!("Checking that {bin_name} starts..."));
    if let Err(err) = verify_companion_binary(&exe).await {
        let _ = tokio::fs::remove_dir_all(&build_dir).await;
        return Err(err);
    }

    let old = read_meta(&backend_dir);
    let previous = old
        .as_ref()
        .map(|m| m.tag.clone())
        .filter(|t| *t != release.tag_name && backend_dir.join(t).is_dir());
    let meta = RuntimeMeta {
        tag: release.tag_name.clone(),
        backend: effective_backend,
        asset: asset.name.clone(),
        channel: RuntimeChannel::Official,
        previous: previous.clone(),
    };
    write_meta(&backend_dir, &meta)?;
    prune_builds(
        &backend_dir,
        &[Some(release.tag_name.as_str()), previous.as_deref()],
    );

    on_progress(1, 1, &format!("{} installed.", engine.label()));
    Ok(RuntimeBinary {
        engine,
        capabilities: RuntimeCapabilities::default(),
        path: exe,
        library_path: None,
        backend: effective_backend,
        version: Some(release.tag_name.clone()),
        source: RuntimeSource::Managed,
        channel: None,
    })
}

fn is_archive_name(lower: &str) -> bool {
    lower.ends_with(".zip") || lower.ends_with(".tar.gz") || lower.ends_with(".tgz")
}

fn matches_os(lower: &str, os: &str) -> bool {
    match os {
        "windows" => {
            !lower.contains("darwin")
                && (lower.contains("-win")
                    || lower.contains("_win")
                    || lower.contains("windows")
                    || lower.starts_with("win"))
        }
        "linux" => lower.contains("linux") || lower.contains("ubuntu"),
        "macos" => lower.contains("macos") || lower.contains("darwin"),
        _ => false,
    }
}

fn matches_arch(lower: &str, arch: &str) -> bool {
    match arch {
        "x86_64" => lower.contains("x86_64") || lower.contains("x64"),
        "aarch64" => lower.contains("aarch64") || lower.contains("arm64"),
        _ => false,
    }
}

fn has_gpu_tag(lower: &str) -> bool {
    lower.contains("cuda")
        || lower.contains("vulkan")
        || lower.contains("rocm")
        || lower.contains("hip")
        || lower.contains("opencl")
        || lower.contains("sycl")
}

fn cuda_major_hint(lower: &str) -> Option<&'static str> {
    if lower.contains("cuda-12") || lower.contains("cuda12") || lower.contains("cu12") {
        Some("12")
    } else if lower.contains("cuda-13") || lower.contains("cuda13") || lower.contains("cu13") {
        Some("13")
    } else if lower.contains("cuda-11") || lower.contains("cuda11") || lower.contains("cu11") {
        Some("11")
    } else {
        None
    }
}

fn find_cuda_asset<'a, F>(assets: &'a [GhAsset], base_filter: F) -> Option<&'a GhAsset>
where
    F: Fn(&str) -> bool,
{
    let try_pred = |extra: &dyn Fn(&str) -> bool| -> Option<&'a GhAsset> {
        assets.iter().find(|a| {
            let n = a.name.to_ascii_lowercase();
            !n.starts_with("cudart-") && is_archive_name(&n) && base_filter(&n) && extra(&n)
        })
    };
    try_pred(&|n| n.contains("cuda-12") || n.contains("cuda12"))
        .or_else(|| try_pred(&|n| n.contains("cuda-13") || n.contains("cuda13")))
        .or_else(|| try_pred(&|n| n.contains("cuda")))
}

fn select_companion_cudart<'a>(
    assets: &'a [GhAsset],
    engine: ModelEngine,
    main_name: &str,
    os: &str,
    arch: &str,
) -> Option<&'a GhAsset> {
    if let Some(exact) = select_cudart_companion(assets, main_name) {
        return Some(exact);
    }
    let engine_prefix = match engine {
        ModelEngine::StableDiffusionCpp => "cudart-sd-",
        ModelEngine::WhisperCpp => "cudart-whisper-",
        ModelEngine::LlamaCpp | ModelEngine::Onnx | ModelEngine::Mlx => "cudart-llama-",
    };
    let main_lower = main_name.to_ascii_lowercase();
    let major = cuda_major_hint(&main_lower);
    let matches_base = |a: &&GhAsset| -> bool {
        let n = a.name.to_ascii_lowercase();
        n.starts_with(engine_prefix)
            && is_archive_name(&n)
            && matches_os(&n, os)
            && matches_arch(&n, arch)
    };
    if let Some(m) = major {
        assets
            .iter()
            .find(|a| matches_base(a) && cuda_major_hint(&a.name.to_ascii_lowercase()) == Some(m))
            .or_else(|| {
                assets.iter().find(|a| {
                    matches_base(a) && cuda_major_hint(&a.name.to_ascii_lowercase()).is_none()
                })
            })
    } else {
        assets.iter().find(matches_base)
    }
}

fn select_whisper_asset<'a>(
    assets: &'a [GhAsset],
    os: &str,
    arch: &str,
    backend: BackendPreference,
) -> Option<(&'a GhAsset, BackendPreference)> {
    let find = |pred: &dyn Fn(&str) -> bool| -> Option<&'a GhAsset> {
        assets.iter().find(|a| {
            let n = a.name.to_ascii_lowercase();
            !n.starts_with("cudart-") && is_archive_name(&n) && pred(&n)
        })
    };
    match (os, arch) {
        ("windows", "x86_64") => {
            let gpu_pick = match backend {
                BackendPreference::Cuda => {
                    find_cuda_asset(assets, |n| matches_os(n, os) && matches_arch(n, arch))
                        .map(|a| (a, BackendPreference::Cuda))
                        .or_else(|| {
                            find(&|n| {
                                matches_os(n, os) && matches_arch(n, arch) && n.contains("vulkan")
                            })
                            .map(|a| (a, BackendPreference::Vulkan))
                        })
                }
                BackendPreference::Vulkan => {
                    find(&|n| matches_os(n, os) && matches_arch(n, arch) && n.contains("vulkan"))
                        .map(|a| (a, BackendPreference::Vulkan))
                }
                BackendPreference::Rocm => {
                    find(&|n| matches_os(n, os) && matches_arch(n, arch) && n.contains("rocm"))
                        .map(|a| (a, BackendPreference::Rocm))
                }
                _ => None,
            };
            gpu_pick.or_else(|| {
                find(&|n| n == "whisper-blas-bin-x64.zip")
                    .or_else(|| find(&|n| n == "whisper-bin-x64.zip"))
                    .or_else(|| find(&|n| n.contains("win-cpu") && matches_arch(n, arch)))
                    .map(|a| (a, BackendPreference::Cpu))
            })
        }
        ("windows", "aarch64") => {
            let gpu_pick = match backend {
                BackendPreference::Cuda => {
                    find_cuda_asset(assets, |n| matches_os(n, os) && matches_arch(n, arch))
                        .map(|a| (a, BackendPreference::Cuda))
                }
                BackendPreference::Vulkan => {
                    find(&|n| matches_os(n, os) && matches_arch(n, arch) && n.contains("vulkan"))
                        .map(|a| (a, BackendPreference::Vulkan))
                }
                _ => None,
            };
            gpu_pick.or_else(|| {
                find(&|n| n.contains("win-cpu-arm64") && n.ends_with(".zip"))
                    .map(|a| (a, BackendPreference::Cpu))
            })
        }
        ("linux", "x86_64") | ("linux", "aarch64") => {
            let gpu_pick = match backend {
                BackendPreference::Cuda => {
                    find_cuda_asset(assets, |n| matches_os(n, os) && matches_arch(n, arch))
                        .map(|a| (a, BackendPreference::Cuda))
                        .or_else(|| {
                            find(&|n| {
                                matches_os(n, os) && matches_arch(n, arch) && n.contains("vulkan")
                            })
                            .map(|a| (a, BackendPreference::Vulkan))
                        })
                }
                BackendPreference::Vulkan => {
                    find(&|n| matches_os(n, os) && matches_arch(n, arch) && n.contains("vulkan"))
                        .map(|a| (a, BackendPreference::Vulkan))
                }
                BackendPreference::Rocm => {
                    find(&|n| matches_os(n, os) && matches_arch(n, arch) && n.contains("rocm"))
                        .map(|a| (a, BackendPreference::Rocm))
                        .or_else(|| {
                            find(&|n| {
                                matches_os(n, os) && matches_arch(n, arch) && n.contains("vulkan")
                            })
                            .map(|a| (a, BackendPreference::Vulkan))
                        })
                }
                _ => None,
            };
            gpu_pick.or_else(|| {
                find(&|n| matches_os(n, os) && matches_arch(n, arch) && !has_gpu_tag(n))
                    .map(|a| (a, BackendPreference::Cpu))
            })
        }
        _ => None,
    }
}

fn select_sd_asset<'a>(
    assets: &'a [GhAsset],
    os: &str,
    arch: &str,
    backend: BackendPreference,
) -> Option<(&'a GhAsset, BackendPreference)> {
    let is_sd = |n: &str| n.starts_with("sd-") && is_archive_name(n);
    let find = |pred: &dyn Fn(&str) -> bool| -> Option<&'a GhAsset> {
        assets.iter().find(|a| {
            let n = a.name.to_ascii_lowercase();
            is_sd(&n) && pred(&n)
        })
    };
    match (os, arch) {
        ("windows", "x86_64") | ("windows", "aarch64") => match backend {
            BackendPreference::Cuda => find_cuda_asset(assets, |n| {
                is_sd(n) && matches_os(n, os) && matches_arch(n, arch)
            })
            .map(|a| (a, BackendPreference::Cuda))
            .or_else(|| {
                find(&|n| matches_os(n, os) && matches_arch(n, arch) && n.contains("vulkan"))
                    .map(|a| (a, BackendPreference::Vulkan))
            }),
            BackendPreference::Vulkan => {
                find(&|n| matches_os(n, os) && matches_arch(n, arch) && n.contains("vulkan"))
                    .map(|a| (a, BackendPreference::Vulkan))
            }
            BackendPreference::Rocm => {
                find(&|n| matches_os(n, os) && matches_arch(n, arch) && n.contains("rocm"))
                    .map(|a| (a, BackendPreference::Rocm))
                    .or_else(|| {
                        find(&|n| {
                            matches_os(n, os) && matches_arch(n, arch) && n.contains("vulkan")
                        })
                        .map(|a| (a, BackendPreference::Vulkan))
                    })
            }
            _ => find(&|n| n.contains("win-cpu") && matches_arch(n, arch))
                .map(|a| (a, BackendPreference::Cpu)),
        }
        .or_else(|| {
            find(&|n| n.contains("win-cpu") && matches_arch(n, arch))
                .map(|a| (a, BackendPreference::Cpu))
        }),
        ("linux", "x86_64") | ("linux", "aarch64") => match backend {
            BackendPreference::Cuda => find_cuda_asset(assets, |n| {
                is_sd(n) && matches_os(n, os) && matches_arch(n, arch)
            })
            .map(|a| (a, BackendPreference::Cuda))
            .or_else(|| {
                find(&|n| matches_os(n, os) && matches_arch(n, arch) && n.contains("vulkan"))
                    .map(|a| (a, BackendPreference::Vulkan))
            }),
            BackendPreference::Rocm => {
                find(&|n| matches_os(n, os) && matches_arch(n, arch) && n.contains("rocm"))
                    .map(|a| (a, BackendPreference::Rocm))
                    .or_else(|| {
                        find(&|n| {
                            matches_os(n, os) && matches_arch(n, arch) && n.contains("vulkan")
                        })
                        .map(|a| (a, BackendPreference::Vulkan))
                    })
            }
            BackendPreference::Vulkan => {
                find(&|n| matches_os(n, os) && matches_arch(n, arch) && n.contains("vulkan"))
                    .map(|a| (a, BackendPreference::Vulkan))
            }
            _ => None,
        }
        .or_else(|| {
            find(&|n| matches_os(n, os) && matches_arch(n, arch) && !has_gpu_tag(n))
                .map(|a| (a, BackendPreference::Cpu))
        }),
        ("macos", "aarch64") => find(&|n| matches_os(n, os) && matches_arch(n, arch))
            .map(|a| (a, BackendPreference::Metal)),
        _ => None,
    }
}

fn select_onnx_asset<'a>(
    assets: &'a [GhAsset],
    os: &str,
    arch: &str,
    backend: BackendPreference,
) -> Option<(&'a GhAsset, BackendPreference)> {
    let find = |pred: &dyn Fn(&str) -> bool| -> Option<&'a GhAsset> {
        assets.iter().find(|a| {
            let n = a.name.to_ascii_lowercase();
            n.starts_with("onnxruntime-")
                && is_archive_name(&n)
                && !n.contains("training")
                && !n.contains("static")
                && !n.contains("arm64x")
                && pred(&n)
        })
    };
    let is_gpu = |n: &str| n.contains("-gpu");
    match (os, arch) {
        ("windows", "x86_64") => {
            let gpu_pick = if backend == BackendPreference::Cuda {
                find(&|n| n.starts_with("onnxruntime-win-x64-gpu_cuda12-") && n.ends_with(".zip"))
                    .or_else(|| {
                        find(&|n| {
                            n.starts_with("onnxruntime-win-x64-gpu_cuda13-") && n.ends_with(".zip")
                        })
                    })
                    .or_else(|| {
                        find(&|n| n.starts_with("onnxruntime-win-x64-gpu-") && n.ends_with(".zip"))
                    })
                    .map(|a| (a, BackendPreference::Cuda))
            } else {
                None
            };
            gpu_pick.or_else(|| {
                find(&|n| {
                    n.starts_with("onnxruntime-win-x64-") && !is_gpu(n) && n.ends_with(".zip")
                })
                .map(|a| (a, BackendPreference::Cpu))
            })
        }
        ("windows", "aarch64") => {
            find(&|n| n.starts_with("onnxruntime-win-arm64-") && !is_gpu(n) && n.ends_with(".zip"))
                .map(|a| (a, BackendPreference::Cpu))
        }
        ("linux", "x86_64") => {
            let gpu_pick = if backend == BackendPreference::Cuda {
                find(&|n| n.starts_with("onnxruntime-linux-x64-gpu_cuda12-"))
                    .or_else(|| find(&|n| n.starts_with("onnxruntime-linux-x64-gpu_cuda13-")))
                    .or_else(|| find(&|n| n.starts_with("onnxruntime-linux-x64-gpu-")))
                    .map(|a| (a, BackendPreference::Cuda))
            } else {
                None
            };
            gpu_pick.or_else(|| {
                find(&|n| n.starts_with("onnxruntime-linux-x64-") && !is_gpu(n))
                    .map(|a| (a, BackendPreference::Cpu))
            })
        }
        ("linux", "aarch64") => {
            find(&|n| n.starts_with("onnxruntime-linux-aarch64-") && !is_gpu(n))
                .map(|a| (a, BackendPreference::Cpu))
        }
        ("macos", "aarch64") => find(&|n| n.starts_with("onnxruntime-osx-arm64-") && !is_gpu(n))
            .map(|a| (a, BackendPreference::Metal)),
        ("macos", "x86_64") => find(&|n| {
            (n.starts_with("onnxruntime-osx-x86_64-") || n.starts_with("onnxruntime-osx-x64-"))
                && !is_gpu(n)
        })
        .map(|a| (a, BackendPreference::Cpu)),
        _ => None,
    }
}

/// Copies the files of an extracted companion archive (flattened) into `dest`.
fn merge_libraries(from: &Path, dest: &Path) -> Result<(), InstallError> {
    let mut stack = vec![from.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir)?.flatten() {
            let path = entry.path();
            let kind = entry.file_type()?;
            if kind.is_dir() {
                stack.push(path);
            } else if let Some(name) = path.file_name() {
                let target = dest.join(name);
                if std::fs::symlink_metadata(&target).is_ok() {
                    std::fs::remove_file(&target)?;
                }
                #[cfg(unix)]
                if kind.is_symlink() {
                    let link = std::fs::read_link(&path)?;
                    std::os::unix::fs::symlink(link, &target)?;
                    continue;
                }
                std::fs::copy(&path, &target)?;
            }
        }
    }
    Ok(())
}

/// Removes build folders other than `keep` (the active and the previous build).
fn prune_builds(backend_dir: &Path, keep: &[Option<&str>]) {
    let Ok(entries) = std::fs::read_dir(backend_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let is_build = path.is_dir()
            && !name.starts_with('.')
            && ((name.starts_with('b') && name[1..].chars().all(|c| c.is_ascii_digit()))
                || (name.starts_with('v')
                    && name[1..].chars().next().is_some_and(|c| c.is_ascii_digit()))
                || name.chars().next().is_some_and(|c| c.is_ascii_digit())
                || name.starts_with("enif-")
                || name.starts_with("master-"));
        if is_build
            && !keep.contains(&Some(name))
            && let Err(err) = std::fs::remove_dir_all(&path)
        {
            tracing::warn!("Cannot remove old runtime {}: {err}", path.display());
        }
    }
}

/// Switches back to the llama.cpp build that was active before the last install.
pub fn rollback_runtime(
    runtime_dir: &Path,
    backend: BackendPreference,
) -> Result<String, InstallError> {
    rollback_engine_runtime(ModelEngine::LlamaCpp, runtime_dir, backend)
}

/// Switches back to the build of `engine` that was active before the last install.
pub fn rollback_engine_runtime(
    engine: ModelEngine,
    runtime_dir: &Path,
    backend: BackendPreference,
) -> Result<String, InstallError> {
    let root = engine_runtime_root(runtime_dir, engine);
    let backend_dir = {
        let preferred = root.join(backend.short_name());
        if read_meta(&preferred).is_some() {
            preferred
        } else {
            // Companion engines can fall back (e.g. Vulkan -> CPU for ONNX); locate the installed one.
            [
                BackendPreference::Cuda,
                BackendPreference::Metal,
                BackendPreference::Vulkan,
                BackendPreference::Rocm,
                BackendPreference::Cpu,
            ]
            .into_iter()
            .map(|b| root.join(b.short_name()))
            .find(|d| read_meta(d).is_some())
            .unwrap_or(preferred)
        }
    };
    let meta = read_meta(&backend_dir).ok_or_else(|| {
        InstallError::Archive(format!(
            "No managed {} runtime is installed for this backend",
            engine.label()
        ))
    })?;
    let previous = meta
        .previous
        .clone()
        .filter(|p| backend_dir.join(p).is_dir())
        .ok_or_else(|| InstallError::Archive("No previous runtime build to roll back to".into()))?;
    let rolled = RuntimeMeta {
        tag: previous.clone(),
        previous: Some(meta.tag.clone()),
        ..meta
    };
    write_meta(&backend_dir, &rolled)?;
    Ok(previous)
}

fn select_cudart_companion<'a>(assets: &'a [GhAsset], main_name: &str) -> Option<&'a GhAsset> {
    // Match `llama-bXXXX-bin-win-cuda-12.4-x64.zip` -> `cudart-llama-bin-win-cuda-12.4-x64.zip`
    let suffix = main_name.split_once("-bin-")?.1;
    let needle = format!("-bin-{suffix}").to_ascii_lowercase();
    assets.iter().find(|a| {
        let lower = a.name.to_ascii_lowercase();
        lower.starts_with("cudart-") && lower.ends_with(&needle)
    })
}

fn select_release_asset<'a>(
    assets: &'a [GhAsset],
    os: &str,
    arch: &str,
    backend: BackendPreference,
) -> Option<&'a GhAsset> {
    let patterns: Vec<&[&str]> = match (os, arch, backend) {
        ("windows", "x86_64", BackendPreference::Cuda) => vec![
            &["bin-win-cuda-12", "x64", ".zip"],
            &["bin-win-cuda-13", "x64", ".zip"],
            &["bin-win-cuda", "x64", ".zip"],
        ],
        ("windows", "x86_64", BackendPreference::Vulkan) => {
            vec![
                &["bin-win-vulkan-x64", ".zip"],
                &["win-vulkan", "x64", ".zip"],
            ]
        }
        ("windows", "x86_64", BackendPreference::Rocm) => vec![
            &["bin-win-rocm", "x64", ".zip"],
            &["bin-win-hip", "x64", ".zip"],
            &["win-rocm", ".zip"],
        ],
        ("windows", "x86_64", _) => {
            vec![&["bin-win-cpu-x64", ".zip"], &["bin-win-avx2-x64", ".zip"]]
        }
        ("windows", "aarch64", BackendPreference::Vulkan) => {
            vec![&["bin-win-vulkan-arm64", ".zip"]]
        }
        ("windows", "aarch64", BackendPreference::Cuda) => {
            vec![&["bin-win-cuda", "arm64", ".zip"]]
        }
        ("windows", "aarch64", _) => vec![&["bin-win-cpu-arm64", ".zip"]],
        ("linux", "x86_64", BackendPreference::Vulkan) => vec![
            &["bin-ubuntu-vulkan-x64", ".tar.gz"],
            &["bin-ubuntu-vulkan-x64", ".zip"],
        ],
        ("linux", "x86_64", BackendPreference::Rocm) => vec![
            &["bin-ubuntu-rocm", "x64", ".tar.gz"],
            &["bin-ubuntu-rocm", "x64", ".zip"],
        ],
        ("linux", "x86_64", BackendPreference::Cuda) => vec![
            &["bin-ubuntu-cuda-12", "x64", ".tar.gz"],
            &["bin-ubuntu-cuda-13", "x64", ".tar.gz"],
            &["bin-ubuntu-cuda", "x64", ".tar.gz"],
            &["bin-ubuntu-vulkan-x64", ".tar.gz"],
        ],
        ("linux", "x86_64", _) => vec![&["bin-ubuntu-x64", ".tar.gz"], &["bin-ubuntu-x64", ".zip"]],
        ("linux", "aarch64", BackendPreference::Vulkan) => {
            vec![&["bin-ubuntu-vulkan-arm64", ".tar.gz"]]
        }
        ("linux", "aarch64", BackendPreference::Cuda) => {
            vec![&["bin-ubuntu-cuda", "arm64", ".tar.gz"]]
        }
        ("linux", "aarch64", _) => vec![&["bin-ubuntu-arm64", ".tar.gz"]],
        ("macos", "aarch64", _) => vec![
            &["bin-macos-arm64", ".tar.gz"],
            &["bin-macos-arm64", ".zip"],
        ],
        ("macos", "x86_64", _) => vec![&["bin-macos-x64", ".tar.gz"], &["bin-macos-x64", ".zip"]],
        _ => vec![],
    };

    for required in patterns {
        if let Some(found) = assets.iter().find(|a| {
            let lower = a.name.to_ascii_lowercase();
            // Skip cudart-only companion archives when picking the primary binary archive.
            !lower.starts_with("cudart-") && required.iter().all(|needle| lower.contains(needle))
        }) {
            return Some(found);
        }
    }
    None
}

/// Permission bits kept from archive entries (no setuid/setgid/sticky).
#[cfg(unix)]
const PERMISSION_MASK: u32 = 0o777;
/// Resolution passes for links that point at other links.
const LINK_PASSES: usize = 4;

/// A symlink or hard link created after all regular files are extracted.
struct PendingLink {
    /// Where the link goes.
    path: PathBuf,
    /// Target as written in the archive (relative for symlinks).
    raw_target: PathBuf,
    /// Target resolved inside the install directory.
    resolved: PathBuf,
    /// Symlinks become real symlinks on Unix; hard links (and everything on Windows) are copies.
    #[cfg_attr(not(unix), allow(dead_code))]
    symlink: bool,
}

/// `true` if `rel` is a plain relative path (no `..`, root or drive prefix).
fn is_contained(rel: &Path) -> bool {
    rel.components().all(|c| {
        matches!(
            c,
            std::path::Component::Normal(_) | std::path::Component::CurDir
        )
    })
}

/// Lexically normalizes `path`; `None` if it climbs above its root.
fn normalize(path: &Path) -> Option<PathBuf> {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            std::path::Component::ParentDir => {
                if !out.pop() {
                    return None;
                }
            }
            std::path::Component::CurDir => {}
            other => out.push(other),
        }
    }
    Some(out)
}

/// Builds a pending link; `None` (skipped with a warning) if its target leaves `dest_dir`.
fn pending_link(
    dest_dir: &Path,
    out_path: &Path,
    target: &Path,
    symlink: bool,
) -> Option<PendingLink> {
    let resolved = if symlink {
        if target.is_absolute() {
            None
        } else {
            out_path.parent().and_then(|p| normalize(&p.join(target)))
        }
    } else if is_contained(target) {
        Some(dest_dir.join(target))
    } else {
        None
    };
    match resolved.filter(|r| r.starts_with(dest_dir)) {
        Some(resolved) => Some(PendingLink {
            path: out_path.to_path_buf(),
            raw_target: target.to_path_buf(),
            resolved,
            symlink,
        }),
        None => {
            tracing::warn!(
                "Skipping archive link {} -> {} (target outside the install directory)",
                out_path.display(),
                target.display()
            );
            None
        }
    }
}

#[cfg(unix)]
fn set_mode(path: &Path, mode: Option<u32>) {
    use std::os::unix::fs::PermissionsExt;
    if let Some(mode) = mode.map(|m| m & PERMISSION_MASK).filter(|m| *m != 0)
        && let Err(err) = std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
    {
        tracing::warn!("Cannot set permissions on {}: {err}", path.display());
    }
}

#[cfg(not(unix))]
fn set_mode(_path: &Path, _mode: Option<u32>) {}

fn write_entry(
    out_path: &Path,
    reader: &mut impl Read,
    mode: Option<u32>,
) -> Result<(), InstallError> {
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // Replace whatever an older runtime left there (including a symlink).
    if std::fs::symlink_metadata(out_path).is_ok() {
        std::fs::remove_file(out_path)?;
    }
    let mut out = std::fs::File::create(out_path)?;
    std::io::copy(reader, &mut out)?;
    drop(out);
    set_mode(out_path, mode);
    Ok(())
}

/// Creates the links once their targets exist: real symlinks on Unix, copies elsewhere
/// (Windows needs extra privileges for symlinks) and for hard links.
fn create_links(mut pending: Vec<PendingLink>) -> Result<(), InstallError> {
    // Files an older runtime left at link paths must not stand in for link targets.
    for link in &pending {
        if std::fs::symlink_metadata(&link.path).is_ok_and(|m| !m.is_dir()) {
            std::fs::remove_file(&link.path)?;
        }
    }
    for _ in 0..LINK_PASSES {
        if pending.is_empty() {
            break;
        }
        let waiting: std::collections::HashSet<PathBuf> =
            pending.iter().map(|l| l.path.clone()).collect();
        let mut next = Vec::new();
        for link in pending {
            // A target that is itself a link still to be created waits for the next pass.
            if !link.resolved.exists() || waiting.contains(&link.resolved) {
                next.push(link);
                continue;
            }
            if let Some(parent) = link.path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            if std::fs::symlink_metadata(&link.path).is_ok() {
                std::fs::remove_file(&link.path)?;
            }
            #[cfg(unix)]
            if link.symlink {
                std::os::unix::fs::symlink(&link.raw_target, &link.path)?;
                continue;
            }
            if link.resolved.is_dir() {
                tracing::warn!("Skipping link to directory {}", link.path.display());
                continue;
            }
            std::fs::copy(&link.resolved, &link.path)?;
        }
        pending = next;
    }
    for link in pending {
        tracing::warn!(
            "Archive link {} points at missing {}",
            link.path.display(),
            link.raw_target.display()
        );
    }
    Ok(())
}

pub(crate) fn extract_archive(archive_path: &Path, dest_dir: &Path) -> Result<(), InstallError> {
    let name = archive_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let mut links = Vec::new();

    if name.ends_with(".zip") {
        let file = std::fs::File::open(archive_path)?;
        let mut zip =
            zip::ZipArchive::new(file).map_err(|e| InstallError::Archive(e.to_string()))?;
        for i in 0..zip.len() {
            let mut entry = zip
                .by_index(i)
                .map_err(|e| InstallError::Archive(e.to_string()))?;
            let Some(enclosed) = entry.enclosed_name() else {
                continue;
            };
            let out_path = dest_dir.join(enclosed);
            if entry.is_dir() {
                std::fs::create_dir_all(&out_path)?;
            } else if entry.is_symlink() {
                let mut target = String::new();
                entry.read_to_string(&mut target)?;
                links.extend(pending_link(
                    dest_dir,
                    &out_path,
                    Path::new(target.trim()),
                    true,
                ));
            } else {
                let mode = entry.unix_mode();
                write_entry(&out_path, &mut entry, mode)?;
            }
        }
    } else if name.ends_with(".tar.gz") || name.ends_with(".tgz") {
        let file = std::fs::File::open(archive_path)?;
        let gz = flate2::read::GzDecoder::new(file);
        let mut archive = tar::Archive::new(gz);
        for entry in archive.entries()? {
            let mut entry = entry?;
            let rel = entry.path()?.into_owned();
            if !is_contained(&rel) {
                tracing::warn!(
                    "Skipping archive entry outside the install directory: {}",
                    rel.display()
                );
                continue;
            }
            let out_path = dest_dir.join(&rel);
            let kind = entry.header().entry_type();
            if kind.is_dir() {
                std::fs::create_dir_all(&out_path)?;
            } else if kind.is_symlink() || kind.is_hard_link() {
                if let Some(target) = entry.link_name()? {
                    links.extend(pending_link(
                        dest_dir,
                        &out_path,
                        &target,
                        kind.is_symlink(),
                    ));
                }
            } else if kind.is_file() {
                let mode = entry.header().mode().ok();
                write_entry(&out_path, &mut entry, mode)?;
            }
        }
    } else {
        return Err(InstallError::Archive(format!(
            "Unsupported archive format: {name}"
        )));
    }
    create_links(links)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onnx_cli_and_test_binaries_use_themselves() {
        for name in ["enif", "enif.exe", "enif-gui-test"] {
            let exe = Path::new("bin").join(name);
            assert_eq!(resolve_built_in_onnx_path(&exe, None), Some(exe));
        }
    }

    #[test]
    fn onnx_gui_prefers_sibling_then_path_and_never_itself() {
        let root = std::env::temp_dir().join(format!("enif-onnx-{}", uuid_like()));
        let bin = root.join("other bin");
        std::fs::create_dir_all(&bin).unwrap();
        let gui = root.join(format!("Enif-GUI{}", std::env::consts::EXE_SUFFIX));
        let cli = format!("enif{}", std::env::consts::EXE_SUFFIX);
        let sibling = root.join(&cli);
        let fallback = bin.join(&cli);
        let paths = std::env::join_paths([root.join("empty"), bin]).unwrap();
        std::fs::write(&gui, []).unwrap();
        assert_eq!(resolve_built_in_onnx_path(&gui, None), None);
        assert_eq!(resolve_built_in_onnx_path(&gui, Some(&paths)), None);

        std::fs::write(&fallback, []).unwrap();
        assert_eq!(
            resolve_built_in_onnx_path(&gui, Some(&paths)),
            Some(fallback)
        );
        std::fs::write(&sibling, []).unwrap();
        assert_eq!(
            resolve_built_in_onnx_path(&gui, Some(&paths)),
            Some(sibling)
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    /// Archive shaped like the llama.cpp Linux releases: versioned shared libraries behind
    /// symlink chains, plus a hard link and a link that tries to escape.
    fn build_tar_gz(path: &Path) {
        let file = std::fs::File::create(path).unwrap();
        let gz = flate2::write::GzEncoder::new(file, flate2::Compression::fast());
        let mut b = tar::Builder::new(gz);
        let add_file = |b: &mut tar::Builder<_>, name: &str, mode: u32, data: &[u8]| {
            let mut h = tar::Header::new_gnu();
            h.set_size(data.len() as u64);
            h.set_mode(mode);
            h.set_entry_type(tar::EntryType::Regular);
            b.append_data(&mut h, name, data).unwrap();
        };
        add_file(&mut b, "build/bin/llama-server", 0o755, b"#!/bin/sh\n");
        add_file(&mut b, "build/bin/libllama.so.0.0.1", 0o644, b"lib");
        let link = |b: &mut tar::Builder<_>, name: &str, target: &str, kind: tar::EntryType| {
            let mut h = tar::Header::new_gnu();
            h.set_size(0);
            h.set_entry_type(kind);
            b.append_link(&mut h, name, target).unwrap();
        };
        // Chain declared before its target exists in the archive order.
        link(
            &mut b,
            "build/bin/libllama.so",
            "libllama.so.0",
            tar::EntryType::Symlink,
        );
        link(
            &mut b,
            "build/bin/libllama.so.0",
            "libllama.so.0.0.1",
            tar::EntryType::Symlink,
        );
        link(
            &mut b,
            "build/bin/llama-cli",
            "build/bin/llama-server",
            tar::EntryType::Link,
        );
        link(
            &mut b,
            "build/bin/evil",
            "../../../outside",
            tar::EntryType::Symlink,
        );
        b.into_inner().unwrap().finish().unwrap();
    }

    #[test]
    fn versioned_builds_resolve_roll_back_and_prune() {
        let root = std::env::temp_dir().join(format!("enif-runtime-{}", uuid_like()));
        let backend_dir = root.join(BackendPreference::Cuda.short_name());
        for tag in ["b100", "b101", "b099"] {
            let bin = backend_dir.join(tag).join("build").join("bin");
            std::fs::create_dir_all(&bin).unwrap();
            std::fs::write(bin.join(server_binary_name()), tag).unwrap();
        }
        let meta = RuntimeMeta {
            tag: "b101".into(),
            backend: BackendPreference::Cuda,
            asset: "x".into(),
            channel: RuntimeChannel::Official,
            previous: Some("b100".into()),
        };
        write_meta(&backend_dir, &meta).unwrap();

        let found = find_managed_in(&root, BackendPreference::Cuda).unwrap();
        assert_eq!(found.version.as_deref(), Some("b101"));
        assert_eq!(std::fs::read_to_string(&found.path).unwrap(), "b101");

        assert_eq!(
            rollback_runtime(&root, BackendPreference::Cuda).unwrap(),
            "b100"
        );
        let found = find_managed_in(&root, BackendPreference::Cuda).unwrap();
        assert_eq!(std::fs::read_to_string(&found.path).unwrap(), "b100");
        assert_eq!(
            read_meta(&backend_dir).unwrap().previous.as_deref(),
            Some("b101")
        );

        prune_builds(&backend_dir, &[Some("b100"), Some("b101")]);
        assert!(!backend_dir.join("b099").exists());
        assert!(backend_dir.join("b101").exists());
        assert!(!valid_tag("../evil") && valid_tag("b13171"));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn extracts_symlink_chains_hard_links_and_modes() {
        let dir = std::env::temp_dir().join(format!("enif-extract-{}", uuid_like()));
        std::fs::create_dir_all(&dir).unwrap();
        let archive = dir.join("llama-test-bin-ubuntu-x64.tar.gz");
        build_tar_gz(&archive);
        let dest = dir.join("out");
        // A stale file from an older runtime must not block the link.
        std::fs::create_dir_all(dest.join("build/bin")).unwrap();
        std::fs::write(dest.join("build/bin/libllama.so.0"), b"old").unwrap();

        extract_archive(&archive, &dest).unwrap();

        let bin = dest.join("build/bin");
        assert_eq!(std::fs::read(bin.join("libllama.so")).unwrap(), b"lib");
        assert_eq!(std::fs::read(bin.join("libllama.so.0")).unwrap(), b"lib");
        assert_eq!(
            std::fs::read(bin.join("llama-cli")).unwrap(),
            b"#!/bin/sh\n"
        );
        assert!(!bin.join("evil").exists(), "escaping link is skipped");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert!(
                std::fs::symlink_metadata(bin.join("libllama.so"))
                    .unwrap()
                    .file_type()
                    .is_symlink()
            );
            let mode = std::fs::metadata(bin.join("llama-server"))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o755);
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    fn uuid_like() -> String {
        format!(
            "{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        )
    }

    fn sample_assets() -> Vec<GhAsset> {
        [
            "cudart-llama-bin-win-cuda-12.4-x64.zip",
            "llama-b13068-bin-macos-arm64.tar.gz",
            "llama-b13068-bin-ubuntu-cuda-12.8-x64.tar.gz",
            "llama-b13068-bin-ubuntu-rocm-10.0-x64.tar.gz",
            "llama-b13068-bin-ubuntu-vulkan-x64.tar.gz",
            "llama-b13068-bin-ubuntu-x64.tar.gz",
            "llama-b13068-bin-win-cpu-x64.zip",
            "llama-b13068-bin-win-cuda-12.4-x64.zip",
            "llama-b13068-bin-win-rocm-10.0-x64.zip",
            "llama-b13068-bin-win-vulkan-x64.zip",
        ]
        .into_iter()
        .map(|name| GhAsset {
            name: name.to_string(),
            browser_download_url: format!("https://example.invalid/{name}"),
            size: 1000,
        })
        .collect()
    }

    #[test]
    fn selects_exact_2026_llama_cpp_release_assets() {
        let assets = sample_assets();
        assert_eq!(
            select_release_asset(&assets, "windows", "x86_64", BackendPreference::Vulkan)
                .map(|a| a.name.as_str()),
            Some("llama-b13068-bin-win-vulkan-x64.zip")
        );
        assert_eq!(
            select_release_asset(&assets, "windows", "x86_64", BackendPreference::Rocm)
                .map(|a| a.name.as_str()),
            Some("llama-b13068-bin-win-rocm-10.0-x64.zip")
        );
        let cuda = select_release_asset(&assets, "windows", "x86_64", BackendPreference::Cuda)
            .expect("win cuda");
        assert_eq!(cuda.name, "llama-b13068-bin-win-cuda-12.4-x64.zip");
        assert_eq!(
            select_cudart_companion(&assets, &cuda.name).map(|a| a.name.as_str()),
            Some("cudart-llama-bin-win-cuda-12.4-x64.zip")
        );
        assert_eq!(
            select_release_asset(&assets, "macos", "aarch64", BackendPreference::Metal)
                .map(|a| a.name.as_str()),
            Some("llama-b13068-bin-macos-arm64.tar.gz")
        );
        assert_eq!(
            select_release_asset(&assets, "linux", "x86_64", BackendPreference::Rocm)
                .map(|a| a.name.as_str()),
            Some("llama-b13068-bin-ubuntu-rocm-10.0-x64.tar.gz")
        );
    }

    #[test]
    fn selects_whisper_and_sd_release_assets() {
        let mk = |names: &[&str]| -> Vec<GhAsset> {
            names
                .iter()
                .map(|name| GhAsset {
                    name: (*name).to_string(),
                    browser_download_url: format!("https://example.invalid/{name}"),
                    size: 1000,
                })
                .collect()
        };

        let whisper_assets = mk(&[
            "whisper-bin-ubuntu-arm64.tar.gz",
            "whisper-bin-ubuntu-x64.tar.gz",
            "whisper-bin-win-cpu-arm64.zip",
            "whisper-bin-win-cuda-11.8.0-x64.zip",
            "whisper-bin-win-cuda-12.4.0-x64.zip",
            "whisper-bin-win-cuda-13.5-arm64.zip",
            "whisper-blas-bin-x64.zip",
            "whisper-bin-x64.zip",
        ]);
        assert_eq!(
            select_whisper_asset(
                &whisper_assets,
                "windows",
                "x86_64",
                BackendPreference::Cuda
            )
            .map(|(a, b)| (a.name.as_str(), b)),
            Some((
                "whisper-bin-win-cuda-12.4.0-x64.zip",
                BackendPreference::Cuda
            ))
        );
        assert_eq!(
            select_whisper_asset(
                &whisper_assets,
                "windows",
                "aarch64",
                BackendPreference::Cuda
            )
            .map(|(a, b)| (a.name.as_str(), b)),
            Some((
                "whisper-bin-win-cuda-13.5-arm64.zip",
                BackendPreference::Cuda
            ))
        );
        assert_eq!(
            select_whisper_asset(
                &whisper_assets,
                "windows",
                "aarch64",
                BackendPreference::Cpu
            )
            .map(|(a, b)| (a.name.as_str(), b)),
            Some(("whisper-bin-win-cpu-arm64.zip", BackendPreference::Cpu))
        );
        assert_eq!(
            select_whisper_asset(&whisper_assets, "linux", "x86_64", BackendPreference::Cuda)
                .map(|(a, b)| (a.name.as_str(), b)),
            Some(("whisper-bin-ubuntu-x64.tar.gz", BackendPreference::Cpu))
        );
        // If upstream adds Linux CUDA whisper builds, prefer them over CPU.
        let whisper_linux_cuda = mk(&[
            "cudart-whisper-bin-ubuntu-cuda-12.8-x64.tar.gz",
            "whisper-bin-ubuntu-cuda-12.8-x64.tar.gz",
            "whisper-bin-ubuntu-x64.tar.gz",
        ]);
        assert_eq!(
            select_whisper_asset(
                &whisper_linux_cuda,
                "linux",
                "x86_64",
                BackendPreference::Cuda
            )
            .map(|(a, b)| (a.name.as_str(), b)),
            Some((
                "whisper-bin-ubuntu-cuda-12.8-x64.tar.gz",
                BackendPreference::Cuda
            ))
        );
        assert_eq!(
            select_companion_cudart(
                &whisper_linux_cuda,
                ModelEngine::WhisperCpp,
                "whisper-bin-ubuntu-cuda-12.8-x64.tar.gz",
                "linux",
                "x86_64",
            )
            .map(|a| a.name.as_str()),
            Some("cudart-whisper-bin-ubuntu-cuda-12.8-x64.tar.gz")
        );
        // Prefer CUDA 13 over 11 when CUDA 12 is absent.
        let whisper_cu11_cu13 = mk(&[
            "whisper-bin-win-cuda-11.8.0-x64.zip",
            "whisper-bin-win-cuda-13.5-x64.zip",
        ]);
        assert_eq!(
            select_whisper_asset(
                &whisper_cu11_cu13,
                "windows",
                "x86_64",
                BackendPreference::Cuda
            )
            .map(|(a, b)| (a.name.as_str(), b)),
            Some(("whisper-bin-win-cuda-13.5-x64.zip", BackendPreference::Cuda))
        );

        let sd_assets = mk(&[
            "cudart-sd-bin-linux-cu12-x64.tar.gz",
            "cudart-sd-bin-win-cu13-x64.zip",
            "cudart-sd-bin-win-cu12-x64.zip",
            "sd-master-999f489-bin-Darwin-macOS-26.7.3-arm64.zip",
            "sd-master-999f489-bin-Linux-Ubuntu-24.04-x86_64-rocm-10.1.0.zip",
            "sd-master-999f489-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
            "sd-master-999f489-bin-Linux-Ubuntu-24.04-x86_64.zip",
            "sd-master-999f489-bin-win-cpu-x64.zip",
            "sd-master-999f489-bin-win-cuda12-x64.zip",
            "sd-master-999f489-bin-win-vulkan-x64.zip",
        ]);
        assert_eq!(
            select_sd_asset(&sd_assets, "windows", "x86_64", BackendPreference::Cuda)
                .map(|(a, b)| (a.name.as_str(), b)),
            Some((
                "sd-master-999f489-bin-win-cuda12-x64.zip",
                BackendPreference::Cuda
            ))
        );
        // Companion cudart matches OS, arch, and CUDA major version (not just the first cudart-sd-*).
        assert_eq!(
            select_companion_cudart(
                &sd_assets,
                ModelEngine::StableDiffusionCpp,
                "sd-master-999f489-bin-win-cuda12-x64.zip",
                "windows",
                "x86_64",
            )
            .map(|a| a.name.as_str()),
            Some("cudart-sd-bin-win-cu12-x64.zip")
        );
        // Never download a conflicting CUDA major version cudart (e.g. cu13 for a cuda12 binary).
        let mismatched_cudart = mk(&["cudart-sd-bin-win-cu13-x64.zip"]);
        assert!(
            select_companion_cudart(
                &mismatched_cudart,
                ModelEngine::StableDiffusionCpp,
                "sd-master-999f489-bin-win-cuda12-x64.zip",
                "windows",
                "x86_64",
            )
            .is_none()
        );
        // Darwin archives must never match Windows even if they contain a GPU tag.
        let darwin_vulkan = mk(&["sd-master-999f489-bin-Darwin-macOS-26.7.3-arm64-vulkan.zip"]);
        assert!(
            select_sd_asset(
                &darwin_vulkan,
                "windows",
                "aarch64",
                BackendPreference::Vulkan
            )
            .is_none()
        );
        assert_eq!(
            select_sd_asset(&sd_assets, "linux", "x86_64", BackendPreference::Cuda)
                .map(|(a, b)| (a.name.as_str(), b)),
            Some((
                "sd-master-999f489-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
                BackendPreference::Vulkan
            ))
        );
        // If upstream adds a Linux CUDA SD build, prefer it over Vulkan.
        let sd_linux_cuda = mk(&[
            "sd-master-999f489-bin-Linux-Ubuntu-24.04-x86_64-cuda12.zip",
            "sd-master-999f489-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
            "sd-master-999f489-bin-Linux-Ubuntu-24.04-x86_64.zip",
        ]);
        assert_eq!(
            select_sd_asset(&sd_linux_cuda, "linux", "x86_64", BackendPreference::Cuda)
                .map(|(a, b)| (a.name.as_str(), b)),
            Some((
                "sd-master-999f489-bin-Linux-Ubuntu-24.04-x86_64-cuda12.zip",
                BackendPreference::Cuda
            ))
        );
        assert_eq!(
            select_sd_asset(&sd_assets, "linux", "x86_64", BackendPreference::Vulkan)
                .map(|(a, b)| (a.name.as_str(), b)),
            Some((
                "sd-master-999f489-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
                BackendPreference::Vulkan
            ))
        );
        assert_eq!(
            select_sd_asset(&sd_assets, "macos", "aarch64", BackendPreference::Metal)
                .map(|(a, b)| (a.name.as_str(), b)),
            Some((
                "sd-master-999f489-bin-Darwin-macOS-26.7.3-arm64.zip",
                BackendPreference::Metal
            ))
        );
    }

    #[test]
    fn companion_binary_verification_rejects_loader_errors() {
        assert!(
            classify_companion_help_output(true, "exit status: 0", "usage: sd-server", "").is_ok()
        );
        assert!(
            classify_companion_help_output(
                false,
                "exit status: 1",
                "",
                "usage: whisper-server [options]\n  --port PORT"
            )
            .is_ok()
        );
        let missing_so = classify_companion_help_output(
            false,
            "exit status: 127",
            "",
            "./sd-server: error while loading shared libraries: libcudart.so.12: cannot open shared object file: No such file or directory",
        )
        .unwrap_err();
        assert!(missing_so.contains("shared library"), "{missing_so}");
        let old_glibc = classify_companion_help_output(
            false,
            "exit status: 1",
            "",
            "./whisper-server: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.38' not found",
        )
        .unwrap_err();
        assert!(old_glibc.contains("glibc"), "{old_glibc}");
        let missing_dll =
            classify_companion_help_output(false, "exit code: 0xc0000135", "", "").unwrap_err();
        assert!(missing_dll.contains("0xc0000135"), "{missing_dll}");
    }

    #[test]
    fn selects_onnx_release_assets() {
        let mk = |names: &[&str]| -> Vec<GhAsset> {
            names
                .iter()
                .map(|name| GhAsset {
                    name: (*name).to_string(),
                    browser_download_url: format!("https://example.invalid/{name}"),
                    size: 1000,
                })
                .collect()
        };
        let ort_assets = mk(&[
            "onnxruntime-linux-aarch64-1.32.0.tgz",
            "onnxruntime-linux-x64-1.32.0.tgz",
            "onnxruntime-linux-x64-gpu_cuda12-1.32.0.tgz",
            "onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz",
            "onnxruntime-osx-arm64-1.32.0.tgz",
            "onnxruntime-win-arm64-1.32.0.zip",
            "onnxruntime-win-arm64x-1.32.0.zip",
            "onnxruntime-win-x64-1.32.0.zip",
            "onnxruntime-win-x64-gpu_cuda12-1.32.0.zip",
            "onnxruntime-win-x64-gpu_cuda13-1.32.0.zip",
        ]);
        assert_eq!(
            select_onnx_asset(&ort_assets, "windows", "x86_64", BackendPreference::Cuda)
                .map(|(a, b)| (a.name.as_str(), b)),
            Some((
                "onnxruntime-win-x64-gpu_cuda12-1.32.0.zip",
                BackendPreference::Cuda
            ))
        );
        assert_eq!(
            select_onnx_asset(&ort_assets, "windows", "x86_64", BackendPreference::Cpu)
                .map(|(a, b)| (a.name.as_str(), b)),
            Some(("onnxruntime-win-x64-1.32.0.zip", BackendPreference::Cpu))
        );
        assert_eq!(
            select_onnx_asset(&ort_assets, "windows", "x86_64", BackendPreference::Vulkan)
                .map(|(a, b)| (a.name.as_str(), b)),
            Some(("onnxruntime-win-x64-1.32.0.zip", BackendPreference::Cpu))
        );
        assert_eq!(
            select_onnx_asset(&ort_assets, "windows", "aarch64", BackendPreference::Cpu)
                .map(|(a, b)| (a.name.as_str(), b)),
            Some(("onnxruntime-win-arm64-1.32.0.zip", BackendPreference::Cpu))
        );
        assert_eq!(
            select_onnx_asset(&ort_assets, "linux", "x86_64", BackendPreference::Cuda)
                .map(|(a, b)| (a.name.as_str(), b)),
            Some((
                "onnxruntime-linux-x64-gpu_cuda12-1.32.0.tgz",
                BackendPreference::Cuda
            ))
        );
        assert_eq!(
            select_onnx_asset(&ort_assets, "linux", "x86_64", BackendPreference::Cpu)
                .map(|(a, b)| (a.name.as_str(), b)),
            Some(("onnxruntime-linux-x64-1.32.0.tgz", BackendPreference::Cpu))
        );
        assert_eq!(
            select_onnx_asset(&ort_assets, "linux", "aarch64", BackendPreference::Cpu)
                .map(|(a, b)| (a.name.as_str(), b)),
            Some((
                "onnxruntime-linux-aarch64-1.32.0.tgz",
                BackendPreference::Cpu
            ))
        );
        assert_eq!(
            select_onnx_asset(&ort_assets, "macos", "aarch64", BackendPreference::Metal)
                .map(|(a, b)| (a.name.as_str(), b)),
            Some(("onnxruntime-osx-arm64-1.32.0.tgz", BackendPreference::Metal))
        );
        // Falls back to cuda13 when cuda12 is absent.
        let cuda13_only = mk(&[
            "onnxruntime-linux-x64-1.32.0.tgz",
            "onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz",
        ]);
        assert_eq!(
            select_onnx_asset(&cuda13_only, "linux", "x86_64", BackendPreference::Cuda)
                .map(|(a, b)| (a.name.as_str(), b)),
            Some((
                "onnxruntime-linux-x64-gpu_cuda13-1.32.0.tgz",
                BackendPreference::Cuda
            ))
        );
    }

    #[test]
    fn discovers_and_rolls_back_managed_onnx_runtime() {
        let root = std::env::temp_dir().join(format!("enif-onnx-mgr-{}", uuid_like()));
        let cli = root.join(ModelEngine::Onnx.binary_name());
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(&cli, b"cli").unwrap();
        let hw = HardwareSnapshot {
            os: std::env::consts::OS.into(),
            arch: std::env::consts::ARCH.into(),
            cpu_brand: "Test CPU".into(),
            cpu_physical_cores: 4,
            cpu_logical_cores: 8,
            cpu_usage_percent: 0.0,
            cpu_details: Default::default(),
            ram_total_bytes: 16 * 1024 * 1024 * 1024,
            ram_used_bytes: 0,
            ram_available_bytes: 16 * 1024 * 1024 * 1024,
            gpus: Vec::new(),
            recommended_backend: BackendPreference::Cpu,
        };
        let mut cfg = AppConfig {
            runtime_dir: root.join("runtime"),
            ..AppConfig::default()
        };

        // Nothing installed yet.
        assert!(discover_onnx_runtime_with(cli.clone(), &cfg, &hw, None).is_none());

        // ORT_DYLIB_PATH fallback.
        let env_lib = root.join("env").join(onnx_library_name());
        std::fs::create_dir_all(env_lib.parent().unwrap()).unwrap();
        std::fs::write(&env_lib, b"env").unwrap();
        let found =
            discover_onnx_runtime_with(cli.clone(), &cfg, &hw, Some(env_lib.as_os_str())).unwrap();
        assert_eq!(found.source, RuntimeSource::SystemPath);
        assert_eq!(found.library_path.as_deref(), Some(env_lib.as_path()));

        // Managed builds (v1.31.0 and v1.32.0) beat ORT_DYLIB_PATH and support rollback.
        let backend_dir = cfg.runtime_dir.join("onnx").join("cpu");
        for tag in ["v1.31.0", "v1.32.0"] {
            let lib_dir = backend_dir.join(tag).join("onnxruntime").join("lib");
            std::fs::create_dir_all(&lib_dir).unwrap();
            std::fs::write(lib_dir.join(onnx_library_name()), tag).unwrap();
        }
        write_meta(
            &backend_dir,
            &RuntimeMeta {
                tag: "v1.32.0".into(),
                backend: BackendPreference::Cpu,
                asset: "ort.zip".into(),
                channel: RuntimeChannel::Official,
                previous: Some("v1.31.0".into()),
            },
        )
        .unwrap();

        let found =
            discover_onnx_runtime_with(cli.clone(), &cfg, &hw, Some(env_lib.as_os_str())).unwrap();
        assert_eq!(found.source, RuntimeSource::Managed);
        assert_eq!(found.version.as_deref(), Some("v1.32.0"));
        assert_eq!(
            std::fs::read_to_string(found.library_path.unwrap()).unwrap(),
            "v1.32.0"
        );

        assert_eq!(
            rollback_engine_runtime(ModelEngine::Onnx, &cfg.runtime_dir, BackendPreference::Cpu)
                .unwrap(),
            "v1.31.0"
        );
        let found = discover_onnx_runtime_with(cli.clone(), &cfg, &hw, None).unwrap();
        assert_eq!(found.version.as_deref(), Some("v1.31.0"));
        assert_eq!(
            std::fs::read_to_string(found.library_path.unwrap()).unwrap(),
            "v1.31.0"
        );

        // Custom path overrides managed.
        let custom_lib = root.join("custom").join(onnx_library_name());
        std::fs::create_dir_all(custom_lib.parent().unwrap()).unwrap();
        std::fs::write(&custom_lib, b"custom").unwrap();
        cfg.custom_onnx_runtime_path = Some(custom_lib.clone());
        let found = discover_onnx_runtime_with(cli, &cfg, &hw, None).unwrap();
        assert_eq!(found.source, RuntimeSource::Custom);
        assert_eq!(found.library_path.as_deref(), Some(custom_lib.as_path()));

        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn silero_vad_path_and_discovery() {
        let root = std::env::temp_dir().join(format!("enif-silero-vad-{}", uuid_like()));
        let expected = root.join("onnx").join(SILERO_VAD_FILE);
        assert_eq!(silero_vad_path(&root), expected);
        assert_eq!(discover_silero_vad(&root), None);

        std::fs::create_dir_all(expected.parent().unwrap()).unwrap();
        // Empty file is ignored.
        std::fs::write(&expected, b"").unwrap();
        assert_eq!(discover_silero_vad(&root), None);

        // Non-empty file is discovered.
        std::fs::write(&expected, b"onnx").unwrap();
        assert_eq!(discover_silero_vad(&root), Some(expected));

        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn onnx_preferred_backend_keeps_vulkan_on_windows() {
        assert_eq!(
            onnx_preferred_backend(BackendPreference::Cuda),
            BackendPreference::Cuda
        );
        assert_eq!(
            onnx_preferred_backend(BackendPreference::Metal),
            BackendPreference::Metal
        );
        let expected_vulkan = if cfg!(target_os = "windows") {
            BackendPreference::Vulkan
        } else {
            BackendPreference::Cpu
        };
        assert_eq!(
            onnx_preferred_backend(BackendPreference::Vulkan),
            expected_vulkan
        );
    }

    #[test]
    fn nuget_version_parsing_and_directml_selection() {
        let json = r#"{"versions":["1.9.0","1.19.2","1.20.0","1.21.0-rc.1","1.18.1"]}"#;
        assert_eq!(parse_latest_stable_nuget_version(json).unwrap(), "1.20.0");
        assert!(parse_latest_stable_nuget_version(r#"{"versions":["1.21.0-rc.1"]}"#).is_err());
        assert!(parse_latest_stable_nuget_version("not json").is_err());

        assert_eq!(normalize_nuget_version("v1.20.0").unwrap(), "1.20.0");
        assert_eq!(normalize_nuget_version("1.20.1").unwrap(), "1.20.1");
        assert!(normalize_nuget_version("1.20.0/../bad").is_err());
        assert!(normalize_nuget_version("latest").is_err());

        assert_eq!(
            directml_native_dir("x86_64").unwrap(),
            "runtimes/win-x64/native/"
        );
        assert_eq!(
            directml_native_dir("aarch64").unwrap(),
            "runtimes/win-arm64/native/"
        );
        assert!(directml_native_dir("riscv64").is_err());

        assert_eq!(
            directml_nupkg_url("1.20.0"),
            "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.20.0/microsoft.ml.onnxruntime.directml.1.20.0.nupkg"
        );
    }

    #[test]
    fn safe_directml_nupkg_extraction_and_traversal_rejection() {
        use std::io::Write;
        let root = std::env::temp_dir().join(format!("enif-dml-nupkg-{}", uuid_like()));
        std::fs::create_dir_all(&root).unwrap();

        let good_zip = root.join("good.nupkg");
        {
            let file = std::fs::File::create(&good_zip).unwrap();
            let mut writer = zip::ZipWriter::new(file);
            let opts = zip::write::SimpleFileOptions::default();
            writer.start_file("[Content_Types].xml", opts).unwrap();
            writer.write_all(b"<Types/>").unwrap();
            writer
                .start_file("runtimes/win-x64/native/onnxruntime.dll", opts)
                .unwrap();
            writer.write_all(b"ort-dll").unwrap();
            writer
                .start_file("runtimes/win-x64/native/DirectML.dll", opts)
                .unwrap();
            writer.write_all(b"dml-dll").unwrap();
            writer
                .start_file("runtimes/win-arm64/native/onnxruntime.dll", opts)
                .unwrap();
            writer.write_all(b"arm64-ort").unwrap();
            writer.finish().unwrap();
        }
        let dest = root.join("out");
        std::fs::create_dir_all(&dest).unwrap();
        let extracted = extract_directml_nupkg(&good_zip, "x86_64", &dest).unwrap();
        assert_eq!(extracted.len(), 2);
        assert_eq!(
            std::fs::read_to_string(dest.join("onnxruntime.dll")).unwrap(),
            "ort-dll"
        );
        assert_eq!(
            std::fs::read_to_string(dest.join("DirectML.dll")).unwrap(),
            "dml-dll"
        );

        let bad_zip = root.join("bad.nupkg");
        {
            let file = std::fs::File::create(&bad_zip).unwrap();
            let mut writer = zip::ZipWriter::new(file);
            let opts = zip::write::SimpleFileOptions::default();
            writer
                .start_file("runtimes/win-x64/native/../../evil.dll", opts)
                .unwrap();
            writer.write_all(b"bad").unwrap();
            writer.finish().unwrap();
        }
        let err = extract_directml_nupkg(&bad_zip, "x86_64", &dest).unwrap_err();
        assert!(matches!(err, InstallError::Archive(_)));
        assert!(!root.join("evil.dll").exists());

        let _ = std::fs::remove_dir_all(root);
    }
}
