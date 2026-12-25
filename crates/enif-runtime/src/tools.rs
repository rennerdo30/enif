use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use enif_core::AppConfig;
use enif_hw::HardwareSnapshot;
use serde::{Deserialize, Serialize};
use tokio::process::Command;

use crate::installer::{
    GhRelease, InstallError, discover_runtime, download, extract_archive, find_binary_recursive,
    find_on_path,
};

const TOOL_META_FILE: &str = "enif-tool-meta.json";
const CONVERT_SCRIPT_NAME: &str = "convert_hf_to_gguf.py";
const MLX_UNSUPPORTED_REASON: &str = "MLX conversion requires Apple Silicon macOS";
const USER_AGENT: &str = "enif/0.1.0";
const UV_RELEASES_LATEST_URL: &str = "https://api.github.com/repos/astral-sh/uv/releases/latest";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LlamaToolBinaries {
    pub quantize: Option<PathBuf>,
    pub imatrix: Option<PathBuf>,
    pub llama_tag: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConverterToolKind {
    GgufConverter,
    MlxConverter,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConverterToolStatus {
    pub kind: ConverterToolKind,
    pub supported: bool,
    pub unsupported_reason: Option<String>,
    pub installed: bool,
    pub version: Option<String>,
    pub python_path: Option<PathBuf>,
    pub script_path: Option<PathBuf>,
    pub uv_path: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConverterToolsStatus {
    pub llama_quantize: Option<PathBuf>,
    pub llama_imatrix: Option<PathBuf>,
    pub gguf_converter: ConverterToolStatus,
    pub mlx_converter: ConverterToolStatus,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConverterInstallStatus {
    pub active: bool,
    pub kind: Option<ConverterToolKind>,
    pub downloaded: u64,
    pub total: u64,
    pub message: String,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ToolMeta {
    version: String,
}

fn read_tool_meta(tool_dir: &Path) -> Option<ToolMeta> {
    std::fs::read_to_string(tool_dir.join(TOOL_META_FILE))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
}

fn write_tool_meta(tool_dir: &Path, meta: &ToolMeta) -> std::io::Result<()> {
    let json = serde_json::to_string_pretty(meta).map_err(std::io::Error::other)?;
    std::fs::write(tool_dir.join(TOOL_META_FILE), json)
}

fn quantize_binary_name() -> &'static str {
    if cfg!(windows) {
        "llama-quantize.exe"
    } else {
        "llama-quantize"
    }
}

fn imatrix_binary_name() -> &'static str {
    if cfg!(windows) {
        "llama-imatrix.exe"
    } else {
        "llama-imatrix"
    }
}

fn uv_binary_name() -> &'static str {
    if cfg!(windows) { "uv.exe" } else { "uv" }
}

/// Returns `true` when running on Apple Silicon macOS (where MLX conversion is supported).
pub fn is_mlx_supported() -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
}

/// Returns the Python executable path inside a virtual environment directory (`.venv`).
pub fn venv_python_path(venv_dir: &Path) -> PathBuf {
    if cfg!(windows) {
        venv_dir.join("Scripts").join("python.exe")
    } else {
        venv_dir.join("bin").join("python")
    }
}

/// Maps `(os, arch)` to the exact `astral-sh/uv` release archive filename.
pub fn select_uv_asset_name(os: &str, arch: &str) -> Option<&'static str> {
    match (os, arch) {
        ("windows", "x86_64") => Some("uv-x86_64-pc-windows-msvc.zip"),
        ("windows", "aarch64") => Some("uv-aarch64-pc-windows-msvc.zip"),
        ("macos", "aarch64") => Some("uv-aarch64-apple-darwin.tar.gz"),
        ("macos", "x86_64") => Some("uv-x86_64-apple-darwin.tar.gz"),
        ("linux", "x86_64") => Some("uv-x86_64-unknown-linux-gnu.tar.gz"),
        ("linux", "aarch64") => Some("uv-aarch64-unknown-linux-gnu.tar.gz"),
        _ => None,
    }
}

/// Returns free disk space in bytes available to the current user at `path`
/// (walking up to the nearest existing directory ancestor if `path` does not yet exist).
pub fn free_disk_bytes(path: &Path) -> Option<u64> {
    let existing = path.ancestors().find(|p| {
        if p.as_os_str().is_empty() {
            false
        } else {
            p.exists()
        }
    });
    let fallback_cwd;
    let target = match existing {
        Some(p) => p,
        None => {
            fallback_cwd = std::env::current_dir().ok()?;
            &fallback_cwd
        }
    };
    free_disk_bytes_impl(target)
}

#[cfg(windows)]
fn free_disk_bytes_impl(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

    let dir = if path.is_file() { path.parent()? } else { path };
    let mut wide: Vec<u16> = dir.as_os_str().encode_wide().collect();
    wide.push(0);
    let mut free_available = 0u64;
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free_available,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(free_available)
}

#[cfg(unix)]
fn free_disk_bytes_impl(path: &Path) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) };
    if rc != 0 {
        return None;
    }
    #[allow(clippy::unnecessary_cast)]
    let avail = stat.f_bavail as u64;
    #[allow(clippy::unnecessary_cast)]
    let frsize = stat.f_frsize as u64;
    Some(avail.saturating_mul(frsize))
}

#[cfg(not(any(windows, unix)))]
fn free_disk_bytes_impl(_path: &Path) -> Option<u64> {
    None
}

fn find_sibling_tool(runtime_exe: Option<&Path>, bin_name: &str) -> Option<PathBuf> {
    if let Some(exe) = runtime_exe
        && let Some(parent) = exe.parent()
    {
        if let Some(found) = find_binary_recursive(parent, bin_name, 2) {
            return Some(found);
        }
        if let Some(grandparent) = parent.parent()
            && let Some(found) = find_binary_recursive(grandparent, bin_name, 2)
        {
            return Some(found);
        }
    }
    find_on_path(bin_name, std::env::var_os("PATH").as_deref())
}

/// Discovers `llama-quantize` and `llama-imatrix` alongside the configured `llama-server`
/// (searching its parent and grandparent directories up to depth 2), falling back to `PATH`.
pub fn discover_llama_tools(config: &AppConfig, hw: &HardwareSnapshot) -> LlamaToolBinaries {
    let runtime = discover_runtime(config, hw);
    let exe_path = runtime.as_ref().map(|r| r.path.as_path());
    let quantize = find_sibling_tool(exe_path, quantize_binary_name());
    let imatrix = find_sibling_tool(exe_path, imatrix_binary_name());
    let llama_tag = runtime.and_then(|r| r.version);
    LlamaToolBinaries {
        quantize,
        imatrix,
        llama_tag,
    }
}

fn find_uv(runtime_dir: &Path) -> Option<PathBuf> {
    let uv_dir = runtime_dir.join("tools").join("uv");
    if uv_dir.is_dir()
        && let Some(found) = find_binary_recursive(&uv_dir, uv_binary_name(), 3)
    {
        return Some(found);
    }
    find_on_path(uv_binary_name(), std::env::var_os("PATH").as_deref())
}

fn gguf_converter_status(runtime_dir: &Path, uv_path: Option<PathBuf>) -> ConverterToolStatus {
    let tool_dir = runtime_dir.join("tools").join("gguf-convert");
    let python = venv_python_path(&tool_dir.join(".venv"));
    let script = tool_dir.join(CONVERT_SCRIPT_NAME);
    let meta = read_tool_meta(&tool_dir);
    let python_exists = python.is_file();
    let script_exists = script.is_file();
    ConverterToolStatus {
        kind: ConverterToolKind::GgufConverter,
        supported: true,
        unsupported_reason: None,
        installed: python_exists && script_exists,
        version: meta.map(|m| m.version),
        python_path: python_exists.then_some(python),
        script_path: script_exists.then_some(script),
        uv_path,
    }
}

const MLX_SERVER_LAUNCHER_NAME: &str = "enif_mlx_server.py";
const MLX_SERVER_LAUNCHER_SCRIPT: &str = r#"import os
import sys
import mlx.core as mx

cache_limit = os.environ.get("ENIF_MLX_CACHE_LIMIT_BYTES")
if cache_limit:
    val = int(cache_limit)
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(val)
    elif hasattr(mx, "metal") and hasattr(mx.metal, "set_cache_limit"):
        mx.metal.set_cache_limit(val)

memory_limit = os.environ.get("ENIF_MLX_MEMORY_LIMIT_BYTES")
if memory_limit:
    val = int(memory_limit)
    if hasattr(mx, "set_memory_limit"):
        mx.set_memory_limit(val)


def install_kv_quantization_check():
    """Makes --kv-bits safe: every loaded model is tried once with a quantized cache.

    By default mlx-lm starts to quantize at token 5000, and models that cannot work with a
    quantized cache fail every request from there on. With this check, models that pass are
    quantized from the first token, and all others run without quantization.
    """
    from mlx_lm import server
    from mlx_lm.generate import maybe_quantize_kv_cache
    from mlx_lm.models.cache import RotatingKVCache, make_prompt_cache

    quantize_rotating = RotatingKVCache.to_quantized

    def quantize_or_keep(self, *args, **kwargs):
        # Not implemented for sliding-window caches, but their window limits the size already.
        try:
            return quantize_rotating(self, *args, **kwargs)
        except NotImplementedError:
            return self

    def try_quantized(model, args):
        cache = make_prompt_cache(model)
        prompt = mx.array([[0, 0]])
        mx.eval(model(prompt, cache=cache))
        maybe_quantize_kv_cache(cache, 0, args.kv_group_size, args.kv_bits)
        if not any(hasattr(c, "bits") for c in cache):
            raise ValueError("none of its caches can be quantized")
        mx.eval(model(prompt, cache=cache))
        mx.eval(model(prompt[:, :1], cache=cache))

    load_model = server.ModelProvider._load

    def load_and_check(self, *args, **kwargs):
        load_model(self, *args, **kwargs)
        options = self.cli_args
        if options.kv_bits is None or self.is_distributed:
            return
        try:
            for model in (self.model, self.draft_model):
                if model is not None:
                    try_quantized(model, options)
        except Exception as exc:
            # MLX errors can span many lines; keep the start of the reason on one.
            reason = " ".join(str(exc).split())[:200]
            sys.stderr.write(
                f"KV cache quantization is not supported by this model, running without it: {reason}\n"
            )
            sys.stderr.flush()
            options.kv_bits = None
            return
        if not any(a.split("=")[0] == "--quantized-kv-start" for a in sys.argv):
            options.quantized_kv_start = 0

    RotatingKVCache.to_quantized = quantize_or_keep
    server.ModelProvider._load = load_and_check


if os.environ.get("ENIF_MLX_VLM") == "1":
    try:
        from mlx_vlm.server import main
    except ImportError as exc:
        sys.stderr.write(
            f"Error: mlx-vlm is required to serve MLX vision-language models ({exc}). "
            "Install it with: uv pip install mlx-vlm (or reinstall the MLX runtime in Enif).\n"
        )
        sys.exit(1)
else:
    try:
        install_kv_quantization_check()
    except (ImportError, AttributeError) as exc:
        # Another mlx-lm version: keep its own behaviour.
        sys.stderr.write(f"KV cache quantization check is not available: {exc}\n")
    from mlx_lm.server import main

if __name__ == "__main__":
    main()
"#;

/// Start of the line the launcher prints when a loaded model cannot use a quantized KV cache.
pub const MLX_KV_QUANT_UNSUPPORTED: &str = "KV cache quantization is not supported by this model";

/// Writes `<runtime_dir>/tools/mlx-convert/enif_mlx_server.py` if missing or changed.
pub fn ensure_mlx_server_launcher(runtime_dir: &Path) -> std::io::Result<PathBuf> {
    let dir = runtime_dir.join("tools").join("mlx-convert");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(MLX_SERVER_LAUNCHER_NAME);
    let current = std::fs::read_to_string(&path).ok();
    if current.as_deref() != Some(MLX_SERVER_LAUNCHER_SCRIPT) {
        std::fs::write(&path, MLX_SERVER_LAUNCHER_SCRIPT)?;
    }
    Ok(path)
}

pub(crate) fn mlx_converter_status(
    runtime_dir: &Path,
    uv_path: Option<PathBuf>,
) -> ConverterToolStatus {
    let supported = is_mlx_supported();
    let unsupported_reason = (!supported).then(|| MLX_UNSUPPORTED_REASON.to_string());
    let tool_dir = runtime_dir.join("tools").join("mlx-convert");
    let python = venv_python_path(&tool_dir.join(".venv"));
    let meta = read_tool_meta(&tool_dir);
    let python_exists = python.is_file();
    let installed = supported && python_exists && meta.is_some();
    ConverterToolStatus {
        kind: ConverterToolKind::MlxConverter,
        supported,
        unsupported_reason,
        installed,
        version: meta.map(|m| m.version),
        python_path: python_exists.then_some(python),
        script_path: None,
        uv_path,
    }
}

/// Discovers sibling llama.cpp tools plus managed GGUF and MLX converter environments.
pub fn discover_converter_tools(config: &AppConfig, hw: &HardwareSnapshot) -> ConverterToolsStatus {
    let llama_tools = discover_llama_tools(config, hw);
    let uv_path = find_uv(&config.runtime_dir);
    let gguf_converter = gguf_converter_status(&config.runtime_dir, uv_path.clone());
    let mlx_converter = mlx_converter_status(&config.runtime_dir, uv_path);
    ConverterToolsStatus {
        llama_quantize: llama_tools.quantize,
        llama_imatrix: llama_tools.imatrix,
        gguf_converter,
        mlx_converter,
    }
}

fn configure_command(cmd: &mut Command) {
    cmd.stdin(Stdio::null()).kill_on_drop(true);
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
}

fn configure_uv_command(cmd: &mut Command, runtime_dir: &Path) {
    configure_command(cmd);
    let tools_dir = runtime_dir.join("tools");
    cmd.env("UV_PYTHON_INSTALL_DIR", tools_dir.join("python"));
    cmd.env("UV_CACHE_DIR", tools_dir.join("uv-cache"));
}

fn summarize_process_failure(
    label: &str,
    status: std::process::ExitStatus,
    stderr: &[u8],
    stdout: &[u8],
) -> InstallError {
    let err_text = String::from_utf8_lossy(stderr);
    let out_text = String::from_utf8_lossy(stdout);
    let detail = if !err_text.trim().is_empty() {
        err_text.trim()
    } else if !out_text.trim().is_empty() {
        out_text.trim()
    } else {
        ""
    };
    let lines: Vec<&str> = detail
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let tail = if lines.len() > 8 {
        lines[lines.len() - 8..].join(" | ")
    } else {
        lines.join(" | ")
    };
    if tail.is_empty() {
        InstallError::Verify(format!("{label} failed ({status})"))
    } else {
        InstallError::Verify(format!("{label} failed ({status}): {tail}"))
    }
}

fn is_numeric_llama_tag(tag: &str) -> bool {
    tag.starts_with('b') && tag.len() > 1 && tag[1..].bytes().all(|b| b.is_ascii_digit())
}

async fn ensure_uv<F>(
    http: &reqwest::Client,
    runtime_dir: &Path,
    on_progress: &mut F,
) -> Result<PathBuf, InstallError>
where
    F: FnMut(u64, u64, &str) + Send,
{
    if let Some(existing) = find_uv(runtime_dir) {
        return Ok(existing);
    }

    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let asset_name = select_uv_asset_name(os, arch).ok_or_else(|| {
        InstallError::Unsupported(format!(
            "No prebuilt uv archive is available for {os}/{arch}"
        ))
    })?;

    on_progress(0, 0, "Fetching latest uv release metadata...");
    let resp = http
        .get(UV_RELEASES_LATEST_URL)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await?;
    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        return Err(InstallError::ApiStatus(code, body));
    }
    let release: GhRelease = resp.json().await?;
    let asset = release
        .assets
        .iter()
        .find(|a| a.name == asset_name)
        .ok_or_else(|| {
            InstallError::Archive(format!(
                "Asset {asset_name} not found in uv release {}",
                release.tag_name
            ))
        })?;

    let uv_dir = runtime_dir.join("tools").join("uv");
    tokio::fs::create_dir_all(&uv_dir).await?;
    let archive_path = uv_dir.join(&asset.name);
    let label = format!("Downloading {} ({})...", asset.name, release.tag_name);
    download(
        http,
        &asset.browser_download_url,
        &archive_path,
        asset.size,
        &label,
        on_progress,
    )
    .await?;

    on_progress(1, 1, "Extracting uv...");
    let archive_clone = archive_path.clone();
    let dest_clone = uv_dir.clone();
    let extracted =
        tokio::task::spawn_blocking(move || extract_archive(&archive_clone, &dest_clone))
            .await
            .map_err(|e| InstallError::Archive(e.to_string()));
    let _ = tokio::fs::remove_file(&archive_path).await;
    extracted??;

    let uv_exe = find_binary_recursive(&uv_dir, uv_binary_name(), 3).ok_or_else(|| {
        InstallError::Archive(format!(
            "{} not found inside downloaded archive {}",
            uv_binary_name(),
            asset.name
        ))
    })?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = std::fs::metadata(&uv_exe) {
            let mut perms = meta.permissions();
            perms.set_mode(perms.mode() | 0o755);
            let _ = std::fs::set_permissions(&uv_exe, perms);
        }
    }

    tracing::info!("Installed uv {} at {}", release.tag_name, uv_exe.display());
    Ok(uv_exe)
}

async fn run_uv_command(
    uv_path: &Path,
    runtime_dir: &Path,
    args: &[&str],
    label: &str,
) -> Result<(), InstallError> {
    let mut cmd = Command::new(uv_path);
    cmd.args(args);
    configure_uv_command(&mut cmd, runtime_dir);
    let output = cmd.output().await?;
    if !output.status.success() {
        return Err(summarize_process_failure(
            label,
            output.status,
            &output.stderr,
            &output.stdout,
        ));
    }
    Ok(())
}

fn extract_convert_bundle(archive_path: &Path, tool_dir: &Path) -> Result<(), InstallError> {
    let file = std::fs::File::open(archive_path)?;
    let gz = flate2::read::GzDecoder::new(file);
    let mut archive = tar::Archive::new(gz);

    let staging = tool_dir.join(".extract-tmp");
    let _ = std::fs::remove_dir_all(&staging);
    std::fs::create_dir_all(&staging)?;

    let mut extracted_script = false;
    let extract_res: Result<(), InstallError> = (|| {
        for entry in archive.entries()? {
            let mut entry = entry?;
            if !entry.header().entry_type().is_file() {
                continue;
            }
            let path = entry.path()?;
            let mut components = path.components();
            // Skip the top-level GitHub archive directory (e.g. `llama.cpp-b13526/`).
            if components.next().is_none() {
                continue;
            }
            let mut rel = PathBuf::new();
            let mut safe = true;
            for c in components {
                match c {
                    std::path::Component::Normal(part) => rel.push(part),
                    _ => {
                        safe = false;
                        break;
                    }
                }
            }
            if !safe || rel.as_os_str().is_empty() {
                continue;
            }
            let is_script = rel == Path::new(CONVERT_SCRIPT_NAME);
            let is_conversion = rel.starts_with("conversion");
            let is_gguf_py = rel.starts_with("gguf-py");
            if !(is_script || is_conversion || is_gguf_py) {
                continue;
            }
            let out_path = staging.join(&rel);
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let mut out_file = std::fs::File::create(&out_path)?;
            std::io::copy(&mut entry, &mut out_file)?;
            if is_script {
                extracted_script = true;
            }
        }
        if !extracted_script {
            return Err(InstallError::Archive(format!(
                "{CONVERT_SCRIPT_NAME} not found inside llama.cpp source archive"
            )));
        }
        Ok(())
    })();

    if let Err(err) = extract_res {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(err);
    }

    // Only replace existing converter files after the staged extraction succeeds completely.
    let conversion_dir = tool_dir.join("conversion");
    let gguf_py_dir = tool_dir.join("gguf-py");
    let script_path = tool_dir.join(CONVERT_SCRIPT_NAME);
    let _ = std::fs::remove_dir_all(&conversion_dir);
    let _ = std::fs::remove_dir_all(&gguf_py_dir);
    if staging.join("conversion").is_dir() {
        std::fs::rename(staging.join("conversion"), &conversion_dir)?;
    }
    if staging.join("gguf-py").is_dir() {
        std::fs::rename(staging.join("gguf-py"), &gguf_py_dir)?;
    }
    std::fs::rename(staging.join(CONVERT_SCRIPT_NAME), &script_path)?;
    let _ = std::fs::remove_dir_all(&staging);
    Ok(())
}

async fn download_convert_bundle<F>(
    http: &reqwest::Client,
    tool_dir: &Path,
    llama_tag: Option<&str>,
    on_progress: &mut F,
) -> Result<String, InstallError>
where
    F: FnMut(u64, u64, &str) + Send,
{
    let candidates: Vec<(&str, String)> =
        match llama_tag.map(str::trim).filter(|t| is_numeric_llama_tag(t)) {
            Some(tag) => vec![
                (
                    tag,
                    format!("https://github.com/ggml-org/llama.cpp/archive/refs/tags/{tag}.tar.gz"),
                ),
                (
                    "master",
                    "https://github.com/ggml-org/llama.cpp/archive/refs/heads/master.tar.gz"
                        .to_string(),
                ),
            ],
            None => vec![(
                "master",
                "https://github.com/ggml-org/llama.cpp/archive/refs/heads/master.tar.gz"
                    .to_string(),
            )],
        };

    let archive_path = tool_dir.join(".llama-cpp-src.tar.gz");
    let mut last_err = None;
    for (tag, url) in candidates {
        let label = format!("Downloading llama.cpp converter sources ({tag})...");
        match download(http, &url, &archive_path, 0, &label, on_progress).await {
            Ok(()) => {
                on_progress(
                    0,
                    0,
                    "Extracting converter script, conversion/ and gguf-py/...",
                );
                let archive_clone = archive_path.clone();
                let dir_clone = tool_dir.to_path_buf();
                let extracted = tokio::task::spawn_blocking(move || {
                    extract_convert_bundle(&archive_clone, &dir_clone)
                })
                .await
                .map_err(|e| InstallError::Archive(e.to_string()));
                let _ = tokio::fs::remove_file(&archive_path).await;
                extracted??;
                return Ok(tag.to_string());
            }
            Err(InstallError::ApiStatus(404, _)) if tag != "master" => {
                tracing::warn!(
                    "llama.cpp source archive not found for tag {tag}; falling back to master"
                );
                continue;
            }
            Err(err) => {
                let _ = tokio::fs::remove_file(&archive_path).await;
                last_err = Some(err);
                break;
            }
        }
    }

    Err(last_err.unwrap_or_else(|| {
        InstallError::Archive(format!("Failed to download {CONVERT_SCRIPT_NAME}"))
    }))
}

async fn query_python_package_version(python: &Path, package: &str) -> Option<String> {
    let mut cmd = Command::new(python);
    cmd.args([
        "-c",
        &format!("import importlib.metadata; print(importlib.metadata.version('{package}'))"),
    ]);
    configure_command(&mut cmd);
    let output = cmd.output().await.ok()?;
    if !output.status.success() {
        return None;
    }
    let version = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!version.is_empty()).then_some(version)
}

/// Installs or repairs an optional `uv`-managed converter environment under `<runtime_dir>/tools/`.
pub async fn install_converter_tool<F>(
    runtime_dir: &Path,
    kind: ConverterToolKind,
    llama_tag: Option<&str>,
    mut on_progress: F,
) -> Result<ConverterToolStatus, InstallError>
where
    F: FnMut(u64, u64, &str) + Send,
{
    if kind == ConverterToolKind::MlxConverter && !is_mlx_supported() {
        return Err(InstallError::Unsupported(MLX_UNSUPPORTED_REASON.into()));
    }

    let http = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(Duration::from_secs(15))
        .build()?;

    let tools_dir = runtime_dir.join("tools");
    tokio::fs::create_dir_all(tools_dir.join("python")).await?;
    tokio::fs::create_dir_all(tools_dir.join("uv-cache")).await?;

    let uv_path = ensure_uv(&http, runtime_dir, &mut on_progress).await?;

    match kind {
        ConverterToolKind::GgufConverter => {
            let tool_dir = tools_dir.join("gguf-convert");
            let venv_dir = tool_dir.join(".venv");
            let python = venv_python_path(&venv_dir);
            let script = tool_dir.join(CONVERT_SCRIPT_NAME);
            tokio::fs::create_dir_all(&tool_dir).await?;

            on_progress(0, 0, "Creating Python 3.12 virtual environment...");
            let venv_str = venv_dir.to_string_lossy().into_owned();
            run_uv_command(
                &uv_path,
                runtime_dir,
                &["venv", "--clear", "--python", "3.12", &venv_str],
                "uv venv",
            )
            .await?;

            on_progress(0, 0, "Installing GGUF converter Python packages...");
            let python_str = python.to_string_lossy().into_owned();
            run_uv_command(
                &uv_path,
                runtime_dir,
                &[
                    "pip",
                    "install",
                    "--python",
                    &python_str,
                    "--index-strategy",
                    "unsafe-best-match",
                    "--extra-index-url",
                    "https://download.pytorch.org/whl/cpu",
                    "torch",
                    "safetensors",
                    "numpy",
                    "sentencepiece",
                    "transformers",
                    "pyyaml",
                    "protobuf",
                    "huggingface-hub",
                ],
                "uv pip install",
            )
            .await?;

            let tag_used =
                download_convert_bundle(&http, &tool_dir, llama_tag, &mut on_progress).await?;

            on_progress(0, 0, "Verifying convert_hf_to_gguf.py...");
            let mut verify = Command::new(&python);
            verify.arg(&script).arg("--help");
            configure_command(&mut verify);
            let output = verify.output().await?;
            if !output.status.success() {
                return Err(summarize_process_failure(
                    "convert_hf_to_gguf.py --help",
                    output.status,
                    &output.stderr,
                    &output.stdout,
                ));
            }

            write_tool_meta(&tool_dir, &ToolMeta { version: tag_used })?;
            on_progress(1, 1, "GGUF converter installed.");
            Ok(gguf_converter_status(runtime_dir, Some(uv_path)))
        }
        ConverterToolKind::MlxConverter => {
            let tool_dir = tools_dir.join("mlx-convert");
            let venv_dir = tool_dir.join(".venv");
            let python = venv_python_path(&venv_dir);
            tokio::fs::create_dir_all(&tool_dir).await?;

            on_progress(0, 0, "Creating Python 3.12 virtual environment...");
            let venv_str = venv_dir.to_string_lossy().into_owned();
            run_uv_command(
                &uv_path,
                runtime_dir,
                &["venv", "--clear", "--python", "3.12", &venv_str],
                "uv venv",
            )
            .await?;

            on_progress(0, 0, "Installing mlx-lm Python packages...");
            let python_str = python.to_string_lossy().into_owned();
            run_uv_command(
                &uv_path,
                runtime_dir,
                &[
                    "pip",
                    "install",
                    "--python",
                    &python_str,
                    "mlx-lm",
                    "huggingface-hub",
                ],
                "uv pip install",
            )
            .await?;

            on_progress(
                0,
                0,
                "Installing optional mlx-vlm package for vision models...",
            );
            if let Err(err) = run_uv_command(
                &uv_path,
                runtime_dir,
                &["pip", "install", "--python", &python_str, "mlx-vlm"],
                "uv pip install mlx-vlm",
            )
            .await
            {
                tracing::warn!(
                    "Optional mlx-vlm install failed; continuing with mlx-lm only: {err}"
                );
            }

            on_progress(0, 0, "Verifying mlx_lm.convert...");
            let mut verify = Command::new(&python);
            verify.args(["-m", "mlx_lm.convert", "--help"]);
            configure_command(&mut verify);
            let output = verify.output().await?;
            if !output.status.success() {
                return Err(summarize_process_failure(
                    "python -m mlx_lm.convert --help",
                    output.status,
                    &output.stderr,
                    &output.stdout,
                ));
            }

            let version = query_python_package_version(&python, "mlx-lm")
                .await
                .unwrap_or_else(|| "mlx-lm".to_string());
            write_tool_meta(&tool_dir, &ToolMeta { version })?;
            ensure_mlx_server_launcher(runtime_dir)?;
            on_progress(1, 1, "MLX converter installed.");
            Ok(mlx_converter_status(runtime_dir, Some(uv_path)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use enif_core::BackendPreference;

    fn test_temp_dir(prefix: &str) -> PathBuf {
        std::env::temp_dir().join(format!("enif-{prefix}-{}", uuid::Uuid::new_v4()))
    }

    fn minimal_hw() -> HardwareSnapshot {
        HardwareSnapshot {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            cpu_brand: "Test CPU".to_string(),
            cpu_physical_cores: 4,
            cpu_logical_cores: 8,
            cpu_usage_percent: 0.0,
            cpu_details: Default::default(),
            ram_total_bytes: 16 * 1024 * 1024 * 1024,
            ram_used_bytes: 0,
            ram_available_bytes: 16 * 1024 * 1024 * 1024,
            gpus: Vec::new(),
            recommended_backend: BackendPreference::Cpu,
        }
    }

    #[test]
    fn select_uv_asset_name_maps_all_supported_targets() {
        assert_eq!(
            select_uv_asset_name("windows", "x86_64"),
            Some("uv-x86_64-pc-windows-msvc.zip")
        );
        assert_eq!(
            select_uv_asset_name("windows", "aarch64"),
            Some("uv-aarch64-pc-windows-msvc.zip")
        );
        assert_eq!(
            select_uv_asset_name("macos", "aarch64"),
            Some("uv-aarch64-apple-darwin.tar.gz")
        );
        assert_eq!(
            select_uv_asset_name("macos", "x86_64"),
            Some("uv-x86_64-apple-darwin.tar.gz")
        );
        assert_eq!(
            select_uv_asset_name("linux", "x86_64"),
            Some("uv-x86_64-unknown-linux-gnu.tar.gz")
        );
        assert_eq!(
            select_uv_asset_name("linux", "aarch64"),
            Some("uv-aarch64-unknown-linux-gnu.tar.gz")
        );
        assert_eq!(select_uv_asset_name("freebsd", "x86_64"), None);
        assert_eq!(select_uv_asset_name("linux", "riscv64"), None);
    }

    #[test]
    fn discover_llama_tools_finds_sibling_binaries() {
        let root = test_temp_dir("llama-tools");
        let bin_dir = root.join("cpu").join("b1234").join("build").join("bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::write(bin_dir.join(crate::installer::server_binary_name()), "").unwrap();
        let expected_quantize = bin_dir.join(quantize_binary_name());
        let expected_imatrix = bin_dir.join(imatrix_binary_name());
        std::fs::write(&expected_quantize, "").unwrap();
        std::fs::write(&expected_imatrix, "").unwrap();
        std::fs::write(
            root.join("cpu").join("enif-runtime-meta.json"),
            r#"{"tag":"b1234","backend":"cpu","asset":"test","channel":"official","previous":null}"#,
        )
        .unwrap();

        let config = AppConfig {
            runtime_dir: root.clone(),
            backend_preference: BackendPreference::Cpu,
            custom_llama_server_path: None,
            ..AppConfig::default()
        };
        let found = discover_llama_tools(&config, &minimal_hw());
        assert_eq!(found.quantize, Some(expected_quantize));
        assert_eq!(found.imatrix, Some(expected_imatrix));
        assert_eq!(found.llama_tag.as_deref(), Some("b1234"));

        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn free_disk_bytes_reports_positive_for_existing_and_nested_missing_path() {
        let root = test_temp_dir("disk-space");
        std::fs::create_dir_all(&root).unwrap();

        let existing = free_disk_bytes(&root);
        assert!(existing.is_some_and(|n| n > 0), "got {existing:?}");

        let missing_child = root.join("does").join("not").join("exist").join("yet");
        let nested = free_disk_bytes(&missing_child);
        assert!(nested.is_some_and(|n| n > 0), "got {nested:?}");

        let _ = std::fs::remove_dir_all(root);
    }

    #[tokio::test]
    async fn mlx_converter_platform_gating() {
        assert_eq!(
            is_mlx_supported(),
            cfg!(all(target_os = "macos", target_arch = "aarch64"))
        );

        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let root = test_temp_dir("mlx-gate");
            let err =
                install_converter_tool(&root, ConverterToolKind::MlxConverter, None, |_, _, _| {})
                    .await
                    .unwrap_err();
            assert!(
                matches!(err, InstallError::Unsupported(_)),
                "expected Unsupported, got {err:?}"
            );
            let _ = std::fs::remove_dir_all(root);
        }
    }

    #[test]
    fn venv_python_path_matches_platform() {
        let venv = Path::new("tool").join(".venv");
        let expected = if cfg!(windows) {
            venv.join("Scripts").join("python.exe")
        } else {
            venv.join("bin").join("python")
        };
        assert_eq!(venv_python_path(&venv), expected);
    }

    #[test]
    fn extract_convert_bundle_keeps_converter_dirs_and_skips_unrelated() {
        let root = test_temp_dir("convert-bundle");
        std::fs::create_dir_all(&root).unwrap();
        let archive_path = root.join("llama-src.tar.gz");
        let tool_dir = root.join("tool");
        std::fs::create_dir_all(&tool_dir).unwrap();
        // Pre-seed stale file to verify cleanup before extraction.
        std::fs::create_dir_all(tool_dir.join("conversion")).unwrap();
        std::fs::write(tool_dir.join("conversion").join("stale.py"), b"old").unwrap();

        {
            let file = std::fs::File::create(&archive_path).unwrap();
            let gz = flate2::write::GzEncoder::new(file, flate2::Compression::fast());
            let mut tar = tar::Builder::new(gz);
            for (name, body) in [
                (
                    "llama.cpp-b13526/convert_hf_to_gguf.py",
                    b"print('ok')".as_slice(),
                ),
                (
                    "llama.cpp-b13526/conversion/__init__.py",
                    b"x = 1".as_slice(),
                ),
                (
                    "llama.cpp-b13526/gguf-py/gguf/__init__.py",
                    b"y = 2".as_slice(),
                ),
                ("llama.cpp-b13526/README.md", b"ignored".as_slice()),
            ] {
                let mut hdr = tar::Header::new_gnu();
                hdr.set_size(body.len() as u64);
                hdr.set_mode(0o644);
                hdr.set_cksum();
                tar.append_data(&mut hdr, name, body).unwrap();
            }
            let gz = tar.into_inner().unwrap();
            gz.finish().unwrap();
        }

        extract_convert_bundle(&archive_path, &tool_dir).unwrap();
        assert!(tool_dir.join(CONVERT_SCRIPT_NAME).is_file());
        assert!(tool_dir.join("conversion").join("__init__.py").is_file());
        assert!(
            tool_dir
                .join("gguf-py")
                .join("gguf")
                .join("__init__.py")
                .is_file()
        );
        assert!(!tool_dir.join("conversion").join("stale.py").exists());
        assert!(!tool_dir.join("README.md").exists());

        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn mlx_launcher_dispatches_vlm_with_clear_error() {
        let root = test_temp_dir("mlx-launcher");
        let path = ensure_mlx_server_launcher(&root).unwrap();
        let body = std::fs::read_to_string(&path).unwrap();
        assert!(body.contains("ENIF_MLX_VLM"));
        assert!(body.contains("mlx_vlm.server"));
        assert!(body.contains("mlx_lm.server"));
        assert!(body.contains("uv pip install mlx-vlm"));
        let check = body
            .find("        install_kv_quantization_check()")
            .expect("models must be tried with a quantized cache");
        let start = body
            .find("from mlx_lm.server import main")
            .expect("server import");
        assert!(
            check < start,
            "the check must be in place before the server"
        );
        assert!(
            body.contains(MLX_KV_QUANT_UNSUPPORTED),
            "auto-tune looks for this line"
        );
        let _ = std::fs::remove_dir_all(root);
    }
}
