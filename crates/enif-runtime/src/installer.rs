use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Duration;

use enif_core::{AppConfig, BackendPreference};
use enif_hw::HardwareSnapshot;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::AsyncWriteExt;

const LLAMA_CPP_RELEASES_API: &str =
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15";

#[derive(Debug, Error)]
pub enum InstallError {
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Archive error: {0}")]
    Archive(String),
    #[error("No compatible llama.cpp release asset found for {os}/{arch} ({backend:?})")]
    NoMatchingAsset {
        os: &'static str,
        arch: &'static str,
        backend: BackendPreference,
    },
    #[error("GitHub API returned status {0}: {1}")]
    ApiStatus(u16, String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeSource {
    Custom,
    Managed,
    SystemPath,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeBinary {
    pub path: PathBuf,
    pub backend: BackendPreference,
    pub version: Option<String>,
    pub source: RuntimeSource,
}

#[derive(Debug, Serialize, Deserialize)]
struct RuntimeMeta {
    tag: String,
    backend: BackendPreference,
    asset: String,
}

pub fn server_binary_name() -> &'static str {
    if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

/// Discovers the best available `llama-server` binary:
/// 1. Explicit custom path in `AppConfig`
/// 2. Managed binary inside `<runtime_dir>/<resolved_backend>/`
/// 3. Any other managed backend inside `<runtime_dir>/`
/// 4. `llama-server` on system `PATH`
pub fn discover_runtime(config: &AppConfig, hw: &HardwareSnapshot) -> Option<RuntimeBinary> {
    let resolved = hw.resolve_backend(config.backend_preference);

    if let Some(custom) = &config.custom_llama_server_path
        && custom.is_file()
    {
        return Some(RuntimeBinary {
            path: custom.clone(),
            backend: resolved,
            version: None,
            source: RuntimeSource::Custom,
        });
    }

    if let Some(found) = find_managed_in(&config.runtime_dir, resolved) {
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
            && let Some(found) = find_managed_in(&config.runtime_dir, candidate)
        {
            return Some(found);
        }
    }

    if let Some(path_bin) = find_on_path(server_binary_name()) {
        return Some(RuntimeBinary {
            path: path_bin,
            backend: resolved,
            version: None,
            source: RuntimeSource::SystemPath,
        });
    }

    None
}

fn find_managed_in(runtime_dir: &Path, backend: BackendPreference) -> Option<RuntimeBinary> {
    let dir = runtime_dir.join(backend.short_name());
    if !dir.is_dir() {
        return None;
    }
    let exe = find_binary_recursive(&dir, server_binary_name(), 3)?;
    let meta = std::fs::read_to_string(dir.join("enif-runtime-meta.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<RuntimeMeta>(&s).ok());
    Some(RuntimeBinary {
        path: exe,
        backend,
        version: meta.map(|m| m.tag),
        source: RuntimeSource::Managed,
    })
}

fn find_binary_recursive(dir: &Path, target_name: &str, depth: usize) -> Option<PathBuf> {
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

fn find_on_path(bin_name: &str) -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&paths) {
        let candidate = dir.join(bin_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[derive(Debug, Deserialize)]
struct GhRelease {
    tag_name: String,
    assets: Vec<GhAsset>,
}

#[derive(Debug, Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
    size: u64,
}

/// Downloads and extracts the latest official `ggml-org/llama.cpp` prebuilt binary for the
/// requested OS, architecture, and accelerator backend.
pub async fn install_llama_cpp<F>(
    backend: BackendPreference,
    runtime_dir: &Path,
    mut on_progress: F,
) -> Result<RuntimeBinary, InstallError>
where
    F: FnMut(u64, u64, &str),
{
    let http = reqwest::Client::builder()
        .user_agent("enif/0.1.0")
        .connect_timeout(Duration::from_secs(15))
        .build()?;

    on_progress(0, 0, "Fetching latest llama.cpp releases from GitHub...");
    let resp = http
        .get(LLAMA_CPP_RELEASES_API)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await?;
    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        return Err(InstallError::ApiStatus(code, body));
    }

    let releases: Vec<GhRelease> = resp.json().await?;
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

    let install_dir = runtime_dir.join(backend.short_name());
    tokio::fs::create_dir_all(&install_dir).await?;
    let archive_path = install_dir.join(&asset.name);

    on_progress(
        0,
        asset.size,
        &format!("Downloading {} ({})...", asset.name, release.tag_name),
    );
    let dl_resp = http.get(&asset.browser_download_url).send().await?;
    if !dl_resp.status().is_success() {
        let code = dl_resp.status().as_u16();
        let body = dl_resp.text().await.unwrap_or_default();
        return Err(InstallError::ApiStatus(code, body));
    }

    let total = dl_resp.content_length().unwrap_or(asset.size);
    let mut file = tokio::fs::File::create(&archive_path).await?;
    let mut stream = dl_resp.bytes_stream();
    let mut downloaded = 0u64;

    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        file.write_all(&chunk).await?;
        downloaded = downloaded.saturating_add(chunk.len() as u64);
        on_progress(
            downloaded,
            total,
            &format!("Downloading {} ({})...", asset.name, release.tag_name),
        );
    }
    file.flush().await?;
    drop(file);

    on_progress(total, total, "Extracting runtime archive...");
    let archive_clone = archive_path.clone();
    let dest_clone = install_dir.clone();
    tokio::task::spawn_blocking(move || extract_archive(&archive_clone, &dest_clone))
        .await
        .map_err(|e| InstallError::Archive(e.to_string()))??;

    let _ = tokio::fs::remove_file(&archive_path).await;

    // For CUDA builds, also grab the companion cudart runtime DLLs/libs if published in the same release.
    if backend == BackendPreference::Cuda
        && let Some(cudart) = select_cudart_companion(&release.assets, &asset.name)
    {
        let cudart_path = install_dir.join(&cudart.name);
        on_progress(
            0,
            cudart.size,
            &format!("Downloading CUDA runtime {}...", cudart.name),
        );
        if let Ok(c_resp) = http.get(&cudart.browser_download_url).send().await
            && c_resp.status().is_success()
        {
            let c_total = c_resp.content_length().unwrap_or(cudart.size);
            let mut c_file = tokio::fs::File::create(&cudart_path).await?;
            let mut c_stream = c_resp.bytes_stream();
            let mut c_done = 0u64;
            while let Some(chunk) = c_stream.next().await {
                let chunk = chunk?;
                c_file.write_all(&chunk).await?;
                c_done = c_done.saturating_add(chunk.len() as u64);
                on_progress(
                    c_done,
                    c_total,
                    &format!("Downloading CUDA runtime {}...", cudart.name),
                );
            }
            c_file.flush().await?;
            drop(c_file);
            on_progress(c_total, c_total, "Extracting CUDA runtime libraries...");
            let c_clone = cudart_path.clone();
            let d_clone = install_dir.clone();
            let _ = tokio::task::spawn_blocking(move || extract_archive(&c_clone, &d_clone)).await;
            let _ = tokio::fs::remove_file(&cudart_path).await;
        }
    }

    let exe = find_binary_recursive(&install_dir, server_binary_name(), 4).ok_or_else(|| {
        InstallError::Archive(format!(
            "{} not found inside downloaded archive {}",
            server_binary_name(),
            asset.name
        ))
    })?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = std::fs::metadata(&exe) {
            let mut perms = meta.permissions();
            perms.set_mode(0o755);
            let _ = std::fs::set_permissions(&exe, perms);
        }
    }

    let meta = RuntimeMeta {
        tag: release.tag_name.clone(),
        backend,
        asset: asset.name.clone(),
    };
    if let Ok(json) = serde_json::to_string_pretty(&meta) {
        let _ = tokio::fs::write(install_dir.join("enif-runtime-meta.json"), json).await;
    }

    on_progress(total, total, "Runtime installed.");

    Ok(RuntimeBinary {
        path: exe,
        backend,
        version: Some(release.tag_name.clone()),
        source: RuntimeSource::Managed,
    })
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

fn extract_archive(archive_path: &Path, dest_dir: &Path) -> Result<(), InstallError> {
    let name = archive_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();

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
            } else {
                if let Some(parent) = out_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let mut out = std::fs::File::create(&out_path)?;
                std::io::copy(&mut entry, &mut out)?;
            }
        }
        Ok(())
    } else if name.ends_with(".tar.gz") || name.ends_with(".tgz") {
        let file = std::fs::File::open(archive_path)?;
        let gz = flate2::read::GzDecoder::new(file);
        let mut archive = tar::Archive::new(gz);
        for entry in archive.entries()? {
            let mut entry = entry?;
            let rel = entry.path()?.into_owned();
            // Guard against path traversal.
            if rel.components().any(|c| {
                matches!(
                    c,
                    std::path::Component::ParentDir | std::path::Component::RootDir
                )
            }) {
                continue;
            }
            let out_path = dest_dir.join(rel);
            if entry.header().entry_type().is_dir() {
                std::fs::create_dir_all(&out_path)?;
            } else if entry.header().entry_type().is_file() {
                if let Some(parent) = out_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let mut out = std::fs::File::create(&out_path)?;
                let mut buf = Vec::new();
                entry.read_to_end(&mut buf)?;
                std::io::Write::write_all(&mut out, &buf)?;
            }
        }
        Ok(())
    } else {
        Err(InstallError::Archive(format!(
            "Unsupported archive format: {name}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
